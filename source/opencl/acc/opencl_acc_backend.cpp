// Danu (GPL-3.0), 2026-12-08: the OpenCL back end for the dense loops of the
// CPU ACC solver (see gpu/acc_backend.h), for Intel Arc / Iris, AMD and other
// OpenCL 1.2+ GPUs. The OpenCL twin of metal/acc/metal_acc_backend.mm.
//
// The arrays the kernels change are moved into page-aligned allocations that
// back CL_MEM_USE_HOST_PTR buffers, and the Arrays pointers are pointed at
// them. Between GPU passes the buffers are mapped, so the stock CPU routines
// that IterateQ still runs (boundaries, point sources, DryCheck, rain, mass,
// output) work on the same memory. On integrated GPUs (Intel, AMD APUs) and
// CPU devices mapping is free; on discrete GPUs it copies. Read-only inputs
// (DEM, ChanMask, Manning's n) are copied to the device once.
// finish() copies the arrays back into their original allocations and
// restores the pointers, so LF's clean-up frees what it allocated.
//
// On a device with its own memory (a discrete card; or DANU_OPENCL_MIRROR=1,
// which tests this path on any device) mapping means copying, so only the
// five arrays the stock CPU code touches every step (H, Qx, Qy, Qxold, Qyold:
// "hot") move each pass. The other eight (velocities, maxima, inundation
// times: "cold") stay on the device and the CPU gets them from sync_cold(),
// which IterateQ calls before it reads or writes them (resetting the
// inundation time, gauge velocities, hazard, checkpoints, regular output).
// There the arrays are separate device buffers and the Arrays pointers are
// not changed, so a missed sync reads stale data and shows up in the tests.
#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif
#include "../../gpu/acc_backend.h"
#include "opencl_acc_source.h"
#include "../opencl_select.h"
#include <vector>
#include <string>
#include <cstring>
#include <cstdlib>
#include <algorithm>


// the build options for a device: Danu's, plus -DDANU_NO_FP64=1 without doubles
static std::string danu_cl_build_options(cl_device_id dev)
{
	std::string o = "-cl-std=CL1.2 -cl-fp32-correctly-rounded-divide-sqrt";
	size_t n = 0;
	std::string ext;
	if (clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, 0, NULL, &n) == CL_SUCCESS && n > 0)
	{
		ext.assign(n, '\0');
		clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, n, &ext[0], NULL);
	}
	if (ext.find("cl_khr_fp64") == std::string::npos) o += " -DDANU_NO_FP64=1";
	return o;
}

namespace {

static const cl_uint kSegLen = 256;

static void *aligned_alloc_4k(size_t bytes)
{
#ifdef _WIN32
	return _aligned_malloc(bytes, 4096);
#else
	void *p = NULL;
	if (posix_memalign(&p, 4096, bytes) != 0) return NULL;
	return p;
#endif
}

static void aligned_free_4k(void *p)
{
#ifdef _WIN32
	_aligned_free(p);
#else
	free(p);
#endif
}

class OpenClAccBackend : public DanuAccBackend
{
	Pars *Par;
	Arrays *Arr;
	int verbose;
	bool ok;
	bool started;          // the constructor finished: every later failure stops the run
	const char *fail_at;   // DANU_OPENCL_ACC_FAIL: the first mid-run call of this name is treated as failed (tests)
	cl_context ctx;
	cl_device_id dev;
	cl_command_queue q;
	cl_program prog;
	cl_kernel kMax, kFx, kFy, kH, kQs, kMaxima, kDry;
	cl_mem bParams, bParamsQ, bSeg, bCount, bList, bDummy;
	cl_mem bDEM, bMask, bN;
	cl_mem bH, bQx, bQy, bQxold, bQyold, bVx, bVy, bMaxVx, bMaxVy, bInit, bTotal, bMaxH, bMaxHtm;
	cl_uint nseg;
	size_t local2[2];
	bool max_ready, pending, host_owned;
	bool mirror, cold_synced;
	std::vector<int> cand;
	std::vector<float> segHost;
	std::string devname;

	struct Moved { void **field; void *orig; void *mem; size_t bytes; cl_mem buf; bool hot; };
	std::vector<Moved> moved;

	// While the back end is being set up a failure only marks it unusable and
	// the factory falls back to the CPU loops. Once a run is under way, a failed
	// launch or transfer leaves the arrays stale and every later step builds on
	// them, so it stops the run like the SWE device does. Before (Danu
	// 2026-12-20, issue #48) it only set ok, which nothing read after
	// construction: a mid-run driver error let the simulation finish normally,
	// exit 0, with results from buffers that were never updated again.
	bool check(cl_int e, const char *what)
	{
		if (started && fail_at && !strcmp(what, fail_at)) { e = CL_OUT_OF_RESOURCES; fail_at = NULL; }
		if (e == CL_SUCCESS) return true;
		if (started)
		{
			printf("\nDanu: OpenCL ACC: %s failed (%d); results are not reliable; stopping\n", what, (int)e);
			fprintf(stderr, "Danu: OpenCL ACC: %s failed (%d); results are not reliable; stopping\n", what, (int)e);
			exit(1);
		}
		if (verbose) printf("OpenCL ACC: %s failed (%d)\n", what, (int)e);
		ok = false;
		return false;
	}

	// a buffer the CPU and GPU share, in place of *field (mirror mode: a
	// device copy of *field, which stays the host copy)
	cl_mem move(void **field, size_t bytes, bool hot)
	{
		if (*field == NULL || !ok) return bDummy;
		cl_int e;
		if (mirror)
		{
			cl_mem b = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, bytes, *field, &e);
			if (!check(e, "clCreateBuffer")) return bDummy;
			moved.push_back({field, *field, *field, bytes, b, hot});
			return b;
		}
		size_t padded = (bytes + 4095) & ~(size_t)4095;
		void *mem = aligned_alloc_4k(padded);
		if (!mem) { ok = false; return bDummy; }
		memset(mem, 0, padded);
		memcpy(mem, *field, bytes);
		cl_mem b = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, padded, mem, &e);
		if (!check(e, "clCreateBuffer")) { aligned_free_4k(mem); return bDummy; }
		moved.push_back({field, *field, mem, bytes, b, hot});
		*field = mem;
		return b;
	}

	// a device copy of an input the CPU only reads
	cl_mem copy_in(const void *src, size_t bytes)
	{
		if (src == NULL || !ok) return bDummy;
		cl_int e;
		cl_mem b = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, (void *)src, &e);
		if (!check(e, "clCreateBuffer")) return bDummy;
		return b;
	}

	cl_mem scratch(size_t bytes)
	{
		cl_int e;
		cl_mem b = clCreateBuffer(ctx, CL_MEM_READ_WRITE, bytes, NULL, &e);
		check(e, "clCreateBuffer");
		return b;
	}

	cl_kernel kernel(const char *fn)
	{
		cl_int e;
		cl_kernel k = clCreateKernel(prog, fn, &e);
		check(e, fn);
		return k;
	}

	void arg(cl_kernel k, cl_uint i, cl_mem b) { check(clSetKernelArg(k, i, sizeof(cl_mem), &b), "clSetKernelArg"); }
	template <class T> void argv(cl_kernel k, cl_uint i, T v) { check(clSetKernelArg(k, i, sizeof(T), &v), "clSetKernelArg"); }

	// The CPU gives the shared buffers to the GPU, or takes them back.
	void to_device()
	{
		if (!host_owned) return;
		if (mirror)
		{
			for (size_t k = 0; k < moved.size(); k++)
				if (moved[k].hot || cold_synced)
					check(clEnqueueWriteBuffer(q, moved[k].buf, CL_TRUE, 0, moved[k].bytes, moved[k].mem, 0, NULL, NULL), "write array");
			cold_synced = false;
		}
		else
		{
			for (size_t k = 0; k < moved.size(); k++)
				clEnqueueUnmapMemObject(q, moved[k].buf, moved[k].mem, 0, NULL, NULL);
		}
		host_owned = false;
	}

	void to_host()
	{
		if (host_owned) return;
		if (mirror)
		{
			for (size_t k = 0; k < moved.size(); k++)
				if (moved[k].hot)
					check(clEnqueueReadBuffer(q, moved[k].buf, CL_TRUE, 0, moved[k].bytes, moved[k].mem, 0, NULL, NULL), "read array");
			host_owned = true;
			return;
		}
		cl_int e = CL_SUCCESS;
		for (size_t k = 0; k < moved.size(); k++)
		{
			size_t padded = (moved[k].bytes + 4095) & ~(size_t)4095;
			cl_bool last = (k + 1 == moved.size()) ? CL_TRUE : CL_FALSE;
			void *p = clEnqueueMapBuffer(q, moved[k].buf, last, CL_MAP_READ | CL_MAP_WRITE,
				0, padded, 0, NULL, NULL, &e);
			// A CL_MEM_USE_HOST_PTR buffer mapped at offset 0 returns a pointer
			// derived from mem, i.e. normally mem itself (OpenCL 1.2, 5.4.3).
			// Unlike the SWE device, the stock CPU ACC routines dereference the
			// Arrays pointers (pointed at mem) directly, so a driver that staged
			// the map to a different address could not be followed without
			// re-pointing them mid-run; rather than risk silent corruption we
			// require identity and abort cleanly if a non-conformant driver ever
			// breaks it (Danu 2026-12-15).
			if (e != CL_SUCCESS || p != moved[k].mem)
			{
				printf("\nDanu: OpenCL map failed (%d); results are not reliable\n", (int)e);
				exit(1);
			}
		}
		clFinish(q);
		host_owned = true;
	}

	void launch(cl_kernel k, size_t gx, size_t gy)
	{
		size_t g[2], l[2];
		if (gy <= 1)
		{
			l[0] = 256 < local2[0] * local2[1] ? 256 : local2[0] * local2[1];
			g[0] = (gx + l[0] - 1) / l[0] * l[0];
			check(clEnqueueNDRangeKernel(q, k, 1, NULL, g, l, 0, NULL, NULL), "launch");
			return;
		}
		l[0] = local2[0]; l[1] = local2[1];
		g[0] = (gx + l[0] - 1) / l[0] * l[0];
		g[1] = (gy + l[1] - 1) / l[1] * l[1];
		check(clEnqueueNDRangeKernel(q, k, 2, NULL, g, l, 0, NULL, NULL), "launch");
	}

	NUMERIC_TYPE reduce_seg()
	{
		check(clEnqueueReadBuffer(q, bSeg, CL_TRUE, 0, sizeof(float) * segHost.size(), segHost.data(), 0, NULL, NULL), "read max");
		NUMERIC_TYPE Hmax = C(0.0);
		for (size_t k = 0; k < segHost.size(); k++) Hmax = getmax(Hmax, segHost[k]);
		return Hmax;
	}

	void set_params(const DanuAccParams &P)
	{
		check(clEnqueueWriteBuffer(q, bParams, CL_FALSE, 0, sizeof(DanuAccParams), &P, 0, NULL, NULL), "params");
	}

	// Try one device: divide and sqrt rounded like the CPU's, a context, a
	// queue and the kernels built. On success dev, ctx, q and prog are set; on
	// failure they are released again and why says what was wrong.
	bool try_device(cl_device_id d, std::string &why)
	{
		std::string nm = danu_opencl_device_name(d);
		cl_device_fp_config fp = 0;
		clGetDeviceInfo(d, CL_DEVICE_SINGLE_FP_CONFIG, sizeof fp, &fp, NULL);
		if (!(fp & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT))
		{
			why = nm + " cannot round divide and sqrt like the CPU";
			return false;
		}
		cl_int e;
		ctx = clCreateContext(NULL, 1, &d, NULL, NULL, &e);
		if (e != CL_SUCCESS) { ctx = NULL; why = nm + ": clCreateContext failed (" + std::to_string((int)e) + ")"; return false; }
		q = clCreateCommandQueue(ctx, d, 0, &e);
		if (e != CL_SUCCESS)
		{
			why = nm + ": clCreateCommandQueue failed (" + std::to_string((int)e) + ")";
			q = NULL; clReleaseContext(ctx); ctx = NULL;
			return false;
		}
		const char *src = danu_opencl_acc_source;
		prog = clCreateProgramWithSource(ctx, 1, &src, NULL, &e);
		if (e == CL_SUCCESS) e = clBuildProgram(prog, 1, &d, danu_cl_build_options(d).c_str(), NULL, NULL);
		if (e != CL_SUCCESS)
		{
			std::string log;
			if (prog)
			{
				size_t n = 0;
				clGetProgramBuildInfo(prog, d, CL_PROGRAM_BUILD_LOG, 0, NULL, &n);
				log.assign(n, '\0');
				clGetProgramBuildInfo(prog, d, CL_PROGRAM_BUILD_LOG, n, &log[0], NULL);
				clReleaseProgram(prog); prog = NULL;
			}
			why = "kernel build failed on " + nm + ":\n" + log;
			clReleaseCommandQueue(q); q = NULL;
			clReleaseContext(ctx); ctx = NULL;
			return false;
		}
		dev = d;
		devname = nm;
		return true;
	}

	// The device: the one DANU_OPENCL_DEVICE names, which is the only one tried,
	// or else the first device Danu can use, GPUs first (opencl_select.h). A
	// device that is refused is reported when it was named, when the listing is
	// verbose, or when no device at all could be used (Danu 2026-12-20, #49).
	bool pick_device()
	{
		std::vector<cl_device_id> devs;
		std::vector<bool> is_gpu;
		danu_opencl_enumerate(devs, is_gpu);
		if (verbose)
			for (size_t i = 0; i < devs.size(); i++)
				printf("OpenCL ACC: device %d: %s%s\n", (int)i, danu_opencl_device_name(devs[i]).c_str(), is_gpu[i] ? " (GPU)" : "");
		const char *want = getenv("DANU_OPENCL_DEVICE");
		std::vector<int> order;
		std::string why;
		if (!danu_opencl_order(want, is_gpu, order, why))
		{
			if (want || verbose) printf("OpenCL ACC: %s\n", why.c_str());
			return false;
		}
		for (size_t k = 0; k < order.size(); k++)
		{
			if (try_device(devs[order[k]], why)) return true;
			if (want || verbose || k + 1 == order.size())
				printf("OpenCL ACC: device %d: %s\n", order[k], why.c_str());
		}
		return false;
	}

public:
	OpenClAccBackend(Pars *p, Arrays *a, int verb) : Par(p), Arr(a), verbose(verb), ok(true),
		started(false), fail_at(getenv("DANU_OPENCL_ACC_FAIL")),
		ctx(NULL), dev(NULL), q(NULL), prog(NULL),
		kMax(NULL), kFx(NULL), kFy(NULL), kH(NULL), kQs(NULL), kMaxima(NULL), kDry(NULL),
		bParams(NULL), bParamsQ(NULL), bSeg(NULL), bCount(NULL), bList(NULL), bDummy(NULL),
		bDEM(NULL), bMask(NULL), bN(NULL),
		max_ready(false), pending(false), host_owned(false), mirror(false), cold_synced(false)
	{
		// pick_device() leaves dev, ctx, q and prog set, the kernels built
		if (!pick_device()) { ok = false; return; }
		{
			cl_bool unified = CL_FALSE;
			clGetDeviceInfo(dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof unified, &unified, NULL);
			mirror = !unified || getenv("DANU_OPENCL_MIRROR") != NULL;
		}
		kMax = kernel("acc_segment_max_h");
		kFx = kernel("acc_faces_x");
		kFy = kernel("acc_faces_y");
		kH = kernel("acc_update_h");
		kQs = kernel("acc_update_qs");
		kMaxima = kernel("acc_maxima");
		kDry = kernel("acc_dry_candidates");
		if (!ok) return;

		// the work-group size: the device limit, and each kernel's own limit,
		// which a device may set lower (then every launch would fail with
		// CL_INVALID_WORK_GROUP_SIZE); the SWE device does the same
		size_t wg = 0;
		clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof wg, &wg, NULL);
		cl_kernel all[7] = {kMax, kFx, kFy, kH, kQs, kMaxima, kDry};
		for (int k = 0; k < 7; k++)
		{
			size_t kw = 0;
			if (clGetKernelWorkGroupInfo(all[k], dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof kw, &kw, NULL) == CL_SUCCESS && kw > 0 && kw < wg) wg = kw;
		}
		if (wg == 0) wg = 64;
		local2[0] = 32; local2[1] = 8;
		while (local2[0] * local2[1] > wg && local2[1] > 1) local2[1] /= 2;
		while (local2[0] * local2[1] > wg && local2[0] > 1) local2[0] /= 2;

		const size_t nc = (size_t)Par->xsz * Par->ysz;
		const size_t nq = (size_t)(Par->xsz + 1) * (Par->ysz + 1);
		const size_t F = sizeof(NUMERIC_TYPE);
		bDummy = scratch(64);
		bParams = scratch(sizeof(DanuAccParams));
		bParamsQ = scratch(sizeof(DanuAccParams));
		nseg = (cl_uint)((Par->xsz + kSegLen - 1) / kSegLen);
		segHost.resize((size_t)nseg * Par->ysz);
		bSeg = scratch(sizeof(float) * segHost.size());
		bCount = scratch(sizeof(cl_uint));
		bList = scratch(sizeof(int) * nc);
		if (!ok) return;
		{
			DanuAccParams Q; memset(&Q, 0, sizeof Q);
			Q.xsz = Par->xsz; Q.ysz = Par->ysz; Q.dA = Par->dA;
			check(clEnqueueWriteBuffer(q, bParamsQ, CL_TRUE, 0, sizeof Q, &Q, 0, NULL, NULL), "params");
		}

		bDEM = copy_in(Arr->DEM, nc * F);
		bMask = copy_in(Arr->ChanMask, nc * sizeof(int));
		bN = copy_in(Arr->Manningsn, nc * F);
		bH = move((void **)&Arr->H, nc * F, true);
		bQx = move((void **)&Arr->Qx, nq * F, true);
		bQy = move((void **)&Arr->Qy, nq * F, true);
		bQxold = move((void **)&Arr->Qxold, nq * F, true);
		bQyold = move((void **)&Arr->Qyold, nq * F, true);
		bVx = move((void **)&Arr->Vx, nq * F, false);
		bVy = move((void **)&Arr->Vy, nq * F, false);
		bMaxVx = move((void **)&Arr->maxVx, nq * F, false);
		bMaxVy = move((void **)&Arr->maxVy, nq * F, false);
		bInit = move((void **)&Arr->initHtm, nc * F, false);
		bTotal = move((void **)&Arr->totalHtm, nc * F, false);
		bMaxH = move((void **)&Arr->maxH, nc * F, false);
		bMaxHtm = move((void **)&Arr->maxHtm, nc * F, false);
		if (!ok) return;

		// the arguments that never change
		arg(kMax, 0, bParamsQ); arg(kMax, 1, bH); arg(kMax, 2, bMask); arg(kMax, 3, bSeg); argv(kMax, 4, kSegLen);
		cl_kernel kf[2] = {kFx, kFy};
		for (int s = 0; s < 2; s++)
		{
			arg(kf[s], 0, bParams); arg(kf[s], 1, bDEM); arg(kf[s], 2, bH); arg(kf[s], 3, bQxold);
			arg(kf[s], 4, bQyold); arg(kf[s], 5, bN); arg(kf[s], 6, bMask);
		}
		arg(kFx, 7, bQx); arg(kFx, 8, bVx); arg(kFx, 9, bMaxVx);
		arg(kFy, 7, bQy); arg(kFy, 8, bVy); arg(kFy, 9, bMaxVy);
		arg(kH, 0, bParams); arg(kH, 1, bQx); arg(kH, 2, bQy); arg(kH, 3, bMask); arg(kH, 4, bH);
		arg(kQs, 0, bParamsQ); arg(kQs, 1, bQx); arg(kQs, 2, bQy); arg(kQs, 3, bQxold); arg(kQs, 4, bQyold);
		arg(kMaxima, 5, bH); arg(kMaxima, 6, bInit); arg(kMaxima, 7, bTotal); arg(kMaxima, 8, bMaxH); arg(kMaxima, 9, bMaxHtm);
		arg(kDry, 0, bParams); arg(kDry, 1, bH); arg(kDry, 2, bQx); arg(kDry, 3, bQy); arg(kDry, 4, bCount); arg(kDry, 5, bList);

		// the CPU owns the shared buffers until the first GPU pass
		host_owned = false;
		to_host();
		if (verbose) printf("OpenCL ACC: %s, %zu cells%s\n", devname.c_str(), nc, mirror ? ", arrays copied (separate device memory)" : "");
		started = true;
	}

	bool usable() const { return ok; }
	const char *name() const { return "the OpenCL GPU"; }

	NUMERIC_TYPE max_h()
	{
		if (max_ready) { max_ready = false; return reduce_seg(); }
		to_device();
		launch(kMax, nseg, Par->ysz);
		NUMERIC_TYPE m = reduce_seg();
		to_host();
		return m;
	}

	void faces(const DanuAccParams &P)
	{
		to_device();
		set_params(P);
		cl_uint zero = 0;
		check(clEnqueueWriteBuffer(q, bCount, CL_FALSE, 0, sizeof zero, &zero, 0, NULL, NULL), "count");
		launch(kFx, Par->xsz - 1, Par->ysz);
		launch(kFy, Par->xsz, Par->ysz - 1);
		// in-order queue: the candidates start after both face passes
		launch(kDry, Par->xsz, Par->ysz);
		to_host();
	}

	void encode_update_h() { launch(kH, Par->xsz, Par->ysz); }

	void update_h(const DanuAccParams &P, int defer)
	{
		if (defer) { pending_P = P; pending = true; return; }
		to_device();
		set_params(P);
		encode_update_h();
		to_host();
	}

	void dry_check(NUMERIC_TYPE Tstep, NUMERIC_TYPE dA, NUMERIC_TYPE DepthThresh)
	{
		cl_uint n = 0;
		check(clEnqueueReadBuffer(q, bCount, CL_TRUE, 0, sizeof n, &n, 0, NULL, NULL), "count");
		if (n == 0) return;
		cand.resize(n);
		check(clEnqueueReadBuffer(q, bList, CL_TRUE, 0, sizeof(int) * n, cand.data(), 0, NULL, NULL), "list");
		std::sort(cand.begin(), cand.end());
		const int xsz = Par->xsz;
		for (size_t k = 0; k < cand.size(); k++)
		{
			int p = cand[k];
			if (Arr->H[p] > DepthThresh)
				danu_dry_check_cell(p % xsz, p / xsz, xsz, Tstep, dA, Arr->H + p, Arr->Qx, Arr->Qy);
		}
	}

	void end_step(NUMERIC_TYPE dxinv, int do_maxima, NUMERIC_TYPE t, NUMERIC_TYPE Tstep, NUMERIC_TYPE DepthThresh)
	{
		to_device();
		if (pending)
		{
			set_params(pending_P);
			encode_update_h();
			pending = false;
		}
		argv(kQs, 5, (float)dxinv);
		launch(kQs, Par->xsz + 1, Par->ysz + 1);
		if (do_maxima)
		{
			argv(kMaxima, 0, (float)t); argv(kMaxima, 1, (float)Tstep);
			argv(kMaxima, 2, (float)DepthThresh); argv(kMaxima, 3, (float)NULLVAL);
			argv(kMaxima, 4, (int)(Par->xsz * Par->ysz));
			launch(kMaxima, (size_t)Par->xsz * Par->ysz, 1);
		}
		launch(kMax, nseg, Par->ysz);
		to_host();
		max_ready = true;
	}

	// the CPU gets the cold arrays (velocities, maxima, inundation times) from
	// the device; only a device with its own memory needs it
	void sync_cold()
	{
		if (!mirror || host_owned == false || cold_synced) return;
		for (size_t k = 0; k < moved.size(); k++)
			if (!moved[k].hot)
				check(clEnqueueReadBuffer(q, moved[k].buf, CL_TRUE, 0, moved[k].bytes, moved[k].mem, 0, NULL, NULL), "read array");
		cold_synced = true;
	}

	void finish()
	{
		if (mirror)
		{
			if (q)
				for (size_t k = 0; k < moved.size(); k++)
					check(clEnqueueReadBuffer(q, moved[k].buf, CL_TRUE, 0, moved[k].bytes, moved[k].mem, 0, NULL, NULL), "read array");
			for (size_t k = 0; k < moved.size(); k++) clReleaseMemObject(moved[k].buf);
			moved.clear();
			host_owned = false;
			return;
		}
		if (q) to_host();
		for (size_t k = 0; k < moved.size(); k++)
		{
			memcpy(moved[k].orig, moved[k].mem, moved[k].bytes);
			*moved[k].field = moved[k].orig;
			// unmap, release, then free the host memory behind the buffer
			clEnqueueUnmapMemObject(q, moved[k].buf, moved[k].mem, 0, NULL, NULL);
		}
		if (q) clFinish(q);
		for (size_t k = 0; k < moved.size(); k++)
		{
			clReleaseMemObject(moved[k].buf);
			aligned_free_4k(moved[k].mem);
		}
		moved.clear();
		host_owned = false;
	}

	~OpenClAccBackend()
	{
		finish();
		cl_kernel ks[7] = {kMax, kFx, kFy, kH, kQs, kMaxima, kDry};
		for (int k = 0; k < 7; k++) if (ks[k]) clReleaseKernel(ks[k]);
		// the inputs may share bDummy; release each handle once
		cl_mem ms[9] = {bParams, bParamsQ, bSeg, bCount, bList, bDEM, bMask, bN, bDummy};
		for (int k = 0; k < 9; k++)
		{
			if (!ms[k]) continue;
			bool seen = false;
			for (int j = 0; j < k; j++) if (ms[j] == ms[k]) seen = true;
			if (!seen) clReleaseMemObject(ms[k]);
		}
		if (prog) clReleaseProgram(prog);
		if (q) clReleaseCommandQueue(q);
		if (ctx) clReleaseContext(ctx);
	}

	DanuAccParams pending_P;
};

} // namespace

DanuAccBackend *danu_make_opencl_acc_backend(States *S, Pars *Par, Solver *Sol, Arrays *Arr, int verbose)
{
	(void)S; (void)Sol;
	if (sizeof(NUMERIC_TYPE) != 4)
	{
		printf("\nDanu: OpenCL ACC needs the single-precision build (config.float.cmake)\n");
		return NULL;
	}
	OpenClAccBackend *b = new OpenClAccBackend(Par, Arr, verbose);
	if (b->usable()) return b;
	delete b;
	return NULL;
}
