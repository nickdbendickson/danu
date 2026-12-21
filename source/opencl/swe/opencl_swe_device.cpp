// Danu (GPL-3.0), 2026-12-08: the OpenCL device for the shallow-water kernels
// (FV2, DG2; gpu/swe/swe_device.h), for Intel Arc / Iris, AMD, NVIDIA and other
// OpenCL 1.2 devices. Every buffer is page-aligned host memory behind a
// CL_MEM_USE_HOST_PTR buffer: the host maps it to read or write it (free on
// integrated GPUs and CPU devices, a copy on discrete GPUs).
#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif
#include "../../gpu/swe/swe_device.h"
#include "opencl_swe_source.h"
#include "../opencl_select.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace danu {
namespace swe {
namespace {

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


void *aligned_alloc_4k(size_t bytes)
{
#ifdef _WIN32
	return _aligned_malloc(bytes, 4096);
#else
	void *p = NULL;
	if (posix_memalign(&p, 4096, bytes) != 0) return NULL;
	return p;
#endif
}

void aligned_free_4k(void *p)
{
#ifdef _WIN32
	_aligned_free(p);
#else
	free(p);
#endif
}

class OpenClDevice : public Device
{
	int verbose;
	bool ok, host_owned, args_set;
	cl_context ctx;
	cl_device_id dev;
	cl_command_queue q;
	cl_program prog;
	cl_kernel kern[2];
	cl_mem mem[B_COUNT];
	void *host[B_COUNT];
	void *mapped[B_COUNT];   // pointer clEnqueueMapBuffer returned (need not equal host[])
	size_t bytes[B_COUNT];
	size_t local2[2], local1;
	std::string devname;

	bool check(cl_int e, const char *what)
	{
		if (e == CL_SUCCESS) return true;
		printf("Danu OpenCL: %s failed (%d)\n", what, (int)e);
		ok = false;
		return false;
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
		const char *src = danu_opencl_swe_source;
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
		devname = std::string("OpenCL ") + nm;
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
				printf("Danu OpenCL: device %d: %s%s\n", (int)i, danu_opencl_device_name(devs[i]).c_str(), is_gpu[i] ? " (GPU)" : "");
		const char *want = getenv("DANU_OPENCL_DEVICE");
		std::vector<int> order;
		std::string why;
		if (!danu_opencl_order(want, is_gpu, order, why))
		{
			if (want || verbose) printf("Danu OpenCL: %s\n", why.c_str());
			return false;
		}
		for (size_t k = 0; k < order.size(); k++)
		{
			if (try_device(devs[order[k]], why)) return true;
			if (want || verbose || k + 1 == order.size())
				printf("Danu OpenCL: device %d: %s\n", order[k], why.c_str());
		}
		return false;
	}

	void set_fixed_args()
	{
		for (int q = 0; q < 2; q++)
			for (int s = 0; s < B_COUNT; s++)
			{
				if (s >= B_U1 && s <= B_OUTDUMMY) continue;
				check(clSetKernelArg(kern[q], s, sizeof(cl_mem), &mem[s]), "clSetKernelArg");
			}
		args_set = true;
	}

public:
	OpenClDevice(int v) : verbose(v), ok(true), host_owned(false), args_set(false),
		ctx(NULL), dev(NULL), q(NULL), prog(NULL)
	{
		kern[0] = kern[1] = NULL;
		for (int s = 0; s < B_COUNT; s++) { mem[s] = NULL; host[s] = NULL; mapped[s] = NULL; bytes[s] = 0; }
		if (sizeof(NUMERIC_TYPE) != 4)
		{
			printf("Danu OpenCL: only the single-precision build runs on OpenCL\n");
			ok = false; return;
		}
		// pick_device() leaves dev, ctx, q and prog set, the kernels built
		if (!pick_device()) { ok = false; return; }
		cl_int e;
		kern[0] = clCreateKernel(prog, "dsw_fv2", &e);
		if (!check(e, "clCreateKernel dsw_fv2")) return;
		kern[1] = clCreateKernel(prog, "dsw_dg2", &e);
		if (!check(e, "clCreateKernel dsw_dg2")) return;
		size_t wg = 0, wg2 = 0;
		clGetKernelWorkGroupInfo(kern[0], dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg, &wg, NULL);
		clGetKernelWorkGroupInfo(kern[1], dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof wg2, &wg2, NULL);
		if (wg2 < wg) wg = wg2;
		if (wg == 0) wg = 64;
		local2[0] = 32; local2[1] = 8;
		while (local2[0] * local2[1] > wg && local2[1] > 1) local2[1] /= 2;
		while (local2[0] * local2[1] > wg && local2[0] > 1) local2[0] /= 2;
		local1 = wg < 256 ? wg : 256;
	}

	~OpenClDevice()
	{
		if (q) { host_end(); clFinish(q); }
		for (int s = 0; s < B_COUNT; s++)
		{
			if (mem[s]) clReleaseMemObject(mem[s]);
			if (host[s]) aligned_free_4k(host[s]);
		}
		for (int q = 0; q < 2; q++) if (kern[q]) clReleaseKernel(kern[q]);
		if (prog) clReleaseProgram(prog);
		if (q) clReleaseCommandQueue(q);
		if (ctx) clReleaseContext(ctx);
	}

	bool usable() const { return ok; }
	const char *name() const { return devname.c_str(); }

	bool alloc(int id, size_t n)
	{
		if (!ok) return false;
		host_end();
		size_t padded = ((n > 0 ? n : 1) + 4095) & ~(size_t)4095;
		void *m = aligned_alloc_4k(padded);
		if (!m) return false;
		memset(m, 0, padded);
		cl_int e;
		cl_mem b = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, padded, m, &e);
		if (!check(e, "clCreateBuffer")) { aligned_free_4k(m); return false; }
		if (mem[id]) clReleaseMemObject(mem[id]);
		if (host[id]) aligned_free_4k(host[id]);
		mem[id] = b; host[id] = m; bytes[id] = padded;
		args_set = false;
		return true;
	}

	void *ptr(int id) { return host_owned ? mapped[id] : host[id]; }

	void run(const DswParams &P, int gx, int gy, int u, int a, int b, int out)
	{
		if (!ok) return;
		host_end();
		if (!args_set) set_fixed_args();
		cl_kernel k = kern[P.scheme == DSW_SCHEME_DG2 ? 1 : 0];
		check(clSetKernelArg(k, B_U1, sizeof(cl_mem), &mem[u]), "arg U");
		check(clSetKernelArg(k, B_UX, sizeof(cl_mem), &mem[a]), "arg A");
		check(clSetKernelArg(k, B_UINT, sizeof(cl_mem), &mem[b]), "arg B");
		check(clSetKernelArg(k, B_OUTDUMMY, sizeof(cl_mem), &mem[out]), "arg OUT");
		check(clSetKernelArg(k, B_COUNT, sizeof(DswParams), &P), "arg P");
		size_t g[2], l[2];
		if (gy <= 1)
		{
			l[0] = local1;
			g[0] = ((size_t)gx + l[0] - 1) / l[0] * l[0];
			check(clEnqueueNDRangeKernel(q, k, 1, NULL, g, l, 0, NULL, NULL), "launch");
		}
		else
		{
			l[0] = local2[0]; l[1] = local2[1];
			g[0] = ((size_t)gx + l[0] - 1) / l[0] * l[0];
			g[1] = ((size_t)gy + l[1] - 1) / l[1] * l[1];
			check(clEnqueueNDRangeKernel(q, k, 2, NULL, g, l, 0, NULL, NULL), "launch");
		}
		if (!ok)
		{
			printf("Danu OpenCL: results are not reliable; stopping\n");
			exit(1);
		}
	}

	void host_begin()
	{
		if (host_owned) return;
		cl_int e = CL_SUCCESS;
		for (int s = 0; s < B_COUNT; s++)
		{
			if (!mem[s]) continue;
			// For a CL_MEM_USE_HOST_PTR buffer mapped at offset 0 the spec says
			// the returned pointer is derived from host[s], i.e. normally host[s]
			// itself. We still use whatever pointer the map returns (and unmap
			// that same pointer in host_end) rather than assuming identity, so a
			// non-zero offset or a driver that stages the map is handled too
			// (Danu 2026-12-15).
			void *p = clEnqueueMapBuffer(q, mem[s], CL_FALSE, CL_MAP_READ | CL_MAP_WRITE,
				0, bytes[s], 0, NULL, NULL, &e);
			if (e != CL_SUCCESS || !p)
			{
				printf("\nDanu OpenCL: map failed (%d); results are not reliable\n", (int)e);
				exit(1);
			}
			mapped[s] = p;
		}
		clFinish(q);
		host_owned = true;
	}

	void host_end()
	{
		if (!host_owned) return;
		for (int s = 0; s < B_COUNT; s++)
			if (mem[s] && mapped[s]) { clEnqueueUnmapMemObject(q, mem[s], mapped[s], 0, NULL, NULL); mapped[s] = NULL; }
		host_owned = false;
	}

	void read(int id, void *dst, size_t n)
	{
		if (host_owned) { memcpy(dst, mapped[id], n); return; }
		check(clEnqueueReadBuffer(q, mem[id], CL_TRUE, 0, n, dst, 0, NULL, NULL), "read");
		// a failed transfer would leave the caller using stale data (e.g. the
		// adaptive-dt reduction); stop instead (Danu 2026-12-15).
		if (!ok) { printf("Danu OpenCL: device read failed; stopping\n"); exit(1); }
	}

	void write(int id, const void *src, size_t n)
	{
		if (host_owned) { memcpy(mapped[id], src, n); return; }
		check(clEnqueueWriteBuffer(q, mem[id], CL_TRUE, 0, n, src, 0, NULL, NULL), "write");
		if (!ok) { printf("Danu OpenCL: device write failed; stopping\n"); exit(1); }
	}
};

} // namespace

Device *make_opencl_device(int verbose)
{
	OpenClDevice *d = new OpenClDevice(verbose);
	if (!d->usable()) { delete d; return NULL; }
	return d;
}

} // namespace swe
} // namespace danu
