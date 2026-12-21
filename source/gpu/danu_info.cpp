// Danu (GPL-3.0), 2026-12-13: lisflood -devices lists the GPU devices Danu can
// use and what each would do, so a new machine can be checked in a minute
// before any run. For every OpenCL device: its limits, whether it passes the
// two checks Danu makes (single-precision divide and sqrt rounded like the
// CPU's, so results can match; doubles, which the ACC power function needs
// to be bit-identical to the CPU), and whether Danu's kernels build on it.
#include "danu_info.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef OPENCL_ENABLED
#define CL_TARGET_OPENCL_VERSION 120
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif
#include "opencl_acc_source.h"
#include "opencl_swe_source.h"
#include "../opencl/opencl_select.h"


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

std::string info_str(cl_device_id d, cl_device_info what)
{
	size_t n = 0;
	if (clGetDeviceInfo(d, what, 0, NULL, &n) != CL_SUCCESS || n == 0) return "?";
	std::string s(n, '\0');
	clGetDeviceInfo(d, what, n, &s[0], NULL);
	while (!s.empty() && s[s.size() - 1] == '\0') s.erase(s.size() - 1);
	return s;
}

bool builds(cl_context ctx, cl_device_id dev, const char *src, std::string &log)
{
	cl_int e;
	cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &e);
	if (e != CL_SUCCESS) { log = "clCreateProgramWithSource failed"; return false; }
	e = clBuildProgram(p, 1, &dev, danu_cl_build_options(dev).c_str(), NULL, NULL);
	if (e != CL_SUCCESS)
	{
		size_t n = 0;
		clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &n);
		std::string l(n, '\0');
		clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, n, &l[0], NULL);
		log = l;
	}
	clReleaseProgram(p);
	return e == CL_SUCCESS;
}

} // namespace
#endif

int danu_print_devices()
{
	printf("Danu GPU devices\n\n");
#ifdef OPENCL_ENABLED
	cl_uint np = 0;
	if (clGetPlatformIDs(0, NULL, &np) != CL_SUCCESS || np == 0)
	{
		printf("OpenCL: no platform (no driver installed, or no ICD loader)\n");
	}
	else
	{
		std::vector<cl_platform_id> plats(np);
		clGetPlatformIDs(np, plats.data(), NULL);
		int idx = 0;
		std::vector<bool> is_gpu, is_usable;   // per device, for the default pick below
		for (cl_uint p = 0; p < np; p++)
		{
			cl_uint nd = 0;
			if (clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, 0, NULL, &nd) != CL_SUCCESS || nd == 0) continue;
			std::vector<cl_device_id> devs(nd);
			clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, nd, devs.data(), NULL);
			for (cl_uint k = 0; k < nd; k++, idx++)
			{
				cl_device_id d = devs[k];
				cl_device_type type = 0;
				clGetDeviceInfo(d, CL_DEVICE_TYPE, sizeof type, &type, NULL);
				cl_device_fp_config fp = 0;
				clGetDeviceInfo(d, CL_DEVICE_SINGLE_FP_CONFIG, sizeof fp, &fp, NULL);
				cl_ulong gmem = 0, maxalloc = 0;
				clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof gmem, &gmem, NULL);
				clGetDeviceInfo(d, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof maxalloc, &maxalloc, NULL);
				cl_bool unified = CL_FALSE;
				clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof unified, &unified, NULL);
				size_t wg = 0;
				clGetDeviceInfo(d, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof wg, &wg, NULL);
				cl_uint cu = 0;
				clGetDeviceInfo(d, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof cu, &cu, NULL);
				std::string ext = info_str(d, CL_DEVICE_EXTENSIONS);
				bool fp64 = ext.find("cl_khr_fp64") != std::string::npos;
				bool rounded = (fp & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT) != 0;

				printf("OpenCL device %d (DANU_OPENCL_DEVICE=%d): %s\n", idx, idx, info_str(d, CL_DEVICE_NAME).c_str());
				printf("  vendor / driver     %s / %s\n", info_str(d, CL_DEVICE_VENDOR).c_str(), info_str(d, CL_DRIVER_VERSION).c_str());
				printf("  OpenCL version      %s\n", info_str(d, CL_DEVICE_VERSION).c_str());
				printf("  type                %s%s%s\n", (type & CL_DEVICE_TYPE_GPU) ? "GPU" : (type & CL_DEVICE_TYPE_CPU) ? "CPU" : "other",
					unified ? ", memory shared with the host" : ", own memory (arrays are copied)", "");
				printf("  compute units       %u, work-group size %zu\n", cu, wg);
				printf("  memory              %.1f GB, largest buffer %.1f GB\n", gmem / 1073741824.0, maxalloc / 1073741824.0);
				printf("  float divide, sqrt  %s\n", rounded ? "correctly rounded" : "NOT correctly rounded");
				printf("  doubles             %s\n", fp64 ? "yes" : "no");
				printf("  ACC bit-identical to the CPU  %s\n", (rounded && fp64) ? "yes" : "no (needs doubles for the power function; results differ in the last bits)");
				bool usable = false;
				if (rounded)
				{
					cl_int e;
					cl_context ctx = clCreateContext(NULL, 1, &d, NULL, NULL, &e);
					if (e == CL_SUCCESS)
					{
						std::string log;
						bool a = builds(ctx, d, danu_opencl_acc_source, log);
						printf("  ACC kernels build   %s\n", a ? "yes" : "NO");
						if (!a) printf("%s\n", log.c_str());
						bool s = builds(ctx, d, danu_opencl_swe_source, log);
						printf("  FV1/FV2/DG2 kernels build  %s\n", s ? "yes" : "NO");
						if (!s) printf("%s\n", log.c_str());
						usable = a && s;
						clReleaseContext(ctx);
					}
					else printf("  clCreateContext failed (%d)\n", (int)e);
				}
				printf("  Danu can run on it  %s\n", usable ? "yes (single-precision build only)"
					: rounded ? "NO: the kernels do not build" : "NO: divide and sqrt are not CPU-exact");
				printf("\n");
				is_gpu.push_back((type & CL_DEVICE_TYPE_GPU) != 0);
				is_usable.push_back(usable);
			}
		}
		if (idx == 0) printf("OpenCL: platforms found but no devices\n\n");
		else
		{
			// the device the back ends take without DANU_OPENCL_DEVICE: the first
			// usable one in the order opencl_select.h tries them (GPUs first)
			std::vector<int> order;
			std::string why;
			int pick = -1;
			if (danu_opencl_order(NULL, is_gpu, order, why))
				for (size_t k = 0; k < order.size() && pick < 0; k++)
					if (is_usable[order[k]]) pick = order[k];
			if (pick >= 0) printf("Without DANU_OPENCL_DEVICE, Danu runs on device %d (the first it can run on, GPUs first).\n\n", pick);
			else printf("Without DANU_OPENCL_DEVICE, Danu has no OpenCL device it can run on.\n\n");
		}
	}
#else
	printf("OpenCL: this build has no OpenCL back end\n\n");
#endif
#ifdef METAL_ENABLED
	danu_metal_print_info();
#endif
	printf("Pick a device with DANU_OPENCL_DEVICE=<n>; DANU_SWE_BACKEND=cpu|opencl|metal and\nDANU_ACC_BACKEND=opencl choose the back end.\n");
	return 0;
}
