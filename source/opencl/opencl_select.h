// Danu (GPL-3.0), 2026-12-20: which OpenCL device to run on, shared by the ACC
// back end (acc/opencl_acc_backend.cpp) and the shallow-water device
// (swe/opencl_swe_device.cpp). Issue #49.
//
// Devices are numbered over all platforms in enumeration order, the index that
// `lisflood -devices` prints. DANU_OPENCL_DEVICE=n names one: only that device
// is tried, and if it cannot be used (divide and sqrt not correctly rounded, or
// the kernels do not build) the back end declines instead of quietly running on
// another device. Without it the devices are tried in a fixed order, the GPUs
// first and then the rest, each in enumeration order, and the first one that
// passes the usability checks is used. Before this the first GPU was taken
// without a check, so a machine whose first GPU Danu refuses never reached a
// later device it could have used.
//
// danu_opencl_order() is pure (no OpenCL calls) so tests/unit/test_opencl_select.cpp
// can exercise it on a host with no OpenCL driver; the helpers that talk to
// OpenCL are only compiled when CL/cl.h was included first.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// The devices to try, in order, as indices into is_gpu (one entry per device,
// in enumeration order). want is the DANU_OPENCL_DEVICE value, or NULL when it
// is not set. Returns false, with why saying what is wrong, when want names no
// device (not all digits, or outside 0..n-1) or when there is no device at all;
// then nothing may be tried.
inline bool danu_opencl_order(const char *want, const std::vector<bool> &is_gpu,
	std::vector<int> &order, std::string &why)
{
	order.clear();
	why.clear();
	const int n = (int)is_gpu.size();
	if (want)
	{
		// only an all-digit value names a device: "0abc", "+1", "-1", "1 " and
		// "" do not (Danu 2026-12-15), and neither does an index past the list
		bool numeric = *want != '\0';
		for (const char *s = want; numeric && *s; s++) if (*s < '0' || *s > '9') numeric = false;
		long v = numeric ? strtol(want, NULL, 10) : -1;   // too long for a long: LONG_MAX, out of range below
		if (!numeric || v < 0 || v >= n)
		{
			char range[64];
			if (n > 0) snprintf(range, sizeof range, "a device index 0..%d", n - 1);
			else snprintf(range, sizeof range, "a device index (there is no OpenCL device)");
			why = std::string("DANU_OPENCL_DEVICE=\"") + want + "\" is not " + range
				+ "; not running on another device (lisflood -devices lists them)";
			return false;
		}
		order.push_back((int)v);
		return true;
	}
	for (int i = 0; i < n; i++) if (is_gpu[i]) order.push_back(i);
	for (int i = 0; i < n; i++) if (!is_gpu[i]) order.push_back(i);
	if (order.empty())
	{
		why = "no OpenCL device";
		return false;
	}
	return true;
}

#ifdef CL_VERSION_1_0
// every device of every platform, in the order `lisflood -devices` numbers them
inline void danu_opencl_enumerate(std::vector<cl_device_id> &devs, std::vector<bool> &is_gpu)
{
	devs.clear();
	is_gpu.clear();
	cl_uint np = 0;
	if (clGetPlatformIDs(0, NULL, &np) != CL_SUCCESS || np == 0) return;
	std::vector<cl_platform_id> plats(np);
	clGetPlatformIDs(np, plats.data(), NULL);
	for (cl_uint p = 0; p < np; p++)
	{
		cl_uint nd = 0;
		if (clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, 0, NULL, &nd) != CL_SUCCESS || nd == 0) continue;
		std::vector<cl_device_id> d(nd);
		clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_ALL, nd, d.data(), NULL);
		for (cl_uint k = 0; k < nd; k++)
		{
			cl_device_type t = 0;
			clGetDeviceInfo(d[k], CL_DEVICE_TYPE, sizeof t, &t, NULL);
			devs.push_back(d[k]);
			is_gpu.push_back((t & CL_DEVICE_TYPE_GPU) != 0);
		}
	}
}

inline std::string danu_opencl_device_name(cl_device_id d)
{
	char nm[256] = {0};
	clGetDeviceInfo(d, CL_DEVICE_NAME, sizeof nm - 1, nm, NULL);
	return nm;
}
#endif
