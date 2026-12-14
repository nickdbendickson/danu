// Danu (GPL-3.0), 2026-12-08: the device a shallow-water solver (FV2 now,
// DG2 next) runs its kernels on. One kernel entry point and one fixed list of
// buffers (gpu/swe/fv2_dispatch.h, dg2_dispatch.h); a back end only has to allocate buffers
// the host can also reach, launch the entry point over a grid, and wait.
//   CPU     plain arrays and OpenMP loops (gpu/swe/swe_device_cpu.cpp)
//   OpenCL  CL_MEM_USE_HOST_PTR buffers, mapped for the host (opencl/swe)
//   Metal   shared-storage buffers on Apple Silicon (metal/swe)
#pragma once
#include "../../lisflood.h"
#include "swe_common.h"
#include <cstddef>

namespace danu {
namespace swe {

// the buffer slots, in the order of the kernel arguments
enum Buf
{
	B_DEM, B_ZX, B_ZY, B_MAN, B_BCT, B_BCV,
	B_U1, B_UX, B_UINT, B_OUTDUMMY, B_F, B_MIN, B_MOUT,
	B_CIN, B_COUT, B_PSIDX, B_PST, B_PSV, B_PSCIN, B_PSCOUT,
	B_DINST, B_DCUM, B_MAXH, B_SEG,
	B_DEM1X, B_DEM1Y, B_SLOPES, B_HMAX,   // DG2 only
	B_RAIN,                               // the rain grid (one value without rain)
	B_COUNT
};

class Device
{
public:
	virtual ~Device() {}
	virtual const char *name() const = 0;
	// a zeroed buffer of the given size for slot id; the host reaches it
	// through ptr(id) between host_begin() and host_end()
	virtual bool alloc(int slot, size_t bytes) = 0;
	virtual void *ptr(int slot) = 0;
	// queue the kernel P.kid of scheme P.scheme over gx * gy threads; u, a,
	// b and out name the buffers bound to the U, A, B and OUT arguments
	virtual void run(const DswParams &P, int gx, int gy, int u, int a, int b, int out) = 0;
	// wait for the queue and give every buffer to the host / back to the device
	virtual void host_begin() = 0;
	virtual void host_end() = 0;
	// small blocking transfers outside host_begin/host_end
	virtual void read(int slot, void *dst, size_t bytes) = 0;
	virtual void write(int slot, const void *src, size_t bytes) = 0;
};

Device *make_cpu_device(int verbose);
#ifdef OPENCL_ENABLED
Device *make_opencl_device(int verbose); // NULL if no usable device
#endif
#ifdef METAL_ENABLED
Device *make_metal_device(int verbose);  // NULL if no usable device
#endif

} // namespace swe
} // namespace danu
