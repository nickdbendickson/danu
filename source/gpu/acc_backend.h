// Danu (GPL-3.0), 2026-12-08: back ends that run the dense loops of the CPU
// ACC solver (max depth, face flows, depth update, Q copy, maxima) somewhere
// other than the stock loops. IterateQ keeps running everything else
// (boundaries, point sources, DryCheck, rain, mass balance, output) with the
// stock CPU code, on the same arrays.
#pragma once
#include "../lisflood.h"
#include "acc_kernels.h"

class DanuAccBackend
{
public:
	virtual ~DanuAccBackend() {}
	virtual const char *name() const = 0;
	// largest depth over floodplain cells (CalcMaxH)
	virtual NUMERIC_TYPE max_h() = 0;
	// Qx and Qy for every face (the ACC branch of FloodplainQ), and in the
	// same pass the DryCheck candidates (see danu_dry_candidate)
	virtual void faces(const DanuAccParams &P) = 0;
	// DryCheck, after BCs(): the candidates found by faces() finished in
	// raster order with the stock cell body (exact)
	virtual void dry_check(NUMERIC_TYPE Tstep, NUMERIC_TYPE dA, NUMERIC_TYPE DepthThresh) = 0;
	// the non-porous dense loop of UpdateH; with defer, it runs at the start
	// of end_step instead (allowed when nothing in between touches H)
	virtual void update_h(const DanuAccParams &P, int defer) = 0;
	// End of a time step, in one go: UpdateQs, then (if do_maxima) the
	// maxima and inundation times, then the maximum depth for the next step's
	// CalcT, which max_h() then returns without another pass. Nothing between
	// here and the next max_h() changes H.
	virtual void end_step(NUMERIC_TYPE dxinv, int do_maxima, NUMERIC_TYPE t,
		NUMERIC_TYPE Tstep, NUMERIC_TYPE DepthThresh) = 0;
	// The CPU is about to read or write the "cold" arrays (velocities, maxima,
	// inundation times): bring them from the device. Only a device with its own
	// memory keeps them away from the CPU; elsewhere this does nothing.
	virtual void sync_cold() {}
	// called once after the run, before output that reads the arrays
	virtual void finish() {}
};

// Whether the run uses only what the back ends cover; if not, why not.
const char *danu_acc_backend_unsupported(States *, Pars *, Arrays *);

// The back end chosen for this run, or NULL for the stock CPU loops.
// DANU_ACC_BACKEND=cpuloop selects the CPU reference back end (tests); the
// GPU (the cuda keyword) uses Metal where it was compiled in and available,
// else OpenCL; DANU_ACC_BACKEND=opencl asks for OpenCL first.
DanuAccBackend *danu_make_acc_backend(States *, Pars *, Solver *, Arrays *, int verbose);

#ifdef METAL_ENABLED
DanuAccBackend *danu_make_metal_acc_backend(States *, Pars *, Solver *, Arrays *, int verbose);
#endif
#ifdef OPENCL_ENABLED
DanuAccBackend *danu_make_opencl_acc_backend(States *, Pars *, Solver *, Arrays *, int verbose);
#endif
