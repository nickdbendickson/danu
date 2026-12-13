// Danu (GPL-3.0), 2026-12-08: FV2 and DG2 on the shared-kernel devices (CPU,
// OpenCL, Metal); the port of LF 8.3's cuda/fv2/cuda_fv2_simulate.cu,
// cuda/dg2/cuda_dg2_simulate.cu and cuda/fv1/cuda_fv1_simulate.cu.
#pragma once
#include "../../lisflood.h"

// the schemes danu_swe_run runs (the values of DSW_SCHEME_* in swe_common.h)
enum { DANU_SWE_FV2 = 0, DANU_SWE_DG2 = 1, DANU_SWE_FV1 = 2 };

// Runs the whole FV2, DG2 or FV1 simulation and returns
// true when a Danu device was asked for (the cuda keyword, or
// DANU_SWE_BACKEND=cpu|opencl|metal) and could run it; false leaves the run
// to LF's own CPU solver.
bool danu_swe_run(int scheme, Fnames &filenames, States &states, Pars &pars, Solver &solver, int verbose);
