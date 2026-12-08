// Danu (GPL-3.0), 2026-12-08: FV2 on the shared-kernel devices (CPU, OpenCL,
// Metal); the port of LF 8.3's cuda/fv2/cuda_fv2_simulate.cu.
#pragma once
#include "../../lisflood.h"

// Runs the whole FV2 simulation and returns true when a Danu device was asked
// for (the cuda keyword, or DANU_SWE_BACKEND=cpu|opencl|metal) and could run
// it; false leaves the run to LF's own CPU FV2.
bool danu_fv2_run(Fnames &filenames, States &states, Pars &pars, Solver &solver, int verbose);
