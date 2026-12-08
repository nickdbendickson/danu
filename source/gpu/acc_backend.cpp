// Danu (GPL-3.0), 2026-12-08: the CPU reference back end for the ACC dense
// loops, and the back-end selection. The CPU back end runs the shared bodies
// in gpu/acc_kernels.h in plain loops, one element per iteration exactly as a
// GPU thread would, so a cloud machine without a GPU can check that the
// back-end path of IterateQ gives the stock answers bit for bit.
#include "acc_backend.h"
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

namespace {

class CpuLoopBackend : public DanuAccBackend
{
	Pars *Par;
	Arrays *Arr;
	std::vector<int> cand;
	DanuAccParams pendP;
	bool pending;
public:
	CpuLoopBackend(Pars *p, Arrays *a) : Par(p), Arr(a), pending(false) {}
	const char *name() const { return "CPU loops (reference)"; }

	NUMERIC_TYPE max_h()
	{
		const int xsz = Par->xsz, ysz = Par->ysz;
		NUMERIC_TYPE Hmax = C(0.0);
		for (int j = 0; j < ysz; j++)
			Hmax = getmax(Hmax, danu_row_max_h(j, xsz, Arr->H, Arr->ChanMask));
		return Hmax;
	}

	void faces(const DanuAccParams &P)
	{
		const int xsz = Par->xsz, ysz = Par->ysz;
#pragma omp parallel for
		for (int j = 0; j < ysz; j++)
			for (int i = 0; i < xsz - 1; i++)
			{
				int pq = i + j*(xsz + 1) + 1;
				Arr->Qx[pq] = C(0.0);
				if (Arr->H[i + j*xsz] > P.DepthThresh || Arr->H[i + 1 + j*xsz] > P.DepthThresh)
					Arr->Qx[pq] = danu_acc_qx(i, j, P, Arr->DEM, Arr->H, Arr->Qxold, Arr->Qyold,
						Arr->Manningsn, Arr->ChanMask, Arr->Vx, Arr->maxVx);
			}
#pragma omp parallel for
		for (int j = 0; j < ysz - 1; j++)
			for (int i = 0; i < xsz; i++)
			{
				int pq = i + (j + 1)*(xsz + 1);
				Arr->Qy[pq] = C(0.0);
				if (Arr->H[i + j*xsz] > P.DepthThresh || Arr->H[i + (j + 1)*xsz] > P.DepthThresh)
					Arr->Qy[pq] = danu_acc_qy(i, j, P, Arr->DEM, Arr->H, Arr->Qxold, Arr->Qyold,
						Arr->Manningsn, Arr->ChanMask, Arr->Vy, Arr->maxVy);
			}
		const int n = xsz*ysz;
		cand.clear();
		for (int p = 0; p < n; p++)
			if (danu_dry_candidate(p % xsz, p / xsz, xsz, ysz, P.Tstep, P.dA, P.DepthThresh, Arr->H, Arr->Qx, Arr->Qy))
				cand.push_back(p);
	}

	void update_h(const DanuAccParams &P, int defer)
	{
		if (defer) { pendP = P; pending = true; return; }
		run_update_h(P);
	}

	void run_update_h(const DanuAccParams &P)
	{
		const int xsz = Par->xsz, ysz = Par->ysz;
#pragma omp parallel for
		for (int j = 0; j < ysz; j++)
			for (int i = 0; i < xsz; i++)
				danu_update_h_cell(i, j, P, Arr->Qx, Arr->Qy, Arr->ChanMask, Arr->H);
	}

	void dry_check(NUMERIC_TYPE Tstep, NUMERIC_TYPE dA, NUMERIC_TYPE DepthThresh)
	{
		const int xsz = Par->xsz;
		std::sort(cand.begin(), cand.end());
		for (size_t k = 0; k < cand.size(); k++)
		{
			int p = cand[k];
			if (Arr->H[p] > DepthThresh)
				danu_dry_check_cell(p % xsz, p / xsz, xsz, Tstep, dA, Arr->H + p, Arr->Qx, Arr->Qy);
		}
	}

	void end_step(NUMERIC_TYPE dxinv, int do_maxima, NUMERIC_TYPE t, NUMERIC_TYPE Tstep, NUMERIC_TYPE DepthThresh)
	{
		if (pending) { run_update_h(pendP); pending = false; }
		const int xsz = Par->xsz, ysz = Par->ysz;
#pragma omp parallel for
		for (int j = 0; j < ysz; j++)
			for (int i = 0; i < xsz + 1; i++)
				danu_update_q_face(i + j*(xsz + 1), dxinv, Arr->Qx, Arr->Qxold);
#pragma omp parallel for
		for (int j = 0; j < ysz + 1; j++)
			for (int i = 0; i < xsz; i++)
				danu_update_q_face(i + j*(xsz + 1), dxinv, Arr->Qy, Arr->Qyold);
		if (do_maxima)
		{
			const int n = xsz*ysz;
#pragma omp parallel for
			for (int p = 0; p < n; p++)
				danu_maxima_cell(p, t, Tstep, DepthThresh, NULLVAL, Arr->H,
					Arr->initHtm, Arr->totalHtm, Arr->maxH, Arr->maxHtm);
		}
	}
};

} // namespace

const char *danu_acc_backend_unsupported(States *S, Pars *Par, Arrays *Arr)
{
	if (S->acceleration != ON) return "not the acceleration solver";
	if (S->SGC == ON) return "sub-grid channels";
	if (S->porosity == ON) return "porosity";
	if (S->weirs == ON) return "weirs";
	if (S->ChannelPresent == ON) return "1D channels";
	if (S->latlong == ON) return "lat-long grid";
	if (S->Roe == ON) return "Roe solver";
	if (Par->xsz < 2 || Par->ysz < 2) return "grid narrower than 2 cells";
	(void)Arr;
	return NULL;
}

DanuAccBackend *danu_make_acc_backend(States *S, Pars *Par, Solver *Sol, Arrays *Arr, int verbose)
{
	const char *env = getenv("DANU_ACC_BACKEND");
	bool want_cpuloop = env && strcmp(env, "cpuloop") == 0;
	bool want_gpu = S->cuda == ON || (env && strcmp(env, "opencl") == 0);
	if (!want_cpuloop && !want_gpu) return NULL;
	const char *why = danu_acc_backend_unsupported(S, Par, Arr);
	if (why)
	{
		if (S->acceleration == ON)
			printf("\nDanu: ACC on the GPU does not cover %s yet; using the CPU solver\n\n", why);
		return NULL;
	}
	if (want_cpuloop) return new CpuLoopBackend(Par, Arr);
	bool opencl_first = env && strcmp(env, "opencl") == 0;
	DanuAccBackend *b = NULL;
	(void)Sol; (void)verbose; (void)opencl_first;
#ifdef OPENCL_ENABLED
	if (opencl_first) b = danu_make_opencl_acc_backend(S, Par, Sol, Arr, verbose);
	if (b) return b;
#endif
#ifdef METAL_ENABLED
	b = danu_make_metal_acc_backend(S, Par, Sol, Arr, verbose);
	if (b) return b;
#endif
#ifdef OPENCL_ENABLED
	if (!opencl_first) b = danu_make_opencl_acc_backend(S, Par, Sol, Arr, verbose);
	if (b) return b;
#endif
#if defined(METAL_ENABLED) || defined(OPENCL_ENABLED)
	printf("\nDanu: no usable GPU for ACC; using the CPU solver\n\n");
#else
	printf("\nDanu: this build has no GPU back end for ACC; using the CPU solver\n\n");
#endif
	return NULL;
}
