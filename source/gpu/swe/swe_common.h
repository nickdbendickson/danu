// Danu (GPL-3.0), 2026-12-08: the shared-memory-free pieces of LF 8.3's CUDA
// shallow-water back end (cuda/cuda_flow.cu, cuda_hll.cu, cuda_boundary.cu),
// rewritten as plain functions so that one source text runs on the CPU, on
// Metal and on OpenCL. The expressions are the CUDA ones.
//
// Written in the common subset of C++14, the Metal Shading Language and
// OpenCL C: no references or operators in the bodies, parameters by value.
#pragma once

#if defined(__METAL_VERSION__)
#define DSW_FN inline
#define DSW_DEV device
#define DSW_CDEV const device
#define DSW_IN(T) const thread T &
#ifndef NUMERIC_TYPE
#define NUMERIC_TYPE float
#endif
#ifndef C
#define C(x) x##f
#endif
#define DSW_POW(a, b) pow(a, b)
#define DSW_FMIN(a, b) fmin(a, b)
#define DSW_FMAX(a, b) fmax(a, b)
#define DSW_FABS(a) fabs(a)
#define DSW_SQRT(a) sqrt(a)
#elif defined(__OPENCL_VERSION__)
#pragma OPENCL FP_CONTRACT OFF
#define DSW_FN static inline
#define DSW_DEV __global
#define DSW_CDEV const __global
#define DSW_IN(T) const T
#ifndef NUMERIC_TYPE
#define NUMERIC_TYPE float
#endif
#ifndef C
#define C(x) x##f
#endif
#ifdef DANU_HAVE_POWF
#define DSW_POW(a, b) danu_powf(a, b)
#else
#define DSW_POW(a, b) pow(a, b)
#endif
#define DSW_FMIN(a, b) fmin(a, b)
#define DSW_FMAX(a, b) fmax(a, b)
#define DSW_FABS(a) fabs(a)
#define DSW_SQRT(a) sqrt(a)
typedef struct DswParams DswParams;
typedef struct DswFV DswFV;
#else
#include <math.h>
#define DSW_FN static inline
#define DSW_DEV
#define DSW_CDEV const
#define DSW_IN(T) const T &
#ifdef __APPLE__
#define DSW_POW(a, b) pow(a, b)
#else
#include "../danu_powf.h"
static inline float dsw_pow(float a, float b) { return danu_powf(a, b); }
static inline double dsw_pow(double a, double b) { return pow(a, b); }
#define DSW_POW(a, b) dsw_pow(a, b)
#endif
#define DSW_FMIN(a, b) FMIN(a, b)
#define DSW_FMAX(a, b) FMAX(a, b)
#define DSW_FABS(a) FABS(a)
#define DSW_SQRT(a) SQRT(a)
#endif

// 64-bit index for plane offsets (DSW_X * n). n is one plane (up to ~2.1e9 cells);
// with int, 9*n and k*n overflow at ~2.4e8 and ~2.7e8 cells, so hold the stride
// in 64 bits (OpenCL/Metal long and host long long are both 64-bit). Danu 2026-12-15.
#if defined(__METAL_VERSION__) || defined(__OPENCL_VERSION__)
typedef long DSW_IDX;
#else
typedef long long DSW_IDX;
#endif

// boundary kinds, the values of ESourceType in lisflood.h
#define DSW_NONE0 0
#define DSW_FREE1 1
#define DSW_HFIX2 2
#define DSW_HVAR3 3
#define DSW_QFIX4 4
#define DSW_QVAR5 5

// the nine fields of a flow (FV2 and DG2), as planes of one buffer
#define DSW_H 0
#define DSW_H1X 1
#define DSW_H1Y 2
#define DSW_HU 3
#define DSW_HU1X 4
#define DSW_HU1Y 5
#define DSW_HV 6
#define DSW_HV1X 7
#define DSW_HV1Y 8

// the schemes (DswParams.scheme): which entry point a device runs
#define DSW_SCHEME_FV2 0
#define DSW_SCHEME_DG2 1
#define DSW_SCHEME_FV1 2

// Everything a kernel reads besides the grids (cuda::geometry, pitch,
// physical_params, solver_params and dt of the CUDA back end).
struct DswParams
{
	int xsz, ysz, pitch, n;      // n = pitch * (ysz + 2), one plane
	int has_manning;
	int nbc;                     // boundary cells: 2*(xsz+ysz)
	int stage;                   // RK stage of the sweep kernels (1 or 2)
	int kind;                    // RK operator of the cell passes
	int kid;                     // which kernel (dispatch)
	int nps;                     // point sources
	int drain;                   // drain_nodata on
	int scheme;                  // DSW_SCHEME_FV2, _DG2 or _FV1
	int rain_mode;               // 0 none, 1 a rain grid (NetCDF), 2 one uniform rate
	int rain_xsz, rain_ysz;      // the rain grid, in tiles
	NUMERIC_TYPE dx, dy, dt;
	NUMERIC_TYPE g, manning;
	NUMERIC_TYPE DepthThresh, SpeedThresh, cfl, max_dt, nodata_elevation;
	NUMERIC_TYPE KrivodonovaThresh;
	NUMERIC_TYPE tly, rain_dx, rain_dy, rain_tly;   // DEM and rain grid geometry
	NUMERIC_TYPE rain_rate;      // m/s, for rain_mode 2
};

// cuda::FlowVector
struct DswFV { NUMERIC_TYPE H, HU, HV; };

DSW_FN DswFV dsw_fv(NUMERIC_TYPE H, NUMERIC_TYPE HU, NUMERIC_TYPE HV)
{
	DswFV v; v.H = H; v.HU = HU; v.HV = HV; return v;
}
DSW_FN DswFV dsw_add(DswFV a, DswFV b) { return dsw_fv(a.H+b.H, a.HU+b.HU, a.HV+b.HV); }
DSW_FN DswFV dsw_sub(DswFV a, DswFV b) { return dsw_fv(a.H-b.H, a.HU-b.HU, a.HV-b.HV); }
DSW_FN DswFV dsw_scale(NUMERIC_TYPE s, DswFV a) { return dsw_fv(s*a.H, s*a.HU, s*a.HV); }

// FlowVector::star
DSW_FN DswFV dsw_star(DswFV U, NUMERIC_TYPE Z, NUMERIC_TYPE Zstar, DSW_IN(DswParams) P)
{
	NUMERIC_TYPE ETA = U.H + Z;
	NUMERIC_TYPE Hstar = DSW_FMAX(C(0.0), ETA - Zstar);
	NUMERIC_TYPE su = (U.H >= P.DepthThresh) ? U.HU/U.H : C(0.0);
	NUMERIC_TYPE sv = (U.H >= P.DepthThresh) ? U.HV/U.H : C(0.0);
	return dsw_fv(Hstar, Hstar*su, Hstar*sv);
}

// HLL::x
DSW_FN DswFV dsw_hll_x(DswFV u_neg, DswFV u_pos, DSW_IN(DswParams) P)
{
	if (u_neg.H <= P.DepthThresh && u_pos.H <= P.DepthThresh)
	{
		return dsw_fv(C(0.0), C(0.0), C(0.0));
	}
	NUMERIC_TYPE g = P.g;
	NUMERIC_TYPE U_neg = C(0.0);
	NUMERIC_TYPE V_neg = C(0.0);
	if (u_neg.H > P.DepthThresh)
	{
		U_neg = u_neg.HU / u_neg.H;
		V_neg = u_neg.HV / u_neg.H;
	}
	NUMERIC_TYPE U_pos = C(0.0);
	NUMERIC_TYPE V_pos = C(0.0);
	if (u_pos.H > P.DepthThresh)
	{
		U_pos = u_pos.HU / u_pos.H;
		V_pos = u_pos.HV / u_pos.H;
	}
	NUMERIC_TYPE A_neg = DSW_SQRT(g * u_neg.H);
	NUMERIC_TYPE A_pos = DSW_SQRT(g * u_pos.H);
	NUMERIC_TYPE H_star = DSW_POW(C(0.5)*(A_neg+A_pos) + C(0.25)*(U_neg - U_pos),
			C(2.0)) / g;
	NUMERIC_TYPE U_star = C(0.5)*(U_neg + U_pos) + A_neg - A_pos;
	NUMERIC_TYPE A_star = DSW_SQRT(g*H_star);
	NUMERIC_TYPE S_neg;
	if (u_neg.H <= P.DepthThresh)
	{
		S_neg = U_pos - C(2.0)*A_pos;
	}
	else
	{
		S_neg = DSW_FMIN(U_neg - A_neg, U_star - A_star);
	}
	NUMERIC_TYPE S_pos;
	if (u_pos.H <= P.DepthThresh)
	{
		S_pos = U_neg + C(2.0)*A_neg;
	}
	else
	{
		S_pos = DSW_FMAX(U_pos + A_pos, U_star + A_star);
	}
	DswFV F_neg = dsw_fv(u_neg.HU,
		U_neg * u_neg.HU + C(0.5) * g * u_neg.H * u_neg.H,
		u_neg.HV*U_neg);
	DswFV F_pos = dsw_fv(u_pos.HU,
		U_pos * u_pos.HU + C(0.5) * g * u_pos.H * u_pos.H,
		u_pos.HV*U_pos);
	if (S_neg >= C(0.0))
	{
		return F_neg;
	}
	else if (S_neg < C(0.0) && S_pos >= C(0.0))
	{
		DswFV F;
		F.H = (S_pos*F_neg.H - S_neg*F_pos.H + S_neg*S_pos*(u_pos.H-u_neg.H))
			/ (S_pos - S_neg);
		F.HU = (S_pos*F_neg.HU - S_neg*F_pos.HU + S_neg*S_pos*(u_pos.HU-u_neg.HU))
			/ (S_pos - S_neg);
		NUMERIC_TYPE S_mid =
			(S_neg*u_pos.H*(U_pos - S_pos) - S_pos*u_neg.H*(U_neg - S_neg))
			/ (u_pos.H*(U_pos-S_pos) - u_neg.H*(U_neg - S_neg));
		if (S_neg < C(0.0) && S_mid >= C(0.0))
		{
			F.HV = F.H * V_neg;
		}
		else
		{
			F.HV = F.H * V_pos;
		}
		return F;
	}
	else
	{
		return F_pos;
	}
}

// HLL::y
DSW_FN DswFV dsw_hll_y(DswFV u_neg, DswFV u_pos, DSW_IN(DswParams) P)
{
	DswFV u_neg_rotated = dsw_fv(u_neg.H, u_neg.HV, -u_neg.HU);
	DswFV u_pos_rotated = dsw_fv(u_pos.H, u_pos.HV, -u_pos.HU);
	DswFV F_rotated = dsw_hll_x(u_neg_rotated, u_pos_rotated, P);
	return dsw_fv(F_rotated.H, -F_rotated.HV, F_rotated.HU);
}

// Boundary::index_w/e/n/s (1-based i, j of the interior cell)
DSW_FN int dsw_index_w(int i, int j, DSW_IN(DswParams) P) { return 2*P.xsz + 2*P.ysz - j; }
DSW_FN int dsw_index_e(int i, int j, DSW_IN(DswParams) P) { return P.xsz + j-1; }
DSW_FN int dsw_index_n(int i, int j, DSW_IN(DswParams) P) { return i-1; }
DSW_FN int dsw_index_s(int i, int j, DSW_IN(DswParams) P) { return 2*P.xsz + P.ysz - i; }

// Boundary::outside_x
DSW_FN DswFV dsw_outside_x(DswFV U_const, int type, NUMERIC_TYPE value,
	int HU_sign, NUMERIC_TYPE Zstar, DSW_IN(DswParams) P)
{
	DswFV U_outside = U_const;
	if (type == DSW_FREE1)
	{
	}
	else if (type == DSW_HFIX2 || type == DSW_HVAR3)
	{
		U_outside.H = DSW_FMAX(C(0.0), value - Zstar);
	}
	else if (type == DSW_QFIX4 || type == DSW_QVAR5)
	{
		U_outside.HU = HU_sign * value;
		U_outside.HV = C(0.0);
		if (DSW_FABS(U_outside.HU) > C(1e-6))
		{
			U_outside.H = DSW_FMAX(U_const.H, C(1.1)*P.DepthThresh);
		}
	}
	else
	{
		U_outside.HU = -U_const.HU;
	}
	return U_outside;
}

// Boundary::outside_y
DSW_FN DswFV dsw_outside_y(DswFV U_const, int type, NUMERIC_TYPE value,
	int HU_sign, NUMERIC_TYPE Zstar, DSW_IN(DswParams) P)
{
	DswFV U_const_rotated = dsw_fv(U_const.H, U_const.HV, U_const.HU);
	DswFV U_outside = dsw_outside_x(U_const_rotated, type, value, HU_sign, Zstar, P);
	return dsw_fv(U_outside.H, U_outside.HV, U_outside.HU);
}

// Boundary::inside_x
DSW_FN DswFV dsw_inside_x(DswFV U_outside, DswFV U_const, DswFV U_inside, int type)
{
	if (type == DSW_FREE1) return U_inside;
	if (type == DSW_HFIX2 || type == DSW_HVAR3)
	{
		U_const.H = U_outside.H;
	}
	else if (type == DSW_QFIX4 || type == DSW_QVAR5)
	{
		return dsw_fv(U_outside.H, U_outside.HU, U_const.HV);
	}
	return U_const;
}

// Boundary::inside_y
DSW_FN DswFV dsw_inside_y(DswFV U_outside, DswFV U_const, DswFV U_inside, int type)
{
	DswFV o = dsw_fv(U_outside.H, U_outside.HV, U_outside.HU);
	DswFV c = dsw_fv(U_const.H, U_const.HV, U_const.HU);
	DswFV in = dsw_fv(U_inside.H, U_inside.HV, U_inside.HU);
	DswFV r = dsw_inside_x(o, c, in, type);
	return dsw_fv(r.H, r.HV, r.HU);
}

// update_mass_stats_x/y, without atomics: each boundary face owns its slot.
// Adds this sweep's share to in/out (time_stage_fraction 0.5 for RK2).
DSW_FN void dsw_mass_x(NUMERIC_TYPE FH, int i, NUMERIC_TYPE frac, NUMERIC_TYPE dy,
	int xsz, DSW_DEV NUMERIC_TYPE *in, DSW_DEV NUMERIC_TYPE *out)
{
	if (i == 0)
	{
		if (FH > C(0.0)) *in += frac*FH*dy;
		else *out += -frac*FH*dy;
	}
	else if (i == xsz)
	{
		if (FH < C(0.0)) *in += -frac*FH*dy;
		else *out += frac*FH*dy;
	}
}

DSW_FN void dsw_mass_y(NUMERIC_TYPE FH, int j, NUMERIC_TYPE frac, NUMERIC_TYPE dx,
	int ysz, DSW_DEV NUMERIC_TYPE *in, DSW_DEV NUMERIC_TYPE *out)
{
	if (j == 0)
	{
		if (FH < C(0.0)) *in += -frac*FH*dx;
		else *out += frac*FH*dx;
	}
	else if (j == ysz)
	{
		if (FH > C(0.0)) *in += frac*FH*dx;
		else *out += -frac*FH*dx;
	}
}

// CFL time step of one cell (fv2::min_dt; FV1 and DG2 use the same rule)
DSW_FN NUMERIC_TYPE dsw_min_dt(NUMERIC_TYPE dt, NUMERIC_TYPE H, NUMERIC_TYPE HU,
	NUMERIC_TYPE HV, DSW_IN(DswParams) P)
{
	if (H > P.DepthThresh)
	{
		NUMERIC_TYPE Uspeed = HU/H;
		NUMERIC_TYPE Vspeed = HV/H;
		NUMERIC_TYPE dt_local_x = P.cfl*P.dx / (DSW_FABS(Uspeed)+DSW_SQRT(P.g*H));
		NUMERIC_TYPE dt_local_y = P.cfl*P.dy / (DSW_FABS(Vspeed)+DSW_SQRT(P.g*H));
		return DSW_FMIN(dt, DSW_FMIN(dt_local_x, dt_local_y));
	}
	return dt;
}

// FlowVector::physical_flux_x / _y
DSW_FN DswFV dsw_flux_x(DswFV U, DSW_IN(DswParams) P)
{
	if (U.H <= P.DepthThresh) return dsw_fv(C(0.0), C(0.0), C(0.0));
	return dsw_fv(U.HU, U.HU*U.HU/U.H + C(0.5)*P.g*U.H*U.H, U.HU*U.HV/U.H);
}
DSW_FN DswFV dsw_flux_y(DswFV U, DSW_IN(DswParams) P)
{
	if (U.H <= P.DepthThresh) return dsw_fv(C(0.0), C(0.0), C(0.0));
	return dsw_fv(U.HV, U.HU*U.HV/U.H, U.HV*U.HV/U.H + C(0.5)*P.g*U.H*U.H);
}

// friction() of cuda_dg2_solver.cu at one point: returns (H, HU, HV) with
// the new discharges
DSW_FN DswFV dsw_friction_point(NUMERIC_TYPE n, NUMERIC_TYPE H, NUMERIC_TYPE HU,
	NUMERIC_TYPE HV, DSW_IN(DswParams) P)
{
	if (H <= P.DepthThresh) return dsw_fv(H, C(0.0), C(0.0));
	NUMERIC_TYPE U = HU/H;
	NUMERIC_TYPE V = HV/H;
	if (DSW_FABS(U) <= P.SpeedThresh && DSW_FABS(V) <= P.SpeedThresh)
		return dsw_fv(H, C(0.0), C(0.0));
	NUMERIC_TYPE speed = DSW_SQRT(U*U+V*V);
	NUMERIC_TYPE Cf = P.g * n * n / DSW_POW(H, C(1.0)/C(3.0));
	NUMERIC_TYPE Sfx = -Cf*U*speed;
	NUMERIC_TYPE Sfy = -Cf*V*speed;
	NUMERIC_TYPE Dx = C(1.0) + P.dt*Cf/H * (C(2.0)*U*U + V*V)/speed;
	NUMERIC_TYPE Dy = C(1.0) + P.dt*Cf/H * (U*U + C(2.0)*V*V)/speed;
	return dsw_fv(H, HU + P.dt * Sfx / Dx, HV + P.dt * Sfy / Dy);
}
