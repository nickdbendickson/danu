// Danu (GPL-3.0), 2026-12-08: one entry point for every FV2 kernel, so the
// Metal and OpenCL back ends need a single compute pipeline and one fixed
// list of buffers, and the CPU back end a single loop. P.kid picks the
// kernel; (gx, gy) is the thread's position in the grid the host launched.
#pragma once
#include "fv2_kernels.h"

#define DSW_K_PS 1          // point sources, gx < nps (uses P.dt = previous dt)
#define DSW_K_GHOST 2       // ghost cells of slot U, gx < max(xsz, ysz)
#define DSW_K_FRICTION 3    // interior of slot U
#define DSW_K_LIMIT 4       // interior of slot U, in place
#define DSW_K_FACE_X 5      // gx 0..xsz, gy < ysz; slot U
#define DSW_K_CELL_X 6      // interior; slots U, A, B -> OUT; P.kind
#define DSW_K_FACE_Y 7      // gx < xsz, gy 0..ysz; slot U
#define DSW_K_CELL_Y 8      // interior; slots U, A, B -> OUT; P.kind
#define DSW_K_ZERO_DIS 9    // interior of slot U
#define DSW_K_DRAIN 10      // interior of slot U
#define DSW_K_ACCUM 11      // gx < max(nbc, n)
#define DSW_K_MAXH 12       // interior of slot U
#define DSW_K_DTSEG 13      // gx < number of 256-element segments of a plane
#define DSW_K_ZERO_GHOST 14 // gx < max(pitch, ysz + 2), slot U

#define DSW_SEG 256

// The kernel arguments, in this order, for every kernel:
//   0 DEM      1 Zx      2 Zy      3 manning  4 bct     5 bcv
//   6 U        7 A       8 B       9 OUT     10 F      11 mfin    12 mfout
//  13 cin     14 cout   15 psidx  16 pst     17 psv    18 pscin  19 pscout
//  20 dinst   21 dcum   22 maxH   23 seg
DSW_FN void dsw_fv2_dispatch(int gx, int gy, DSW_IN(DswParams) P,
	DSW_CDEV NUMERIC_TYPE *DEM, DSW_CDEV NUMERIC_TYPE *Zx, DSW_CDEV NUMERIC_TYPE *Zy,
	DSW_CDEV NUMERIC_TYPE *manning, DSW_CDEV int *bct, DSW_CDEV NUMERIC_TYPE *bcv,
	DSW_DEV NUMERIC_TYPE *U, DSW_CDEV NUMERIC_TYPE *A, DSW_CDEV NUMERIC_TYPE *B,
	DSW_DEV NUMERIC_TYPE *OUT, DSW_DEV NUMERIC_TYPE *F,
	DSW_DEV NUMERIC_TYPE *mfin, DSW_DEV NUMERIC_TYPE *mfout,
	DSW_DEV NUMERIC_TYPE *cin, DSW_DEV NUMERIC_TYPE *cout,
	DSW_CDEV int *psidx, DSW_CDEV int *pst, DSW_CDEV NUMERIC_TYPE *psv,
	DSW_DEV NUMERIC_TYPE *pscin, DSW_DEV NUMERIC_TYPE *pscout,
	DSW_DEV NUMERIC_TYPE *dinst, DSW_DEV NUMERIC_TYPE *dcum,
	DSW_DEV NUMERIC_TYPE *maxH, DSW_DEV NUMERIC_TYPE *seg)
{
	const int kid = P.kid;
	const int interior = (gx < P.xsz && gy < P.ysz);
	const int i = gx + 1, j = gy + 1;
	if (kid == DSW_K_FACE_X)
	{
		if (gx <= P.xsz && gy < P.ysz)
			dsw_fv2_face_x(gx, gy + 1, P, DEM, Zx, U, bct, F, mfin, mfout);
	}
	else if (kid == DSW_K_CELL_X)
	{
		if (interior) dsw_fv2_cell_x(i, j, P.kind, P, DEM, Zx, U, F, A, B, OUT);
	}
	else if (kid == DSW_K_FACE_Y)
	{
		if (gx < P.xsz && gy <= P.ysz)
			dsw_fv2_face_y(gx + 1, gy, P, DEM, Zy, U, bct, F, mfin, mfout);
	}
	else if (kid == DSW_K_CELL_Y)
	{
		if (interior) dsw_fv2_cell_y(i, j, P.kind, P, DEM, Zy, U, F, A, B, OUT);
	}
	else if (kid == DSW_K_FRICTION)
	{
		if (interior) dsw_fv2_friction(i, j, P, U, manning);
	}
	else if (kid == DSW_K_LIMIT)
	{
		if (interior) dsw_fv2_limit_cell(i, j, P, DEM, U);
	}
	else if (kid == DSW_K_ZERO_DIS)
	{
		if (interior) dsw_fv2_zero_discharge(i, j, P, U);
	}
	else if (kid == DSW_K_GHOST)
	{
		if (gy == 0)
		{
			if (gx < P.ysz) dsw_fv2_ghost_we(gx + 1, P, DEM, Zx, U, bct, bcv);
			if (gx < P.xsz) dsw_fv2_ghost_ns(gx + 1, P, DEM, Zy, U, bct, bcv);
		}
	}
	else if (kid == DSW_K_PS)
	{
		// update_point_sources of cuda_boundary.cu (as 8.3 has it, with FMIN
		// for HFIX/HVAR), with the step's discharge added to this source's
		// own running totals instead of an atomic sum
		if (gy == 0 && gx < P.nps)
		{
			int k = gx;
			int idx = psidx[k];
			NUMERIC_TYPE Hvalue = U[idx];
			NUMERIC_TYPE discharge = C(0.0);
			int t = pst[k];
			if (t == DSW_HFIX2 || t == DSW_HVAR3)
			{
				NUMERIC_TYPE Z = DEM[idx];
				NUMERIC_TYPE H_new = DSW_FMIN(C(0.0), psv[k] - Z);
				discharge = (H_new - Hvalue) * P.dx*P.dy / P.dt;
				U[idx] = H_new;
			}
			else if (t == DSW_QFIX4 || t == DSW_QVAR5)
			{
				NUMERIC_TYPE q = psv[k];
				U[idx] = Hvalue + q * P.dt / P.dx;
				discharge = q * P.dx;
			}
			else
			{
				return;
			}
			if (discharge > C(0.0)) pscin[k] += discharge * P.dt;
			else pscout[k] += -discharge * P.dt;
		}
	}
	else if (kid == DSW_K_DRAIN)
	{
		// drain_nodata_water
		if (interior)
		{
			int p = j*P.pitch + i;
			NUMERIC_TYPE out = C(0.0);
			NUMERIC_TYPE Z = DEM[p];
			if (DSW_FABS(Z - P.nodata_elevation) < C(1e-6))
			{
				NUMERIC_TYPE Hold = U[p];
				U[p] = C(0.0);
				if (Hold != C(0.0))
				{
					NUMERIC_TYPE Q = -Hold * P.dx * P.dy / P.dt;
					out = -Q;
				}
			}
			dinst[p] = out;
		}
	}
	else if (kid == DSW_K_ACCUM)
	{
		// accumulate_mass: running totals += this step's flux * dt
		if (gy == 0)
		{
			if (gx < P.nbc)
			{
				cin[gx] += mfin[gx] * P.dt;
				cout[gx] += mfout[gx] * P.dt;
			}
			if (P.drain && gx < P.n) dcum[gx] += dinst[gx] * P.dt;
		}
	}
	else if (kid == DSW_K_MAXH)
	{
		if (interior)
		{
			int p = j*P.pitch + i;
			maxH[p] = DSW_FMAX(maxH[p], U[p]);
		}
	}
	else if (kid == DSW_K_DTSEG)
	{
		// update_dt_per_element over the whole plane (ghosts included), then
		// the minimum of one segment; the host takes the minimum of those
		if (gy == 0)
		{
			int p0 = gx * DSW_SEG;
			if (p0 < P.n)
			{
				int p1 = p0 + DSW_SEG;
				if (p1 > P.n) p1 = P.n;
				NUMERIC_TYPE m = P.max_dt;
				for (int p = p0; p < p1; p++)
				{
					NUMERIC_TYPE local_dt = dsw_min_dt(P.max_dt, U[DSW_H*P.n + p],
						U[DSW_HU*P.n + p], U[DSW_HV*P.n + p], P);
					m = DSW_FMIN(m, local_dt);
				}
				seg[gx] = m;
			}
		}
	}
	else if (kid == DSW_K_ZERO_GHOST)
	{
		// zero_ghost_cells_north_south / _east_west (H, HU, HV)
		if (gy == 0)
		{
			int n = P.n;
			if (gx >= 1 && gx < P.pitch - 1)
			{
				int a = gx, b = (P.ysz + 1)*P.pitch + gx;
				U[DSW_H*n + a] = C(0.0); U[DSW_HU*n + a] = C(0.0); U[DSW_HV*n + a] = C(0.0);
				U[DSW_H*n + b] = C(0.0); U[DSW_HU*n + b] = C(0.0); U[DSW_HV*n + b] = C(0.0);
			}
			if (gx >= 1 && gx < P.ysz + 1)
			{
				int a = gx*P.pitch, b = gx*P.pitch + P.xsz + 1;
				U[DSW_H*n + a] = C(0.0); U[DSW_HU*n + a] = C(0.0); U[DSW_HV*n + a] = C(0.0);
				U[DSW_H*n + b] = C(0.0); U[DSW_HU*n + b] = C(0.0); U[DSW_HV*n + b] = C(0.0);
			}
		}
	}
}
