// Danu (GPL-3.0), 2026-12-08: the kernels FV2 and DG2 share (point sources,
// nodata drain, mass sums, maximum depth, time step, ghost and discharge
// zeroing), from LF 8.3's cuda_boundary.cu, cuda_stats.cu, cuda_max_field.cu
// and the zero_* / update_dt_per_element kernels of cuda/fv2 and cuda/dg2,
// which are the same in both. Kernel ids for both dispatchers.
#pragma once
#include "swe_common.h"

#define DSW_K_PS 1          // point sources, one thread (gx = 1; uses P.dt = previous dt)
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
// DG2 only
#define DSW_K_COPY_SLOPES 15 // whole plane (pitch x ysz+2), slot U -> slopes
#define DSW_K_HMAX_SEG 16    // gx < segments: max of H over a segment -> seg
#define DSW_K_HMAX_FIN 17    // one thread: max of seg -> hmax[0]
#define DSW_K_ZERO_PERIM 18  // gx < max(xsz, ysz): slopes of the edge cells, slot U
// both
#define DSW_K_RAIN 19        // interior of slot U: rain over the step's dt (the previous dt)

#define DSW_SEG 256

// zero_discharge, interior cell
DSW_FN void dsw_zero_discharge(int i, int j, DSW_IN(DswParams) P, DSW_DEV NUMERIC_TYPE *U)
{
	DSW_IDX n = P.n;
	int p = j*P.pitch + i;
	if (U[DSW_H*n + p] < P.DepthThresh)
	{
		U[DSW_HU*n + p] = C(0.0);
		U[DSW_HU1X*n + p] = C(0.0);
		U[DSW_HU1Y*n + p] = C(0.0);
		U[DSW_HV*n + p] = C(0.0);
		U[DSW_HV1X*n + p] = C(0.0);
		U[DSW_HV1Y*n + p] = C(0.0);
	}
}

// DynamicRain::update (cuda_rain.cu; rate_at_cell) and, for FV1,
// update_uniform_rain_func (cuda_fv1_solver.cu), interior cell (i, j). A tile
// row past the end of the rain grid gets no rain (8.3 reads past it).
DSW_FN void dsw_rain_cell(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_DEV NUMERIC_TYPE *U, DSW_CDEV NUMERIC_TYPE *rain)
{
	int p = j*P.pitch + i;
	NUMERIC_TYPE Z = DEM[p];
	if (DSW_FABS(Z - P.nodata_elevation) < C(1e-6)) return;
	NUMERIC_TYPE rate;
	if (P.rain_mode == 2)
	{
		rate = P.rain_rate;
	}
	else
	{
		int tile_i = (i-1) * P.dx / P.rain_dx;
		NUMERIC_TYPE top_gap = P.tly - P.rain_tly;
		int tile_j = (j-1 - top_gap/P.dy) * P.dy / P.rain_dy;
		if (tile_i < P.rain_xsz && tile_j >= 0 && tile_j < P.rain_ysz)
			rate = rain[tile_j*P.rain_xsz + tile_i];
		else
			rate = C(0.0);
	}
	U[DSW_H*(DSW_IDX)P.n + p] += rate * P.dt;
}

// The shared kernels; returns 0 when kid is not one of them.
DSW_FN int dsw_shared_dispatch(int gx, int gy, DSW_IN(DswParams) P,
	DSW_CDEV NUMERIC_TYPE *DEM, DSW_DEV NUMERIC_TYPE *U,
	DSW_DEV NUMERIC_TYPE *mfin, DSW_DEV NUMERIC_TYPE *mfout,
	DSW_DEV NUMERIC_TYPE *cin, DSW_DEV NUMERIC_TYPE *cout,
	DSW_CDEV int *psidx, DSW_CDEV int *pst, DSW_CDEV NUMERIC_TYPE *psv,
	DSW_DEV NUMERIC_TYPE *pscin, DSW_DEV NUMERIC_TYPE *pscout,
	DSW_DEV NUMERIC_TYPE *dinst, DSW_DEV NUMERIC_TYPE *dcum,
	DSW_DEV NUMERIC_TYPE *maxH, DSW_DEV NUMERIC_TYPE *seg, DSW_CDEV NUMERIC_TYPE *rain)
{
	const int kid = P.kid;
	const int interior = (gx < P.xsz && gy < P.ysz);
	const int i = gx + 1, j = gy + 1;
	if (kid == DSW_K_ZERO_DIS)
	{
		if (interior) dsw_zero_discharge(i, j, P, U);
	}
	else if (kid == DSW_K_RAIN)
	{
		if (interior) dsw_rain_cell(i, j, P, DEM, U, rain);
	}
	else if (kid == DSW_K_PS)
	{
		// update_point_sources of cuda_boundary.cu (as 8.3 has it, with FMIN
		// for HFIX/HVAR), with the step's discharge added to this source's
		// own running totals instead of an atomic sum. One thread runs the
		// sources in order, so two sources in one cell give the same answer
		// on every device (8.3's threads race there).
		if (gx == 0 && gy == 0)
		{
			for (int k = 0; k < P.nps; k++)
			{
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
					continue;
				}
				if (P.dt > C(0.0))
				{
					if (discharge > C(0.0)) pscin[k] += discharge * P.dt;
					else pscout[k] += -discharge * P.dt;
				}
				else if (t == DSW_HFIX2 || t == DSW_HVAR3)
				{
					// The first adaptive step has dt = 0, so discharge is
					// infinite or NaN (8.3 puts NaN in the totals), but the
					// level was still set: count the volume it moved.
					NUMERIC_TYPE vol = (U[idx] - Hvalue) * P.dx*P.dy;
					if (vol > C(0.0)) pscin[k] += vol;
					else pscout[k] += -vol;
				}
			}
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
					NUMERIC_TYPE local_dt = dsw_min_dt(P.max_dt, U[DSW_H*(DSW_IDX)P.n + p],
						U[DSW_HU*(DSW_IDX)P.n + p], U[DSW_HV*(DSW_IDX)P.n + p], P);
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
			DSW_IDX n = P.n;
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
	else
	{
		return 0;
	}
	return 1;
}
