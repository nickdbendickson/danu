// Danu (GPL-3.0), 2026-12-08: one entry point for every DG2 kernel (see
// fv2_dispatch.h). The arguments are FV2's 24 and four more:
//  24 DEM1x   25 DEM1y   26 S (slope copy, 8 planes)   27 hmax (1 value)
//  28 rain (the rain grid, for rain_mode 1)
#pragma once
#include "dg2_kernels.h"
#include "swe_shared.h"

DSW_FN void dsw_dg2_dispatch(int gx, int gy, DSW_IN(DswParams) P,
	DSW_CDEV NUMERIC_TYPE *DEM, DSW_CDEV NUMERIC_TYPE *Zx, DSW_CDEV NUMERIC_TYPE *Zy,
	DSW_CDEV NUMERIC_TYPE *manning, DSW_CDEV int *bct, DSW_CDEV NUMERIC_TYPE *bcv,
	DSW_DEV NUMERIC_TYPE *U, DSW_CDEV NUMERIC_TYPE *A, DSW_CDEV NUMERIC_TYPE *B,
	DSW_DEV NUMERIC_TYPE *OUT, DSW_DEV NUMERIC_TYPE *F,
	DSW_DEV NUMERIC_TYPE *mfin, DSW_DEV NUMERIC_TYPE *mfout,
	DSW_DEV NUMERIC_TYPE *cin, DSW_DEV NUMERIC_TYPE *cout,
	DSW_CDEV int *psidx, DSW_CDEV int *pst, DSW_CDEV NUMERIC_TYPE *psv,
	DSW_DEV NUMERIC_TYPE *pscin, DSW_DEV NUMERIC_TYPE *pscout,
	DSW_DEV NUMERIC_TYPE *dinst, DSW_DEV NUMERIC_TYPE *dcum,
	DSW_DEV NUMERIC_TYPE *maxH, DSW_DEV NUMERIC_TYPE *seg,
	DSW_CDEV NUMERIC_TYPE *Z1x, DSW_CDEV NUMERIC_TYPE *Z1y,
	DSW_DEV NUMERIC_TYPE *S, DSW_DEV NUMERIC_TYPE *hmax, DSW_CDEV NUMERIC_TYPE *rain)
{
	const int kid = P.kid;
	const int interior = (gx < P.xsz && gy < P.ysz);
	const int i = gx + 1, j = gy + 1;
	if (kid == DSW_K_FACE_X)
	{
		if (gx <= P.xsz && gy < P.ysz)
			dsw_dg2_face_x(gx, gy + 1, P, DEM, Z1x, Zx, U, bct, F, mfin, mfout);
	}
	else if (kid == DSW_K_CELL_X)
	{
		if (interior) dsw_dg2_cell_x(i, j, P.kind, P, DEM, Z1x, Zx, U, F, A, B, OUT);
	}
	else if (kid == DSW_K_FACE_Y)
	{
		if (gx < P.xsz && gy <= P.ysz)
			dsw_dg2_face_y(gx + 1, gy, P, DEM, Z1y, Zy, U, bct, F, mfin, mfout);
	}
	else if (kid == DSW_K_CELL_Y)
	{
		if (interior) dsw_dg2_cell_y(i, j, P.kind, P, DEM, Z1y, Zy, U, F, A, B, OUT);
	}
	else if (kid == DSW_K_FRICTION)
	{
		if (interior) dsw_dg2_friction(i, j, P, U, manning);
	}
	else if (kid == DSW_K_LIMIT)
	{
		if (interior) dsw_dg2_limit_cell(i, j, P, DEM, Z1x, Z1y, U, S, hmax[0]);
	}
	else if (kid == DSW_K_GHOST)
	{
		if (gy == 0)
		{
			if (gx < P.ysz) dsw_dg2_ghost_we(gx + 1, P, Zx, U, bct, bcv);
			if (gx < P.xsz) dsw_dg2_ghost_ns(gx + 1, P, Zy, U, bct, bcv);
		}
	}
	else if (kid == DSW_K_COPY_SLOPES)
	{
		if (gx < P.pitch && gy < P.ysz + 2) dsw_dg2_copy_slopes(gy*P.pitch + gx, P, Z1x, Z1y, U, S);
	}
	else if (kid == DSW_K_HMAX_SEG)
	{
		// MaxH::update: max of H over the whole plane, one segment per thread
		if (gy == 0)
		{
			int p0 = gx * DSW_SEG;
			if (p0 < P.n)
			{
				int p1 = p0 + DSW_SEG;
				if (p1 > P.n) p1 = P.n;
				NUMERIC_TYPE m = U[DSW_H*(DSW_IDX)P.n + p0];
				for (int p = p0 + 1; p < p1; p++) m = DSW_FMAX(m, U[DSW_H*(DSW_IDX)P.n + p]);
				seg[gx] = m;
			}
		}
	}
	else if (kid == DSW_K_HMAX_FIN)
	{
		if (gx == 0 && gy == 0)
		{
			int nseg = (P.n + DSW_SEG - 1) / DSW_SEG;
			NUMERIC_TYPE m = seg[0];
			for (int k = 1; k < nseg; k++) m = DSW_FMAX(m, seg[k]);
			hmax[0] = m;
		}
	}
	else if (kid == DSW_K_ZERO_PERIM)
	{
		// zero_perimeter_slopes_north_south / _east_west
		if (gy == 0)
		{
			if (gx < P.xsz)
			{
				dsw_dg2_zero_slopes(1*P.pitch + gx + 1, P.n, U);
				dsw_dg2_zero_slopes(P.ysz*P.pitch + gx + 1, P.n, U);
			}
			if (gx < P.ysz)
			{
				dsw_dg2_zero_slopes((gx + 1)*P.pitch + 1, P.n, U);
				dsw_dg2_zero_slopes((gx + 1)*P.pitch + P.xsz, P.n, U);
			}
		}
	}
	else
	{
		dsw_shared_dispatch(gx, gy, P, DEM, U, mfin, mfout, cin, cout, psidx, pst, psv,
			pscin, pscout, dinst, dcum, maxH, seg, rain);
	}
}
