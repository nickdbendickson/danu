// Danu (GPL-3.0), 2026-12-08: one entry point for every FV2 kernel, so the
// Metal and OpenCL back ends need a single compute pipeline and one fixed
// list of buffers, and the CPU back end a single loop. P.kid picks the
// kernel; (gx, gy) is the thread's position in the grid the host launched.
#pragma once
#include "fv2_kernels.h"
#include "fv1_kernels.h"
#include "swe_shared.h"


// The kernel arguments, in this order, for every kernel:
//   0 DEM      1 Zx      2 Zy      3 manning  4 bct     5 bcv
//   6 U        7 A       8 B       9 OUT     10 F      11 mfin    12 mfout
//  13 cin     14 cout   15 psidx  16 pst     17 psv    18 pscin  19 pscout
//  20 dinst   21 dcum   22 maxH   23 seg    (24-27 DG2 only)   28 rain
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
	DSW_DEV NUMERIC_TYPE *maxH, DSW_DEV NUMERIC_TYPE *seg, DSW_CDEV NUMERIC_TYPE *rain)
{
	const int kid = P.kid;
	const int interior = (gx < P.xsz && gy < P.ysz);
	const int i = gx + 1, j = gy + 1;
	const int fv1 = (P.scheme == DSW_SCHEME_FV1);
	if (kid == DSW_K_FACE_X)
	{
		if (gx <= P.xsz && gy < P.ysz)
		{
			if (fv1) dsw_fv1_face_x(gx, gy + 1, P, DEM, Zx, U, bct, F, mfin, mfout);
			else dsw_fv2_face_x(gx, gy + 1, P, DEM, Zx, U, bct, F, mfin, mfout);
		}
	}
	else if (kid == DSW_K_CELL_X)
	{
		if (interior)
		{
			if (fv1) dsw_fv1_cell_x(i, j, P, DEM, Zx, U, F, OUT);
			else dsw_fv2_cell_x(i, j, P.kind, P, DEM, Zx, U, F, A, B, OUT);
		}
	}
	else if (kid == DSW_K_FACE_Y)
	{
		if (gx < P.xsz && gy <= P.ysz)
		{
			if (fv1) dsw_fv1_face_y(gx + 1, gy, P, DEM, Zy, U, bct, F, mfin, mfout);
			else dsw_fv2_face_y(gx + 1, gy, P, DEM, Zy, U, bct, F, mfin, mfout);
		}
	}
	else if (kid == DSW_K_CELL_Y)
	{
		if (interior)
		{
			if (fv1) dsw_fv1_cell_y(i, j, P, DEM, Zy, U, F, A, OUT);
			else dsw_fv2_cell_y(i, j, P.kind, P, DEM, Zy, U, F, A, B, OUT);
		}
	}
	else if (kid == DSW_K_FRICTION)
	{
		if (interior) dsw_fv2_friction(i, j, P, U, manning);
	}
	else if (kid == DSW_K_LIMIT)
	{
		if (interior) dsw_fv2_limit_cell(i, j, P, DEM, U);
	}
	else if (kid == DSW_K_GHOST)
	{
		if (gy == 0)
		{
			if (gx < P.ysz) dsw_fv2_ghost_we(gx + 1, P, DEM, Zx, U, bct, bcv);
			if (gx < P.xsz) dsw_fv2_ghost_ns(gx + 1, P, DEM, Zy, U, bct, bcv);
		}
	}
	else
	{
		dsw_shared_dispatch(gx, gy, P, DEM, U, mfin, mfout, cin, cout, psidx, pst, psv,
			pscin, pscout, dinst, dcum, maxH, seg, rain);
	}
}
