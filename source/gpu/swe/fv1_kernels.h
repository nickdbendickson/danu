// Danu (GPL-3.0), 2026-12-13: the per-cell and per-face bodies of LF 8.3's
// CUDA FV1 solver (cuda/fv1/cuda_fv1_solver.cu), for the CPU, Metal and
// OpenCL back ends, on the same buffers as FV2 (fv2_kernels.h). The
// expressions and their order are the CUDA ones. FV1 is first order with a
// forward Euler step: both sweeps take their fluxes from the old state, the x
// sweep writes an intermediate state, and the y sweep adds its fluxes to it.
//
// Differences in structure from CUDA, as for FV2:
//  - each sweep is a face pass, which stores every interface flux once, and a
//    cell pass that reads them (CUDA shares them through shared memory).
//  - the face pass also stores the star depth on each side of the interface
//    after any boundary change (planes 3 and 4 of F), which is what CUDA
//    keeps in its shared "Hstar" array and in the thread's own variables.
//  - the boundary mass fluxes go to one slot per boundary cell.
// Only the H, HU and HV planes of a flow are used; the slope planes stay zero.
#pragma once
#include "swe_common.h"

// bed_source_x / bed_source_y of cuda_fv1_solver.cu
DSW_FN NUMERIC_TYPE dsw_fv1_bed_source(NUMERIC_TYPE Zstar_a, NUMERIC_TYPE Zstar_b,
	NUMERIC_TYPE Hstar_a, NUMERIC_TYPE Hstar_b, NUMERIC_TYPE ETA, NUMERIC_TYPE d,
	DSW_IN(DswParams) P)
{
	NUMERIC_TYPE Zdagger_a = Zstar_a - DSW_FMAX(C(0.0), -(ETA - Zstar_a));
	NUMERIC_TYPE Zdagger_b = Zstar_b - DSW_FMAX(C(0.0), -(ETA - Zstar_b));
	return -P.g * C(0.5) * (Hstar_a + Hstar_b) * (Zdagger_b - Zdagger_a) / d;
}

// update_flow_variables_x, face pass: the interface between cells i and i+1
// of row j (i 0..xsz, j 1..ysz). F planes 0-2: the flux; 3: H of the star
// state on the west (neg) side; 4: H of the star state on the east (pos) side.
DSW_FN void dsw_fv1_face_x(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_CDEV NUMERIC_TYPE *Zx, DSW_CDEV NUMERIC_TYPE *U, DSW_CDEV int *bct,
	DSW_DEV NUMERIC_TYPE *F, DSW_DEV NUMERIC_TYPE *mfin, DSW_DEV NUMERIC_TYPE *mfout)
{
	DSW_IDX n = P.n;
	int p = j*P.pitch + i;
	NUMERIC_TYPE Zstar_e = Zx[p];
	DswFV Ustar_neg = dsw_star(dsw_fv(U[DSW_H*n + p], U[DSW_HU*n + p], U[DSW_HV*n + p]),
		DEM[p], Zstar_e, P);
	DswFV Ustar_pos = dsw_star(dsw_fv(U[DSW_H*n + p+1], U[DSW_HU*n + p+1], U[DSW_HV*n + p+1]),
		DEM[p+1], Zstar_e, P);
	int b = -1;
	if (i == 0)
	{
		b = dsw_index_w(i, j, P);
		Ustar_pos = dsw_inside_x(Ustar_neg, Ustar_pos, Ustar_pos, bct[b]);
	}
	else if (i == P.xsz)
	{
		b = dsw_index_e(i, j, P);
		Ustar_neg = dsw_inside_x(Ustar_pos, Ustar_neg, Ustar_neg, bct[b]);
	}
	DswFV F_e = dsw_hll_x(Ustar_neg, Ustar_pos, P);
	F[0*n + p] = F_e.H; F[1*n + p] = F_e.HU; F[2*n + p] = F_e.HV;
	F[3*n + p] = Ustar_neg.H; F[4*n + p] = Ustar_pos.H;
	if (b >= 0)
	{
		mfin[b] = C(0.0); mfout[b] = C(0.0);
		dsw_mass_x(F_e.H, i, C(1.0), P.dy, P.xsz, mfin + b, mfout + b);
	}
}

// update_flow_variables_x, cell pass: Uout = Uold - dt*(...) for interior
// cell (i, j) from the fluxes of its west (i-1) and east (i) faces
DSW_FN void dsw_fv1_cell_x(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_CDEV NUMERIC_TYPE *Zx, DSW_CDEV NUMERIC_TYPE *U, DSW_CDEV NUMERIC_TYPE *F,
	DSW_DEV NUMERIC_TYPE *Uout)
{
	DSW_IDX n = P.n;
	int p = j*P.pitch + i;
	NUMERIC_TYPE F_eH = F[0*n + p], F_eHU = F[1*n + p], F_eHV = F[2*n + p];
	NUMERIC_TYPE F_wH = F[0*n + p-1], F_wHU = F[1*n + p-1], F_wHV = F[2*n + p-1];
	NUMERIC_TYPE Zstar_w = Zx[p-1];
	NUMERIC_TYPE Zstar_e = Zx[p];
	NUMERIC_TYPE Hstar_w = F[4*n + p-1];
	NUMERIC_TYPE Hstar_e = F[3*n + p];
	NUMERIC_TYPE ETA = U[DSW_H*n + p] + DEM[p];
	Uout[DSW_H*n + p] = U[DSW_H*n + p] - P.dt * (F_eH - F_wH)/P.dx;
	Uout[DSW_HU*n + p] = U[DSW_HU*n + p] - P.dt * ((F_eHU - F_wHU)/P.dx
		- dsw_fv1_bed_source(Zstar_w, Zstar_e, Hstar_w, Hstar_e, ETA, P.dx, P));
	Uout[DSW_HV*n + p] = U[DSW_HV*n + p] - P.dt * (F_eHV - F_wHV)/P.dx;
}

// update_flow_variables_y, face pass: the interface between rows j and j+1 of
// column i (j 0..ysz, i 1..xsz); row j+1 is the south ("neg") side. F planes
// 0-2: the flux; 3: H of the star state on the south (neg) side; 4: on the
// north (pos) side.
DSW_FN void dsw_fv1_face_y(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_CDEV NUMERIC_TYPE *Zy, DSW_CDEV NUMERIC_TYPE *U, DSW_CDEV int *bct,
	DSW_DEV NUMERIC_TYPE *F, DSW_DEV NUMERIC_TYPE *mfin, DSW_DEV NUMERIC_TYPE *mfout)
{
	DSW_IDX n = P.n;
	int p = j*P.pitch + i;
	int ps = p + P.pitch;
	NUMERIC_TYPE Zstar_s = Zy[p];
	DswFV Ustar_neg = dsw_star(dsw_fv(U[DSW_H*n + ps], U[DSW_HU*n + ps], U[DSW_HV*n + ps]),
		DEM[ps], Zstar_s, P);
	DswFV Ustar_pos = dsw_star(dsw_fv(U[DSW_H*n + p], U[DSW_HU*n + p], U[DSW_HV*n + p]),
		DEM[p], Zstar_s, P);
	int b = -1;
	if (j == 0)
	{
		b = dsw_index_n(i, j, P);
		Ustar_neg = dsw_inside_y(Ustar_pos, Ustar_neg, Ustar_neg, bct[b]);
	}
	else if (j == P.ysz)
	{
		b = dsw_index_s(i, j, P);
		Ustar_pos = dsw_inside_y(Ustar_neg, Ustar_pos, Ustar_pos, bct[b]);
	}
	DswFV F_s = dsw_hll_y(Ustar_neg, Ustar_pos, P);
	F[0*n + p] = F_s.H; F[1*n + p] = F_s.HU; F[2*n + p] = F_s.HV;
	F[3*n + p] = Ustar_neg.H; F[4*n + p] = Ustar_pos.H;
	if (b >= 0)
	{
		mfin[b] = C(0.0); mfout[b] = C(0.0);
		dsw_mass_y(F_s.H, j, C(1.0), P.dx, P.ysz, mfin + b, mfout + b);
	}
}

// update_flow_variables_y, cell pass: Uout = Ux - dt*(...) for interior cell
// (i, j) from the fluxes of its north (j-1) and south (j) faces; U is the old
// state (for the depth the bed source uses), Ux the state after the x sweep
DSW_FN void dsw_fv1_cell_y(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_CDEV NUMERIC_TYPE *Zy, DSW_CDEV NUMERIC_TYPE *U, DSW_CDEV NUMERIC_TYPE *F,
	DSW_CDEV NUMERIC_TYPE *Ux, DSW_DEV NUMERIC_TYPE *Uout)
{
	DSW_IDX n = P.n;
	int p = j*P.pitch + i;
	int pn = p - P.pitch;
	NUMERIC_TYPE F_sH = F[0*n + p], F_sHU = F[1*n + p], F_sHV = F[2*n + p];
	NUMERIC_TYPE F_nH = F[0*n + pn], F_nHU = F[1*n + pn], F_nHV = F[2*n + pn];
	NUMERIC_TYPE Zstar_s = Zy[p];
	NUMERIC_TYPE Zstar_n = Zy[pn];
	NUMERIC_TYPE Hstar_s = F[4*n + p];
	NUMERIC_TYPE Hstar_n = F[3*n + pn];
	NUMERIC_TYPE ETA = U[DSW_H*n + p] + DEM[p];
	Uout[DSW_H*n + p] = Ux[DSW_H*n + p] - P.dt * (F_nH - F_sH)/P.dy;
	Uout[DSW_HU*n + p] = Ux[DSW_HU*n + p] - P.dt * (F_nHU - F_sHU)/P.dy;
	Uout[DSW_HV*n + p] = Ux[DSW_HV*n + p] - P.dt * ((F_nHV - F_sHV)/P.dy
		- dsw_fv1_bed_source(Zstar_s, Zstar_n, Hstar_s, Hstar_n, ETA, P.dy, P));
}
