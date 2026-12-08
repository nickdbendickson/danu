// Danu (GPL-3.0), 2026-12-08: the per-cell and per-face bodies of LF 8.3's
// CUDA FV2 solver (cuda/fv2/cuda_fv2_solver.cu, cuda_fv2_flow.cu,
// cuda_fv2_slope_limit.cu, cuda_fv2_dem.cu), for the CPU, Metal and OpenCL
// back ends. The expressions are the CUDA ones. Differences in structure:
//  - each sweep (rk_stage*_x/_y) is split into a face pass, which stores every
//    interface flux once, and a cell pass that reads them; CUDA shares the same
//    fluxes through shared memory, so the arithmetic is the same.
//  - the nine fields of a flow (H, H1x, H1y, HU, HU1x, HU1y, HV, HV1x, HV1y)
//    are nine planes of one buffer, plane stride P.n.
//  - the boundary mass fluxes go to one slot per boundary cell instead of an
//    atomic sum (the sum is taken when the .mass line is written).
#pragma once
#include "swe_common.h"

#define DSW_H 0
#define DSW_H1X 1
#define DSW_H1Y 2
#define DSW_HU 3
#define DSW_HU1X 4
#define DSW_HU1Y 5
#define DSW_HV 6
#define DSW_HV1X 7
#define DSW_HV1Y 8

// FlowCoeffs::neg_x / pos_x / neg_y / pos_y / get_0 of cell p
DSW_FN DswFV dsw_fv2_get0(DSW_CDEV NUMERIC_TYPE *U, int p, int n)
{
	return dsw_fv(U[DSW_H*n + p], U[DSW_HU*n + p], U[DSW_HV*n + p]);
}
DSW_FN DswFV dsw_fv2_neg_x(DSW_CDEV NUMERIC_TYPE *U, int p, int n)
{
	return dsw_fv(U[DSW_H*n + p] + C(0.5) * U[DSW_H1X*n + p],
		U[DSW_HU*n + p] + C(0.5) * U[DSW_HU1X*n + p],
		U[DSW_HV*n + p] + C(0.5) * U[DSW_HV1X*n + p]);
}
DSW_FN DswFV dsw_fv2_pos_x(DSW_CDEV NUMERIC_TYPE *U, int p, int n)
{
	return dsw_fv(U[DSW_H*n + p] - C(0.5) * U[DSW_H1X*n + p],
		U[DSW_HU*n + p] - C(0.5) * U[DSW_HU1X*n + p],
		U[DSW_HV*n + p] - C(0.5) * U[DSW_HV1X*n + p]);
}
DSW_FN DswFV dsw_fv2_neg_y(DSW_CDEV NUMERIC_TYPE *U, int p, int n)
{
	return dsw_fv(U[DSW_H*n + p] + C(0.5) * U[DSW_H1Y*n + p],
		U[DSW_HU*n + p] + C(0.5) * U[DSW_HU1Y*n + p],
		U[DSW_HV*n + p] + C(0.5) * U[DSW_HV1Y*n + p]);
}
DSW_FN DswFV dsw_fv2_pos_y(DSW_CDEV NUMERIC_TYPE *U, int p, int n)
{
	return dsw_fv(U[DSW_H*n + p] - C(0.5) * U[DSW_H1Y*n + p],
		U[DSW_HU*n + p] - C(0.5) * U[DSW_HU1Y*n + p],
		U[DSW_HV*n + p] - C(0.5) * U[DSW_HV1Y*n + p]);
}

// DeviceTopography::Zdagger
DSW_FN NUMERIC_TYPE dsw_zdagger(NUMERIC_TYPE ETA, NUMERIC_TYPE Zstar)
{
	return Zstar - DSW_FMAX(C(0.0), -(ETA - Zstar));
}

// initialise_Zstar_x / _y: Zx over i 0..xsz, rows 1..ysz; Zy over j 0..ysz,
// columns 1..xsz
DSW_FN void dsw_fv2_zstar_x(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_DEV NUMERIC_TYPE *Zx)
{
	NUMERIC_TYPE Z_neg = DEM[j*P.pitch + i];
	NUMERIC_TYPE Z_pos = DEM[j*P.pitch + i+1];
	Zx[j*P.pitch + i] = DSW_FMAX(Z_neg, Z_pos);
}
DSW_FN void dsw_fv2_zstar_y(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_DEV NUMERIC_TYPE *Zy)
{
	NUMERIC_TYPE Z_neg = DEM[(j+1)*P.pitch + i];
	NUMERIC_TYPE Z_pos = DEM[j*P.pitch + i];
	Zy[j*P.pitch + i] = DSW_FMAX(Z_neg, Z_pos);
}

// friction() / apply_friction, interior cell (i, j), 1-based
DSW_FN void dsw_fv2_friction(int i, int j, DSW_IN(DswParams) P, DSW_DEV NUMERIC_TYPE *U,
	DSW_CDEV NUMERIC_TYPE *manning)
{
	int p = j*P.pitch + i;
	NUMERIC_TYPE n = P.has_manning ? manning[p] : P.manning;
	NUMERIC_TYPE H = U[DSW_H*P.n + p];
	NUMERIC_TYPE HU = U[DSW_HU*P.n + p];
	NUMERIC_TYPE HV = U[DSW_HV*P.n + p];
	if (H <= P.DepthThresh)
	{
		U[DSW_HU*P.n + p] = C(0.0);
		U[DSW_HV*P.n + p] = C(0.0);
		return;
	}
	NUMERIC_TYPE Uv = HU/H;
	NUMERIC_TYPE Vv = HV/H;
	if (DSW_FABS(Uv) <= P.SpeedThresh && DSW_FABS(Vv) <= P.SpeedThresh)
	{
		U[DSW_HU*P.n + p] = C(0.0);
		U[DSW_HV*P.n + p] = C(0.0);
		return;
	}
	NUMERIC_TYPE speed = DSW_SQRT(Uv*Uv+Vv*Vv);
	NUMERIC_TYPE Cf = P.g * n * n / DSW_POW(H, C(1.0)/C(3.0));
	NUMERIC_TYPE Sfx = -Cf*Uv*speed;
	NUMERIC_TYPE Sfy = -Cf*Vv*speed;
	NUMERIC_TYPE Dx = C(1.0) + P.dt*Cf/H * (C(2.0)*Uv*Uv + Vv*Vv)/speed;
	NUMERIC_TYPE Dy = C(1.0) + P.dt*Cf/H * (Uv*Uv + C(2.0)*Vv*Vv)/speed;
	U[DSW_HU*P.n + p] = HU + P.dt * Sfx / Dx;
	U[DSW_HV*P.n + p] = HV + P.dt * Sfy / Dy;
}

// update_ghost_cells: west and east ghosts of row j (1..ysz)
DSW_FN void dsw_fv2_ghost_we(int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_CDEV NUMERIC_TYPE *Zx, DSW_DEV NUMERIC_TYPE *U,
	DSW_CDEV int *bct, DSW_CDEV NUMERIC_TYPE *bcv)
{
	int n = P.n;
	{
		int i = 1;
		int p = j*P.pitch + i;
		NUMERIC_TYPE Zstar = Zx[j*P.pitch + i-1];
		DswFV U0 = dsw_fv2_get0(U, p, n);
		int b = dsw_index_w(i, j, P);
		DswFV o = dsw_outside_x(U0, bct[b], bcv[b], 1, Zstar, P);
		U[DSW_H*n + p-1] = o.H; U[DSW_HU*n + p-1] = o.HU; U[DSW_HV*n + p-1] = o.HV;
	}
	{
		int i = P.xsz;
		int p = j*P.pitch + i;
		NUMERIC_TYPE Zstar = Zx[j*P.pitch + i];
		DswFV U0 = dsw_fv2_get0(U, p, n);
		int b = dsw_index_e(i, j, P);
		DswFV o = dsw_outside_x(U0, bct[b], bcv[b], -1, Zstar, P);
		U[DSW_H*n + p+1] = o.H; U[DSW_HU*n + p+1] = o.HU; U[DSW_HV*n + p+1] = o.HV;
	}
}

// update_ghost_cells: north and south ghosts of column i (1..xsz)
DSW_FN void dsw_fv2_ghost_ns(int i, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_CDEV NUMERIC_TYPE *Zy, DSW_DEV NUMERIC_TYPE *U,
	DSW_CDEV int *bct, DSW_CDEV NUMERIC_TYPE *bcv)
{
	int n = P.n;
	{
		int j = 1;
		int p = j*P.pitch + i;
		NUMERIC_TYPE Zstar = Zy[(j-1)*P.pitch + i];
		DswFV U0 = dsw_fv2_get0(U, p, n);
		int b = dsw_index_n(i, j, P);
		DswFV o = dsw_outside_y(U0, bct[b], bcv[b], -1, Zstar, P);
		int q = p - P.pitch;
		U[DSW_H*n + q] = o.H; U[DSW_HU*n + q] = o.HU; U[DSW_HV*n + q] = o.HV;
	}
	{
		int j = P.ysz;
		int p = j*P.pitch + i;
		NUMERIC_TYPE Zstar = Zy[j*P.pitch + i];
		DswFV U0 = dsw_fv2_get0(U, p, n);
		int b = dsw_index_s(i, j, P);
		DswFV o = dsw_outside_y(U0, bct[b], bcv[b], 1, Zstar, P);
		int q = p + P.pitch;
		U[DSW_H*n + q] = o.H; U[DSW_HU*n + q] = o.HU; U[DSW_HV*n + q] = o.HV;
	}
}

// Stencil::limit (the stencil's slopes are always zero in 8.3)
DSW_FN NUMERIC_TYPE dsw_fv2_limit(NUMERIC_TYPE backward_const, NUMERIC_TYPE local_const,
	NUMERIC_TYPE forward_const, NUMERIC_TYPE stencil_minH)
{
	if (stencil_minH <= C(0.09)) return C(0.0);
	NUMERIC_TYPE b_neg = backward_const;
	NUMERIC_TYPE l_pos = local_const;
	NUMERIC_TYPE l_neg = local_const;
	NUMERIC_TYPE f_pos = forward_const;
	NUMERIC_TYPE b_jump = l_pos - b_neg;
	NUMERIC_TYPE f_jump = l_neg - f_pos;
	NUMERIC_TYPE r;
	if (DSW_FABS(b_jump) <= C(0.0))
	{
		r = C(0.0);
	}
	else
	{
		r = f_jump / b_jump;
	}
	NUMERIC_TYPE beta = C(1.25);
	NUMERIC_TYPE phi = DSW_FMAX(C(0.0), DSW_FMAX(DSW_FMIN(beta * r, C(1.0)), DSW_FMIN(r, beta)));
	return phi * b_jump;
}

// limit_slopes, interior cell (i, j); reads H, HU, HV of the neighbours and
// writes the six slopes of the cell, so it can work in place
DSW_FN void dsw_fv2_limit_cell(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_DEV NUMERIC_TYPE *U)
{
	int n = P.n, pt = P.pitch;
	int p = j*pt + i;
	DSW_DEV NUMERIC_TYPE *H = U + DSW_H*n;
	DSW_DEV NUMERIC_TYPE *HU = U + DSW_HU*n;
	DSW_DEV NUMERIC_TYPE *HV = U + DSW_HV*n;
	NUMERIC_TYPE minH_x = DSW_FMIN(H[p-1], DSW_FMIN(H[p], H[p+1]));
	U[DSW_H1X*n + p] = dsw_fv2_limit(DEM[p-1] + H[p-1], DEM[p] + H[p], DEM[p+1] + H[p+1], minH_x);
	U[DSW_HU1X*n + p] = dsw_fv2_limit(HU[p-1], HU[p], HU[p+1], minH_x);
	U[DSW_HV1X*n + p] = dsw_fv2_limit(HV[p-1], HV[p], HV[p+1], minH_x);
	NUMERIC_TYPE minH_y = DSW_FMIN(H[p+pt], DSW_FMIN(H[p], H[p-pt]));
	U[DSW_H1Y*n + p] = dsw_fv2_limit(DEM[p+pt] + H[p+pt], DEM[p] + H[p], DEM[p-pt] + H[p-pt], minH_y);
	U[DSW_HU1Y*n + p] = dsw_fv2_limit(HU[p+pt], HU[p], HU[p-pt], minH_y);
	U[DSW_HV1Y*n + p] = dsw_fv2_limit(HV[p+pt], HV[p], HV[p-pt], minH_y);
}

// x sweep, face pass: the interface between cells i and i+1 of row j
// (i 0..xsz, j 1..ysz); flux into F (3 planes), boundary mass into the
// slot of the boundary cell (stage 1 starts the step's sum)
DSW_FN void dsw_fv2_face_x(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_CDEV NUMERIC_TYPE *Zx, DSW_CDEV NUMERIC_TYPE *U, DSW_CDEV int *bct,
	DSW_DEV NUMERIC_TYPE *F, DSW_DEV NUMERIC_TYPE *mfin, DSW_DEV NUMERIC_TYPE *mfout)
{
	int n = P.n;
	int p = j*P.pitch + i;
	NUMERIC_TYPE Z_neg = DEM[p];
	NUMERIC_TYPE Z_pos = DEM[p+1];
	NUMERIC_TYPE Zstar = Zx[p];
	DswFV Ustar_neg = dsw_star(dsw_fv2_neg_x(U, p, n), Z_neg, Zstar, P);
	DswFV Ustar_pos = dsw_star(dsw_fv2_pos_x(U, p+1, n), Z_pos, Zstar, P);
	DswFV Ustar_neg_flux = Ustar_neg;
	int b = -1;
	if (i == 0)
	{
		b = dsw_index_w(i+1, j, P);
		Ustar_pos = dsw_inside_x(Ustar_neg, dsw_fv2_get0(U, p+1, n), Ustar_pos, bct[b]);
	}
	else if (i == P.xsz)
	{
		b = dsw_index_e(i, j, P);
		Ustar_neg_flux = dsw_inside_x(Ustar_pos, dsw_fv2_get0(U, p, n), Ustar_neg, bct[b]);
	}
	DswFV F_e = dsw_hll_x(Ustar_neg_flux, Ustar_pos, P);
	F[0*n + p] = F_e.H; F[1*n + p] = F_e.HU; F[2*n + p] = F_e.HV;
	if (b >= 0)
	{
		if (P.stage == 1) { mfin[b] = C(0.0); mfout[b] = C(0.0); }
		dsw_mass_x(F_e.H, i, C(0.5), P.dy, P.xsz, mfin + b, mfout + b);
	}
}

// y sweep, face pass: the interface between rows j and j+1 of column i
// (j 0..ysz, i 1..xsz); row j+1 is the south ("neg") side
DSW_FN void dsw_fv2_face_y(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_CDEV NUMERIC_TYPE *Zy, DSW_CDEV NUMERIC_TYPE *U, DSW_CDEV int *bct,
	DSW_DEV NUMERIC_TYPE *F, DSW_DEV NUMERIC_TYPE *mfin, DSW_DEV NUMERIC_TYPE *mfout)
{
	int n = P.n;
	int p = j*P.pitch + i;
	int ps = p + P.pitch;
	NUMERIC_TYPE Z_neg = DEM[ps];
	NUMERIC_TYPE Z_pos = DEM[p];
	NUMERIC_TYPE Zstar = Zy[p];
	DswFV Ustar_neg = dsw_star(dsw_fv2_neg_y(U, ps, n), Z_neg, Zstar, P);
	DswFV Ustar_pos = dsw_star(dsw_fv2_pos_y(U, p, n), Z_pos, Zstar, P);
	DswFV Ustar_pos_flux = Ustar_pos;
	int b = -1;
	if (j == 0)
	{
		b = dsw_index_n(i, j+1, P);
		Ustar_neg = dsw_inside_y(Ustar_pos, dsw_fv2_get0(U, ps, n), Ustar_neg, bct[b]);
	}
	else if (j == P.ysz)
	{
		b = dsw_index_s(i, j, P);
		Ustar_pos_flux = dsw_inside_y(Ustar_neg, dsw_fv2_get0(U, p, n), Ustar_pos, bct[b]);
	}
	DswFV F_s = dsw_hll_y(Ustar_neg, Ustar_pos_flux, P);
	F[0*n + p] = F_s.H; F[1*n + p] = F_s.HU; F[2*n + p] = F_s.HV;
	if (b >= 0)
	{
		if (P.stage == 1) { mfin[b] = C(0.0); mfout[b] = C(0.0); }
		dsw_mass_y(F_s.H, j, C(0.5), P.dx, P.ysz, mfin + b, mfout + b);
	}
}

// the Runge-Kutta operators of rk_stage1_x/_y and rk_stage2_x/_y for one
// field k, given L (nonzero only for H, HU, HV)
//   kind 1 (stage1_x): A + dt*L                A = Uold
//   kind 2 (stage1_y): A + dt*L                A = Ux
//   kind 3 (stage2_x): 0.5*((A + B) + dt*L)    A = Uold, B = Uint
//   kind 4 (stage2_y): A + (0.5*dt)*L          A = Ux
DSW_FN NUMERIC_TYPE dsw_fv2_rk(int kind, NUMERIC_TYPE a, NUMERIC_TYPE b, NUMERIC_TYPE L,
	NUMERIC_TYPE dt)
{
	if (kind == 3) return C(0.5)*((a + b) + dt*L);
	if (kind == 4) return a + (C(0.5)*dt)*L;
	return a + dt*L;
}

// x sweep, cell pass, interior cell (i, j): L from the fluxes of its west
// (i-1) and east (i) faces and the bed source, then the RK operator
DSW_FN void dsw_fv2_cell_x(int i, int j, int kind, DSW_IN(DswParams) P,
	DSW_CDEV NUMERIC_TYPE *DEM, DSW_CDEV NUMERIC_TYPE *Zx, DSW_CDEV NUMERIC_TYPE *U,
	DSW_CDEV NUMERIC_TYPE *F, DSW_CDEV NUMERIC_TYPE *A, DSW_CDEV NUMERIC_TYPE *B,
	DSW_DEV NUMERIC_TYPE *Uout)
{
	int n = P.n;
	int p = j*P.pitch + i;
	NUMERIC_TYPE Z = DEM[p];
	NUMERIC_TYPE Zstar_w = Zx[p-1];
	NUMERIC_TYPE Zstar_e = Zx[p];
	// the star states of this cell at its east face (Ustar_neg of its own
	// face) and at its west face (Ustar_pos of the face to the west, before
	// any boundary change)
	DswFV Ustar_neg = dsw_star(dsw_fv2_neg_x(U, p, n), Z, Zstar_e, P);
	DswFV Ustar_pos = dsw_star(dsw_fv2_pos_x(U, p, n), Z, Zstar_w, P);
	DswFV F_e = dsw_fv(F[0*n + p], F[1*n + p], F[2*n + p]);
	DswFV F_w = dsw_fv(F[0*n + p-1], F[1*n + p-1], F[2*n + p-1]);
	DswFV Ustar_0x = dsw_scale(C(0.5), dsw_add(Ustar_pos, Ustar_neg));
	DswFV d = dsw_sub(F_e, F_w);
	NUMERIC_TYPE LH = -d.H/P.dx;
	NUMERIC_TYPE LHU = -d.HU/P.dx;
	NUMERIC_TYPE LHV = -d.HV/P.dx;
	// bed_source_x
	NUMERIC_TYPE ETA_w = dsw_fv2_pos_x(U, p, n).H + Z;
	NUMERIC_TYPE ETA_e = dsw_fv2_neg_x(U, p, n).H + Z;
	NUMERIC_TYPE Zdagger_w = dsw_zdagger(ETA_w, Zstar_w);
	NUMERIC_TYPE Zdagger_e = dsw_zdagger(ETA_e, Zstar_e);
	NUMERIC_TYPE Zdagger_1x = (Zdagger_e - Zdagger_w) / C(2.0);
	NUMERIC_TYPE Sb = -C(2.0) * P.g*Ustar_0x.H*Zdagger_1x / P.dx;
	LHU = LHU + Sb;
	LH = LH + C(0.0);
	LHV = LHV + C(0.0);
	for (int k = 0; k < 9; k++)
	{
		NUMERIC_TYPE L = (k == DSW_H) ? LH : (k == DSW_HU) ? LHU : (k == DSW_HV) ? LHV : C(0.0);
		NUMERIC_TYPE b = (kind == 3) ? B[k*n + p] : C(0.0);
		Uout[k*n + p] = dsw_fv2_rk(kind, A[k*n + p], b, L, P.dt);
	}
}

// y sweep, cell pass, interior cell (i, j): north face j-1, south face j
DSW_FN void dsw_fv2_cell_y(int i, int j, int kind, DSW_IN(DswParams) P,
	DSW_CDEV NUMERIC_TYPE *DEM, DSW_CDEV NUMERIC_TYPE *Zy, DSW_CDEV NUMERIC_TYPE *U,
	DSW_CDEV NUMERIC_TYPE *F, DSW_CDEV NUMERIC_TYPE *A, DSW_CDEV NUMERIC_TYPE *B,
	DSW_DEV NUMERIC_TYPE *Uout)
{
	int n = P.n;
	int p = j*P.pitch + i;
	int pn = p - P.pitch;
	NUMERIC_TYPE Z = DEM[p];
	NUMERIC_TYPE Zstar_s = Zy[p];
	NUMERIC_TYPE Zstar_n = Zy[pn];
	// Ustar_pos: this cell at its south face (its own face j); Ustar_neg:
	// this cell at its north face (the face j-1, before any boundary change)
	DswFV Ustar_pos = dsw_star(dsw_fv2_pos_y(U, p, n), Z, Zstar_s, P);
	DswFV Ustar_neg = dsw_star(dsw_fv2_neg_y(U, p, n), Z, Zstar_n, P);
	DswFV F_s = dsw_fv(F[0*n + p], F[1*n + p], F[2*n + p]);
	DswFV F_n = dsw_fv(F[0*n + pn], F[1*n + pn], F[2*n + pn]);
	DswFV Ustar_0y = dsw_scale(C(0.5), dsw_add(Ustar_pos, Ustar_neg));
	DswFV d = dsw_sub(F_n, F_s);
	NUMERIC_TYPE LH = -d.H/P.dy;
	NUMERIC_TYPE LHU = -d.HU/P.dy;
	NUMERIC_TYPE LHV = -d.HV/P.dy;
	// bed_source_y
	NUMERIC_TYPE ETA_s = dsw_fv2_pos_y(U, p, n).H + Z;
	NUMERIC_TYPE ETA_n = dsw_fv2_neg_y(U, p, n).H + Z;
	NUMERIC_TYPE Zdagger_s = dsw_zdagger(ETA_s, Zstar_s);
	NUMERIC_TYPE Zdagger_n = dsw_zdagger(ETA_n, Zstar_n);
	NUMERIC_TYPE Zdagger_1y = (Zdagger_n - Zdagger_s) / C(2.0);
	NUMERIC_TYPE Sb = -C(2.0) * P.g*Ustar_0y.H*Zdagger_1y / P.dy;
	LHV = LHV + Sb;
	LH = LH + C(0.0);
	LHU = LHU + C(0.0);
	for (int k = 0; k < 9; k++)
	{
		NUMERIC_TYPE L = (k == DSW_H) ? LH : (k == DSW_HU) ? LHU : (k == DSW_HV) ? LHV : C(0.0);
		NUMERIC_TYPE b = (kind == 3) ? B[k*n + p] : C(0.0);
		Uout[k*n + p] = dsw_fv2_rk(kind, A[k*n + p], b, L, P.dt);
	}
}

// zero_discharge, interior cell
DSW_FN void dsw_fv2_zero_discharge(int i, int j, DSW_IN(DswParams) P, DSW_DEV NUMERIC_TYPE *U)
{
	int n = P.n;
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
