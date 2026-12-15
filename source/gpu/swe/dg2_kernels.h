// Danu (GPL-3.0), 2026-12-08: the per-cell and per-face bodies of LF 8.3's
// CUDA DG2 solver (cuda/dg2/cuda_dg2_solver.cu, cuda_dg2_flow.cu,
// cuda_dg2_slope_limit.cu, cuda_dg2_dem.cu), for the CPU, Metal and OpenCL
// back ends. The expressions are the CUDA ones. As for FV2 (fv2_kernels.h)
// each sweep is a face pass and a cell pass, the nine fields are planes of
// one buffer and the boundary mass goes to one slot per boundary cell.
// One change: the slope limiter reads its neighbours' H slopes from the copy
// made before it starts (CUDA reads them from the array it is rewriting, so
// its answer depends on thread timing); every other input it already took
// from that copy.
#pragma once
#include "swe_common.h"

#define DSW_SQRT3 DSW_SQRT(C(3.0))

// planes of the slope copy (copy_slopes), plus the H slopes (see above)
#define DSW_S_ETA1X 0
#define DSW_S_ETA1Y 1
#define DSW_S_HU1X 2
#define DSW_S_HU1Y 3
#define DSW_S_HV1X 4
#define DSW_S_HV1Y 5
#define DSW_S_H1X 6
#define DSW_S_H1Y 7

// FlowCoeffs::get_0 / neg_x / pos_x / neg_y / pos_y
DSW_FN DswFV dsw_dg2_get0(DSW_CDEV NUMERIC_TYPE *U, int p, DSW_IDX n)
{
	return dsw_fv(U[DSW_H*n + p], U[DSW_HU*n + p], U[DSW_HV*n + p]);
}
DSW_FN DswFV dsw_dg2_neg_x(DSW_CDEV NUMERIC_TYPE *U, int p, DSW_IDX n)
{
	return dsw_fv(U[DSW_H*n + p] + DSW_SQRT3*U[DSW_H1X*n + p],
		U[DSW_HU*n + p] + DSW_SQRT3*U[DSW_HU1X*n + p],
		U[DSW_HV*n + p] + DSW_SQRT3*U[DSW_HV1X*n + p]);
}
DSW_FN DswFV dsw_dg2_pos_x(DSW_CDEV NUMERIC_TYPE *U, int p, DSW_IDX n)
{
	return dsw_fv(U[DSW_H*n + p] - DSW_SQRT3*U[DSW_H1X*n + p],
		U[DSW_HU*n + p] - DSW_SQRT3*U[DSW_HU1X*n + p],
		U[DSW_HV*n + p] - DSW_SQRT3*U[DSW_HV1X*n + p]);
}
DSW_FN DswFV dsw_dg2_neg_y(DSW_CDEV NUMERIC_TYPE *U, int p, DSW_IDX n)
{
	return dsw_fv(U[DSW_H*n + p] + DSW_SQRT3*U[DSW_H1Y*n + p],
		U[DSW_HU*n + p] + DSW_SQRT3*U[DSW_HU1Y*n + p],
		U[DSW_HV*n + p] + DSW_SQRT3*U[DSW_HV1Y*n + p]);
}
DSW_FN DswFV dsw_dg2_pos_y(DSW_CDEV NUMERIC_TYPE *U, int p, DSW_IDX n)
{
	return dsw_fv(U[DSW_H*n + p] - DSW_SQRT3*U[DSW_H1Y*n + p],
		U[DSW_HU*n + p] - DSW_SQRT3*U[DSW_HU1Y*n + p],
		U[DSW_HV*n + p] - DSW_SQRT3*U[DSW_HV1Y*n + p]);
}

// DeviceTopography::neg_x / pos_x / neg_y / pos_y / Zdagger
DSW_FN NUMERIC_TYPE dsw_dg2_z_neg_x(DSW_CDEV NUMERIC_TYPE *Z0, DSW_CDEV NUMERIC_TYPE *Z1x, int p)
{
	return Z0[p] + DSW_SQRT3*Z1x[p];
}
DSW_FN NUMERIC_TYPE dsw_dg2_z_pos_x(DSW_CDEV NUMERIC_TYPE *Z0, DSW_CDEV NUMERIC_TYPE *Z1x, int p)
{
	return Z0[p] - DSW_SQRT3*Z1x[p];
}
DSW_FN NUMERIC_TYPE dsw_dg2_zdagger(NUMERIC_TYPE ETA, NUMERIC_TYPE Zstar)
{
	return Zstar - DSW_FMAX(C(0.0), -(ETA - Zstar));
}

// initialise_Zstar_x / _y
DSW_FN void dsw_dg2_zstar_x(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *Z0,
	DSW_CDEV NUMERIC_TYPE *Z1x, DSW_DEV NUMERIC_TYPE *Zx)
{
	NUMERIC_TYPE Z_neg = dsw_dg2_z_neg_x(Z0, Z1x, j*P.pitch + i);
	NUMERIC_TYPE Z_pos = dsw_dg2_z_pos_x(Z0, Z1x, j*P.pitch + i+1);
	Zx[j*P.pitch + i] = DSW_FMAX(Z_neg, Z_pos);
}
DSW_FN void dsw_dg2_zstar_y(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *Z0,
	DSW_CDEV NUMERIC_TYPE *Z1y, DSW_DEV NUMERIC_TYPE *Zy)
{
	NUMERIC_TYPE Z_neg = dsw_dg2_z_neg_x(Z0, Z1y, (j+1)*P.pitch + i);
	NUMERIC_TYPE Z_pos = dsw_dg2_z_pos_x(Z0, Z1y, j*P.pitch + i);
	Zy[j*P.pitch + i] = DSW_FMAX(Z_neg, Z_pos);
}

// apply_friction, interior cell (i, j)
DSW_FN void dsw_dg2_friction(int i, int j, DSW_IN(DswParams) P, DSW_DEV NUMERIC_TYPE *U,
	DSW_CDEV NUMERIC_TYPE *manning)
{
	DSW_IDX n = P.n;
	int p = j*P.pitch + i;
	NUMERIC_TYPE H = U[DSW_H*n + p], H1x = U[DSW_H1X*n + p], H1y = U[DSW_H1Y*n + p];
	NUMERIC_TYPE HU = U[DSW_HU*n + p], HU1x = U[DSW_HU1X*n + p], HU1y = U[DSW_HU1Y*n + p];
	NUMERIC_TYPE HV = U[DSW_HV*n + p], HV1x = U[DSW_HV1X*n + p], HV1y = U[DSW_HV1Y*n + p];
	DswFV lx = dsw_fv(H - H1x, HU - HU1x, HV - HV1x);
	DswFV ux = dsw_fv(H + H1x, HU + HU1x, HV + HV1x);
	DswFV ly = dsw_fv(H - H1y, HU - HU1y, HV - HV1y);
	DswFV uy = dsw_fv(H + H1y, HU + HU1y, HV + HV1y);
	NUMERIC_TYPE nn = P.has_manning ? manning[p] : P.manning;
	DswFV c = dsw_friction_point(nn, H, HU, HV, P);
	U[DSW_HU*n + p] = c.HU;
	U[DSW_HV*n + p] = c.HV;
	lx = dsw_friction_point(nn, lx.H, lx.HU, lx.HV, P);
	ux = dsw_friction_point(nn, ux.H, ux.HU, ux.HV, P);
	ly = dsw_friction_point(nn, ly.H, ly.HU, ly.HV, P);
	uy = dsw_friction_point(nn, uy.H, uy.HU, uy.HV, P);
	U[DSW_HU1X*n + p] = C(0.5) * (ux.HU - lx.HU);
	U[DSW_HU1Y*n + p] = C(0.5) * (uy.HU - ly.HU);
	U[DSW_HV1X*n + p] = C(0.5) * (ux.HV - lx.HV);
	U[DSW_HV1Y*n + p] = C(0.5) * (uy.HV - ly.HV);
}

// update_ghost_cells: west and east of row j; a dry edge cell on a FREE
// boundary is emptied
DSW_FN void dsw_dg2_ghost_we(int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *Zx,
	DSW_DEV NUMERIC_TYPE *U, DSW_CDEV int *bct, DSW_CDEV NUMERIC_TYPE *bcv)
{
	DSW_IDX n = P.n;
	for (int side = 0; side < 2; side++)
	{
		int i = side == 0 ? 1 : P.xsz;
		int p = j*P.pitch + i;
		NUMERIC_TYPE Zstar = side == 0 ? Zx[p-1] : Zx[p];
		int b = side == 0 ? dsw_index_w(i, j, P) : dsw_index_e(i, j, P);
		DswFV o = dsw_outside_x(dsw_dg2_get0(U, p, n), bct[b], bcv[b], side == 0 ? 1 : -1, Zstar, P);
		if (bct[b] == DSW_FREE1 && U[DSW_H*n + p] <= P.DepthThresh)
		{
			U[DSW_H*n + p] = C(0.0);
			U[DSW_H1X*n + p] = C(0.0);
			U[DSW_H1Y*n + p] = C(0.0);
			o.H = C(0.0);
		}
		int q = side == 0 ? p-1 : p+1;
		U[DSW_H*n + q] = o.H; U[DSW_HU*n + q] = o.HU; U[DSW_HV*n + q] = o.HV;
	}
}

// update_ghost_cells: north and south of column i
DSW_FN void dsw_dg2_ghost_ns(int i, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *Zy,
	DSW_DEV NUMERIC_TYPE *U, DSW_CDEV int *bct, DSW_CDEV NUMERIC_TYPE *bcv)
{
	DSW_IDX n = P.n;
	for (int side = 0; side < 2; side++)
	{
		int j = side == 0 ? 1 : P.ysz;
		int p = j*P.pitch + i;
		NUMERIC_TYPE Zstar = side == 0 ? Zy[p - P.pitch] : Zy[p];
		int b = side == 0 ? dsw_index_n(i, j, P) : dsw_index_s(i, j, P);
		DswFV o = dsw_outside_y(dsw_dg2_get0(U, p, n), bct[b], bcv[b], side == 0 ? -1 : 1, Zstar, P);
		if (bct[b] == DSW_FREE1 && U[DSW_H*n + p] <= P.DepthThresh)
		{
			U[DSW_H*n + p] = C(0.0);
			U[DSW_H1X*n + p] = C(0.0);
			U[DSW_H1Y*n + p] = C(0.0);
			o.H = C(0.0);
		}
		int q = side == 0 ? p - P.pitch : p + P.pitch;
		U[DSW_H*n + q] = o.H; U[DSW_HU*n + q] = o.HU; U[DSW_HV*n + q] = o.HV;
	}
}

// copy_slopes over the whole plane, and the H slopes the limiter reads
DSW_FN void dsw_dg2_copy_slopes(int p, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *Z1x,
	DSW_CDEV NUMERIC_TYPE *Z1y, DSW_CDEV NUMERIC_TYPE *U, DSW_DEV NUMERIC_TYPE *S)
{
	DSW_IDX n = P.n;
	S[DSW_S_ETA1X*n + p] = Z1x[p] + U[DSW_H1X*n + p];
	S[DSW_S_ETA1Y*n + p] = Z1y[p] + U[DSW_H1Y*n + p];
	S[DSW_S_HU1X*n + p] = U[DSW_HU1X*n + p];
	S[DSW_S_HU1Y*n + p] = U[DSW_HU1Y*n + p];
	S[DSW_S_HV1X*n + p] = U[DSW_HV1X*n + p];
	S[DSW_S_HV1Y*n + p] = U[DSW_HV1Y*n + p];
	S[DSW_S_H1X*n + p] = U[DSW_H1X*n + p];
	S[DSW_S_H1Y*n + p] = U[DSW_H1Y*n + p];
}

// Stencil::minmod
DSW_FN NUMERIC_TYPE dsw_dg2_minmod(NUMERIC_TYPE a, NUMERIC_TYPE b, NUMERIC_TYPE c)
{
	if (a*b > C(0.0) && a*c > C(0.0))
	{
		NUMERIC_TYPE sign_a = (NUMERIC_TYPE)((a > C(0.0)) - (a < C(0.0)));
		return sign_a * DSW_FMIN(DSW_FABS(a), DSW_FMIN(DSW_FABS(b), DSW_FABS(c)));
	}
	return C(0.0);
}

// Stencil::limit
DSW_FN NUMERIC_TYPE dsw_dg2_limit(NUMERIC_TYPE backward_const, NUMERIC_TYPE backward_slope,
	NUMERIC_TYPE local_const, NUMERIC_TYPE local_slope, NUMERIC_TYPE forward_const,
	NUMERIC_TYPE forward_slope, NUMERIC_TYPE mesh_delta, NUMERIC_TYPE stencil_minH,
	NUMERIC_TYPE maxH, DSW_IN(DswParams) P)
{
	if (stencil_minH <= C(0.30)*maxH) return local_slope;
	NUMERIC_TYPE b_neg = backward_const + DSW_SQRT3*backward_slope;
	NUMERIC_TYPE l_pos = local_const - DSW_SQRT3*local_slope;
	NUMERIC_TYPE l_neg = local_const + DSW_SQRT3*local_slope;
	NUMERIC_TYPE f_pos = forward_const - DSW_SQRT3*forward_slope;
	NUMERIC_TYPE b_jump = DSW_FABS(l_pos - b_neg);
	NUMERIC_TYPE f_jump = DSW_FABS(l_neg - f_pos);
	NUMERIC_TYPE norm = DSW_FMAX(DSW_FABS(local_const-backward_const), DSW_FABS(forward_const-local_const));
	NUMERIC_TYPE DS_backward = C(0.0);
	NUMERIC_TYPE DS_forward = C(0.0);
	if (DSW_FABS(norm) > C(1e-6))
	{
		DS_backward = b_jump/(C(0.5)*mesh_delta*norm);
		DS_forward = f_jump/(C(0.5)*mesh_delta*norm);
	}
	if (DSW_FMAX(DS_backward, DS_forward) >= P.KrivodonovaThresh)
	{
		return dsw_dg2_minmod(local_slope,
			(local_const-backward_const)/DSW_SQRT3,
			(forward_const-local_const)/DSW_SQRT3);
	}
	return local_slope;
}

// limit_slopes, interior cell (i, j); S is the copy of copy_slopes
DSW_FN void dsw_dg2_limit_cell(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *DEM,
	DSW_CDEV NUMERIC_TYPE *Z1x, DSW_CDEV NUMERIC_TYPE *Z1y, DSW_DEV NUMERIC_TYPE *U,
	DSW_CDEV NUMERIC_TYPE *S, NUMERIC_TYPE maxH)
{
	DSW_IDX n = P.n; int pt = P.pitch;
	int p = j*pt + i;
	int pw = p - 1, pe = p + 1, ps = p + pt, pn = p - pt;
	DSW_CDEV NUMERIC_TYPE *H = U + DSW_H*n;
	DSW_CDEV NUMERIC_TYPE *HU = U + DSW_HU*n;
	DSW_CDEV NUMERIC_TYPE *HV = U + DSW_HV*n;
	DSW_CDEV NUMERIC_TYPE *H1x = S + DSW_S_H1X*n;
	DSW_CDEV NUMERIC_TYPE *H1y = S + DSW_S_H1Y*n;
	DSW_CDEV NUMERIC_TYPE *E1x = S + DSW_S_ETA1X*n;
	DSW_CDEV NUMERIC_TYPE *E1y = S + DSW_S_ETA1Y*n;
	DSW_CDEV NUMERIC_TYPE *U1x = S + DSW_S_HU1X*n;
	DSW_CDEV NUMERIC_TYPE *U1y = S + DSW_S_HU1Y*n;
	DSW_CDEV NUMERIC_TYPE *V1x = S + DSW_S_HV1X*n;
	DSW_CDEV NUMERIC_TYPE *V1y = S + DSW_S_HV1Y*n;

	// Stencil::minH_x
	NUMERIC_TYPE b_min = DSW_FMIN(H[pw] - H1x[pw], H[pw] + H1x[pw]);
	NUMERIC_TYPE l_min = DSW_FMIN(H[p] - H1x[p], H[p] + H1x[p]);
	NUMERIC_TYPE f_min = DSW_FMIN(H[pe] - H1x[pe], H[pe] + H1x[pe]);
	NUMERIC_TYPE minH_x = DSW_FMIN(b_min, DSW_FMIN(l_min, f_min));
	NUMERIC_TYPE r;
	r = dsw_dg2_limit(DEM[pw] + H[pw], E1x[pw], DEM[p] + H[p], E1x[p], DEM[pe] + H[pe], E1x[pe],
		P.dx, minH_x, maxH, P);
	U[DSW_H1X*n + p] = r - Z1x[p];
	U[DSW_HU1X*n + p] = dsw_dg2_limit(HU[pw], U1x[pw], HU[p], U1x[p], HU[pe], U1x[pe],
		P.dx, minH_x, maxH, P);
	U[DSW_HV1X*n + p] = dsw_dg2_limit(HV[pw], V1x[pw], HV[p], V1x[p], HV[pe], V1x[pe],
		P.dx, minH_x, maxH, P);

	// Stencil::minH_y: backward is the row below (j+1), forward the row above
	b_min = DSW_FMIN(H[ps] - H1y[ps], H[ps] + H1y[ps]);
	l_min = DSW_FMIN(H[p] - H1y[p], H[p] + H1y[p]);
	f_min = DSW_FMIN(H[pn] - H1y[pn], H[pn] + H1y[pn]);
	NUMERIC_TYPE minH_y = DSW_FMIN(b_min, DSW_FMIN(l_min, f_min));
	r = dsw_dg2_limit(DEM[ps] + H[ps], E1y[ps], DEM[p] + H[p], E1y[p], DEM[pn] + H[pn], E1y[pn],
		P.dy, minH_y, maxH, P);
	U[DSW_H1Y*n + p] = r - Z1y[p];
	U[DSW_HU1Y*n + p] = dsw_dg2_limit(HU[ps], U1y[ps], HU[p], U1y[p], HU[pn], U1y[pn],
		P.dy, minH_y, maxH, P);
	U[DSW_HV1Y*n + p] = dsw_dg2_limit(HV[ps], V1y[ps], HV[p], V1y[p], HV[pn], V1y[pn],
		P.dy, minH_y, maxH, P);
}

// zero_perimeter_slopes: the six slopes of edge cell p
DSW_FN void dsw_dg2_zero_slopes(int p, DSW_IDX n, DSW_DEV NUMERIC_TYPE *U)
{
	U[DSW_H1X*n + p] = C(0.0); U[DSW_H1Y*n + p] = C(0.0);
	U[DSW_HU1X*n + p] = C(0.0); U[DSW_HU1Y*n + p] = C(0.0);
	U[DSW_HV1X*n + p] = C(0.0); U[DSW_HV1Y*n + p] = C(0.0);
}

// x sweep, face pass: interface between cells i and i+1 of row j
DSW_FN void dsw_dg2_face_x(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *Z0,
	DSW_CDEV NUMERIC_TYPE *Z1x, DSW_CDEV NUMERIC_TYPE *Zx, DSW_CDEV NUMERIC_TYPE *U,
	DSW_CDEV int *bct, DSW_DEV NUMERIC_TYPE *F, DSW_DEV NUMERIC_TYPE *mfin,
	DSW_DEV NUMERIC_TYPE *mfout)
{
	DSW_IDX n = P.n;
	int p = j*P.pitch + i;
	NUMERIC_TYPE Z_neg = dsw_dg2_z_neg_x(Z0, Z1x, p);
	NUMERIC_TYPE Z_pos = dsw_dg2_z_pos_x(Z0, Z1x, p+1);
	NUMERIC_TYPE Zstar = Zx[p];
	DswFV Ustar_neg = dsw_star(dsw_dg2_neg_x(U, p, n), Z_neg, Zstar, P);
	DswFV Ustar_pos = dsw_star(dsw_dg2_pos_x(U, p+1, n), Z_pos, Zstar, P);
	DswFV Ustar_neg_flux = Ustar_neg;
	int b = -1;
	if (i == 0)
	{
		b = dsw_index_w(i+1, j, P);
		Ustar_pos = dsw_inside_x(Ustar_neg, dsw_dg2_get0(U, p+1, n), Ustar_pos, bct[b]);
	}
	else if (i == P.xsz)
	{
		b = dsw_index_e(i, j, P);
		Ustar_neg_flux = dsw_inside_x(Ustar_pos, dsw_dg2_get0(U, p, n), Ustar_neg, bct[b]);
	}
	DswFV F_e = dsw_hll_x(Ustar_neg_flux, Ustar_pos, P);
	F[0*n + p] = F_e.H; F[1*n + p] = F_e.HU; F[2*n + p] = F_e.HV;
	if (b >= 0)
	{
		if (P.stage == 1) { mfin[b] = C(0.0); mfout[b] = C(0.0); }
		dsw_mass_x(F_e.H, i, C(0.5), P.dy, P.xsz, mfin + b, mfout + b);
	}
}

// y sweep, face pass: interface between rows j and j+1 of column i
DSW_FN void dsw_dg2_face_y(int i, int j, DSW_IN(DswParams) P, DSW_CDEV NUMERIC_TYPE *Z0,
	DSW_CDEV NUMERIC_TYPE *Z1y, DSW_CDEV NUMERIC_TYPE *Zy, DSW_CDEV NUMERIC_TYPE *U,
	DSW_CDEV int *bct, DSW_DEV NUMERIC_TYPE *F, DSW_DEV NUMERIC_TYPE *mfin,
	DSW_DEV NUMERIC_TYPE *mfout)
{
	DSW_IDX n = P.n;
	int p = j*P.pitch + i;
	int ps = p + P.pitch;
	NUMERIC_TYPE Z_neg = dsw_dg2_z_neg_x(Z0, Z1y, ps);
	NUMERIC_TYPE Z_pos = dsw_dg2_z_pos_x(Z0, Z1y, p);
	NUMERIC_TYPE Zstar = Zy[p];
	DswFV Ustar_neg = dsw_star(dsw_dg2_neg_y(U, ps, n), Z_neg, Zstar, P);
	DswFV Ustar_pos = dsw_star(dsw_dg2_pos_y(U, p, n), Z_pos, Zstar, P);
	DswFV Ustar_pos_flux = Ustar_pos;
	int b = -1;
	if (j == 0)
	{
		b = dsw_index_n(i, j+1, P);
		Ustar_neg = dsw_inside_y(Ustar_pos, dsw_dg2_get0(U, ps, n), Ustar_neg, bct[b]);
	}
	else if (j == P.ysz)
	{
		b = dsw_index_s(i, j, P);
		Ustar_pos_flux = dsw_inside_y(Ustar_neg, dsw_dg2_get0(U, p, n), Ustar_pos, bct[b]);
	}
	DswFV F_s = dsw_hll_y(Ustar_neg, Ustar_pos_flux, P);
	F[0*n + p] = F_s.H; F[1*n + p] = F_s.HU; F[2*n + p] = F_s.HV;
	if (b >= 0)
	{
		if (P.stage == 1) { mfin[b] = C(0.0); mfout[b] = C(0.0); }
		dsw_mass_y(F_s.H, j, C(0.5), P.dx, P.ysz, mfin + b, mfout + b);
	}
}

// the RK operators (as dsw_fv2_rk), now with all nine fields of L
DSW_FN NUMERIC_TYPE dsw_dg2_rk(int kind, NUMERIC_TYPE a, NUMERIC_TYPE b, NUMERIC_TYPE L,
	NUMERIC_TYPE dt)
{
	if (kind == 3) return C(0.5)*((a + b) + dt*L);
	if (kind == 4) return a + (C(0.5)*dt)*L;
	return a + dt*L;
}

DSW_FN void dsw_dg2_store(int kind, int p, DSW_IDX n, DSW_IN(DswParams) P,
	NUMERIC_TYPE L0, NUMERIC_TYPE L1, NUMERIC_TYPE L2, NUMERIC_TYPE L3, NUMERIC_TYPE L4,
	NUMERIC_TYPE L5, NUMERIC_TYPE L6, NUMERIC_TYPE L7, NUMERIC_TYPE L8,
	DSW_CDEV NUMERIC_TYPE *A, DSW_CDEV NUMERIC_TYPE *B, DSW_DEV NUMERIC_TYPE *Uout)
{
	NUMERIC_TYPE L[9];
	L[0] = L0; L[1] = L1; L[2] = L2; L[3] = L3; L[4] = L4;
	L[5] = L5; L[6] = L6; L[7] = L7; L[8] = L8;
	for (int k = 0; k < 9; k++)
	{
		NUMERIC_TYPE b = (kind == 3) ? B[k*n + p] : C(0.0);
		Uout[k*n + p] = dsw_dg2_rk(kind, A[k*n + p], b, L[k], P.dt);
	}
}

// x sweep, cell pass, interior cell (i, j)
DSW_FN void dsw_dg2_cell_x(int i, int j, int kind, DSW_IN(DswParams) P,
	DSW_CDEV NUMERIC_TYPE *Z0, DSW_CDEV NUMERIC_TYPE *Z1x, DSW_CDEV NUMERIC_TYPE *Zx,
	DSW_CDEV NUMERIC_TYPE *U, DSW_CDEV NUMERIC_TYPE *F, DSW_CDEV NUMERIC_TYPE *A,
	DSW_CDEV NUMERIC_TYPE *B, DSW_DEV NUMERIC_TYPE *Uout)
{
	DSW_IDX n = P.n;
	int p = j*P.pitch + i;
	NUMERIC_TYPE Zstar_w = Zx[p-1];
	NUMERIC_TYPE Zstar_e = Zx[p];
	NUMERIC_TYPE Zn = dsw_dg2_z_neg_x(Z0, Z1x, p);
	NUMERIC_TYPE Zp = dsw_dg2_z_pos_x(Z0, Z1x, p);
	DswFV Ustar_neg = dsw_star(dsw_dg2_neg_x(U, p, n), Zn, Zstar_e, P);
	DswFV Ustar_pos = dsw_star(dsw_dg2_pos_x(U, p, n), Zp, Zstar_w, P);
	DswFV F_e = dsw_fv(F[0*n + p], F[1*n + p], F[2*n + p]);
	DswFV F_w = dsw_fv(F[0*n + p-1], F[1*n + p-1], F[2*n + p-1]);
	DswFV U0 = dsw_scale(C(0.5), dsw_add(Ustar_pos, Ustar_neg));
	NUMERIC_TYPE den = C(2.0)*DSW_SQRT3;
	DswFV d1 = dsw_sub(Ustar_neg, Ustar_pos);
	DswFV U1 = dsw_fv(d1.H/den, d1.HU/den, d1.HV/den);
	DswFV d = dsw_sub(F_e, F_w);
	DswFV L0 = dsw_fv(-d.H/P.dx, -d.HU/P.dx, -d.HV/P.dx);
	NUMERIC_TYPE s = -DSW_SQRT3/P.dx;
	DswFV V = dsw_sub(dsw_sub(dsw_add(F_w, F_e), dsw_flux_x(dsw_sub(U0, U1), P)),
		dsw_flux_x(dsw_add(U0, U1), P));
	DswFV L1 = dsw_scale(s, V);
	// bed_source_x
	NUMERIC_TYPE ETA_w = dsw_dg2_pos_x(U, p, n).H + Zp;
	NUMERIC_TYPE ETA_e = dsw_dg2_neg_x(U, p, n).H + Zn;
	NUMERIC_TYPE Zdagger_w = dsw_dg2_zdagger(ETA_w, Zstar_w);
	NUMERIC_TYPE Zdagger_e = dsw_dg2_zdagger(ETA_e, Zstar_e);
	NUMERIC_TYPE Zdagger_1x = (Zdagger_e - Zdagger_w) / (C(2.0)*DSW_SQRT3);
	NUMERIC_TYPE g = P.g;
	NUMERIC_TYPE Sb0 = -C(2.0)*DSW_SQRT3 * g*U0.H*Zdagger_1x / P.dx;
	NUMERIC_TYPE Sb1 = -C(2.0)*DSW_SQRT3 * g*U1.H*Zdagger_1x / P.dx;
	NUMERIC_TYPE z = C(0.0);
	dsw_dg2_store(kind, p, n, P,
		L0.H + z, L1.H + z, z + z,
		L0.HU + Sb0, L1.HU + Sb1, z + z,
		L0.HV + z, L1.HV + z, z + z, A, B, Uout);
}

// y sweep, cell pass, interior cell (i, j): north face j-1, south face j
DSW_FN void dsw_dg2_cell_y(int i, int j, int kind, DSW_IN(DswParams) P,
	DSW_CDEV NUMERIC_TYPE *Z0, DSW_CDEV NUMERIC_TYPE *Z1y, DSW_CDEV NUMERIC_TYPE *Zy,
	DSW_CDEV NUMERIC_TYPE *U, DSW_CDEV NUMERIC_TYPE *F, DSW_CDEV NUMERIC_TYPE *A,
	DSW_CDEV NUMERIC_TYPE *B, DSW_DEV NUMERIC_TYPE *Uout)
{
	DSW_IDX n = P.n;
	int p = j*P.pitch + i;
	int pn = p - P.pitch;
	NUMERIC_TYPE Zstar_s = Zy[p];
	NUMERIC_TYPE Zstar_n = Zy[pn];
	NUMERIC_TYPE Zn = dsw_dg2_z_neg_x(Z0, Z1y, p);
	NUMERIC_TYPE Zp = dsw_dg2_z_pos_x(Z0, Z1y, p);
	DswFV Ustar_pos = dsw_star(dsw_dg2_pos_y(U, p, n), Zp, Zstar_s, P);
	DswFV Ustar_neg = dsw_star(dsw_dg2_neg_y(U, p, n), Zn, Zstar_n, P);
	DswFV F_s = dsw_fv(F[0*n + p], F[1*n + p], F[2*n + p]);
	DswFV F_n = dsw_fv(F[0*n + pn], F[1*n + pn], F[2*n + pn]);
	DswFV U0 = dsw_scale(C(0.5), dsw_add(Ustar_pos, Ustar_neg));
	NUMERIC_TYPE den = C(2.0)*DSW_SQRT3;
	DswFV d1 = dsw_sub(Ustar_neg, Ustar_pos);
	DswFV U1 = dsw_fv(d1.H/den, d1.HU/den, d1.HV/den);
	DswFV d = dsw_sub(F_n, F_s);
	DswFV L0 = dsw_fv(-d.H/P.dy, -d.HU/P.dy, -d.HV/P.dy);
	NUMERIC_TYPE s = -DSW_SQRT3/P.dy;
	DswFV V = dsw_sub(dsw_sub(dsw_add(F_s, F_n), dsw_flux_y(dsw_sub(U0, U1), P)),
		dsw_flux_y(dsw_add(U0, U1), P));
	DswFV L1 = dsw_scale(s, V);
	// bed_source_y
	NUMERIC_TYPE ETA_s = dsw_dg2_pos_y(U, p, n).H + Zp;
	NUMERIC_TYPE ETA_n = dsw_dg2_neg_y(U, p, n).H + Zn;
	NUMERIC_TYPE Zdagger_s = dsw_dg2_zdagger(ETA_s, Zstar_s);
	NUMERIC_TYPE Zdagger_n = dsw_dg2_zdagger(ETA_n, Zstar_n);
	NUMERIC_TYPE Zdagger_1y = (Zdagger_n - Zdagger_s) / (C(2.0)*DSW_SQRT3);
	NUMERIC_TYPE g = P.g;
	NUMERIC_TYPE Sb0 = -C(2.0)*DSW_SQRT3 * g*U0.H*Zdagger_1y / P.dy;
	NUMERIC_TYPE Sb1 = -C(2.0)*DSW_SQRT3 * g*U1.H*Zdagger_1y / P.dy;
	NUMERIC_TYPE z = C(0.0);
	dsw_dg2_store(kind, p, n, P,
		L0.H + z, z + z, L1.H + z,
		L0.HU + z, z + z, L1.HU + z,
		L0.HV + Sb0, z + z, L1.HV + Sb1, A, B, Uout);
}
