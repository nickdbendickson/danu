// Danu (GPL-3.0), 2026-12-08: the OpenCL entry points of the shallow-water
// kernels. The build puts gpu/danu_powf.h and the gpu/swe headers in front of
// this file; every kernel of FV2 and DG2 is one body there, picked by P.kid.
// Both entry points take the same 29 buffers and the parameters.
#define DSW_CL_ARGS \
	const __global NUMERIC_TYPE *DEM, const __global NUMERIC_TYPE *Zx, \
	const __global NUMERIC_TYPE *Zy, const __global NUMERIC_TYPE *manning, \
	const __global int *bct, const __global NUMERIC_TYPE *bcv, \
	__global NUMERIC_TYPE *U, const __global NUMERIC_TYPE *A, \
	const __global NUMERIC_TYPE *B, __global NUMERIC_TYPE *OUT, \
	__global NUMERIC_TYPE *F, __global NUMERIC_TYPE *mfin, __global NUMERIC_TYPE *mfout, \
	__global NUMERIC_TYPE *cin, __global NUMERIC_TYPE *cout, \
	const __global int *psidx, const __global int *pst, const __global NUMERIC_TYPE *psv, \
	__global NUMERIC_TYPE *pscin, __global NUMERIC_TYPE *pscout, \
	__global NUMERIC_TYPE *dinst, __global NUMERIC_TYPE *dcum, \
	__global NUMERIC_TYPE *maxH, __global NUMERIC_TYPE *seg, \
	const __global NUMERIC_TYPE *Z1x, const __global NUMERIC_TYPE *Z1y, \
	__global NUMERIC_TYPE *S, __global NUMERIC_TYPE *hmax, \
	const __global NUMERIC_TYPE *rain, \
	const DswParams P

__kernel void dsw_fv2(DSW_CL_ARGS)
{
	int gx = (int)get_global_id(0);
	int gy = (int)get_global_id(1);
	dsw_fv2_dispatch(gx, gy, P, DEM, Zx, Zy, manning, bct, bcv, U, A, B, OUT, F,
		mfin, mfout, cin, cout, psidx, pst, psv, pscin, pscout, dinst, dcum, maxH, seg, rain);
}

__kernel void dsw_dg2(DSW_CL_ARGS)
{
	int gx = (int)get_global_id(0);
	int gy = (int)get_global_id(1);
	dsw_dg2_dispatch(gx, gy, P, DEM, Zx, Zy, manning, bct, bcv, U, A, B, OUT, F,
		mfin, mfout, cin, cout, psidx, pst, psv, pscin, pscout, dinst, dcum, maxH, seg,
		Z1x, Z1y, S, hmax, rain);
}
