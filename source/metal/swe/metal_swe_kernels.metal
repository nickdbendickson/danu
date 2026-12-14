// Danu (GPL-3.0), 2026-12-08: the Metal entry points of the shallow-water
// kernels; every FV1, FV2 and DG2 kernel is one body of gpu/swe/fv2_dispatch.h or
// dg2_dispatch.h, picked by P.kid. Both take the same 29 buffers and the
// parameters at buffer 29. Compiled with -fno-fast-math, and with
// contraction off so that a*b + c rounds twice, as on the CPU and in the
// OpenCL kernels (FP_CONTRACT OFF); Metal fuses by default.
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;
#include "swe/fv2_dispatch.h"
#include "swe/dg2_dispatch.h"

#define DSW_MTL_ARGS \
	const device float *DEM [[buffer(0)]], const device float *Zx [[buffer(1)]], \
	const device float *Zy [[buffer(2)]], const device float *manning [[buffer(3)]], \
	const device int *bct [[buffer(4)]], const device float *bcv [[buffer(5)]], \
	device float *U [[buffer(6)]], const device float *A [[buffer(7)]], \
	const device float *B [[buffer(8)]], device float *OUT [[buffer(9)]], \
	device float *F [[buffer(10)]], device float *mfin [[buffer(11)]], \
	device float *mfout [[buffer(12)]], device float *cin [[buffer(13)]], \
	device float *cout [[buffer(14)]], const device int *psidx [[buffer(15)]], \
	const device int *pst [[buffer(16)]], const device float *psv [[buffer(17)]], \
	device float *pscin [[buffer(18)]], device float *pscout [[buffer(19)]], \
	device float *dinst [[buffer(20)]], device float *dcum [[buffer(21)]], \
	device float *maxH [[buffer(22)]], device float *seg [[buffer(23)]], \
	const device float *Z1x [[buffer(24)]], const device float *Z1y [[buffer(25)]], \
	device float *S [[buffer(26)]], device float *hmax [[buffer(27)]], \
	const device float *rain [[buffer(28)]], \
	constant DswParams &Pc [[buffer(29)]], \
	uint2 gid [[thread_position_in_grid]]

kernel void dsw_fv2(DSW_MTL_ARGS)
{
	DswParams P = Pc;
	dsw_fv2_dispatch((int)gid.x, (int)gid.y, P, DEM, Zx, Zy, manning, bct, bcv, U, A, B, OUT, F,
		mfin, mfout, cin, cout, psidx, pst, psv, pscin, pscout, dinst, dcum, maxH, seg, rain);
}

kernel void dsw_dg2(DSW_MTL_ARGS)
{
	DswParams P = Pc;
	dsw_dg2_dispatch((int)gid.x, (int)gid.y, P, DEM, Zx, Zy, manning, bct, bcv, U, A, B, OUT, F,
		mfin, mfout, cin, cout, psidx, pst, psv, pscin, pscout, dinst, dcum, maxH, seg,
		Z1x, Z1y, S, hmax, rain);
}
