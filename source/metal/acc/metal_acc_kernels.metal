// Danu (GPL-3.0), 2026-12-08: Metal kernels for the dense loops of LF 8.3's
// CPU ACC solver. Each kernel runs one shared body from gpu/acc_kernels.h per
// thread, so the arithmetic is the CPU solver's text. Compiled with
// -fno-fast-math, and with contraction off so that a*b + c rounds twice, as in
// the CPU solver (built with -ffp-contract=off) and the OpenCL kernels.
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;
#include "acc_kernels.h"

// Largest floodplain depth over one segment of one row. The host takes the
// max of the segments; max is exact in any order.
kernel void acc_segment_max_h(
	const device DanuAccParams &P [[buffer(0)]],
	const device float *H [[buffer(1)]],
	const device int *ChanMask [[buffer(2)]],
	device float *segmax [[buffer(3)]],
	constant uint &seglen [[buffer(4)]],
	uint2 gid [[thread_position_in_grid]])
{
	uint nseg = ((uint)P.xsz + seglen - 1) / seglen;
	if (gid.x >= nseg || gid.y >= (uint)P.ysz) return;
	int i0 = (int)(gid.x * seglen);
	int i1 = min(i0 + (int)seglen, P.xsz);
	float m = 0.0f;
	for (int i = i0; i < i1; i++)
	{
		int p = i + (int)gid.y * P.xsz;
		if (ChanMask[p] == -1) m = fmax(H[p], m);
	}
	segmax[gid.x + gid.y * nseg] = m;
}

kernel void acc_faces_x(
	const device DanuAccParams &P [[buffer(0)]],
	const device float *DEM [[buffer(1)]],
	const device float *H [[buffer(2)]],
	const device float *Qxold [[buffer(3)]],
	const device float *Qyold [[buffer(4)]],
	const device float *Manningsn [[buffer(5)]],
	const device int *ChanMask [[buffer(6)]],
	device float *Qx [[buffer(7)]],
	device float *Vx [[buffer(8)]],
	device float *maxVx [[buffer(9)]],
	uint2 gid [[thread_position_in_grid]])
{
	int i = (int)gid.x, j = (int)gid.y;
	if (i >= P.xsz - 1 || j >= P.ysz) return;
	int pq = i + j*(P.xsz + 1) + 1;
	float q = 0.0f;
	if (H[i + j*P.xsz] > P.DepthThresh || H[i + 1 + j*P.xsz] > P.DepthThresh)
		q = danu_acc_qx(i, j, P, DEM, H, Qxold, Qyold, Manningsn, ChanMask, Vx, maxVx);
	Qx[pq] = q;
}

kernel void acc_faces_y(
	const device DanuAccParams &P [[buffer(0)]],
	const device float *DEM [[buffer(1)]],
	const device float *H [[buffer(2)]],
	const device float *Qxold [[buffer(3)]],
	const device float *Qyold [[buffer(4)]],
	const device float *Manningsn [[buffer(5)]],
	const device int *ChanMask [[buffer(6)]],
	device float *Qy [[buffer(7)]],
	device float *Vy [[buffer(8)]],
	device float *maxVy [[buffer(9)]],
	uint2 gid [[thread_position_in_grid]])
{
	int i = (int)gid.x, j = (int)gid.y;
	if (i >= P.xsz || j >= P.ysz - 1) return;
	int pq = i + (j + 1)*(P.xsz + 1);
	float q = 0.0f;
	if (H[i + j*P.xsz] > P.DepthThresh || H[i + (j + 1)*P.xsz] > P.DepthThresh)
		q = danu_acc_qy(i, j, P, DEM, H, Qxold, Qyold, Manningsn, ChanMask, Vy, maxVy);
	Qy[pq] = q;
}

kernel void acc_update_h(
	const device DanuAccParams &P [[buffer(0)]],
	const device float *Qx [[buffer(1)]],
	const device float *Qy [[buffer(2)]],
	const device int *ChanMask [[buffer(3)]],
	device float *H [[buffer(4)]],
	uint2 gid [[thread_position_in_grid]])
{
	int i = (int)gid.x, j = (int)gid.y;
	if (i >= P.xsz || j >= P.ysz) return;
	danu_update_h_cell(i, j, P, Qx, Qy, ChanMask, H);
}

// Qxold over (xsz+1) x ysz, Qyold over xsz x (ysz+1), both with pitch xsz+1.
kernel void acc_update_qs(
	const device DanuAccParams &P [[buffer(0)]],
	const device float *Qx [[buffer(1)]],
	const device float *Qy [[buffer(2)]],
	device float *Qxold [[buffer(3)]],
	device float *Qyold [[buffer(4)]],
	constant float &dxinv [[buffer(5)]],
	uint2 gid [[thread_position_in_grid]])
{
	int i = (int)gid.x, j = (int)gid.y;
	int p = i + j*(P.xsz + 1);
	if (i < P.xsz + 1 && j < P.ysz) danu_update_q_face(p, dxinv, Qx, Qxold);
	if (i < P.xsz && j < P.ysz + 1) danu_update_q_face(p, dxinv, Qy, Qyold);
}

struct DanuMaximaArgs { float t, Tstep, DepthThresh, nullval; int n; };

kernel void acc_maxima(
	constant DanuMaximaArgs &A [[buffer(0)]],
	const device float *H [[buffer(1)]],
	device float *initHtm [[buffer(2)]],
	device float *totalHtm [[buffer(3)]],
	device float *maxH [[buffer(4)]],
	device float *maxHtm [[buffer(5)]],
	uint p [[thread_position_in_grid]])
{
	if ((int)p >= A.n) return;
	danu_maxima_cell((int)p, A.t, A.Tstep, A.DepthThresh, A.nullval, H, initHtm, totalHtm, maxH, maxHtm);
}

// DryCheck candidates (see danu_dry_candidate): appended to a list in any
// order; the host sorts the list and finishes those cells in raster order.
kernel void acc_dry_candidates(
	const device DanuAccParams &P [[buffer(1)]],
	const device float *H [[buffer(2)]],
	const device float *Qx [[buffer(3)]],
	const device float *Qy [[buffer(4)]],
	device atomic_uint *count [[buffer(5)]],
	device int *list [[buffer(6)]],
	uint2 gid [[thread_position_in_grid]])
{
	int i = (int)gid.x, j = (int)gid.y;
	if (i >= P.xsz || j >= P.ysz) return;
	if (danu_dry_candidate(i, j, P.xsz, P.ysz, P.Tstep, P.dA, P.DepthThresh, H, Qx, Qy))
	{
		uint k = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
		list[k] = i + j*P.xsz;
	}
}
