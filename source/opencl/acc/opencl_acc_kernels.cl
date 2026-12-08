// Danu (GPL-3.0), 2026-12-08: OpenCL kernels for the dense loops of LF 8.3's
// CPU ACC solver, the OpenCL twin of metal/acc/metal_acc_kernels.metal. Each
// kernel runs one shared body from gpu/acc_kernels.h, which the build puts in
// front of this file, so the arithmetic is the CPU solver's text.

// Largest floodplain depth over one segment of one row. The host takes the
// max of the segments; max is exact in any order.
__kernel void acc_segment_max_h(__constant DanuAccParams *Pp,
	const __global float *H, const __global int *ChanMask,
	__global float *segmax, uint seglen)
{
	const int xsz = Pp->xsz, ysz = Pp->ysz;
	uint sx = get_global_id(0), y = get_global_id(1);
	uint nseg = ((uint)xsz + seglen - 1) / seglen;
	if (sx >= nseg || y >= (uint)ysz) return;
	int i0 = (int)(sx * seglen);
	int i1 = min(i0 + (int)seglen, xsz);
	float m = 0.0f;
	for (int i = i0; i < i1; i++)
	{
		int p = i + (int)y * xsz;
		if (ChanMask[p] == -1) m = fmax(H[p], m);
	}
	segmax[sx + y * nseg] = m;
}

__kernel void acc_faces_x(__constant DanuAccParams *Pp,
	const __global float *DEM, const __global float *H,
	const __global float *Qxold, const __global float *Qyold,
	const __global float *Manningsn, const __global int *ChanMask,
	__global float *Qx, __global float *Vx, __global float *maxVx)
{
	const DanuAccParams P = *Pp;
	int i = (int)get_global_id(0), j = (int)get_global_id(1);
	if (i >= P.xsz - 1 || j >= P.ysz) return;
	int pq = i + j*(P.xsz + 1) + 1;
	float q = 0.0f;
	if (H[i + j*P.xsz] > P.DepthThresh || H[i + 1 + j*P.xsz] > P.DepthThresh)
		q = danu_acc_qx(i, j, P, DEM, H, Qxold, Qyold, Manningsn, ChanMask, Vx, maxVx);
	Qx[pq] = q;
}

__kernel void acc_faces_y(__constant DanuAccParams *Pp,
	const __global float *DEM, const __global float *H,
	const __global float *Qxold, const __global float *Qyold,
	const __global float *Manningsn, const __global int *ChanMask,
	__global float *Qy, __global float *Vy, __global float *maxVy)
{
	const DanuAccParams P = *Pp;
	int i = (int)get_global_id(0), j = (int)get_global_id(1);
	if (i >= P.xsz || j >= P.ysz - 1) return;
	int pq = i + (j + 1)*(P.xsz + 1);
	float q = 0.0f;
	if (H[i + j*P.xsz] > P.DepthThresh || H[i + (j + 1)*P.xsz] > P.DepthThresh)
		q = danu_acc_qy(i, j, P, DEM, H, Qxold, Qyold, Manningsn, ChanMask, Vy, maxVy);
	Qy[pq] = q;
}

__kernel void acc_update_h(__constant DanuAccParams *Pp,
	const __global float *Qx, const __global float *Qy,
	const __global int *ChanMask, __global float *H)
{
	const DanuAccParams P = *Pp;
	int i = (int)get_global_id(0), j = (int)get_global_id(1);
	if (i >= P.xsz || j >= P.ysz) return;
	danu_update_h_cell(i, j, P, Qx, Qy, ChanMask, H);
}

// Qxold over (xsz+1) x ysz, Qyold over xsz x (ysz+1), both with pitch xsz+1.
__kernel void acc_update_qs(__constant DanuAccParams *Pp,
	const __global float *Qx, const __global float *Qy,
	__global float *Qxold, __global float *Qyold, float dxinv)
{
	const int xsz = Pp->xsz, ysz = Pp->ysz;
	int i = (int)get_global_id(0), j = (int)get_global_id(1);
	int p = i + j*(xsz + 1);
	if (i < xsz + 1 && j < ysz) danu_update_q_face(p, dxinv, Qx, Qxold);
	if (i < xsz && j < ysz + 1) danu_update_q_face(p, dxinv, Qy, Qyold);
}

__kernel void acc_maxima(float t, float Tstep, float DepthThresh, float nullval, int n,
	const __global float *H, __global float *initHtm, __global float *totalHtm,
	__global float *maxH, __global float *maxHtm)
{
	int p = (int)get_global_id(0);
	if (p >= n) return;
	danu_maxima_cell(p, t, Tstep, DepthThresh, nullval, H, initHtm, totalHtm, maxH, maxHtm);
}

// DryCheck candidates (see danu_dry_candidate): appended to a list in any
// order; the host sorts the list and finishes those cells in raster order.
__kernel void acc_dry_candidates(__constant DanuAccParams *Pp,
	const __global float *H, const __global float *Qx, const __global float *Qy,
	volatile __global uint *count, __global int *list)
{
	const DanuAccParams P = *Pp;
	int i = (int)get_global_id(0), j = (int)get_global_id(1);
	if (i >= P.xsz || j >= P.ysz) return;
	if (danu_dry_candidate(i, j, P.xsz, P.ysz, P.Tstep, P.dA, P.DepthThresh, H, Qx, Qy))
	{
		uint k = atomic_inc(count);
		list[k] = i + j*P.xsz;
	}
}
