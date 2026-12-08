// Danu: modified from LISFLOOD-FP 8.3 (GPL-3.0), 2026-12-08.
// The per-face and per-cell bodies of the CPU acceleration (ACC) solver,
// moved out of fp_acc.cpp, iterateq.cpp and fp_flow.cpp so that the CPU
// solver and the GPU back ends run the same source text. The expressions and
// their order of operations are LF 8.3's exactly: ACC results are sensitive to
// the last bit, so do not "simplify" them.
//
// The header is written in the common subset of C++, the Metal Shading
// Language and OpenCL C. In C++ it is included after lisflood.h, which defines
// NUMERIC_TYPE, C(), getmax() and getmin(); Metal defines them itself below.
#pragma once

#if defined(__METAL_VERSION__)
#define DANU_FN inline
#define DANU_DEV device
#define DANU_CDEV const device
#define DANU_PARAMS const device DanuAccParams &
#ifndef NUMERIC_TYPE
#define NUMERIC_TYPE float
#endif
#define C(x) x##f
#define getmax(a, b) fmax(a, b)
#define getmin(a, b) fmin(a, b)
#define DANU_POW(a, b) pow(a, b)
#elif defined(__OPENCL_VERSION__)
// OpenCL C has no references, so the bodies take the parameters by value.
// The kernels are built with -cl-fp32-correctly-rounded-divide-sqrt and
// FP_CONTRACT OFF so that +, -, *, / and sqrt round like the CPU's.
#pragma OPENCL FP_CONTRACT OFF
#define DANU_FN static inline
#define DANU_DEV __global
#define DANU_CDEV const __global
#define DANU_PARAMS const DanuAccParams
typedef struct DanuAccParams DanuAccParams;
#ifndef NUMERIC_TYPE
#define NUMERIC_TYPE float
#endif
#define C(x) x##f
#define getmax(a, b) fmax(a, b)
#define getmin(a, b) fmin(a, b)
// The OpenCL build puts gpu/danu_powf.h in front of this file. Without
// doubles on the device, pow is the driver's and ACC is not bit-identical.
#ifdef DANU_HAVE_POWF
#define DANU_POW(a, b) danu_powf(a, b)
#else
#define DANU_POW(a, b) pow(a, b)
#endif
#else
#define DANU_FN static inline
#define DANU_DEV
#define DANU_CDEV const
#define DANU_PARAMS const DanuAccParams &
#ifdef __APPLE__
// the Apple build keeps the platform powf, which the Metal GPU's pow matches
#define DANU_POW(a, b) pow(a, b)
#else
// one powf on every platform and OpenCL device (see danu_powf.h); the
// double build keeps pow
#include "danu_powf.h"
static inline float danu_pow(float a, float b) { return danu_powf(a, b); }
static inline double danu_pow(double a, double b) { return pow(a, b); }
#define DANU_POW(a, b) danu_pow(a, b)
#endif
#endif

// Everything the face and cell bodies read besides the grids. Plain fields
// only, so the same struct is a Metal constant buffer.
struct DanuAccParams
{
	int xsz, ysz;
	int fric2D;          // Solver::fricSolver2D == ON
	int has_manning;     // Arrays::Manningsn != NULL
	int routing;         // States::routing == ON
	int voutput;         // States::voutput == ON
	NUMERIC_TYPE dx, dA;
	NUMERIC_TYPE g, theta, Tstep;
	NUMERIC_TYPE DepthThresh, MaxHflow;
	NUMERIC_TYPE FPn, RouteSfThresh;
};

// MaskTest(m1, m2) of fp_flow.cpp
DANU_FN int danu_mask_test(int m1, int m2)
{
  if(m1==-1 && m2==-1) return(1);
  if(m1==-1 && m2>0) return(1);
  if(m1>0 && m2==-1) return(1);
  return(0);
}

// CalcFPQxAcc: flow between cell (i,j) and (i+1,j); returns Q in m3/s and
// writes Vx/maxVx when velocities are output.
DANU_FN NUMERIC_TYPE danu_acc_qx(int i, int j, DANU_PARAMS P,
	DANU_CDEV NUMERIC_TYPE *DEM, DANU_CDEV NUMERIC_TYPE *H,
	DANU_CDEV NUMERIC_TYPE *Qxold, DANU_CDEV NUMERIC_TYPE *Qyold,
	DANU_CDEV NUMERIC_TYPE *Manningsn, DANU_CDEV int *ChanMask,
	DANU_DEV NUMERIC_TYPE *Vx, DANU_DEV NUMERIC_TYPE *maxVx)
{
  NUMERIC_TYPE z0,z1,h0,h1,Sf=C(0.0),hflow,fn,dh=C(0.0),Q,q0,g,dt;
  int p0,p1,pq0;
  int pqy1,pqy2, pqy3,pqy4;
  NUMERIC_TYPE qy_avg,qvect;
  NUMERIC_TYPE qup,qdown, y0, y1;

  p0=i+j*P.xsz;
  p1=i+1+j*P.xsz;
  pq0=i+j*(P.xsz+1)+1;

  z0=DEM[p0];
  z1=DEM[p1];
  h0=H[p0];
  h1=H[p1];
  q0=Qxold[pq0]; // in m2/s
  g=P.g;
  dt=P.Tstep;

  if(P.fric2D){
	    pqy1=i+j*(P.xsz+1);
	    pqy2=(i+1)+j*(P.xsz+1);
	    pqy3=i+(j+1)*(P.xsz+1);
	    pqy4=(i+1)+(j+1)*(P.xsz+1);
	    qy_avg=(Qyold[pqy1]+Qyold[pqy2]+Qyold[pqy3]+Qyold[pqy4])/4;
	    qvect=sqrt(q0*q0+qy_avg*qy_avg);
  }
  else{
	  qvect=q0;
  }

  if(P.has_manning) fn=C(0.5)*(Manningsn[p0]+Manningsn[p1]);
  else fn=P.FPn;
	y0=z0+h0;
	y1=z1+h1;

	dh=y0-y1;

    Sf=-dh/P.dx;
    hflow=getmax(z0+h0,z1+h1)-getmax(z0,z1);
    hflow=getmax(hflow,C(0.0));
    hflow=getmin(hflow,P.MaxHflow);

    qup=Qxold[pq0-1];
    qdown=Qxold[pq0+1];
    if (i == 0 && qup == 0)
	{
		qup = q0;
	}
    if (i == P.xsz - 2 && qdown == 0)
	{
		qdown = q0;
	}

    if(danu_mask_test(ChanMask[p0],ChanMask[p1]) && hflow>P.DepthThresh)
	{
		if (!P.routing || fabs(Sf)<P.RouteSfThresh)
		{
			//Q-centred scheme
    		Q=((P.theta*q0+C(0.5)*(1-P.theta)*(qup+qdown))-(g*dt*hflow*Sf))/(1+g*dt*hflow*fn*fn*fabs(qvect)/(DANU_POW(hflow,(C(10.0)/C(3.0)))))*P.dx;

			//Correction for situations where centred scheme introduces mass errors
			if (Q*dh < C(0.0)){
				//Semi-implicit scheme of Bates et al (2010)
				Q=(q0-(g*dt*hflow*Sf))/(1+g*dt*hflow*fn*fn*fabs(qvect)/(DANU_POW(hflow,(C(10.0)/C(3.0)))))*P.dx;
			}
		}
		else Q=C(0.0);
    }
    else Q=C(0.0);
	// option to save V's
  if (P.voutput)
  {
	  if (Q!=0)
	  {
	    Vx[pq0]=Q/P.dx/hflow;
	    maxVx[pq0]=getmax(maxVx[pq0],fabs(Vx[pq0]));
	  }
	  else Vx[pq0]=C(0.0);
  }
  return(Q);
}

// CalcFPQyAcc: flow between cell (i,j) and (i,j+1).
DANU_FN NUMERIC_TYPE danu_acc_qy(int i, int j, DANU_PARAMS P,
	DANU_CDEV NUMERIC_TYPE *DEM, DANU_CDEV NUMERIC_TYPE *H,
	DANU_CDEV NUMERIC_TYPE *Qxold, DANU_CDEV NUMERIC_TYPE *Qyold,
	DANU_CDEV NUMERIC_TYPE *Manningsn, DANU_CDEV int *ChanMask,
	DANU_DEV NUMERIC_TYPE *Vy, DANU_DEV NUMERIC_TYPE *maxVy)
{
  NUMERIC_TYPE z0,z1,h0,h1,Sf=C(0.0),hflow,fn,dh=C(0.0),Q=C(0.0),q0,g,dt;
  int p0,p1,pq0;
  int pqx1,pqx2, pqx3,pqx4;
  NUMERIC_TYPE qx_avg,qvect;
  NUMERIC_TYPE qup,qdown, y0, y1;

  p0=i+j*P.xsz;
  p1=i+(j+1)*P.xsz;
  pq0=i+(j+1)*(P.xsz+1);

  z0=DEM[p0];
  z1=DEM[p1];
  h0=H[p0];
  h1=H[p1];
  q0=Qyold[pq0]; // in m2/s
  g=P.g;
  dt=P.Tstep;

  if(P.fric2D){
	  pqx1=i+j*(P.xsz+1);
	  pqx2=(i+1)+j*(P.xsz+1);
	  pqx3=i+(j+1)*(P.xsz+1);
	  pqx4=(i+1)+(j+1)*(P.xsz+1);
	  qx_avg=(Qxold[pqx1]+Qxold[pqx2]+Qxold[pqx3]+Qxold[pqx4])/4;
	  qvect=sqrt(q0*q0+qx_avg*qx_avg);
  }
  else{
	  qvect=q0;
  }

  if(P.has_manning) fn=C(0.5)*(Manningsn[p0]+Manningsn[p1]);
  else fn=P.FPn;
	y0=z0+h0;
	y1=z1+h1;
	dh=y0-y1;

    Sf=-dh/P.dx;
    hflow=getmax(z0+h0,z1+h1)-getmax(z0,z1);
    hflow=getmax(hflow,C(0.0));
    hflow=getmin(hflow,P.MaxHflow);

    qup=Qyold[i+(j)*(P.xsz+1)];
    qdown=Qyold[i+(j+2)*(P.xsz+1)];
    if (j == 0&&qup==0)
	{
		qup = q0;
	}
    if (j == P.ysz - 2 && qdown == 0)
	{
		qdown = q0;
	}
    if(danu_mask_test(ChanMask[p0],ChanMask[p1]) && hflow>P.DepthThresh)
    {
		if (!P.routing || fabs(Sf)<P.RouteSfThresh)
		{
    		// q-centred scheme
			Q=((P.theta*q0+C(0.5)*(1-P.theta)*(qup+qdown))-(g*dt*hflow*Sf))/(1+g*dt*hflow*fn*fn*fabs(qvect)/(DANU_POW(hflow,(C(10.0)/C(3.0)))))*P.dx;

			//Correction for situations where centred scheme introduces mass errors
			if (Q*dh < C(0.0)){
				//Semi-implicit scheme of Bates et al (2010)
				Q=(q0-(g*dt*hflow*Sf))/(1+g*dt*hflow*fn*fn*fabs(qvect)/(DANU_POW(hflow,(C(10.0)/C(3.0)))))*P.dx;
			}
		}
		else Q=C(0.0);
    }
    else Q=C(0.0);
	// option to save V's
  if (P.voutput)
  {
	  if (Q!=0)
	  {
	    Vy[pq0]=Q/P.dx/hflow;
	    maxVy[pq0]=getmax(maxVy[pq0],fabs(Vy[pq0]));
	  }
	  else Vy[pq0]=C(0.0);
  }
  return(Q);
}

// UpdateH, non-porous branch, one cell: depth change from the four face flows.
DANU_FN void danu_update_h_cell(int i, int j, DANU_PARAMS P,
	DANU_CDEV NUMERIC_TYPE *Qx, DANU_CDEV NUMERIC_TYPE *Qy,
	DANU_CDEV int *ChanMask, DANU_DEV NUMERIC_TYPE *H)
{
	NUMERIC_TYPE dV;
	int p = i + j*P.xsz;
	int pqx = i + j*(P.xsz + 1);
	int pqy0 = i + j*(P.xsz + 1);
	int pqy1 = i + (j + 1)*(P.xsz + 1);
	if (ChanMask[p] == -1)
	{
		dV = P.Tstep*(Qx[pqx] - Qx[pqx + 1] + Qy[pqy0] - Qy[pqy1]);
		H[p] += dV / P.dA;
		if (H[p]<C(0.0)) H[p] = C(0.0);
	}
}

// UpdateQs, one face of either kind: the new flow in m2/s.
DANU_FN void danu_update_q_face(int p, NUMERIC_TYPE dxinv,
	DANU_CDEV NUMERIC_TYPE *Q, DANU_DEV NUMERIC_TYPE *Qold)
{
	Qold[p]=Q[p]*dxinv;
}

// The per-cell part of the maxima / inundation-time update in IterateQ.
// t and Tstep are the solver's values after the time step was added.
DANU_FN void danu_maxima_cell(int p, NUMERIC_TYPE t, NUMERIC_TYPE Tstep,
	NUMERIC_TYPE DepthThresh, NUMERIC_TYPE nullval,
	DANU_CDEV NUMERIC_TYPE *H, DANU_DEV NUMERIC_TYPE *initHtm,
	DANU_DEV NUMERIC_TYPE *totalHtm, DANU_DEV NUMERIC_TYPE *maxH,
	DANU_DEV NUMERIC_TYPE *maxHtm)
{
	if (H[p] > DepthThresh)
	{
		if (initHtm[p] == nullval)
			initHtm[p] = t / C(3600.0);
		totalHtm[p] += Tstep / C(3600.0);
		if (H[p] > maxH[p])
		{
			maxH[p] = H[p];
			maxHtm[p] = t / C(3600.0);
		}
	}
}

// CalcMaxH, one row: the largest depth over floodplain cells (MaskTestAcc).
DANU_FN NUMERIC_TYPE danu_row_max_h(int j, int xsz, DANU_CDEV NUMERIC_TYPE *H,
	DANU_CDEV int *ChanMask)
{
	NUMERIC_TYPE ThreadMax=C(0.0);
	for(int i=0;i<xsz;i++)
	{
		int p0=i+j*xsz;
		if(ChanMask[p0]==-1) ThreadMax=getmax(H[p0],ThreadMax);
	}
	return ThreadMax;
}

// DryCheck, one cell (util.cpp): scale this cell's outflows so its depth
// cannot go negative. DryCheck sweeps the grid in raster order, so a cell sees
// its west and north neighbours' already-scaled faces.
DANU_FN void danu_dry_check_cell(int i, int j, int xsz, NUMERIC_TYPE Tstep,
	NUMERIC_TYPE dA, DANU_CDEV NUMERIC_TYPE *hptr, DANU_DEV NUMERIC_TYPE *Qx,
	DANU_DEV NUMERIC_TYPE *Qy)
{
	NUMERIC_TYPE WDweight, dV;
	DANU_DEV NUMERIC_TYPE *q1, *q2, *q3, *q4;
	NUMERIC_TYPE cv;
	q1 = Qx + j*(xsz + 1) + i;
	q2 = Qx + j*(xsz + 1) + i + 1;
	q3 = Qy + j*(xsz + 1) + i;
	q4 = Qy + (j + 1)*(xsz + 1) + i;

	dV = Tstep*(*q1 - *q2 + *q3 - *q4);
	cv = *hptr*dA;

	if (cv + dV < 0)
	{
		WDweight = -cv / dV; // C(0.5) for improved drying stability
		if (*q1 < 0) *q1 *= WDweight;
		if (*q2 > 0) *q2 *= WDweight;
		if (*q3 < 0) *q3 *= WDweight;
		if (*q4 > 0) *q4 *= WDweight;
	}
}

// Danu: can DryCheck scale this cell, whatever its west and north neighbours
// do first? Those neighbours can only shrink this cell's inflows across its
// west and north faces (by a weight in [0, 1)), and nothing else this cell
// reads changes before its turn. Rounding is monotonic, so testing with those
// two inflows set to zero is exact: a cell that passes here is left alone by
// the raster-order sweep, and the cells that fail are finished on the CPU in
// raster order with danu_dry_check_cell, giving the sweep's exact result.
DANU_FN int danu_dry_candidate(int i, int j, int xsz, int ysz, NUMERIC_TYPE Tstep,
	NUMERIC_TYPE dA, NUMERIC_TYPE DepthThresh, DANU_CDEV NUMERIC_TYPE *H,
	DANU_CDEV NUMERIC_TYPE *Qx, DANU_CDEV NUMERIC_TYPE *Qy)
{
	NUMERIC_TYPE h = H[i + j*xsz];
	if (!(h > DepthThresh)) return 0;
	// Danu: the back ends run this test straight after the face flows, before
	// BCs() sets the domain-edge faces, so edge cells are always candidates.
	if (i == 0 || j == 0 || i == xsz - 1 || j == ysz - 1) return 1;
	NUMERIC_TYPE q1 = Qx[j*(xsz + 1) + i];
	NUMERIC_TYPE q2 = Qx[j*(xsz + 1) + i + 1];
	NUMERIC_TYPE q3 = Qy[j*(xsz + 1) + i];
	NUMERIC_TYPE q4 = Qy[(j + 1)*(xsz + 1) + i];
	if (q1 > 0) q1 = 0;
	if (q3 > 0) q3 = 0;
	NUMERIC_TYPE dV = Tstep*(q1 - q2 + q3 - q4);
	NUMERIC_TYPE cv = h*dA;
	return (cv + dV < 0) ? 1 : 0;
}
