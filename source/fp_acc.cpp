/*
*****************************************************************************
FLOODPLAIN FLOW WITH ACCELERATION
---------------------------------

Calculate flow between floodplain cells using acceleration formulation.

*****************************************************************************
*/
// Danu: modified from LISFLOOD-FP 8.3 (GPL-3.0), 2026-12-08: face bodies moved
// to gpu/acc_kernels.h; danu_acc_params added.

#include "lisflood.h"
#include "gpu/acc_kernels.h"

//-----------------------------------------------------------------------------

//-----------------------------------------------------------------------------------

// Danu: the face bodies of CalcFPQxAcc and CalcFPQyAcc moved, unchanged, to
// gpu/acc_kernels.h so the CPU and GPU solvers share them (2026-12-08).
DanuAccParams danu_acc_params(States *Statesptr,Pars *Parptr,Solver *Solverptr,Arrays *Arrptr)
{
  DanuAccParams P;
  P.xsz=Parptr->xsz;
  P.ysz=Parptr->ysz;
  P.fric2D=(Solverptr->fricSolver2D==ON);
  P.has_manning=(Arrptr->Manningsn!=NULL);
  P.routing=(Statesptr->routing==ON);
  P.voutput=(Statesptr->voutput==ON);
  P.dx=Parptr->dx;
  P.dA=Parptr->dA;
  P.g=Solverptr->g;
  P.theta=Solverptr->theta;
  P.Tstep=Solverptr->Tstep;
  P.DepthThresh=Solverptr->DepthThresh;
  P.MaxHflow=Solverptr->MaxHflow;
  P.FPn=Parptr->FPn;
  P.RouteSfThresh=Parptr->RouteSfThresh;
  return P;
}

// CALCULATE FLOODPLAIN (ie NON WIER) FLOW BETWEEN A POINT AND ITS W NEIGHBOUR USING ACCELERATION FORMULATION
NUMERIC_TYPE CalcFPQxAcc(int i,int j,States *Statesptr,Pars *Parptr,Solver *Solverptr,Arrays *Arrptr)
{
  DanuAccParams P=danu_acc_params(Statesptr,Parptr,Solverptr,Arrptr);
  return danu_acc_qx(i,j,P,Arrptr->DEM,Arrptr->H,Arrptr->Qxold,Arrptr->Qyold,
    Arrptr->Manningsn,Arrptr->ChanMask,Arrptr->Vx,Arrptr->maxVx);
}

//-----------------------------------------------------------------------------------
// CALCULATE FLOODPLAIN (ie NON WIER) FLOW BETWEEN A POINT AND ITS S NEIGHBOUR USING ACCELERATION FORMULATION
NUMERIC_TYPE CalcFPQyAcc(int i,int j,States *Statesptr,Pars *Parptr,Solver *Solverptr,Arrays *Arrptr)
{
  DanuAccParams P=danu_acc_params(Statesptr,Parptr,Solverptr,Arrptr);
  return danu_acc_qy(i,j,P,Arrptr->DEM,Arrptr->H,Arrptr->Qxold,Arrptr->Qyold,
    Arrptr->Manningsn,Arrptr->ChanMask,Arrptr->Vy,Arrptr->maxVy);
}
////-----------------------------------------------------------------------------------
//// Calculate max(H) for each timestep
NUMERIC_TYPE CalcMaxH(Pars *Parptr, Arrays *Arrptr)
{
	NUMERIC_TYPE Hmax = C(0.0);
// Loop through to calculate maximum water depth
#pragma omp parallel for default(shared)
	for(int j=0;j<Parptr->ysz;j++) {
		int i, p0;
		NUMERIC_TYPE h0, ThreadMax;
		
		ThreadMax=C(0.0);
		for(i=0;i<Parptr->xsz;i++)
		{
			p0=i+j*Parptr->xsz;
			h0=Arrptr->H[p0];
			if(MaskTestAcc(Arrptr->ChanMask[p0])) 
			{
				ThreadMax=getmax(h0,ThreadMax);
			}
		}
		#pragma omp critical
		{
			Hmax=getmax(Hmax,ThreadMax);
		}
	}

return(Hmax);
}
//-----------------------------------------------------------------------------------
// Calculate timestep for acceleration version based on 2D shallow water CFL condition
void CalcT(Pars *Parptr, Solver *Solverptr, Arrays *Arrptr)
{
	// Calculate maximum water depth every timestep
	CalcTFromMaxH(Parptr, Solverptr, CalcMaxH(Parptr, Arrptr));
}
// Danu: the rest of CalcT, given the maximum depth (so a GPU back end can
// supply it), 2026-12-08.
void CalcTFromMaxH(Pars *Parptr, Solver *Solverptr, NUMERIC_TYPE MH)
{
	NUMERIC_TYPE cfl=C(0.7), g;
	NUMERIC_TYPE locT;

	g=Solverptr->g;
	cfl=Solverptr->cfl;
	
	// Apply local 2D CFL condition and use global minimum timestep to ensure global stability
	if(MH >	Solverptr->DepthThresh) //Don't apply where h=0 as h appears in equation denominator
	{
		// Old time step control based on Brett's code (obsolete/wrong)
		/*
		for(j=0;j<Parptr->ysz;j++) for(i=0;i<Parptr->xsz;i++)
		{
			p0=i+j*Parptr->xsz;
			pqx=i+j*(Parptr->xsz+1)+1;
			pqy=i+(j+1)*(Parptr->xsz+1);
			locH=Arrptr->H[p0];
			locV=Arrptr->Qyold[pqx]/Parptr->dx;
			locU=Arrptr->Qxold[pqy]/Parptr->dx;
			if(locH > Solverptr->DepthThresh)
			{
				//locT=cfl*Parptr->dx/(fabs(locU)+fabs(locV)+(2*sqrt(g*locH)));
				locT=cfl*Parptr->dx/(sqrt(g*locH));
				Solverptr->Tstep=getmin(Solverptr->Tstep,locT);
			}
		}
		*/
		// Time step control for stability from actual equations (MSH, implemented by TJF)
		locT=cfl*Parptr->dx/(sqrt(g*MH));
		Solverptr->Tstep=getmin(Solverptr->Tstep,locT);
	}
	else // Set to initial timestep if h=0
	{
		Solverptr->Tstep=Solverptr->InitTstep;
	}
	
return;
}
//----------------------------------------------------------------------------
// MaskTest for channel for MaxH calculation
int MaskTestAcc(int m1)
{
  if(m1==-1) return(1);
  
  return(0);
}

//----------------------------------------------------------------------------
// Update all the old qs with new qs for acceleration version
void UpdateQs(Pars *Parptr,Arrays *Arrptr)
{
	int pqptr,i,j;
	NUMERIC_TYPE dxinv;
	
	dxinv=1/Parptr->dx;

// Loop over all the old qx cells to update with the new qxs (in m2/s)
#pragma omp parallel for private(i,pqptr)
	for(j=0;j<Parptr->ysz;j++)
    {
      for(i=0;i<Parptr->xsz+1;i++)
      {
		  pqptr=i+j*(Parptr->xsz+1);
		  // Divide Q by dx to return m2/s
		  Arrptr->Qxold[pqptr]=Arrptr->Qx[pqptr]*dxinv;
      }
    }

// Loop over all the old qy cells to update with the new qys (in m2/s)
#pragma omp parallel for private(i,pqptr)
	for(j=0;j<Parptr->ysz+1;j++)
    {
      for(i=0;i<Parptr->xsz;i++)
      {
		  pqptr=i+j*(Parptr->xsz+1);
		  // Divide Q by dx to return m2/s
		  Arrptr->Qyold[pqptr]=Arrptr->Qy[pqptr]*dxinv;
      }
    }
	
	return;
}
//----------------------------------------------------------------------------

