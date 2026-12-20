/*
*****************************************************************************
CHECKPOINTING
---------------------

On the command line, -checkpoint turns on checkpointing with the default features
enabled: every 1 hour of computation time, filename based on the output file names.
Or, in the parameter file: "checkpoint" is followed by the frequency in hours of
computation time. When restarting a job, the checkpoint file (.chkpnt) is automatically
found in the output folder, or a different file to load may be specified using
-loadcheck on the command line or "loadcheck" in the parameter file, both followed
by the file name. If it is not found, the job starts from the beginning. A checkpoint
is made at the end of the simulation as well as during it - this makes it possible
to, for example, run the model in steady state for a period, then run multiple
different hydrographs from that point - the new hydrograph should include the period
of steady state in the timings. MDW


Read and write routines for checkpointing of simulations. Read function uses a
previously checkpointed simulation to start the current simulation. Write function
creates checkpoint files every user specified frequency (in hours).

*****************************************************************************
*/

#include "lisflood.h"
#include "VersionHistory.h"

//-----------------------------------------------------------------------------
// CHECKPOINTING: READ
// Added by Matt Wilson, 25 Nov 2004
// MT rewrite open file logic 28 Oct 2007
// Updated by Tim Fewtrell, February 2009
// Danu (2026-12-20): every read of the checkpoint is checked. A file cut short
// by a kill during WriteCheckpoint, or written by a run with other options (a
// different overpass count or channel network), passed the version and domain
// checks and was loaded partially: the fields past the cut kept their start
// values, and the run resumed at the stored time with a half-zero water state
// and exit status 0. Now a short read, or bytes left over at the end, stop the
// run with a message and a non-zero exit status, like the other input readers.
// An empty file (0-3 bytes), the leftover of a kill right after fopen("wb")
// in WriteCheckpoint, is treated the same way instead of as a fresh start.
static void checkpoint_abort(const char *filename, const char *why)
{
	fprintf(stderr, "ERROR: checkpoint file %s %s. Aborting.\n", filename, why);
	printf("ERROR: checkpoint file %s %s. Aborting.\n", filename, why);
	exit(-1);
}

static void checkpoint_read(FILE *fp, const char *filename, void *dst, size_t size, size_t count, const char *field)
{
	if (fread(dst, size, count, fp) == count) return;
	char why[256];
	snprintf(why, sizeof why, "is truncated or does not match this run (short read of %s)", field);
	checkpoint_abort(filename, why);
}

void ReadCheckpoint(Fnames *Fnameptr, States *Statesptr, Pars *Parptr, Solver *Solverptr, BoundCs *BCptr,ChannelSegmentType *ChannelSegments, Arrays *Arrptr, const int verbose)
{
  int xchk,ychk;
  FILE *check_fp;
  ChannelSegmentType *csp;  //local pointer to channel segment
  int chseg;	// channel segment loop counter
  int checkv;
  int version,LFv;
  const char *openname = Fnameptr->checkpointfilename; // the file that was opened, for messages

  LFv = (int(LF_VersionMajor) * 100) + (int(LF_VersionMinor) * 10) + int(LF_VersionInc);

  // #### file opening sequence before reading data

  // try and open the default checkpoint file, because if it exists it means a run was started and was halted partway.
  if((check_fp=fopen(Fnameptr->checkpointfilename,"rb"))==NULL) // open file and check it exists
  {
    // message so user knows file does not exist
    if(verbose == ON) printf("\nUnable to find default checkpoint file: %s\n",Fnameptr->checkpointfilename);

    // check if user wants to load a different starting checkpoint file 
    if(Statesptr->checkfile == ON)
    {
      // try and open the file
      if((check_fp=fopen(Fnameptr->loadCheckpointFilename,"rb"))==NULL) // open file and check it exists
      {
        // message so user knows file does not exist
        if(verbose == ON) printf("\nUnable to find alternative starting checkpoint file: %s\n",Fnameptr->loadCheckpointFilename);
      }			 
      else
      {
        // message so user knows alternative file opened ok
        if(verbose == ON) printf("\nAlternative checkpoint file opened: %s",Fnameptr->loadCheckpointFilename);
        openname = Fnameptr->loadCheckpointFilename;
      }
    }
  }
  else
  {
    if(Statesptr->checkfile == ON) // let user know program is using newer default checkpoint rather then alternative file
    {
      printf("\nAlternative checkpoint file: %s not opened as newer default file exists",Fnameptr->loadCheckpointFilename);
      printf("\n - please delete: %s if you want to start from the Alternative file\n",Fnameptr->checkpointfilename);
    }
    // message so user knows default file opened ok
    if(verbose == ON) printf("\nDefault checkpoint file opened: %s",Fnameptr->checkpointfilename);
  }


  // #### reading data from a file if opened correctly sequence

  if(check_fp==NULL) // no file opened in initial sequence
  {
    // message so user knows no files opened and program will start from scratch
    if(verbose == ON) printf("\nNo checkpoint file opened: Starting from scratch\n");
  }
  else		 // go ahead and read data if a file was successfully opened
  {
    // message so user knows file exists and is being read in
    if(verbose == ON) printf("\nReading checkpoint file\n");
	
	// read checkpointing file version - for future compatibility.
	// Danu: a file shorter than this word is what a kill leaves between
	// WriteCheckpoint's fopen("wb"), which empties the only copy, and its first
	// flush. It used to count as "zero size: Starting from scratch" (said only
	// with -v, exit 0): the run restarted at t = 0 and overwrote the .mass and
	// the other outputs of the run it was meant to resume. It now stops the run
	// like every other short read.
	if(fread(&checkv,sizeof(int),1,check_fp) != 1) checkpoint_abort(openname, "is empty or cut short before its version word (the run that wrote it was interrupted inside WriteCheckpoint)");
	if(checkv!=int(LF_CheckVersion)) {
		// a file of another checkpoint format: still a fresh start, but now said without -v
		printf("\nWARNING: checkpoint file %s has format version %i, this build writes %i: Starting from scratch\n",openname,checkv,int(LF_CheckVersion));
	}
	else {
		// file exists and is not of zero length so go ahead and read data
		
		// check LISFLOOD-FP version
		checkpoint_read(check_fp, openname, &version,sizeof(int),1, "version");
		if(version!=LFv) {
			if(verbose == ON) printf("\nWARNING: LISFLOOD-FP version differs from current version\n");
		}
		checkpoint_read(check_fp, openname, &Solverptr->itrn_time,sizeof(NUMERIC_TYPE),1, "Solverptr->itrn_time");
		checkpoint_read(check_fp, openname, &Solverptr->t,sizeof(NUMERIC_TYPE),1, "Solverptr->t");
		checkpoint_read(check_fp, openname, &Solverptr->itCount,sizeof(long),1, "Solverptr->itCount");

		checkpoint_read(check_fp, openname, &Parptr->MassTotal,sizeof(NUMERIC_TYPE),1, "Parptr->MassTotal");
		checkpoint_read(check_fp, openname, &Solverptr->Tstep,sizeof(NUMERIC_TYPE),1, "Solverptr->Tstep");
		checkpoint_read(check_fp, openname, &Solverptr->MinTstep,sizeof(NUMERIC_TYPE),1, "Solverptr->MinTstep");

	    checkpoint_read(check_fp, openname, &Statesptr->single_op,sizeof(int),1, "Statesptr->single_op");
		checkpoint_read(check_fp, openname, Parptr->op_multiswitch,sizeof(int),Parptr->op_multinum, "Parptr->op_multiswitch");
		checkpoint_read(check_fp, openname, &Parptr->SaveNo,sizeof(int),1, "Parptr->SaveNo");
		checkpoint_read(check_fp, openname, &Parptr->SaveTotal,sizeof(NUMERIC_TYPE),1, "Parptr->SaveTotal");

		//Check domain dimensions are as expected to prevent memory overflows/other odd errors
		checkpoint_read(check_fp, openname, &xchk,sizeof(int),1, "xchk");
		checkpoint_read(check_fp, openname, &ychk,sizeof(int),1, "ychk");
		if(xchk!=Parptr->xsz || ychk!=Parptr->ysz) 
		{
			// Danu: said so and exited 0 only with -v; now a non-zero abort either way
			char why[160];
			snprintf(why, sizeof why, "holds a %i x %i domain, this run has %i x %i", xchk, ychk, Parptr->xsz, Parptr->ysz);
			checkpoint_abort(openname, why);
		}

		//Malloc dependent variables - see LoadDEM
		checkpoint_read(check_fp, openname, Arrptr->H,sizeof(NUMERIC_TYPE),(size_t)Parptr->xsz*(size_t)Parptr->ysz, "Arrptr->H");
		checkpoint_read(check_fp, openname, Arrptr->Qx,sizeof(NUMERIC_TYPE),((size_t)Parptr->xsz+1)*((size_t)Parptr->ysz+1), "Arrptr->Qx");
		checkpoint_read(check_fp, openname, Arrptr->Qy,sizeof(NUMERIC_TYPE),((size_t)Parptr->xsz+1)*((size_t)Parptr->ysz+1), "Arrptr->Qy");
		checkpoint_read(check_fp, openname, Arrptr->maxH,sizeof(NUMERIC_TYPE),(size_t)Parptr->xsz*(size_t)Parptr->ysz, "Arrptr->maxH");
		checkpoint_read(check_fp, openname, Arrptr->maxHtm,sizeof(NUMERIC_TYPE),(size_t)Parptr->xsz*(size_t)Parptr->ysz, "Arrptr->maxHtm");
		checkpoint_read(check_fp, openname, Arrptr->initHtm,sizeof(NUMERIC_TYPE),(size_t)Parptr->xsz*(size_t)Parptr->ysz, "Arrptr->initHtm");
		if(checkv>1) checkpoint_read(check_fp, openname, Arrptr->totalHtm,sizeof(NUMERIC_TYPE),(size_t)Parptr->xsz*(size_t)Parptr->ysz, "Arrptr->totalHtm");

		//fread(&ChannelSegments->N_Channel_Segments,sizeof(int),1,check_fp);
		//fread(ChannelSegments,sizeof(ChannelSegmentType),ChannelSegments->N_Channel_Segments,check_fp);

		checkpoint_read(check_fp, openname, Arrptr->ChanMask,sizeof(int),(size_t)Parptr->xsz*(size_t)Parptr->ysz, "Arrptr->ChanMask");
		checkpoint_read(check_fp, openname, Arrptr->SegMask,sizeof(int),(size_t)Parptr->xsz*(size_t)Parptr->ysz, "Arrptr->SegMask");

		checkpoint_read(check_fp, openname, &BCptr->Qin,sizeof(NUMERIC_TYPE),1, "BCptr->Qin");
		checkpoint_read(check_fp, openname, &BCptr->Qout,sizeof(NUMERIC_TYPE),1, "BCptr->Qout");
		checkpoint_read(check_fp, openname, &BCptr->QChanOut,sizeof(NUMERIC_TYPE),1, "BCptr->QChanOut");
		checkpoint_read(check_fp, openname, &Solverptr->Hds,sizeof(NUMERIC_TYPE),1, "Solverptr->Hds");
		checkpoint_read(check_fp, openname, &BCptr->Qpoint_pos, sizeof(NUMERIC_TYPE), 1, "BCptr->Qpoint_pos");
		checkpoint_read(check_fp, openname, &BCptr->Qpoint_neg, sizeof(NUMERIC_TYPE), 1, "BCptr->Qpoint_neg");

		checkpoint_read(check_fp, openname, &Parptr->dx,sizeof(NUMERIC_TYPE),1, "Parptr->dx");
		checkpoint_read(check_fp, openname, &Parptr->dy,sizeof(NUMERIC_TYPE),1, "Parptr->dy");
		checkpoint_read(check_fp, openname, &Parptr->dA,sizeof(NUMERIC_TYPE),1, "Parptr->dA");

		checkpoint_read(check_fp, openname, &Parptr->tlx,sizeof(NUMERIC_TYPE),1, "Parptr->tlx");
		checkpoint_read(check_fp, openname, &Parptr->tly,sizeof(NUMERIC_TYPE),1, "Parptr->tly");
		checkpoint_read(check_fp, openname, &Parptr->blx,sizeof(NUMERIC_TYPE),1, "Parptr->blx");
		checkpoint_read(check_fp, openname, &Parptr->bly,sizeof(NUMERIC_TYPE),1, "Parptr->bly");

		checkpoint_read(check_fp, openname, &Solverptr->FArea,sizeof(NUMERIC_TYPE),1, "Solverptr->FArea");
		checkpoint_read(check_fp, openname, &Solverptr->vol1,sizeof(NUMERIC_TYPE),1, "Solverptr->vol1");
		checkpoint_read(check_fp, openname, &Solverptr->vol2,sizeof(NUMERIC_TYPE),1, "Solverptr->vol2");

		checkpoint_read(check_fp, openname, &Solverptr->Qerror,sizeof(NUMERIC_TYPE),1, "Solverptr->Qerror");

		if(checkv>2) {
			checkpoint_read(check_fp, openname, &Parptr->InfilTotalLoss,sizeof(NUMERIC_TYPE),1, "Parptr->InfilTotalLoss");
			checkpoint_read(check_fp, openname, &Parptr->EvapTotalLoss,sizeof(NUMERIC_TYPE),1, "Parptr->EvapTotalLoss");
		}
		
		if(Statesptr->ChannelPresent==ON) {
		// main loop for channel segments
			for(chseg=0;chseg<ChannelSegments->N_Channel_Segments;chseg++)
			{
				// set up local pointer to this segment
				csp=ChannelSegments+chseg;
				// read in flows
				checkpoint_read(check_fp, openname, csp->ChanQ,sizeof(NUMERIC_TYPE),csp->chsz, "csp->ChanQ");
				// read in A
				checkpoint_read(check_fp, openname, csp->A,sizeof(NUMERIC_TYPE),csp->chsz, "csp->A");
				checkpoint_read(check_fp, openname, csp->NewA,sizeof(NUMERIC_TYPE),csp->chsz, "csp->NewA");
				// read in junction water depth
				checkpoint_read(check_fp, openname, &csp->JunctionH,sizeof(NUMERIC_TYPE),1, "csp->JunctionH");
        
				if(chseg>0) // trib
				{
					// trib outflow
					checkpoint_read(check_fp, openname, &ChannelSegments[csp->Next_Segment].Q_Val[csp->Next_Segment_Loc],sizeof(NUMERIC_TYPE),1, "ChannelSegments[csp->Next_Segment].Q_Val[csp->Next_Segment_Loc]");
				}
			}
		}

		// everything this run would have written has been read: bytes left over
		// mean the file was written with other options (another overpass count,
		// channel network or checkpoint layout) and the fields above are misaligned
		if(fgetc(check_fp) != EOF) checkpoint_abort(openname, "is longer than this run's checkpoint layout: it was written by a run with other options");

		if(verbose == ON) printf("\n - Computation time so far: %.4" NUM_FMT" hrs, Sim time: %.3" NUM_FMT" of %.3" NUM_FMT" secs\n",(Solverptr->itrn_time/C(3600.0)),Solverptr->t,Solverptr->Sim_Time);
		fclose(check_fp);
		}
	}

  return;
}
//-----------------------------------------------------------------------------
// CHECKPOINTING: WRITE
// Added by Matt Wilson, 25 Nov 2004
// Updated by Tim Fewtrell, February 2009
void WriteCheckpoint(Fnames *Fnameptr, States *Statesptr, Pars *Parptr, Solver *Solverptr, BoundCs *BCptr,ChannelSegmentType *ChannelSegments, Arrays *Arrptr, const int verbose)
{
  FILE *check_fp;
  ChannelSegmentType *csp;  //local pointer to channel segment
  int chseg;	// channel segment loop counter
  int checkv;
  int version;

  checkv = int(LF_CheckVersion);
  version = (int(LF_VersionMajor) * 100) + (int(LF_VersionMinor) * 10) + int(LF_VersionInc);

  //File written in binary rather than ASCII to maintain model precision
  if((check_fp=fopen(Fnameptr->checkpointfilename,"wb"))==NULL) {
    if(verbose==ON) printf("Unable to open checkpoint file: checkpointing off");
    Statesptr->checkpoint=OFF;
    return;
  } else {
    //checkpointing file version - for future compatibility
    fwrite(&checkv,sizeof(int),1,check_fp);
	fwrite(&version,sizeof(int),1,check_fp);

    fwrite(&Solverptr->itrn_time_now,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&Solverptr->t,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&Solverptr->itCount,sizeof(long),1,check_fp);

    fwrite(&Parptr->MassTotal,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&Solverptr->Tstep,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&Solverptr->MinTstep,sizeof(NUMERIC_TYPE),1,check_fp);

    fwrite(&Statesptr->single_op,sizeof(int),1,check_fp);
    fwrite(Parptr->op_multiswitch,sizeof(int),Parptr->op_multinum,check_fp);
    fwrite(&Parptr->SaveNo,sizeof(int),1,check_fp);
    fwrite(&Parptr->SaveTotal,sizeof(NUMERIC_TYPE),1,check_fp); 

    fwrite(&Parptr->xsz,sizeof(int),1,check_fp);
    fwrite(&Parptr->ysz,sizeof(int),1,check_fp);

    fwrite(Arrptr->H,sizeof(NUMERIC_TYPE),Parptr->xsz*Parptr->ysz,check_fp);
    fwrite(Arrptr->Qx,sizeof(NUMERIC_TYPE),(Parptr->xsz+1)*(Parptr->ysz+1),check_fp);
    fwrite(Arrptr->Qy,sizeof(NUMERIC_TYPE),(Parptr->xsz+1)*(Parptr->ysz+1),check_fp);
    fwrite(Arrptr->maxH,sizeof(NUMERIC_TYPE),Parptr->xsz*Parptr->ysz,check_fp);
    fwrite(Arrptr->maxHtm,sizeof(NUMERIC_TYPE),Parptr->xsz*Parptr->ysz,check_fp);
    fwrite(Arrptr->initHtm,sizeof(NUMERIC_TYPE),Parptr->xsz*Parptr->ysz,check_fp);
    if(checkv>1) fwrite(Arrptr->totalHtm,sizeof(NUMERIC_TYPE),Parptr->xsz*Parptr->ysz,check_fp);

	//fwrite(&ChannelSegments->N_Channel_Segments,sizeof(int),1,check_fp);
    //fwrite(ChannelSegments,sizeof(ChannelSegmentType),ChannelSegments->N_Channel_Segments,check_fp);

    fwrite(Arrptr->ChanMask,sizeof(int),Parptr->xsz*Parptr->ysz,check_fp);
    fwrite(Arrptr->SegMask,sizeof(int),Parptr->xsz*Parptr->ysz,check_fp);

    fwrite(&BCptr->Qin,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&BCptr->Qout,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&BCptr->QChanOut,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&Solverptr->Hds,sizeof(NUMERIC_TYPE),1,check_fp);
	fwrite(&BCptr->Qpoint_pos, sizeof(NUMERIC_TYPE), 1, check_fp);
	fwrite(&BCptr->Qpoint_neg, sizeof(NUMERIC_TYPE), 1, check_fp);

    fwrite(&Parptr->dx,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&Parptr->dy,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&Parptr->dA,sizeof(NUMERIC_TYPE),1,check_fp);

    fwrite(&Parptr->tlx,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&Parptr->tly,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&Parptr->blx,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&Parptr->bly,sizeof(NUMERIC_TYPE),1,check_fp);

	fwrite(&Solverptr->FArea,sizeof(NUMERIC_TYPE),1,check_fp);
	fwrite(&Solverptr->vol1,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&Solverptr->vol2,sizeof(NUMERIC_TYPE),1,check_fp);
    fwrite(&Solverptr->Qerror,sizeof(NUMERIC_TYPE),1,check_fp);

    if(checkv>2) {
      fwrite(&Parptr->InfilTotalLoss,sizeof(NUMERIC_TYPE),1,check_fp);
      fwrite(&Parptr->EvapTotalLoss,sizeof(NUMERIC_TYPE),1,check_fp);
    }

	if(Statesptr->ChannelPresent==ON) {
	// main loop for channel segments
    for(chseg=0;chseg<ChannelSegments->N_Channel_Segments;chseg++)
    {
      // set up local pointer to this segment
      csp=ChannelSegments+chseg;
      // write out flows
      fwrite(csp->ChanQ,sizeof(NUMERIC_TYPE),csp->chsz,check_fp);
	  // write out A
	  fwrite(csp->A,sizeof(NUMERIC_TYPE),csp->chsz,check_fp);
	  fwrite(csp->NewA,sizeof(NUMERIC_TYPE),csp->chsz,check_fp);
      // read in junction water depth
      fwrite(&csp->JunctionH,sizeof(NUMERIC_TYPE),1,check_fp);

      if(chseg>0) // trib
      {
        // trib outflow
        fwrite(&ChannelSegments[csp->Next_Segment].Q_Val[csp->Next_Segment_Loc],sizeof(NUMERIC_TYPE),1,check_fp);;
      }
	}
    }
	fclose(check_fp);
	printf("Checkpointed at %.4" NUM_FMT" hours computation time\n",(Solverptr->itrn_time_now/C(3600.0)));
  }

  return;
}
