#include "read_chkpnt.cuh"
#include "../../VersionHistory.h"
#include <stdio.h>
#include <stdlib.h>

// Danu (2026-12-20): every read of the checkpoint is checked, as in chkpnt.cpp.
// A file cut short by a kill during write_checkpoint passed the version and
// domain checks and was loaded partially: the arrays past the cut kept their
// start values and the run resumed at the stored time with exit status 0.
// Now a short read, an empty file or another domain size stop the run with
// a message and a non-zero exit status.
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


__host__ void lis::cuda::acc_nugrid::read_chkpnt
(
	AssembledSolution&    d_assem_sol,
	NonUniformNeighbours& d_non_uniform_nghbrs,
	Fnames& filenames,
	States& states,
	Pars& pars,
	Solver& solver,
	NUMERIC_TYPE* d_maxH,
	NUMERIC_TYPE* d_totalHtm,
	NUMERIC_TYPE* d_maxHtm,
	NUMERIC_TYPE* d_initHtm,
	bool non_uniform_n,
	const int& num_finest_elems,
	int verbose
)
{

	int xchk, ychk;
	FILE* check_fp;
	const char* openname = filenames.checkpointfilename; // the file that was opened, for messages
	//	ChannelSegmentType* csp;  //local pointer to channel segment
	//	int chseg;	// channel segment loop counter
	int checkv;
	int version, LFv;

	NUMERIC_TYPE* dummy;

	LFv = (int(LF_VersionMajor) * 100) + (int(LF_VersionMinor) * 10) + int(LF_VersionInc);


	// #### file opening sequence before reading data

	// try and open the default checkpoint file, because if it exists it means a run was started and was halted partway.
	if ((check_fp = fopen(filenames.checkpointfilename, "rb")) == NULL) // open file and check it exists
	{
		// message so user knows file does not exist
		if (verbose == ON) printf("\nUnable to find default checkpoint file: %s\n", filenames.checkpointfilename);

		// check if user wants to load a different starting checkpoint file 
		if (states.checkfile == ON)
		{
			// try and open the file
			if ((check_fp = fopen(filenames.loadCheckpointFilename, "rb")) == NULL) // open file and check it exists
			{
				// message so user knows file does not exist
				if (verbose == ON) printf("\nUnable to find alternative starting checkpoint file: %s\n", filenames.loadCheckpointFilename);
			}
			else
			{
				// message so user knows alternative file opened ok
				if (verbose == ON) printf("\nAlternative checkpoint file opened: %s", filenames.loadCheckpointFilename);
				openname = filenames.loadCheckpointFilename;
			}
		}
	}
	else
	{
		if (states.checkfile == ON) // let user know program is using newer default checkpoint rather then alternative file
		{
			printf("\nAlternative checkpoint file: %s not opened as newer default file exists", filenames.loadCheckpointFilename);
			printf("\n - please delete: %s if you want to start from the Alternative file\n", filenames.checkpointfilename);
		}
		// message so user knows default file opened ok
		if (verbose == ON) printf("\nDefault checkpoint file opened: %s", filenames.checkpointfilename);
	}


	NUMERIC_TYPE* h = new NUMERIC_TYPE[d_assem_sol.length]();
	NUMERIC_TYPE* q = new NUMERIC_TYPE[d_non_uniform_nghbrs.length]();

	NUMERIC_TYPE* maxH = new NUMERIC_TYPE[num_finest_elems]();
	NUMERIC_TYPE* totalHtm = new NUMERIC_TYPE[num_finest_elems]();
	NUMERIC_TYPE* maxHtm = new NUMERIC_TYPE[num_finest_elems]();
	NUMERIC_TYPE* initHtm = new NUMERIC_TYPE[num_finest_elems]();

	size_t bytes_sol     = d_assem_sol.length * sizeof(NUMERIC_TYPE);
	size_t bytes_dis     = d_non_uniform_nghbrs.length * sizeof(NUMERIC_TYPE);
	size_t bytes         = num_finest_elems * sizeof(NUMERIC_TYPE);


	// #### reading data from a file if opened correctly sequence

	if (check_fp == NULL) // no file opened in initial sequence
	{
		// message so user knows no files opened and program will start from scratch
		if (verbose == ON) printf("\nNo checkpoint file opened: Starting from scratch\n");
	}
	else		 // go ahead and read data if a file was successfully opened
	{
		// message so user knows file exists and is being read in
		if (verbose == ON) printf("\nReading checkpoint file\n");

		// read checkpointing file version - for future compatibility
		if (fread(&checkv, sizeof(int), 1, check_fp) != 1) checkpoint_abort(openname, "is empty or cut short before its version word (the run that wrote it was interrupted inside write_checkpoint)");
		if (checkv != int(LF_CheckVersion)) {
			// a file of another checkpoint format: still a fresh start, but now said without -v
			printf("\nWARNING: checkpoint file %s has format version %i, this build writes %i: Starting from scratch\n", openname, checkv, int(LF_CheckVersion));
		}
		else {
			// file exists and is not of zero length so go ahead and read data

			// check LISFLOOD-FP version
			checkpoint_read(check_fp, openname, &version, sizeof(int), 1, "version");
			if (version != LFv) {
				if (verbose == ON) printf("\nWARNING: LISFLOOD-FP version differs from current version\n");
			}
			checkpoint_read(check_fp, openname, &solver.itrn_time, sizeof(NUMERIC_TYPE), 1, "solver.itrn_time");
			checkpoint_read(check_fp, openname, &solver.t, sizeof(NUMERIC_TYPE), 1, "solver.t");
			checkpoint_read(check_fp, openname, &solver.itCount, sizeof(long), 1, "solver.itCount");

			checkpoint_read(check_fp, openname, &pars.MassTotal, sizeof(NUMERIC_TYPE), 1, "pars.MassTotal");
			checkpoint_read(check_fp, openname, &solver.InitTstep, sizeof(NUMERIC_TYPE), 1, "solver.InitTstep");
			checkpoint_read(check_fp, openname, &solver.MinTstep, sizeof(NUMERIC_TYPE), 1, "solver.MinTstep");

			checkpoint_read(check_fp, openname, &pars.SaveNo, sizeof(int), 1, "pars.SaveNo");
			checkpoint_read(check_fp, openname, &pars.SaveTotal, sizeof(NUMERIC_TYPE), 1, "pars.SaveTotal");

			//Check domain dimensions are as expected to prevent memory overflows/other odd errors
			checkpoint_read(check_fp, openname, &xchk, sizeof(int), 1, "xchk");
			checkpoint_read(check_fp, openname, &ychk, sizeof(int), 1, "ychk");
			if (xchk != pars.xsz || ychk != pars.ysz)
			{
				// Danu: said so and exited 0 only with -v; now a non-zero abort either way
				char why[160];
				snprintf(why, sizeof why, "holds a %i x %i domain, this run has %i x %i", xchk, ychk, pars.xsz, pars.ysz);
				checkpoint_abort(openname, why);
			}


			checkpoint_read(check_fp, openname, h, sizeof(NUMERIC_TYPE), d_assem_sol.length, "h");
			checkpoint_read(check_fp, openname, q, sizeof(NUMERIC_TYPE), d_non_uniform_nghbrs.length, "q");

			if (non_uniform_n) {
				NUMERIC_TYPE* n0 = new NUMERIC_TYPE[d_assem_sol.length]();
				checkpoint_read(check_fp, openname, n0, sizeof(NUMERIC_TYPE), d_assem_sol.length, "n0");
				copy_cuda(d_assem_sol.n0, n0, bytes_sol);
			}


			checkpoint_read(check_fp, openname, maxH, sizeof(NUMERIC_TYPE), num_finest_elems, "maxH");
			checkpoint_read(check_fp, openname, maxHtm, sizeof(NUMERIC_TYPE), num_finest_elems, "maxHtm");
			checkpoint_read(check_fp, openname, initHtm, sizeof(NUMERIC_TYPE), num_finest_elems, "initHtm");
			if (checkv > 1) checkpoint_read(check_fp, openname, totalHtm, sizeof(NUMERIC_TYPE), num_finest_elems, "totalHtm");

			//fread(&ChannelSegments->N_Channel_Segments,sizeof(int),1,check_fp);
			//fread(ChannelSegments,sizeof(ChannelSegmentType),ChannelSegments->N_Channel_Segments,check_fp);

//			fread(ChanMask, sizeof(int), pars.xsz * pars.ysz, check_fp);
//			fread(Arrptr->SegMask, sizeof(int), Parptr->xsz * Parptr->ysz, check_fp);

//			fread(&dummy, sizeof(NUMERIC_TYPE), 1, check_fp);
			//			fread(&Stats_Entry.mass.out, sizeof(NUMERIC_TYPE), 1, check_fp);
//			fread(&dummy, sizeof(NUMERIC_TYPE), 1, check_fp);
			//			fread(&Stats_Entry., sizeof(NUMERIC_TYPE), 1, check_fp); // QChanOut -> channel flow routine: no need
			//			fread(&Stats_Entry., sizeof(NUMERIC_TYPE), 1, check_fp); // Hds -> Water depth at the downstream exit of the model domain in meters
			//			fread(&Stats_Entry., sizeof(NUMERIC_TYPE), 1, check_fp);
			//			fread(&Stats_Entry., sizeof(NUMERIC_TYPE), 1, check_fp);

			checkpoint_read(check_fp, openname, &pars.dx, sizeof(NUMERIC_TYPE), 1, "pars.dx");
			checkpoint_read(check_fp, openname, &pars.dy, sizeof(NUMERIC_TYPE), 1, "pars.dy");
			checkpoint_read(check_fp, openname, &pars.dA, sizeof(NUMERIC_TYPE), 1, "pars.dA");

			checkpoint_read(check_fp, openname, &pars.tlx, sizeof(NUMERIC_TYPE), 1, "pars.tlx");
			checkpoint_read(check_fp, openname, &pars.tly, sizeof(NUMERIC_TYPE), 1, "pars.tly");
			checkpoint_read(check_fp, openname, &pars.blx, sizeof(NUMERIC_TYPE), 1, "pars.blx");
			checkpoint_read(check_fp, openname, &pars.bly, sizeof(NUMERIC_TYPE), 1, "pars.bly");

			//			fread(&Stats_Entry.area, sizeof(NUMERIC_TYPE), 1, check_fp);
//			fread(&dummy, sizeof(NUMERIC_TYPE), 1, check_fp);
			//			fread(&Stats_Entry.volume, sizeof(NUMERIC_TYPE), 1, check_fp);
//			fread(&Stats_Collector.previous_volume, sizeof(NUMERIC_TYPE), 1, check_fp);

			//			fread(&Stats_Entry.discharge_error, sizeof(NUMERIC_TYPE), 1, check_fp);
//			fread(&dummy, sizeof(NUMERIC_TYPE), 1, check_fp);

			//			if (checkv > 2) {
			//				fread(dummy, sizeof(NUMERIC_TYPE), 1, check_fp);
			//				fread(dummy, sizeof(NUMERIC_TYPE), 1, check_fp);
			//			}

			if (verbose == ON) printf("\n - Computation time so far: %.4" NUM_FMT" hrs, Sim time: %.3" NUM_FMT" of %.3" NUM_FMT" secs\n", (solver.itrn_time / C(3600.0)), solver.t, solver.Sim_Time);
			fclose(check_fp);
		}
	}


	copy_cuda(d_assem_sol.h, h, bytes_sol);
	copy_cuda(d_non_uniform_nghbrs.q, q, bytes_dis);

	copy_cuda(d_maxH, maxH, bytes);
	copy_cuda(d_totalHtm, totalHtm, bytes);
	copy_cuda(d_maxHtm, maxHtm, bytes);
	copy_cuda(d_initHtm, initHtm, bytes);

	delete[] h;
	delete[] q;

	delete[] maxH;
	delete[] totalHtm;
	delete[] maxHtm;
	delete[] initHtm;

	return;

}
