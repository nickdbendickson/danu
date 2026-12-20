#include "cuda_simulate.cuh"
// Danu (GPL-3.0), 2026-12-15: Qx/Qy start-file names now built with snprintf
// instead of unbounded strcpy+strcat (hu/hv_startfile[800] already fit the
// char[256] startfilename, but this drops the reliance on that size invariant).
#include "cuda_util.cuh"
#include "cuda_unifiedallocator.cuh"
#include "io.h"
#include "../VersionHistory.h"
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

//#include "cuda_stats.cuh"
//#include "acc/cuda_acc_flow.cuh"

void lis::cuda::Simulation::print_device_info()
{
	int device = cuda::get_device();
	cudaDeviceProp cudaDevProp;
	cuda::get_device_properties(cudaDevProp, device);
	printf("Using CUDA device: %i\t", device);
	unsigned char* bytes = reinterpret_cast<unsigned char*>(cudaDevProp.uuid.bytes);
	printf("UUID: GPU-%02x%02x%02x%02x-", bytes[0], bytes[1], bytes[2], bytes[3]);
	printf("%02x%02x-", bytes[4], bytes[5]);
	printf("%02x%02x-", bytes[6], bytes[7]);
	printf("%02x%02x-", bytes[8], bytes[9]);
	printf("%02x%02x%02x%02x%02x%02x\n", bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]);
}

void lis::cuda::Simulation::initialise_H
(
	NUMERIC_TYPE* H,
	const char* filename,
	States& states,
	NUMERIC_TYPE* DEM,
	Geometry& geometry,
	int pitch,
	int offset,
	int verbose
)
{
	if (states.startfile == ON)
	{
		StartFile::load(filename, H, geometry, pitch, offset, verbose);
		if (states.startelev == ON)
		{
			StartFile::subtract_dem(H, DEM, geometry, pitch, offset);
		}
	}


}

void lis::cuda::Simulation::nullify_max
(
	NUMERIC_TYPE* maxHtm,
	NUMERIC_TYPE* initHtm,
	NUMERIC_TYPE* totalHtm,
	Geometry& geometry,
	int pitch,
	int offset,
	int verbose
)
{

	for (int j = 0; j < geometry.ysz; j++)
	{
		for (int i = 0; i < geometry.xsz; i++)
		{
			maxHtm[j * pitch + i + offset] = NULLVAL;
			initHtm[j * pitch + i + offset] = NULLVAL;
			totalHtm[j * pitch + i + offset] = C(0.0);

		}
	}
}

void lis::cuda::Simulation::initialise_discharge
(
	NUMERIC_TYPE* HU,
	NUMERIC_TYPE* HV,
	const char* startfilename,
	States& states,
	Geometry& geometry,
	int pitch,
	int offset,
	int verbose
)
{
	if (states.startq2d == ON)
	{
		char hu_startfile[800];
		snprintf(hu_startfile, sizeof(hu_startfile), "%s%s", startfilename, ".Qx");

		char hv_startfile[800];
		snprintf(hv_startfile, sizeof(hv_startfile), "%s%s", startfilename, ".Qy");

		StartFile::load(hu_startfile, HU, geometry, pitch, offset, verbose);
		StartFile::load(hv_startfile, HV, geometry, pitch, offset, verbose);
	}
}

void lis::cuda::Simulation::initialise_manning
(
	NUMERIC_TYPE* manning,
	const char* filename,
	Geometry& geometry,
	int pitch,
	int offset,
	int verbose
)
{
	FILE* file = fopen_or_die(filename, "rb", "Loading manningfile\n", verbose);
	Geometry manning_file_geometry;
	NUMERIC_TYPE no_data_value;
	AsciiRaster::read_header(file, manning_file_geometry, no_data_value);
	AsciiRaster::match_cell_dimensions_or_die(geometry, manning_file_geometry,
			"initialise_manning");
	AsciiRaster::read(file, manning, geometry, pitch, offset);
	fclose(file);
}

void lis::cuda::Simulation::load_boundaries
(
	Fnames& filenames,
	States& states,
	Pars& pars,
	BoundCs& boundCs,
	int verbose
)
{
	LoadBCs(&filenames, &states, &pars, &boundCs, verbose);
	LoadBCVar(&filenames, &states, &pars, &boundCs, nullptr, nullptr, nullptr,
			verbose);
}

void lis::cuda::Simulation::update_geometry
(
	Pars& dst,
	Geometry& src
)
{
	dst.xsz = src.xsz;
	dst.ysz = src.ysz;
	dst.blx = src.blx;
	dst.bly = src.bly;
	dst.tly = src.tly;
	dst.dx = src.dx;
	dst.dy = src.dy;
}

//read_checkpoint(filenames, states, pars, solver, BCptr, CSTypePtr, Arrptr, verbose);

void lis::cuda::Simulation::read_checkpoint
(
	Fnames& filenames,
	States& states,
	Pars& pars,
	Solver& solver,
	NUMERIC_TYPE* H,
	NUMERIC_TYPE* Qx,
	NUMERIC_TYPE* Qy,
	NUMERIC_TYPE* maxH,
	NUMERIC_TYPE* totalHtm,
	NUMERIC_TYPE* maxHtm,
	NUMERIC_TYPE* initHtm,
	StatsCollector& Stats_Collector,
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

	NUMERIC_TYPE dummy; // fields this solver does not restore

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

			checkpoint_read(check_fp, openname, &states.single_op, sizeof(int), 1, "states.single_op");
			checkpoint_read(check_fp, openname, pars.op_multiswitch, sizeof(int), pars.op_multinum, "pars.op_multiswitch");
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

			//Malloc dependent variables - see LoadDEM
			checkpoint_read(check_fp, openname, H, sizeof(NUMERIC_TYPE), (size_t)pars.xsz * (size_t)pars.ysz, "H");
			checkpoint_read(check_fp, openname, Qx, sizeof(NUMERIC_TYPE), ((size_t)pars.xsz + 1) * ((size_t)pars.ysz + 1), "Qx");
			checkpoint_read(check_fp, openname, Qy, sizeof(NUMERIC_TYPE), ((size_t)pars.xsz + 1) * ((size_t)pars.ysz + 1), "Qy");
			checkpoint_read(check_fp, openname, maxH, sizeof(NUMERIC_TYPE), (size_t)pars.xsz * (size_t)pars.ysz, "maxH");
			checkpoint_read(check_fp, openname, maxHtm, sizeof(NUMERIC_TYPE), (size_t)pars.xsz * (size_t)pars.ysz, "maxHtm");
			checkpoint_read(check_fp, openname, initHtm, sizeof(NUMERIC_TYPE), (size_t)pars.xsz * (size_t)pars.ysz, "initHtm");
			if (checkv > 1) checkpoint_read(check_fp, openname, totalHtm, sizeof(NUMERIC_TYPE), (size_t)pars.xsz * (size_t)pars.ysz, "totalHtm");

			//fread(&ChannelSegments->N_Channel_Segments,sizeof(int),1,check_fp);
			//fread(ChannelSegments,sizeof(ChannelSegmentType),ChannelSegments->N_Channel_Segments,check_fp);

//			fread(ChanMask, sizeof(int), pars.xsz * pars.ysz, check_fp);
//			fread(Arrptr->SegMask, sizeof(int), Parptr->xsz * Parptr->ysz, check_fp);

			checkpoint_read(check_fp, openname, &dummy, sizeof(NUMERIC_TYPE), 1, "Stats_Entry.mass.in (not restored)");
//			fread(&Stats_Entry.mass.out, sizeof(NUMERIC_TYPE), 1, check_fp);
 			checkpoint_read(check_fp, openname, &dummy, sizeof(NUMERIC_TYPE), 1, "Stats_Entry.mass.out (not restored)");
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
			checkpoint_read(check_fp, openname, &dummy, sizeof(NUMERIC_TYPE), 1, "Stats_Entry.area (not restored)");
//			fread(&Stats_Entry.volume, sizeof(NUMERIC_TYPE), 1, check_fp);
			checkpoint_read(check_fp, openname, &Stats_Collector.previous_volume, sizeof(NUMERIC_TYPE), 1, "Stats_Collector.previous_volume");

//			fread(&Stats_Entry.discharge_error, sizeof(NUMERIC_TYPE), 1, check_fp);
			checkpoint_read(check_fp, openname, &dummy, sizeof(NUMERIC_TYPE), 1, "Stats_Entry.discharge_error (not restored)");

//			if (checkv > 2) {
//				fread(dummy, sizeof(NUMERIC_TYPE), 1, check_fp);
//				fread(dummy, sizeof(NUMERIC_TYPE), 1, check_fp);
//			}

			if (verbose == ON) printf("\n - Computation time so far: %.4" NUM_FMT" hrs, Sim time: %.3" NUM_FMT" of %.3" NUM_FMT" secs\n", (solver.itrn_time / C(3600.0)), solver.t, solver.Sim_Time);
			fclose(check_fp);
		}
	}

	return;

}


void lis::cuda::Simulation::write_checkpoint
(
	Fnames& filenames,
	States& states,
	Pars& pars,
	Solver& solver,
	NUMERIC_TYPE* H,
	NUMERIC_TYPE* Qx,
	NUMERIC_TYPE* Qy,
	NUMERIC_TYPE* maxH,
	NUMERIC_TYPE* totalHtm,
	NUMERIC_TYPE* maxHtm,
	NUMERIC_TYPE* initHtm,
	lis::StatsEntry& Stats_Entry,
	NUMERIC_TYPE dt,
	int verbose
)
{

	FILE* check_fp;
//	ChannelSegmentType* csp;  //local pointer to channel segment
//	int chseg;	// channel segment loop counter
	int checkv;
	int version;

	checkv = int(LF_CheckVersion);
	version = (int(LF_VersionMajor) * 100) + (int(LF_VersionMinor) * 10) + int(LF_VersionInc);



	//File written in binary rather than ASCII to maintain model precision
	if ((check_fp = fopen(filenames.checkpointfilename, "wb")) == NULL) {
		if (verbose == ON) printf("Unable to open checkpoint file: checkpointing off");
		states.checkpoint = OFF;
		return;
	}
	else {
		//checkpointing file version - for future compatibility
		fwrite(&checkv, sizeof(int), 1, check_fp);
		fwrite(&version, sizeof(int), 1, check_fp);

		fwrite(&solver.itrn_time_now, sizeof(NUMERIC_TYPE), 1, check_fp);
		fwrite(&solver.t, sizeof(NUMERIC_TYPE), 1, check_fp);
		fwrite(&solver.itCount, sizeof(long), 1, check_fp);

		fwrite(&pars.MassTotal, sizeof(NUMERIC_TYPE), 1, check_fp);
		fwrite(&dt, sizeof(NUMERIC_TYPE), 1, check_fp);
		fwrite(&solver.MinTstep, sizeof(NUMERIC_TYPE), 1, check_fp);

		fwrite(&states.single_op, sizeof(int), 1, check_fp);
		fwrite(pars.op_multiswitch, sizeof(int), pars.op_multinum, check_fp);
		fwrite(&pars.SaveNo, sizeof(int), 1, check_fp);
		fwrite(&pars.SaveTotal, sizeof(NUMERIC_TYPE), 1, check_fp);

		fwrite(&pars.xsz, sizeof(int), 1, check_fp);
		fwrite(&pars.ysz, sizeof(int), 1, check_fp);

		fwrite(H, sizeof(NUMERIC_TYPE), pars.xsz * pars.ysz, check_fp);
		fwrite(Qx, sizeof(NUMERIC_TYPE), (pars.xsz + 1) * (pars.ysz + 1), check_fp);
		fwrite(Qy, sizeof(NUMERIC_TYPE), (pars.xsz + 1) * (pars.ysz + 1), check_fp);
		fwrite(maxH, sizeof(NUMERIC_TYPE), pars.xsz * pars.ysz, check_fp);
		fwrite(maxHtm, sizeof(NUMERIC_TYPE), pars.xsz * pars.ysz, check_fp);
		fwrite(initHtm, sizeof(NUMERIC_TYPE), pars.xsz * pars.ysz, check_fp);
		if (checkv > 1) fwrite(totalHtm, sizeof(NUMERIC_TYPE), pars.xsz * pars.ysz, check_fp);

		//fwrite(&ChannelSegments->N_Channel_Segments,sizeof(int),1,check_fp);
		//fwrite(ChannelSegments,sizeof(ChannelSegmentType),ChannelSegments->N_Channel_Segments,check_fp);

//		fwrite(ChanMask, sizeof(int), pars.xsz * pars.ysz, check_fp);
//		fwrite(Arrptr->SegMask, sizeof(int), Parptr->xsz * Parptr->ysz, check_fp);

		fwrite(&Stats_Entry.mass.in, sizeof(NUMERIC_TYPE), 1, check_fp);
		fwrite(&Stats_Entry.mass.out, sizeof(NUMERIC_TYPE), 1, check_fp);
//		fwrite(&BCptr->QChanOut, sizeof(NUMERIC_TYPE), 1, check_fp);
//		fwrite(&Solverptr->Hds, sizeof(NUMERIC_TYPE), 1, check_fp);
//		fwrite(&BCptr->Qpoint_pos, sizeof(NUMERIC_TYPE), 1, check_fp);
//		fwrite(&BCptr->Qpoint_neg, sizeof(NUMERIC_TYPE), 1, check_fp);

		fwrite(&pars.dx, sizeof(NUMERIC_TYPE), 1, check_fp);
		fwrite(&pars.dy, sizeof(NUMERIC_TYPE), 1, check_fp);
		fwrite(&pars.dA, sizeof(NUMERIC_TYPE), 1, check_fp);

		fwrite(&pars.tlx, sizeof(NUMERIC_TYPE), 1, check_fp);
		fwrite(&pars.tly, sizeof(NUMERIC_TYPE), 1, check_fp);
		fwrite(&pars.blx, sizeof(NUMERIC_TYPE), 1, check_fp);
		fwrite(&pars.bly, sizeof(NUMERIC_TYPE), 1, check_fp);

		fwrite(&Stats_Entry.area, sizeof(NUMERIC_TYPE), 1, check_fp);
//		fwrite(&Solverptr->vol1, sizeof(NUMERIC_TYPE), 1, check_fp);
		fwrite(&Stats_Entry.volume, sizeof(NUMERIC_TYPE), 1, check_fp);
		fwrite(&Stats_Entry.discharge_error, sizeof(NUMERIC_TYPE), 1, check_fp);

		//if (checkv > 2) {
		//	fwrite(&Parptr->InfilTotalLoss, sizeof(NUMERIC_TYPE), 1, check_fp);
		//	fwrite(&Parptr->EvapTotalLoss, sizeof(NUMERIC_TYPE), 1, check_fp);
		//}

		fclose(check_fp);
		printf("Checkpointed at %.4" NUM_FMT" hours computation time\n", (solver.itrn_time_now / C(3600.0)));
	}

	return;

}