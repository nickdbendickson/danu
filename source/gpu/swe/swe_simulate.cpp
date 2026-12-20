// Danu (GPL-3.0), 2026-12-08 (FV1 added 2026-12-13): the host side of FV2, DG2 and FV1 on the
// shared-kernel devices. It follows lis::cuda::fv2::Simulation::run and
// lis::cuda::dg2::Simulation::run of LF 8.3 (cuda_fv2_simulate.cu,
// cuda_dg2_simulate.cu, which differ only in the DEM, the start slopes and
// update_flow_variables) step for step: the same input routines, the
// same kernel order, the same .mass, stage, snapshot and .max output (LF's own
// cuda/io, stats and sample code, which build without CUDA).
#include "swe_simulate.h"
#include "swe_device.h"
#include "fv2_dispatch.h"
#include "dg2_dispatch.h"
#include "../../cuda/io.h"
#include "../../cuda/stats.h"
#include "../../cuda/sample.h"
#include "../../cuda/ghostraster.h"
#include "../../rain/rain.h"
#include "../../rain/Rainfall_uniform.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

static_assert(DANU_SWE_FV2 == DSW_SCHEME_FV2 && DANU_SWE_DG2 == DSW_SCHEME_DG2
	&& DANU_SWE_FV1 == DSW_SCHEME_FV1, "scheme numbers");

namespace {

typedef NUMERIC_TYPE R;

struct VelocityField
{
	const R *H, *Q; R DepthThresh;
	R operator[](int idx) const { return (H[idx] > DepthThresh) ? Q[idx] / H[idx] : C(0.0); }
};

struct ElevationField
{
	const R *H, *DEM;
	R operator[](int idx) const { return DEM[idx] + H[idx]; }
};

// linear_interpolate of cuda_boundary.cu
R interpolate(const TimeSeries *ts, R t)
{
	const R *times = ts->time;
	const R *values = ts->value;
	if (t < times[0]) return values[0];
	for (int i = 1; i < ts->count; i++)
	{
		if (times[i - 1] <= t && times[i] > t)
		{
			R dt, a1, a2;
			dt = times[i] - times[i - 1];
			a1 = (t - times[i - 1]) / dt;
			a2 = C(1.0) - a1;
			return a1*values[i] + a2*values[i - 1];
		}
	}
	return values[ts->count - 1];
}

// the device the run asked for: DANU_SWE_BACKEND, else a GPU when the
// .par file has the cuda keyword, else none (FV1 and DG2 then run LF's own
// CPU scheme; there is no CPU FV2, so lisflood.cpp stops an FV2 run)
danu::swe::Device *pick_device(States &states, int verbose, std::string &why)
{
	const char *env = getenv("DANU_SWE_BACKEND");
	std::string want = env ? env : "";
	// nothing was asked for: say nothing here. FV1 and DG2 drop to LF's own CPU
	// scheme; an FV2 run is stopped by lisflood.cpp, which prints the reason.
	if (want.empty() && states.cuda != ON) return NULL;
	if (want == "cpu") return danu::swe::make_cpu_device(verbose);
	danu::swe::Device *d = NULL;
#ifdef METAL_ENABLED
	if (want.empty() || want == "metal") d = danu::swe::make_metal_device(verbose);
	if (d) return d;
#endif
#ifdef OPENCL_ENABLED
	if (want.empty() || want == "opencl") d = danu::swe::make_opencl_device(verbose);
	if (d) return d;
#endif
	why = "no GPU back end could start";
	if (!want.empty() && want != "metal" && want != "opencl") why = "DANU_SWE_BACKEND=" + want + " is not cpu, opencl or metal";
	return NULL;
}

} // namespace

// a DG2 slope file (dg2::Topography::load_slope, initialise_H_slope)
static void load_slope(const char *base, const char *suffix, std::vector<NUMERIC_TYPE> &a,
	Geometry &geometry, int pitch, int offset, int verbose, const char *what)
{
	std::string fn = std::string(base) + suffix;
	FILE *file = fopen_or_die(fn.c_str(), "rb", what, verbose);
	Geometry g;
	NUMERIC_TYPE ndv;
	lis::AsciiRaster::read_header(file, g, ndv);
	lis::AsciiRaster::match_cell_dimensions_or_die(geometry, g, "dg2::Topography::load");
	lis::AsciiRaster::read(file, a.data(), geometry, pitch, offset);
	fclose(file);
}

bool danu_swe_run(int scheme, Fnames &filenames, States &states, Pars &pars, Solver &solver, int verbose)
{
	using namespace danu::swe;
	std::string why;
	const bool dg2 = (scheme == DSW_SCHEME_DG2);
	const bool fv1 = (scheme == DSW_SCHEME_FV1);
	const char *SN = dg2 ? "DG2" : fv1 ? "FV1" : "FV2";
	// what follows when the devices decline: FV1 and DG2 drop to LF's own CPU
	// scheme, FV2 has none (source/swe/ holds fv1 and dg2 only)
	const char *FB = dg2 ? "running LF's CPU DG2" : fv1 ? "running LF's CPU FV1"
		: "FV2 has no CPU scheme";
#ifdef METAL_ENABLED
	// 8.3's own Metal FV1 runs on the Apple GPU unless a Danu device is named
	if (fv1 && !getenv("DANU_SWE_BACKEND")) return false;
#endif
	// Rain on the devices: a NetCDF rain grid (FV1, FV2, DG2, as in 8.3's CUDA
	// solvers) or, for FV1 only, one uniform rate from a time series.
	const bool grid_rain = (strlen(filenames.dynamicrainfilename) > 0);
	const bool uniform_rain = (states.rainfall == ON && fv1);
	const char *no_rain = NULL;
	if (states.rainfallmask == ON) no_rain = "distributed rainfall masks are";
	else if (states.rainfall == ON && !fv1) no_rain = "uniform rainfall is";
#if _NETCDF != 1
	else if (grid_rain) no_rain = "dynamic rainfall (this build has no NetCDF) is";
#endif
	if (no_rain)
	{
		if (states.cuda == ON || getenv("DANU_SWE_BACKEND"))
			printf("Danu %s: %s not on the Danu devices; %s\n", SN, no_rain, FB);
		return false;
	}
	if (states.checkpoint == ON)
	{
		if (states.cuda == ON || getenv("DANU_SWE_BACKEND"))
			printf("Danu %s: checkpointing is not on the Danu devices; %s\n", SN, FB);
		return false;
	}
	// options 8.3's CUDA solvers (and so the devices) do not implement: say so
	{
		std::string ignored;
		const struct { int on; const char *name; } opts[] = {
			{ states.SGC == ON, "sub-grid channels" }, { states.porosity == ON, "porosity" },
			{ states.weirs == ON, "weirs" }, { states.ChannelPresent == ON, "1D channels" },
			{ states.calc_infiltration == ON, "infiltration" }, { states.calc_evap == ON, "evaporation" },
			{ states.DamMode == ON, "dams" }, { states.latlong == ON, "lat-long grids" },
			{ states.routing == ON, "rainfall routing" }, { states.Roe == ON, "the Roe solver" } };
		for (size_t k = 0; k < sizeof opts / sizeof opts[0]; k++)
			if (opts[k].on) { if (!ignored.empty()) ignored += ", "; ignored += opts[k].name; }
		if (!ignored.empty() && (states.cuda == ON || getenv("DANU_SWE_BACKEND")))
			printf("Danu %s: WARNING: ignoring %s: the device solver does not implement it (nor do 8.3's CUDA solvers)\n",
				SN, ignored.c_str());
	}
	Device *dev = pick_device(states, verbose, why);
	if (!dev)
	{
		if (!why.empty()) printf("Danu %s: %s; %s\n", SN, why.c_str(), FB);
		return false;
	}
	printf("Danu %s on %s\n", SN, dev->name());

	// Topography (cuda_fv2_dem.cu): the DEM with a ghost ring, nodata
	// replaced, the ring clamped to its neighbours
	Geometry geometry;
	FILE *dem_file = fopen_or_die(filenames.demfilename, "rb", "Loading DEM\n", verbose);
	R original_no_data_value = C(0.0);
	lis::AsciiRaster::read_header(dem_file, geometry, original_no_data_value);
	const int pitch = lis::GhostRaster::pitch(geometry);
	const int offset = lis::GhostRaster::offset(geometry);
	const int xsz = geometry.xsz, ysz = geometry.ysz;
	// 64-bit so DSW_X*n plane offsets and the 9*n / 8*n device-buffer sizes below
	// do not overflow int at ~2.4e8 cells (Danu 2026-12-15).
	const long long n = lis::GhostRaster::elements(geometry);
	std::vector<R> DEM(n, C(0.0));
	lis::AsciiRaster::read(dem_file, DEM.data(), geometry, pitch, offset);
	lis::AsciiRaster::replace_no_data(DEM.data(), geometry, pitch, offset,
		original_no_data_value, pars.nodata_elevation);
	fclose(dem_file);
	std::vector<R> DEM1x, DEM1y;
	if (dg2)
	{
		// dg2::Topography: the slope files, zero slopes on the edge cells
		DEM1x.assign(n, C(0.0)); DEM1y.assign(n, C(0.0));
		load_slope(filenames.demfilename, "1x", DEM1x, geometry, pitch, offset, verbose, "Loading DEM slopes\n");
		load_slope(filenames.demfilename, "1y", DEM1y, geometry, pitch, offset, verbose, "Loading DEM slopes\n");
		for (int j = 1; j < ysz + 1; j++)
		{
			DEM1x[j*pitch + 1] = C(0.0); DEM1y[j*pitch + 1] = C(0.0);
			DEM1x[j*pitch + xsz] = C(0.0); DEM1y[j*pitch + xsz] = C(0.0);
		}
		for (int i = 1; i < xsz + 1; i++)
		{
			DEM1y[1*pitch + i] = C(0.0); DEM1x[1*pitch + i] = C(0.0);
			DEM1y[ysz*pitch + i] = C(0.0); DEM1x[ysz*pitch + i] = C(0.0);
		}
	}
	for (int j = 1; j < ysz + 1; j++)
	{
		DEM[j*pitch + 0] = DEM[j*pitch + 1];
		DEM[j*pitch + xsz + 1] = DEM[j*pitch + xsz];
	}
	for (int i = 1; i < xsz + 1; i++)
	{
		DEM[0*pitch + i] = DEM[1*pitch + i];
		DEM[(ysz + 1)*pitch + i] = DEM[ysz*pitch + i];
	}
	pars.xsz = geometry.xsz; pars.ysz = geometry.ysz;
	pars.blx = geometry.blx; pars.bly = geometry.bly; pars.tly = geometry.tly;
	pars.dx = geometry.dx; pars.dy = geometry.dy;

	DswParams P;
	memset(&P, 0, sizeof P);
	P.xsz = xsz; P.ysz = ysz; P.pitch = pitch; P.n = n;
	P.nbc = 2*(xsz + ysz);
	P.dx = geometry.dx; P.dy = geometry.dy;
	P.g = solver.g; P.manning = pars.FPn;
	P.DepthThresh = solver.DepthThresh; P.SpeedThresh = solver.SpeedThresh;
	P.cfl = solver.cfl; P.max_dt = solver.InitTstep;
	P.nodata_elevation = pars.nodata_elevation;
	P.KrivodonovaThresh = solver.krivodonova_threshold;
	P.drain = pars.drain_nodata ? 1 : 0;
	P.scheme = scheme;

	// Zstar_x / Zstar_y (initialise_Zstar_x/_y)
	std::vector<R> Zx(n, C(0.0)), Zy(n, C(0.0));
	for (int j = 1; j < ysz + 1; j++)
		for (int i = 0; i < xsz + 1; i++)
		{
			if (dg2) dsw_dg2_zstar_x(i, j, P, DEM.data(), DEM1x.data(), Zx.data());
			else dsw_fv2_zstar_x(i, j, P, DEM.data(), Zx.data());
		}
	for (int j = 0; j < ysz + 1; j++)
		for (int i = 1; i < xsz + 1; i++)
		{
			if (dg2) dsw_dg2_zstar_y(i, j, P, DEM.data(), DEM1y.data(), Zy.data());
			else dsw_fv2_zstar_y(i, j, P, DEM.data(), Zy.data());
		}

	// initial state (initialise_H, initialise_discharge)
	std::vector<R> H(n, C(0.0)), HU(n, C(0.0)), HV(n, C(0.0)), H1x, H1y;
	if (states.startfile == ON)
	{
		lis::StartFile::load(filenames.startfilename, H.data(), geometry, pitch, offset, verbose);
		if (states.startelev == ON)
			lis::StartFile::subtract_dem(H.data(), DEM.data(), geometry, pitch, offset);
		if (dg2)
		{
			// dg2 initialise_H_slope (StartFile::load of <startfile>1x / 1y)
			H1x.assign(n, C(0.0)); H1y.assign(n, C(0.0));
			std::string f1x = std::string(filenames.startfilename) + "1x";
			std::string f1y = std::string(filenames.startfilename) + "1y";
			lis::StartFile::load(f1x.c_str(), H1x.data(), geometry, pitch, offset, verbose);
			lis::StartFile::load(f1y.c_str(), H1y.data(), geometry, pitch, offset, verbose);
		}
	}
	if (states.startq2d == ON)
	{
		std::string hu = std::string(filenames.startfilename) + ".Qx";
		std::string hv = std::string(filenames.startfilename) + ".Qy";
		lis::StartFile::load(hu.c_str(), HU.data(), geometry, pitch, offset, verbose);
		lis::StartFile::load(hv.c_str(), HV.data(), geometry, pitch, offset, verbose);
	}

	// Manning's n file (initialise_manning)
	std::vector<R> manning;
	if (strlen(filenames.nfilename) > 0)
	{
		manning.assign(n, C(0.0));
		FILE *file = fopen_or_die(filenames.nfilename, "rb", "Loading manningfile\n", verbose);
		Geometry mg;
		R ndv;
		lis::AsciiRaster::read_header(file, mg, ndv);
		lis::AsciiRaster::match_cell_dimensions_or_die(geometry, mg, "initialise_manning");
		lis::AsciiRaster::read(file, manning.data(), geometry, pitch, offset);
		fclose(file);
		P.has_manning = 1;
	}
	const bool friction = (P.manning > C(0.0)) || P.has_manning;

	// boundaries (load_boundaries, Boundary::initialise)
	BoundCs boundCs;
	LoadBCs(&filenames, &states, &pars, &boundCs, verbose);
	LoadBCVar(&filenames, &states, &pars, &boundCs, nullptr, nullptr, nullptr, verbose);
	const int nbcs = boundCs.numBCs > P.nbc ? boundCs.numBCs : P.nbc;
	std::vector<int> bct(nbcs, 0);
	std::vector<R> bcv(nbcs, C(0.0));
	bool bc_var = false;
	for (int k = 0; k < boundCs.numBCs; k++)
	{
		bct[k] = (int)boundCs.BC_Ident[k];
		bcv[k] = boundCs.BC_Val[k];
		if (bct[k] == DSW_HVAR3 || bct[k] == DSW_QVAR5) bc_var = true;
	}
	const int nps = boundCs.numPS > 0 ? boundCs.numPS : 0;
	P.nps = nps;
	std::vector<int> psidx(nps > 0 ? nps : 1, 0), pst(nps > 0 ? nps : 1, 0);
	std::vector<R> psv(nps > 0 ? nps : 1, C(0.0));
	bool ps_var = false;
	for (int k = 0; k < nps; k++)
	{
		psidx[k] = boundCs.ypi[k]*pitch + boundCs.xpi[k] + offset;
		pst[k] = (int)boundCs.PS_Ident[k];
		psv[k] = boundCs.PS_Val[k];
		if (pst[k] == DSW_HVAR3 || pst[k] == DSW_QVAR5) ps_var = true;
	}

	// rain (cuda_fv2_simulate.cu: DynamicRain; cuda_fv1_simulate.cu adds a
	// uniform rate)
	DynamicRain<> rain(filenames.dynamicrainfilename, verbose);
	Rainfall_uniform rainfall_uniform(C(0.0));
	const int rain_cells = rain.enabled() ? rain.geometry().xsz * rain.geometry().ysz : 0;
	P.tly = geometry.tly;
	if (rain.enabled())
	{
		P.rain_xsz = rain.geometry().xsz; P.rain_ysz = rain.geometry().ysz;
		P.rain_dx = rain.geometry().dx; P.rain_dy = rain.geometry().dy;
		P.rain_tly = rain.geometry().tly;
	}

	// device buffers
	const size_t F = sizeof(R);
	const int nseg = (n + DSW_SEG - 1) / DSW_SEG;
	bool ok = true;
	ok = ok && dev->alloc(B_DEM, n*F) && dev->alloc(B_ZX, n*F) && dev->alloc(B_ZY, n*F);
	ok = ok && dev->alloc(B_MAN, (P.has_manning ? n : 1)*F);
	ok = ok && dev->alloc(B_BCT, nbcs*sizeof(int)) && dev->alloc(B_BCV, nbcs*F);
	ok = ok && dev->alloc(B_U1, 9*n*F) && dev->alloc(B_UX, 9*n*F) && dev->alloc(B_UINT, 9*n*F);
	ok = ok && dev->alloc(B_OUTDUMMY, F) && dev->alloc(B_F, (fv1 ? 5 : 3)*n*F);
	ok = ok && dev->alloc(B_MIN, nbcs*F) && dev->alloc(B_MOUT, nbcs*F);
	ok = ok && dev->alloc(B_CIN, nbcs*F) && dev->alloc(B_COUT, nbcs*F);
	ok = ok && dev->alloc(B_PSIDX, psidx.size()*sizeof(int)) && dev->alloc(B_PST, pst.size()*sizeof(int));
	ok = ok && dev->alloc(B_PSV, psv.size()*F);
	ok = ok && dev->alloc(B_PSCIN, psv.size()*F) && dev->alloc(B_PSCOUT, psv.size()*F);
	ok = ok && dev->alloc(B_DINST, (P.drain ? n : 1)*F) && dev->alloc(B_DCUM, (P.drain ? n : 1)*F);
	ok = ok && dev->alloc(B_MAXH, n*F) && dev->alloc(B_SEG, nseg*F);
	ok = ok && dev->alloc(B_DEM1X, (dg2 ? n : 1)*F) && dev->alloc(B_DEM1Y, (dg2 ? n : 1)*F);
	ok = ok && dev->alloc(B_SLOPES, (dg2 ? 8*n : 1)*F) && dev->alloc(B_HMAX, F);
	ok = ok && dev->alloc(B_RAIN, (rain_cells > 0 ? rain_cells : 1)*F);
	if (!ok)
	{
		printf("Danu %s: could not allocate the device buffers\n", SN);
		exit(1);
	}
	dev->host_begin();
	memcpy(dev->ptr(B_DEM), DEM.data(), n*F);
	memcpy(dev->ptr(B_ZX), Zx.data(), n*F);
	memcpy(dev->ptr(B_ZY), Zy.data(), n*F);
	if (P.has_manning) memcpy(dev->ptr(B_MAN), manning.data(), n*F);
	memcpy(dev->ptr(B_BCT), bct.data(), nbcs*sizeof(int));
	memcpy(dev->ptr(B_BCV), bcv.data(), nbcs*F);
	{
		R *U1 = (R *)dev->ptr(B_U1);
		memcpy(U1 + DSW_H*n, H.data(), n*F);
		memcpy(U1 + DSW_HU*n, HU.data(), n*F);
		memcpy(U1 + DSW_HV*n, HV.data(), n*F);
		if (!H1x.empty())
		{
			memcpy(U1 + DSW_H1X*n, H1x.data(), n*F);
			memcpy(U1 + DSW_H1Y*n, H1y.data(), n*F);
		}
	}
	if (dg2)
	{
		memcpy(dev->ptr(B_DEM1X), DEM1x.data(), n*F);
		memcpy(dev->ptr(B_DEM1Y), DEM1y.data(), n*F);
	}
	memcpy(dev->ptr(B_PSIDX), psidx.data(), psidx.size()*sizeof(int));
	memcpy(dev->ptr(B_PST), pst.data(), pst.size()*sizeof(int));
	memcpy(dev->ptr(B_PSV), psv.data(), psv.size()*F);
	dev->host_end();

	// grid of each kernel
	const int gmax = xsz > ysz ? xsz : ysz;
	auto run = [&](int kid, int u, int a, int b, int out) {
		P.kid = kid;
		int gx = xsz, gy = ysz;
		switch (kid)
		{
		case DSW_K_PS: gx = 1; gy = 1; break;
		case DSW_K_GHOST: gx = gmax; gy = 1; break;
		case DSW_K_FACE_X: gx = xsz + 1; break;
		case DSW_K_FACE_Y: gy = ysz + 1; break;
		case DSW_K_ACCUM: gx = P.drain ? (n > nbcs ? n : nbcs) : nbcs; gy = 1; break;
		case DSW_K_DTSEG: gx = nseg; gy = 1; break;
		case DSW_K_ZERO_GHOST: gx = pitch > ysz + 2 ? pitch : ysz + 2; gy = 1; break;
		case DSW_K_COPY_SLOPES: gx = pitch; gy = ysz + 2; break;
		case DSW_K_HMAX_SEG: gx = nseg; gy = 1; break;
		case DSW_K_HMAX_FIN: gx = 1; gy = 1; break;
		case DSW_K_ZERO_PERIM: gx = gmax; gy = 1; break;
		default: break;
		}
		if (gx <= 0) return;
		dev->run(P, gx, gy, u, a, b, out);
	};
	auto run1 = [&](int kid, int u) { run(kid, u, u, u, u); };
	// slope limiting before each stage; DG2 then zeroes the edge slopes
	auto limit = [&](int u) {
		if (dg2)
		{
			if (pars.limit_slopes)
			{
				run1(DSW_K_COPY_SLOPES, u);
				run1(DSW_K_LIMIT, u);
			}
			run1(DSW_K_ZERO_PERIM, u);
		}
		else if (pars.limit_slopes) run1(DSW_K_LIMIT, u);
	};

	// time step (DynamicTimestep): adaptive starts at 0 (cuda::dt is zero
	// until the first update), fixed is InitTstep throughout
	const bool adaptive = (states.adaptive_ts == ON);
	R dt = adaptive ? C(0.0) : solver.InitTstep;
	solver.MinTstep = solver.InitTstep;
	std::vector<R> seg(nseg);

	lis::Stats stats(filenames.resrootname, pars.MassInt, pars.MassTotal, states.checkpoint, solver.t);
	stats.write_header(solver.t);
	R previous_volume = C(0.0);
	R cumulative_time = C(0.0);

	// stage and gauge files (Sampler)
	lis::SamplePoints sample_points;
	memset(&sample_points, 0, sizeof sample_points);
	lis::StageFile stage_file(sample_points);
	lis::GaugeFile gauge_file(sample_points);
	lis::SampleBuffer sample_buf;
	memset(&sample_buf, 0, sizeof sample_buf);
	bool sampling = false, write_speed = false;
	int sample_buf_idx = 0;
	if (states.save_stages == ON)
	{
		lis::Sample::initialise(sample_points, filenames.stagefilename, geometry, pitch, offset, verbose);
		// One row per mass interval, written as soon as it is sampled, as 8.3's
		// CUDA Sampler does (DEFAULT_SAMPLE_BUFFER_SIZE = 1 in cuda_sample.cuh;
		// the CPU solver also flushes the .stage file at every interval). The
		// buffer used to hold `count` rows, so a stage file declaring 0 points
		// got a 1-element time buffer that the flush test (idx == size == 0)
		// never emptied, and every mass interval after the first wrote past it
		// (Danu 2026-12-20, #52).
		const int cnt = sample_points.count;
		sample_buf.size = 1;
		sample_buf.time = (R *)calloc(1, F);
		sample_buf.H = (R *)calloc(cnt > 0 ? cnt : 1, F);
		sample_buf.speed = (R *)calloc(cnt > 0 ? cnt : 1, F);
		sampling = true;
		stage_file.open(filenames.resrootname, states.checkpoint, solver.t);
		stage_file.write_header(DEM.data(), filenames.stagefilename, states.checkpoint, solver.t);
		if (states.voutput_stage == ON)
		{
			gauge_file.open(filenames.resrootname, states.checkpoint, solver.t);
			write_speed = true;
			gauge_file.write_header(DEM.data(), filenames.gaugefilename, solver.t);
		}
	}

	// snapshots
	R snap_next = pars.SaveTotal;
	int snap_counter = pars.SaveNo;
	std::vector<R> sH(n), sHU(n), sHV(n);

	// the flow buffer the step starts from; FV1 writes its result to the other
	int cur = B_U1, oth = B_UINT;

	time_t loop_start;
	time(&loop_start);

	while (solver.t < solver.Sim_Time)
	{
		// update_time_series
		if (bc_var)
		{
			for (int k = 0; k < boundCs.numBCs; k++)
				if (bct[k] == DSW_HVAR3 || bct[k] == DSW_QVAR5)
					bcv[k] = interpolate(boundCs.BC_TimeSeries[k], solver.t);
			dev->write(B_BCV, bcv.data(), nbcs*F);
		}
		if (ps_var)
		{
			for (int k = 0; k < nps; k++)
				if (pst[k] == DSW_HVAR3 || pst[k] == DSW_QVAR5)
					psv[k] = interpolate(boundCs.PS_TimeSeries[k], solver.t);
			dev->write(B_PSV, psv.data(), psv.size()*F);
		}
		// point sources with the previous step's dt, then accumulate_mass
		P.dt = dt;
		if (rain.enabled())
		{
			rain.update_time(solver.t);
			dev->write(B_RAIN, rain.data(), rain_cells*F);
			P.rain_mode = 1;
			run1(DSW_K_RAIN, cur);
		}
		if (uniform_rain)
		{
			rainfall_uniform.update_rainfall(filenames.rainfilename, solver.t);
			P.rain_mode = 2;
			P.rain_rate = rainfall_uniform.value;
			run1(DSW_K_RAIN, cur);
		}
		if (nps > 0) run1(DSW_K_PS, cur);
		cumulative_time += dt;

		run1(DSW_K_GHOST, cur);
		if (adaptive)
		{
			run1(DSW_K_DTSEG, cur);
			dev->read(B_SEG, seg.data(), nseg*F);
			R m = seg[0];
			for (int k = 1; k < nseg; k++) m = FMIN(m, seg[k]);
			dt = m;
		}
		solver.MinTstep = FMIN(solver.MinTstep, dt);
		if (verbose) printf("t=%f\tdt=%f\n", solver.t, dt);
		solver.t += dt;
		solver.itCount++;
		P.dt = dt;

		if (fv1)
		{
			// cuda::fv1::Solver::update_flow_variables: friction, then both
			// sweeps from the old state, the second adding to the first's
			if (friction)
			{
				run1(DSW_K_FRICTION, cur);
				run1(DSW_K_GHOST, cur);
			}
			P.stage = 1;
			run1(DSW_K_FACE_X, cur);
			run(DSW_K_CELL_X, cur, cur, cur, B_UX);
			run1(DSW_K_FACE_Y, cur);
			run(DSW_K_CELL_Y, cur, B_UX, B_UX, oth);
			int t = cur; cur = oth; oth = t;
		}
		else
		{
			// Solver::update_flow_variables (fv2 and dg2)
			if (friction) run1(DSW_K_FRICTION, cur);
			if (dg2 && pars.limit_slopes)
			{
				run1(DSW_K_HMAX_SEG, cur);
				run1(DSW_K_HMAX_FIN, cur);
			}
			run1(DSW_K_GHOST, cur);
			limit(cur);
			P.stage = 1;
			run1(DSW_K_FACE_X, cur);
			P.kind = 1; run(DSW_K_CELL_X, cur, cur, cur, B_UX);
			run1(DSW_K_FACE_Y, cur);
			P.kind = 2; run(DSW_K_CELL_Y, cur, B_UX, B_UX, B_UINT);
			run1(DSW_K_ZERO_DIS, B_UINT);

			run1(DSW_K_GHOST, B_UINT);
			limit(B_UINT);
			P.stage = 2;
			run1(DSW_K_FACE_X, B_UINT);
			P.kind = 3; run(DSW_K_CELL_X, B_UINT, cur, B_UINT, B_UX);
			run1(DSW_K_FACE_Y, B_UINT);
			P.kind = 4; run(DSW_K_CELL_Y, B_UINT, B_UX, B_UX, cur);
			run1(DSW_K_ZERO_DIS, cur);
		}

		if (P.drain) run1(DSW_K_DRAIN, cur);
		run1(DSW_K_ACCUM, cur);
		cumulative_time += dt;
		run1(DSW_K_MAXH, cur);

		if (stats.need_to_write(solver.t))
		{
			dev->host_begin();
			R *U1 = (R *)dev->ptr(cur);
			if (sampling)
			{
				// sample (cuda_sample.cu)
				const int cnt = sample_points.count;
				sample_buf.time[sample_buf_idx] = solver.t;
				for (int i = 0; i < cnt; i++)
				{
					int bo = sample_buf_idx*cnt;
					if (sample_points.inside_domain[i])
					{
						int idx = sample_points.idx[i];
						R Hval = U1[DSW_H*n + idx];
						sample_buf.H[bo + i] = Hval;
						if (Hval > solver.DepthThresh)
						{
							R HUval = U1[DSW_HU*n + idx];
							R HVval = U1[DSW_HV*n + idx];
							R speed = SQRT(HUval/Hval * HUval/Hval + HVval/Hval * HVval/Hval);
							sample_buf.speed[bo + i] = speed;
						}
					}
				}
				sample_buf_idx++;
			}
			dev->host_end();
			run1(DSW_K_ZERO_GHOST, cur);
			dev->host_begin();
			U1 = (R *)dev->ptr(cur);
			// StatsCollector::create_entry
			const R *Hp = U1 + DSW_H*n;
			R vol = C(0.0);
			int wet = 0;
			for (int p = 0; p < n; p++)
			{
				vol += Hp[p];
				if (Hp[p] >= solver.DepthThresh) wet++;
			}
			R current_volume = vol * geometry.dx * geometry.dy;
			R volume_change = current_volume - previous_volume;
			previous_volume = current_volume;
			R *mfin = (R *)dev->ptr(B_MIN), *mfout = (R *)dev->ptr(B_MOUT);
			R *cin = (R *)dev->ptr(B_CIN), *cout = (R *)dev->ptr(B_COUT);
			R *pscin = (R *)dev->ptr(B_PSCIN), *pscout = (R *)dev->ptr(B_PSCOUT);
			R *dinst = (R *)dev->ptr(B_DINST), *dcum = (R *)dev->ptr(B_DCUM);
			lis::MassStats inst = {C(0.0), C(0.0)}, cum = {C(0.0), C(0.0)};
			for (int k = 0; k < nbcs; k++)
			{
				inst.in += mfin[k]; inst.out += mfout[k];
				cum.in += cin[k]; cum.out += cout[k];
				cin[k] = C(0.0); cout[k] = C(0.0);
			}
			for (int k = 0; k < nps; k++)
			{
				cum.in += pscin[k]; cum.out += pscout[k];
				pscin[k] = C(0.0); pscout[k] = C(0.0);
			}
			if (P.drain)
				for (int p = 0; p < n; p++)
				{
					inst.out += dinst[p]; cum.out += dcum[p]; dcum[p] = C(0.0);
				}
			R net_source_flux = cum.in - cum.out;
			lis::StatsEntry e;
			e.t = solver.t; e.dt = dt; e.iteration = solver.itCount; e.min_dt = solver.MinTstep;
			e.area = wet * geometry.dx * geometry.dy;
			e.volume = current_volume;
			e.mass = inst;
			e.volume_error = net_source_flux - volume_change;
			e.discharge_error = (net_source_flux - volume_change) / cumulative_time;
			cumulative_time = C(0.0);
			stats.write(e);
			if (sampling && sample_buf_idx == sample_buf.size)
			{
				stage_file.write(sample_buf, sample_buf_idx);
				if (write_speed) gauge_file.write(sample_buf, sample_buf_idx);
				sample_buf_idx = 0;
			}
			dev->host_end();
		}

		if (solver.t >= snap_next)
		{
			dev->host_begin();
			const R *U1 = (const R *)dev->ptr(cur);
			memcpy(sH.data(), U1 + DSW_H*n, n*F);
			memcpy(sHU.data(), U1 + DSW_HU*n, n*F);
			memcpy(sHV.data(), U1 + DSW_HV*n, n*F);
			dev->host_end();
			if (verbose) printf("Writing snapshot at t=%f\n", solver.t);
			const char *root = filenames.resrootname;
			const int prec = pars.output_precision;
			lis::Snapshot::write(sH.data(), geometry, pitch, offset, root, snap_counter, ".wd",
				verbose, 0, states.call_gzip, prec);
			if (states.save_elev == ON)
			{
				ElevationField ef = {sH.data(), DEM.data()};
				lis::Snapshot::write(ef, geometry, pitch, offset, root, snap_counter, ".elev",
					verbose, 0, states.call_gzip, prec);
			}
			if (states.save_Qs == ON)
			{
				lis::Snapshot::write(sHU.data(), geometry, pitch, offset, root, snap_counter, ".Qx",
					verbose, 0, states.call_gzip, prec);
				lis::Snapshot::write(sHV.data(), geometry, pitch, offset, root, snap_counter, ".Qy",
					verbose, 0, states.call_gzip, prec);
			}
			if (states.voutput == ON)
			{
				VelocityField vx = {sH.data(), sHU.data(), solver.DepthThresh};
				VelocityField vy = {sH.data(), sHV.data(), solver.DepthThresh};
				lis::Snapshot::write(vx, geometry, pitch, offset, root, snap_counter, ".Vx",
					verbose, 0, states.call_gzip, prec);
				lis::Snapshot::write(vy, geometry, pitch, offset, root, snap_counter, ".Vy",
					verbose, 0, states.call_gzip, prec);
			}
			snap_next += pars.SaveInt;
			snap_counter++;
		}
	}

	time_t loop_end;
	time(&loop_end);
	R seconds = difftime(loop_end, loop_start);
	printf("loop time %lf\n", (double)seconds);

	if (sampling)
	{
		stage_file.write(sample_buf, sample_buf_idx);
		if (write_speed) gauge_file.write(sample_buf, sample_buf_idx);
	}

	// MaxField::write
	{
		dev->host_begin();
		std::vector<R> mx((const R *)dev->ptr(B_MAXH), (const R *)dev->ptr(B_MAXH) + n);
		dev->host_end();
		std::string fn = std::string(filenames.resrootname) + ".max";
		FILE *file = fopen_or_die(fn.c_str(), "wb");
		lis::AsciiRaster::write(file, mx.data(), geometry, pitch, offset, NULLVAL, 0, pars.output_precision);
		fclose(file);
	}
	if (sampling)
	{
		// release the sample points (Sample::initialise new[]) and the stage/gauge
		// buffers (calloc above) (Danu 2026-12-15).
		lis::Sample::free(sample_points);
		free(sample_buf.time); free(sample_buf.H); free(sample_buf.speed);
	}
	delete dev;
	return true;
}
