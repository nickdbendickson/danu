// Danu (GPL-3.0), 2026-12-08: the CPU device for the shallow-water kernels:
// the same kernel bodies as the GPUs, in OpenMP loops.
#include "swe_device.h"
#include "fv2_dispatch.h"
#include "dg2_dispatch.h"
#include <cstdlib>
#include <cstring>

namespace danu {
namespace swe {
namespace {

// below this many threads a kernel runs serially: starting the OpenMP team
// costs more than it saves on small grids
const int kParallelMin = 16384;

class CpuDevice : public Device
{
	void *buf[B_COUNT];
	int verbose;
public:
	CpuDevice(int v) : verbose(v) { for (int k = 0; k < B_COUNT; k++) buf[k] = NULL; }
	~CpuDevice() { for (int k = 0; k < B_COUNT; k++) free(buf[k]); }
	const char *name() const { return "CPU"; }
	bool alloc(int slot, size_t bytes)
	{
		free(buf[slot]);
		buf[slot] = calloc(bytes > 0 ? bytes : 1, 1);
		return buf[slot] != NULL;
	}
	void *ptr(int slot) { return buf[slot]; }
	void run(const DswParams &P, int gx, int gy, int u, int a, int b, int out)
	{
		typedef NUMERIC_TYPE R;
		R *DEM = (R *)buf[B_DEM], *Zx = (R *)buf[B_ZX], *Zy = (R *)buf[B_ZY];
		R *man = (R *)buf[B_MAN], *bcv = (R *)buf[B_BCV];
		int *bct = (int *)buf[B_BCT];
		R *U = (R *)buf[u], *A = (R *)buf[a], *B = (R *)buf[b], *OUT = (R *)buf[out];
		R *F = (R *)buf[B_F], *mfin = (R *)buf[B_MIN], *mfout = (R *)buf[B_MOUT];
		R *cin = (R *)buf[B_CIN], *cout = (R *)buf[B_COUT];
		int *psidx = (int *)buf[B_PSIDX], *pst = (int *)buf[B_PST];
		R *psv = (R *)buf[B_PSV], *pscin = (R *)buf[B_PSCIN], *pscout = (R *)buf[B_PSCOUT];
		R *dinst = (R *)buf[B_DINST], *dcum = (R *)buf[B_DCUM];
		R *maxH = (R *)buf[B_MAXH], *seg = (R *)buf[B_SEG];
		R *Z1x = (R *)buf[B_DEM1X], *Z1y = (R *)buf[B_DEM1Y];
		R *S = (R *)buf[B_SLOPES], *hmax = (R *)buf[B_HMAX];
		const bool dg2 = (P.scheme == DSW_SCHEME_DG2);
#define DSW_CALL(X, Y) do { if (dg2) dsw_dg2_dispatch(X, Y, P, DEM, Zx, Zy, man, bct, bcv, U, A, B, OUT, F, \
	mfin, mfout, cin, cout, psidx, pst, psv, pscin, pscout, dinst, dcum, maxH, seg, Z1x, Z1y, S, hmax); \
	else dsw_fv2_dispatch(X, Y, P, DEM, Zx, Zy, man, bct, bcv, U, A, B, OUT, F, \
	mfin, mfout, cin, cout, psidx, pst, psv, pscin, pscout, dinst, dcum, maxH, seg); } while (0)
		if (gy <= 1)
		{
			// one-dimensional kernels: point sources, ghosts, sums; the point
			// sources run in order, as two sources may share a cell
			if (P.kid == DSW_K_PS)
			{
				for (int x = 0; x < gx; x++)
					DSW_CALL(x, 0);
				return;
			}
#pragma omp parallel for schedule(static) if (gx >= kParallelMin)
			for (int x = 0; x < gx; x++)
				DSW_CALL(x, 0);
			return;
		}
#pragma omp parallel for schedule(static) if ((long)gx * gy >= kParallelMin)
		for (int y = 0; y < gy; y++)
			for (int x = 0; x < gx; x++)
				DSW_CALL(x, y);
	}
	void host_begin() {}
	void host_end() {}
	void read(int slot, void *dst, size_t bytes) { memcpy(dst, buf[slot], bytes); }
	void write(int slot, const void *src, size_t bytes) { memcpy(buf[slot], src, bytes); }
};

} // namespace

Device *make_cpu_device(int verbose) { return new CpuDevice(verbose); }

} // namespace swe
} // namespace danu
