# Benchmarks

Wall time of whole `lisflood` runs (start-up, input and output included),
from `tests/bench.py`. Mcell-steps/s is cells x time steps / fastest time. Read
the caveats before comparing numbers.

## Apple M2 Pro, 12 cores, macOS 26.7 (Metal), 2026-12-14

Built by the no-Homebrew Mac kit: single precision, **no OpenMP, so the CPU
solvers run on one thread**; no NetCDF. T05 is the 25-blocks case, 322,200
cells. "metal" is Metal for FV2, DG2 and ACC and 8.3's own Metal FV1 for FV1;
"devmetal" is Danu's Metal FV1; "devcpu" is the Danu CPU device (8.3's CPU FV2
solver collapses its time step on the hump cases, so it is not the baseline).

### T05, 322,200 cells (Mcell-steps/s; seconds in brackets)

| solver | CPU, 1 thread, best of 3 runs | Metal (s) | Metal / best CPU |
|---|---|---|---|
| FV1 | 81 (12.5 s) | 316-322 (3.15 s); Danu's Metal FV1 3.19 s | 4.0x |
| FV2 | 29 (53 s, devcpu) | 194-206 (7.5-7.9 s) | 6.7x |
| DG2 | 17 (199 s) | 170-174 (18.9-19.4 s) | 10.4x |
| ACC | 90 (6.1 s) | 214-217 (2.5 s) | 2.4x |

The Metal times agree within 3 % across three runs on three different
builds. Danu's Metal FV1 matches 8.3's own Metal FV1 (3.19 s against 3.15 s).

### T01, 2,250 cells

Metal takes about 1 to 2 s whatever the solver (start-up and kernel set-up), the
CPU 0.2 to 2 s: a GPU does not pay on a grid this small.

## Caveats

- **The CPU numbers move by 4x to 10x between runs on the same Mac.** The three
  runs of T05 on the CPU: FV1 12.5, 13.4 and 48.6 s; DG2 199, 199 and 895 s;
  ACC 6.1, 6.1 and 22.7 s. On T01 the pattern reversed (FV1 3.5, 3.5, then
  0.35 s). Within a run the repeats agree (fastest and median within 2 %), so
  the machine's state differed between runs: Low Power Mode or battery,
  thermal state, other load, or macOS placing the process on the efficiency
  cores. The table uses the best CPU time seen, which is the fair one for a
  single P-core. Before quoting CPU numbers, check `pmset -g | grep lowpowermode`
  and `pmset -g batt`, close other applications, and keep the Terminal in front.
- The CPU baseline is one thread. A threaded CPU build (Homebrew libomp) would
  be faster, most of all for ACC, where Metal's lead is 2.4x over one thread.
- Not yet measured: the Intel Arc and AMD Radeon GPUs (OpenCL), and a build with
  OpenMP on the M2 Pro.
