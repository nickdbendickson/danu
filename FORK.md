# Danu

Danu is a modified version of **LISFLOOD-FP 8.3**
(Zenodo [10.5281/zenodo.13121119](https://doi.org/10.5281/zenodo.13121119)),
which is free software under the GNU General Public License v3.0. Danu is released
under the same licence (see `LICENSE`) and is not the official LISFLOOD-FP. The first commit is the 8.3
release unchanged, so `git diff <first commit>` shows every change made here.

## Goal

Same answers as LISFLOOD-FP 8.3, faster:

- GPU back ends on hardware 8.3 does not cover: Apple Metal for ACC, FV2 and
  DG2 (8.3 has Metal FV1 only), and OpenCL for Intel and AMD GPUs.
- CPU speedups for the existing solvers.

The numerical methods do not change. A change is accepted only when LF's own
test suite (`tests/`) shows it matches stock 8.3:

| comparison | rule |
|---|---|
| CPU build of this fork vs stock 8.3, same precision | bit-identical except `.mass` |
| GPU kernel vs the single-precision CPU build (`config.float.cmake`) | per-case tolerance in mm, listed in `tests/tolerances.txt` (added with the first GPU kernel) |

GPUs work in single precision. On the hump dam-break cases (T03 ACC, T031 DG2)
stock 8.3 itself differs by up to about 1 m between its single- and
double-precision builds, so GPU results are always compared with the
single-precision CPU build.

## GPU back ends for ACC

`cuda` in the .par file (or `-cuda`) runs ACC's dense loops on the GPU: Metal
on Apple Silicon, else OpenCL. `DANU_ACC_BACKEND=opencl` asks for OpenCL first
(and needs no `cuda` keyword); `DANU_OPENCL_DEVICE=n` picks the n-th OpenCL
device. Boundaries, point sources, rain, mass balance and output stay on the
stock CPU code, on the same arrays.

ACC moves with the last bit of `pow(hflow, 10/3)`, and each C library and GPU
driver rounds `powf` a little differently, so stock 8.3 itself gives different
ACC results on Linux, macOS and Windows. Danu's CPU and OpenCL builds use one
`powf` (`source/gpu/danu_powf.h`: Arm optimized-routines' algorithm, which is
glibc's, checked equal to glibc for every input ACC can give it). On Linux
this is bit-identical to stock 8.3; on Windows the CPU build now gives the
Linux answer, and an OpenCL GPU with doubles gives the CPU's answer bit for
bit. The macOS build keeps Apple's `powf`, which the Metal GPU matches.

## Known issues inherited from 8.3

- The CPU FV2 solver collapses its time step on the hump cases (T01: 2.7
  million steps against about 5,300 for CUDA FV2) and stalls on T05. CPU DG2
  takes the same number of steps as the GPU.
- Case T030 (dynamic rain) needs a build with NetCDF on.

## Modified files

Every file changed from 8.3 says so in a comment at its top, with the date,
as section 5(a) of the GPL requires.
