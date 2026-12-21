# Danu

Danu is a modified version of **LISFLOOD-FP 8.3**
(Zenodo [10.5281/zenodo.13121119](https://doi.org/10.5281/zenodo.13121119)),
which is free software under the GNU General Public License v3.0. Danu is released
under the same licence (see `LICENSE`) and is not the official LISFLOOD-FP. The first commit is the 8.3
release unchanged, so `git diff <first commit>` shows every change made here.

## Goal

Same answers as LISFLOOD-FP 8.3, faster:

- GPU back ends on hardware 8.3 does not cover: Apple Metal for ACC, FV2 and
  DG2 (8.3 has Metal FV1 only), and OpenCL for Intel and AMD GPUs. Done so
  far: ACC, FV1, FV2 and DG2 (Metal, OpenCL), with rain.
- CPU speedups for the existing solvers.

The numerical methods do not change. A change is accepted only when LF's own
test suite (`tests/`) shows it matches stock 8.3:

| comparison | rule |
|---|---|
| CPU build of this fork vs stock 8.3, same precision | bit-identical except `.mass` |
| GPU kernel vs the single-precision CPU build (`config.float.cmake`) | per-case tolerance in mm, listed in `tests/tolerances.txt` and checked by `tests/check_tolerances.py` |

GPUs work in single precision. On the hump dam-break cases (T03 ACC, T031 DG2)
stock 8.3 itself differs by up to about 1 m between its single- and
double-precision builds, so GPU results are always compared with the
single-precision CPU build.

## GPU back ends for ACC

`cuda` in the .par file (or `-cuda`) runs ACC's dense loops on the GPU: Metal
on Apple Silicon, else OpenCL (a build without CUDA, Metal or OpenCL stops with
"not compiled with CUDA support"). `DANU_ACC_BACKEND=opencl` asks for OpenCL first
(and needs no `cuda` keyword). Without `DANU_OPENCL_DEVICE` the first OpenCL
device Danu can run on is used, GPUs before other devices, in the order
`lisflood -devices` numbers them (a device whose divide and sqrt are not
correctly rounded, or whose kernels do not build, is passed over).
`DANU_OPENCL_DEVICE=n` names the n-th device and only that one: if it cannot be
used, or `n` is not an index in the list, the OpenCL back end says so and
declines (ACC then runs on the CPU solver) rather than run on another device.
Boundaries, point sources, rain, mass balance and output stay on the
stock CPU code, on the same arrays.

ACC moves with the last bit of `pow(hflow, 10/3)`, and each C library and GPU
driver rounds `powf` a little differently, so stock 8.3 itself gives different
ACC results on Linux, macOS and Windows. Danu's CPU and OpenCL builds use one
`powf` (`source/gpu/danu_powf.h`: Arm optimized-routines' algorithm, which is
glibc's, checked equal to glibc for every input ACC can give it). On Linux
this is bit-identical to stock 8.3; on Windows the CPU build now gives the
Linux answer, and an OpenCL GPU with doubles gives the CPU's answer bit for
bit. `danu_powf` always uses `fma`, which matches glibc's FMA `powf` path
(verified against glibc 2.39); a stock 8.3 built against a glibc whose `powf`
takes the non-FMA path could differ from Danu in the last bit on a case that
amplifies rounding (a hump dam break). This never affects Danu-vs-Danu
reproducibility: `fma` is correctly rounded on any IEEE host, so the CPU and
OpenCL builds agree whatever the platform. The macOS build keeps Apple's `powf`, which the Metal GPU's `pow` does not match
bit for bit: on an M2 Pro (macOS 26) ACC on Metal writes the CPU's files for T01,
T031 and the fv1 case, differs by under 1 mm on T02, and by 0.6 m on the hump dam
break T03, which amplifies any rounding (the CPU in single precision differs from
the CPU in double precision by 0.8 m there). `tests/tolerances_acc.txt` holds the
allowed differences. Neither the CPU nor the Metal kernels fuse multiply-adds.

## FV1, FV2 and DG2 on GPUs (and a working CPU FV2)

8.3 runs FV1, FV2 and DG2 on NVIDIA GPUs (CUDA), and FV1 on Apple Silicon
(Metal). Danu ports the CUDA solvers once, as
kernel bodies that compile as C++, Metal and OpenCL (`source/gpu/swe/`), with
the host side of `cuda/fv1/cuda_fv1_simulate.cu`, `cuda/fv2/cuda_fv2_simulate.cu` and
`cuda/dg2/cuda_dg2_simulate.cu` step for step: same inputs,
same kernel order, same `.mass`, stage, snapshot and `.max` output.

- `fv1`, `fv2` or `dg2` with `cuda` in the .par file (or `-cuda`) runs on Metal on
  Apple Silicon, else on OpenCL (the first device Danu can use, GPUs first;
  `DANU_OPENCL_DEVICE=n` names one, as for ACC above). On a
  Mac, FV1 with `cuda` still runs 8.3's own Metal FV1; name a Danu device
  (`DANU_SWE_BACKEND=metal`) to run Danu's. `lisflood -devices` lists the OpenCL
  devices and what Danu can do on each.
- `DANU_SWE_BACKEND=cpu|opencl|metal` picks a device without the `cuda`
  keyword; `cpu` runs the same kernels in OpenMP loops.
- Without either, FV1 and DG2 run on 8.3's own CPU solvers (see Known issues).
  FV2 has none: `source/swe/` holds `fv1` and `dg2` only, so `fv2` with no device
  stops with a message instead of silently running the storage-cell solver, which
  is what 8.3 (and Danu up to v0.1.1) did. Use a device for FV2:
  `DANU_SWE_BACKEND=cpu` runs the shared FV2 kernels on the CPU.
- Rain: a NetCDF rain grid (`dynamicrainfile`) on FV1, FV2 and DG2, and a uniform
  `rainfall` time series on FV1, as in 8.3's CUDA solvers (a build without
  NetCDF falls back to the CPU solver). Not on these devices: distributed rain
  masks, uniform rain on FV2 and DG2, and checkpointing: 8.3's CUDA solvers do
  not have them either, so the run falls back to 8.3's CPU solver and says so. GPUs need
  the single-precision build.

Check: `GPU=danu tests/quick_test.sh build/lisflood` compares the step counts
with 8.3's verified CUDA runs (A100). The Danu CPU device takes exactly those
counts for FV1 (fv1 10000, T01 3516, T03 531, T031 211; 8.3's CPU FV1 takes 3517,
532 and 206), FV2 (fv1 10000, T01 5327, T03 798, T031 219) and DG2 within 1 %
(T01 5327, T03 909 against 912, T031 219), and OpenCL (PoCL) gives the CPU
device's output bit for bit, `.mass` included. One deliberate difference in
DG2: the slope limiter reads the neighbours' slopes from a copy taken before
the limiter runs, where the CUDA kernel reads them while other threads are
rewriting them (a race), so Danu's DG2 is repeatable on every device.

## Limits of the GPU back ends

- Discrete GPUs: on a device with its own memory the OpenCL ACC back end copies
  five arrays (H, Qx, Qy, Qxold, Qyold) to and from the card each step and keeps
  the other eight there until the CPU needs them; the FV1, FV2 and DG2 devices
  copy only at output intervals. On integrated GPUs (Intel, AMD APUs) and CPU
  devices nothing is copied. ACC on a discrete card may still be slower than the
  CPU (see `docs/hardware-testing.md`); Metal (Apple Silicon) shares memory and
  has no such cost.
- ACC on a GPU covers the plain solver only (no sub-grid channels, porosity,
  weirs, 1D channels, lat-long grids or Roe); otherwise the run says so and
  uses the CPU solver. FV1, FV2 and DG2 on a Danu device, like 8.3's CUDA ones,
  do not implement sub-grid channels, porosity, weirs, 1D channels,
  infiltration, evaporation, dams, lat-long grids or rainfall routing; the run
  prints a warning naming the ones the .par file turns on.
- FV2 and DG2 devices read the DEM a second time, after `LoadDEM`.
- Point sources run in one thread, in file order, on every device (8.3's
  CUDA threads race when two sources share a cell).
- Path length: start-up used 255-byte buffers for names built from `dirroot`
  and `resroot` (up to 511 characters); those are now 768 bytes. Names of
  *input* files are still limited to 255 characters, as in 8.3.

## Known issues inherited from 8.3

- 8.3's CPU FV1 (`swe/fv1.cpp`) differs from its CUDA FV1, which Danu's device
  follows: at free and wall boundaries it never sets the tangential outside
  momentum (`HV_outside = HV_outside`, so 0), and `bed_source_y` multiplies by
  a `double` 0.5. Hence 3517, 532 and 206 steps on the quick-test cases where
  CUDA takes 3516, 531 and 211.
- The CPU FV1, FV2 and DG2 solvers read a uniform `rainfall` file but never apply
  it (only `dynamicrainfile`); only CUDA, Metal and Danu-device FV1 do. Danu
  prints a warning when this happens.
- HFIX and HVAR point sources set the cell depth to `min(0, level - DEM)`
  (`FMIN`, where `FMAX` is meant) in FV1 (CPU and CUDA), FV2 and DG2, so they
  never put water into the cell. The CPU ACC solver handles them correctly. Danu keeps the
  8.3 behaviour in FV2 and DG2 so that results match CUDA; HFIX and HVAR
  *boundaries* (`H_outside`) use `FMAX` and are fine. Use QFIX/QVAR sources
  with these solvers.
- The CPU FV2 solver collapses its time step on the hump cases (T01: 2.7
  million steps against about 5,300 for CUDA FV2) and stalls on T05; use
  `DANU_SWE_BACKEND=cpu` for FV2 on the CPU. 8.3's CPU DG2 runs, but its step
  counts differ from CUDA's (T031 402 against 219); `DANU_SWE_BACKEND=cpu`
  gives CUDA's.
- Case T030 (dynamic rain) needs a build with NetCDF on.

## Quarantined sources

`unused/` holds sources that are not built. Currently that is the orphaned
CPU `dg2new` solver (never in CMake; call site was commented out upstream).
`source/cuda/adaptive/` (MWDG2/HWFV1) stays in-tree: CMake links it into
`lisflood` when CUDA is available, and `lisflood.cpp` still dispatches to it.

## Modified files

Every file changed from 8.3 says so in a comment at its top, with the date,
as section 5(a) of the GPL requires.
