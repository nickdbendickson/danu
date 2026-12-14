# Testing Danu on real hardware

Everything GPU-side has been tested only on a CPU OpenCL driver (PoCL) and, for
Metal, compiled in CI. These are the steps for the machines that matter. Each
ends in a text report: paste it into an issue or hand it to the person
maintaining Danu.

All builds must be single precision (`-D_CONFIG=config.float.cmake`).

## 1. Any machine: what can Danu use?

```
lisflood -devices
```

Lists each OpenCL device (and each Metal device on a Mac) with: whether divide
and sqrt are correctly rounded (required: otherwise Danu does not run there),
doubles (ACC is bit-identical to the CPU only with them), memory shared with
the host (integrated GPUs and Apple Silicon: yes; discrete cards: no, arrays
are copied), and whether Danu's kernels build on it.

## 2. Mac with Apple Silicon (Metal)

```
cmake -S source -B build -DCMAKE_BUILD_TYPE=Release -D_CONFIG=$PWD/config.float.cmake
cmake --build build -j8 --target lisflood generateDG2DEM generateDG2start
tests/check_metal.sh build/lisflood        # writes check_metal_work/metal-report.txt
python3 tests/bench.py build/lisflood --cases T01,T05 \
    --configs fv1:cpu,fv1:metal,fv1:devmetal,fv2:devcpu,fv2:metal,dg2:cpu,dg2:metal,acc:cpu,acc:metal \
    --md bench-mac.md
```

(Homebrew `libomp` and `netcdf` first; see `.github/workflows/metal.yml` for the
exact CMake flags.) `check_metal.sh` covers ACC on Metal against the CPU,
FV1/FV2/DG2 on the Metal device against the Danu CPU device and the CPU
solvers (within `tests/tolerances.txt`), the CUDA step counts, and 8.3's own
Metal FV1.

To run it from GitHub instead, register the Mac as a self-hosted runner
(repository Settings, Actions, Runners, New self-hosted runner, macOS ARM64),
then run the workflow `danu-metal` by hand (Actions, Run workflow) with runner
`self-hosted-mac`. The hosted macOS runners are virtual machines; if they have
no Metal GPU the workflow reports "nothing was checked".

## 3. Intel Arc PC (OpenCL)

On Linux:

```
sudo apt install libnuma-dev libnetcdf-dev ocl-icd-opencl-dev intel-opencl-icd python3-numpy
cmake -S source -B build -DCMAKE_BUILD_TYPE=Release -D_CONFIG=$PWD/config.float.cmake
cmake --build build -j8 --target lisflood generateDG2DEM generateDG2start
build/lisflood -devices
WORK=$PWD/check_work tests/check_backends.sh build/lisflood
python3 tests/bench.py build/lisflood --cases T01,T05 \
    --configs fv1:cpu,fv1:opencl,fv2:opencl,dg2:cpu,dg2:opencl,acc:cpu,acc:opencl --md bench-arc.md
```

On Windows use MSYS2 (MINGW64 shell) with `mingw-w64-x86_64-{gcc,cmake,ninja,libgomp,opencl-headers,opencl-icd}`
and the driver's OpenCL runtime installed; the CI job `windows-mingw` has the
exact commands (NetCDF off: set `DANU_NO_NETCDF=1` for `check_backends.sh`,
which also skips the Linux reference checksums). Arc cards report no doubles
on some drivers: ACC then differs from the CPU in the last bits (the check
"ACC OpenCL back end matches the CPU" is expected to fail; FV1, FV2 and DG2
need no doubles).

## 4. iMac with a Radeon (OpenCL on macOS)

An Intel iMac has no Metal path in Danu (it needs memory shared with the CPU),
so it runs OpenCL through Apple's deprecated framework. Same build as the Mac
above, then `build/lisflood -devices` (the OpenCL device list), then
`check_backends.sh` as in section 3 and the `opencl` configs of `bench.py`.
If `-devices` says "NOT correctly rounded" for the Radeon, Danu will not run
there and the device needs a different approach.

## What to send back

- the full output of `lisflood -devices`
- `check_metal_work/metal-report.txt` or the output of `check_backends.sh`
- the table from `bench.py`

## Why ACC on a discrete GPU is not done yet

The OpenCL ACC back end keeps its arrays in host memory behind
`CL_MEM_USE_HOST_PTR` buffers and maps them to the CPU for the stock
boundary, rain, drying and output code each step. That is free on integrated
GPUs and costs a copy of five or more arrays twice a step on a discrete card,
which can cancel the speed-up. Keeping the arrays on the card needs: (1) what
`BCs()`, `BoundaryFlux()` and `DryCheck()` read and write (the edge faces and
cells, the point-source cells, the drying candidates), copied as small strips;
(2) dense host routines (rain, infiltration, evaporation, routing, hazard,
`drain_nodata`) either moved to kernels or forcing a full sync only when
switched on; (3) a test mode that makes the host copy stale so a missed
transfer shows up on PoCL. The measurements from `bench.py` on the discrete
cards decide whether it is worth it.
