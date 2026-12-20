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
exact CMake flags. Without Homebrew: a build without OpenMP and NetCDF works
(`-D_CONFIG` a copy of `config.float.cmake` with `_NETCDF 0`, `DANU_NO_NETCDF=1`
for the check scripts); the CPU solvers then run on one thread. Metal needs the
full Xcode, not only the command-line tools.) `check_metal.sh` covers ACC on Metal against the CPU,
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
sudo apt install libnuma-dev libnetcdf-dev ocl-icd-opencl-dev intel-opencl-icd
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

## ACC on a discrete GPU

The OpenCL ACC back end keeps its arrays in host memory behind
`CL_MEM_USE_HOST_PTR` buffers and maps them for the stock boundary, rain,
drying and output code each step: free on integrated GPUs, a copy on a discrete
card. On a device that does not share memory with the host (or with
`DANU_OPENCL_MIRROR=1`, which tests the path on any device) the back end now
copies only the five arrays the stock code touches every step (H, Qx, Qy, Qxold,
Qyold) and keeps the other eight (velocities, maxima, inundation times) on the
card until `IterateQ` needs them (`sync_cold()`: resetting the inundation time,
gauge velocities, hazard, checkpoints, regular output). That is 5 of 13 arrays
each way; `check_backends.sh` runs the copying mode against the CPU, with hazard,
gauge velocities, a reset and a checkpoint switched on.

A device error once the run is under way (a driver reset, `CL_OUT_OF_RESOURCES`)
stops the run: "Danu: OpenCL ACC: <call> failed (<code>); results are not
reliable; stopping", exit status 1, like the FV1/FV2/DG2 device. Setting up the
back end is different: a failure there only makes it unusable and the CPU loops
run. `DANU_OPENCL_ACC_FAIL=<call>` (`launch`, `read max`, `write array`, ...)
makes the first mid-run call of that name fail, for the test in
`check_input_guards.sh`.

Still copied every step: the five hot arrays. Keeping those on the card as well
needs what `BCs()`, `BoundaryFlux()` and `DryCheck()` read and write (edge
faces and cells, point-source cells, the drying candidates) as small strips, and
the dense host routines (rain, infiltration, evaporation, routing,
`drain_nodata`) as kernels. The measurements from `bench.py` on the discrete
cards decide whether that is worth doing.
