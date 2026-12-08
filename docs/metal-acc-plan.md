# Metal ACC: plan

Goal: the ACC (local inertial) solver on the Apple GPU, giving the same
results as Danu's single-precision CPU ACC on LF's test cases.

## Which ACC

8.3 has two ACC solvers: the CPU one (`fp_acc.cpp`, `iterateq.cpp`) and a
separate CUDA one (`cuda/acc/`) that takes different time steps (T03: 369 CPU
steps against 4,929 CUDA steps). Metal ACC follows the CPU solver, because it
is the one ND's runs have always used.

## Where the time goes (CPU, T05, 322k cells, 1 thread)

| routine | share |
|---|---|
| `CalcFPQyAcc` + `CalcFPQxAcc` (face fluxes) | 66 % |
| `DryCheck` (serial) | 4 % |
| everything else | 30 % (mostly call overhead and I/O) |

Results are very sensitive to the last bit: replacing `pow(h, 10/3)` with
`h*h*h*cbrt(h)` moves T05 from 1,701 to 1,694 steps. So the GPU kernels copy
the CPU expressions and their order of operations exactly.

## Design: GPU for the dense loops, stock CPU code for the rest

Apple Silicon shares memory between CPU and GPU. Danu's arrays (`H`, `Qx`,
`Qy`, `Qxold`, `Qyold`, `DEM`, `Manningsn`, `ChanMask`, maxima) are wrapped as
Metal buffers without copying, so the GPU and the unchanged LF routines work
on the same memory. Per time step:

| step | where |
|---|---|
| `CalcMaxH` → `CalcT` | GPU reduction |
| `FloodplainQ` x and y faces | GPU |
| `BCs`, `drain_nodata_water` | CPU, stock code (edge and point cells only) |
| `DryCheck` | CPU, stock code (serial by design: see below) |
| rain, infiltration, evaporation, routing | CPU, stock code |
| point sources QFIX/QVAR, then dense `UpdateH`, then HFIX/HVAR | CPU, GPU, CPU (keeps 8.3's order) |
| `UpdateV`, `BoundaryFlux` | CPU, stock code |
| `UpdateQs`, maxima and inundation times | GPU |

`DryCheck` sweeps the grid in raster order, and a cell sees its west and north
neighbours' already-reduced outflows, so a plain parallel version would give
different answers. It stays on the CPU first. A later step can let the GPU
flag the few cells that could possibly dry and send only those to the CPU.

Anything the GPU path does not cover yet (channels, weirs, porosity, SGC,
lat-long grids, the Roe solver) falls back to the CPU solver with a message.

## Checking it

The kernel bodies live in one header written in the common subset of C++ and
Metal Shading Language. The cloud compiles the same header as C++ and runs it
over the grid in place of the stock loops: that build must be bit-identical
to stock Danu on every case. On the Mac, Metal ACC is compared with the
single-precision CPU build using LF's `compare_suite.py`, with per-case mm
tolerances (Metal's `pow` may differ from the CPU's in the last bit).
