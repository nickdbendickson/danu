# CPU profile of 8.3's ACC and FV1 (2026-12-13)

Where the CPU solvers spend their time, measured so that speed-ups can be
chosen by size and checked for bit-identical results. Rule: a CPU change is
accepted only if `tests/check_backends.sh` still passes (the reference
checksums of stock 8.3 for ACC, FV1 and DG2).

Machine: 4 vCPU Linux VM, gcc 13, single-precision build, `-O3`. Profiles are
gprof, one thread (`OMP_NUM_THREADS=1`), EA test 5 at 10 m (T06: 1.69 million
cells), the first 1500 s of the event. gprof attributes inlined code to the
calling function and the ACC numbers are poor (most time lands in unnamed
symbols); the FV1 numbers are reliable.

## FV1 (10 min of CPU time for 1500 s of EA5, 2,500 steps)

| routine | share |
|---|---|
| `physical_flux` (called from the HLL fluxes) | 41 % |
| `update_max_field` (one `fmax` per cell per step) | 14 % |
| `HLL_x`, `HLL_y` | 6.5 % |
| the star-state helpers `Zdagger_*`, `HUstar_*`, `HVstar_*` (12 of them, each called 4.2 billion times) | 27 % |
| output (`write_field`) | 3 % |

So FV1 on the CPU is dominated by arithmetic in small non-inlined functions
that are called once per face for each of the two sides, recomputing star
states that neighbouring faces also compute.

## ACC (28 s for the same run, 2,143 steps)

`CalcFPQx` / `CalcFPQy` (the face flows, with the `powf`) are about 24 %,
`DryCheck` 6 % (serial). The rest of the profile is not attributable.

## What was done

- Link-time optimisation (`-DDANU_LTO`, on in Release on Linux and Windows):
  results bit-identical, T05 FV1 18.7 s to 16.9 s (10 %), ACC 12.9 s to
  12.4 s (3 %), four threads.

## What would pay, in order, and what it risks

1. **FV1: compute the star states once per cell** into arrays (as `H*` already
   is), and fuse the x and y flux passes. The expressions stay the same, so the
   results stay bit-identical; it spends memory bandwidth to save arithmetic.
   The largest item (the 27 % + part of the 41 %).
2. **`update_max_field` and the ACC maxima**: replace `fmax` (a library call
   with NaN handling) by a compare that vectorises. Identical for all finite
   data; differs only if H is NaN.
3. **ACC `DryCheck`**: serial by design (a cell sees its west and north
   neighbours' already-scaled faces). The GPU back ends already find the cells
   that can change and finish only those in order (`danu_dry_candidate`); the
   same test would let the CPU skip most cells. Bit-identical.
4. Do not use `-march=native`, `-ffast-math` or `-ffp-contract=fast`: fused
   multiply-adds change the last bit, and ACC moves with the last bit.
