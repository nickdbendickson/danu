# Issues found in LISFLOOD-FP 8.3, ready to report upstream

Danu keeps 8.3's behaviour where results must match (see `FORK.md`). These are
the problems found while porting, with how to reproduce each.

## 1. HFIX and HVAR point sources never add water (FV1, FV2, DG2)

`update_point_sources` (CUDA, `cuda/cuda_boundary.cu`) and the CPU FV1
(`swe/fv1.cpp`, `update_point_sources`) set

```
H_new = FMIN(0.0, level - Z);
```

so the cell depth becomes zero or negative whatever the level. `FMAX` is meant
(HFIX/HVAR *boundaries* use `FMAX(0, level - Z)`, and ACC's point sources clamp
at zero from below). Reproduce: `P x y HFIX 50` in a `.bci` on the T01 case with
`fv1`: the cell stays at the depth the neighbours give it.

## 2. CPU FV1 differs from CUDA FV1

`swe/fv1.cpp`, `set_boundary_values`: for free boundaries and walls it writes
`HV_outside = HV_outside;` (no effect, so the outside tangential momentum is
0), where the CUDA code copies the inside value; and `bed_source_y` multiplies
by the `double` constant `0.5`. With CUDA FV1 as the reference, the CPU solver
takes 3517/532/206 steps on the quick-test cases where CUDA takes
3516/531/211.

## 3. The CPU FV1 and DG2 solvers ignore the uniform `rainfall` file

`rainfall <file>` is loaded (`LoadRain`) but the CPU FV1/DG2 loops only
call `DynamicRain::update_H`; only the CUDA and Metal FV1 apply the file. A run
with the keyword gets no rain and no message.

(FV2 is not in this list: 8.3 has no CPU FV2 at all. Asking for `fv2` without a
GPU falls through 8.3's solver dispatch to `IterateQ`, the storage-cell solver,
which runs to completion with FV2's settings and writes plausible output without
saying so - a separate and worse defect, reported below as issue 5.)

## 4. `Snapshot::write` overflows a 255-byte buffer

`cuda/io.templates.cpp`: `sprintf(tmp_sys_com, "gzip -9 -f %s", filename)` with
`char tmp_sys_com[255]` and a filename of up to 800 bytes, run through
`system()` unquoted. Danu builds the command in a `std::string` and quotes the
name. Several `char t1[255]`/`char tmp_sys_com[255]` in `lisflood.cpp` hold
names built from `dirroot` + `resroot`, which can be 511 characters.

## 5. `fv2` without a GPU silently runs the storage-cell solver

8.3 accepts `fv2` in a `.par` file (`pars.cpp`, `Statesptr->fv2 = ON`) but has no
CPU FV2 scheme: `swe/` holds FV1 and DG2 only, and FV2 exists just in
`cuda/fv2/`. The solver dispatch in `lisflood.cpp` tests SGC, then `fv1`, then
`dg2`, and its final `else` calls `IterateQ`. So `fv2` with no `cuda` keyword, or
on a build without CUDA, reaches `IterateQ` - the storage-cell solver - carrying
FV2's CFL. The run completes, writes a full set of output files, and never says
that the solver asked for was not the solver used.

Reproduce: run the T01 case with `fv2` and no `cuda` keyword. It exits 0 and the
`.mass` file reports 60 time steps; the same case on a real FV2 (Danu's CPU
device, `DANU_SWE_BACKEND=cpu`) takes 5,327. Nothing in stdout distinguishes the
two.

Danu stops such a run with a message instead (see `FORK.md`).

## 6. Smaller

- First `.mass` row of the CUDA FV1/FV2/DG2 runs: the volume error counts the
  whole initial volume as a change (`previous_volume` starts at 0).
- `memory_free(void**, size_t)` adds the size to the allocation total instead
  of subtracting it; `memory_free` called `posix_memalign` (a no-op that
  leaked).
- `LoadTimeSeries` reads the unit string with an unbounded `%s` into an 80-byte
  buffer.
