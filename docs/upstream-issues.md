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

## 3. The CPU FV1, FV2 and DG2 solvers ignore the uniform `rainfall` file

`rainfall <file>` is loaded (`LoadRain`) but the CPU FV1/FV2/DG2 loops only
call `DynamicRain::update_H`; only the CUDA and Metal FV1 apply the file. A run
with the keyword gets no rain and no message.

## 4. `Snapshot::write` overflows a 255-byte buffer

`cuda/io.templates.cpp`: `sprintf(tmp_sys_com, "gzip -9 -f %s", filename)` with
`char tmp_sys_com[255]` and a filename of up to 800 bytes, run through
`system()` unquoted. Danu builds the command in a `std::string` and quotes the
name. Several `char t1[255]`/`char tmp_sys_com[255]` in `lisflood.cpp` hold
names built from `dirroot` + `resroot`, which can be 511 characters.

## 5. Smaller

- First `.mass` row of the CUDA FV1/FV2/DG2 runs: the volume error counts the
  whole initial volume as a change (`previous_volume` starts at 0).
- `memory_free(void**, size_t)` adds the size to the allocation total instead
  of subtracting it; `memory_free` called `posix_memalign` (a no-op that
  leaked).
- `LoadTimeSeries` reads the unit string with an unbounded `%s` into an 80-byte
  buffer.
