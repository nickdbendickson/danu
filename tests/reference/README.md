# Reference fingerprints

`linux_float_acc.md5`: MD5 of every ACC output file (except `.mass`) of stock
LISFLOOD-FP 8.3, single-precision build (`config.float.cmake`, NetCDF not needed for these cases),
gcc 13 / glibc 2.39 on x86-64 Linux, for the cases that need no preparation
(fv1, T01, T02, T03, T031), with run directories renamed `<case>_acc_LNX`.

Danu's CPU and OpenCL builds use one `powf` on every platform
(`source/gpu/danu_powf.h`), so their ACC outputs on any machine should match
these bytes. To check a run labelled X: for each line, the file
`work/out/<case>_acc_X/<name>` should have the listed MD5.

`linux_float_fv1.md5`, `linux_float_dg2.md5`: the same for 8.3's CPU FV1 and
CPU DG2 solvers (dg2: T01, T02, T03, T031; the `fv1` case has no DG2 input),
`<case>_fv1_LNX` and `<case>_dg2_LNX`. They are the bytes of stock 8.3 on
glibc 2.39; Danu's CPU build writes the same ones. `tests/check_backends.sh`
checks all three files.
