# Reference fingerprints

`linux_float_acc.md5`: MD5 of every ACC output file (except `.mass`) of stock
LISFLOOD-FP 8.3, single-precision build (`config.float.cmake`, NetCDF not needed for these cases),
gcc 13 / glibc 2.39 on x86-64 Linux, for the cases that need no preparation
(fv1, T01, T02, T03, T031), with run directories renamed `<case>_acc_LNX`.

Danu's CPU and OpenCL builds use one `powf` on every platform
(`source/gpu/danu_powf.h`), so their ACC outputs on any machine should match
these bytes. To check a run labelled X: for each line, the file
`work/out/<case>_acc_X/<name>` should have the listed MD5.
