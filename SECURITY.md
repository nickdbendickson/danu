# Security policy

Danu is a command-line flood model: it reads model input files from disk, runs
a simulation and writes result files. It is not a network service, it has no
users, accounts or authentication, and it does not listen on a socket. The
threat model is therefore **untrusted input**: a `.par`, `.bci`, `.bdy`, DEM
raster, NetCDF rain grid, checkpoint or start file that somebody else prepared,
handed over, or that arrived with a shared test case.

## Reporting a vulnerability

If the **Security** tab of this repository offers **Report a vulnerability**,
use it: that keeps the report private until a fix exists, and needs no email
address or key to be published here.

GitHub's private vulnerability reporting is **not enabled on this repository at
the time of writing**, so that button may not be there. Until it is, open a
normal issue saying only that you have a security report and how to reach
you - no details, no proof of concept and no working input file - and a
maintainer will arrange a private channel. (Maintainers: this is one setting
away, under Settings, Advanced Security, Private vulnerability reporting.)

Helpful in a report: the Danu version or commit, the platform and compiler, the
solver and device (`cpu`, `opencl`, `metal`, `cuda`), and the smallest input
that triggers the problem. A stack trace, or output from a sanitizer build
(`-fsanitize=address,undefined`), saves a lot of time.

This is a small, part-time project. There is no on-call rotation and no
promised response time; reports are looked at when someone is able to.

## In scope

Anything where a *file Danu reads* can make it do more than fail cleanly:

- buffer overflows from long paths, long names or long fields in the input
  files, including the fixed-size `char` buffers inherited from upstream
- integer overflow in grid dimensions or array counts, where the product of
  numbers taken from a file decides an allocation size (main's most recent
  work in this area is commit 2600cd5, "Guard untrusted grid dimensions and
  counts against int-product overflow")
- path traversal or shell injection through a file name that reaches the shell
  (today that is the single `system()` call in `source/danu_shell.h`, used to
  spawn `gzip`)
- out-of-bounds reads and writes, use-after-free and uninitialised memory
  reachable from input, on the CPU and in the OpenCL, Metal and CUDA host code
- anything in the build or CI that would let a third party inject code into a
  release artefact

## Out of scope

- wrong or surprising hydraulic results, mass-balance differences, and
  numerical differences between solvers, devices or precisions. Those are
  ordinary bugs; file an issue. `FORK.md` lists the differences that are known
  and deliberate.
- crashes or exhaustion from an input you wrote yourself that simply asks for
  too much: a grid larger than memory, a run that never ends, a disk that
  fills up
- bugs in NVIDIA, Apple or OpenCL drivers, in NetCDF, or in other dependencies,
  unless Danu's use of them is what makes them exploitable
- running `lisflood` as root, or in a directory you do not trust. Don't.

## Supported versions

Early-stage software. Fixes go to `main` and into the next release; there are
no patch releases for older tags and no backports.

| version | fixes |
|---|---|
| `main` | yes |
| v0.1.2 | latest release; fixes land on `main` and ship in the next tag |
| v0.1.1 | no; upgrade to v0.1.2 or build `main` |
| v0.1.0 | no; upgrade to v0.1.2 or build `main` |

## Issues inherited from LISFLOOD-FP 8.3

Danu is a fork of LISFLOOD-FP 8.3 and is not the official LISFLOOD-FP. Some
memory-safety defects originate upstream and are present in 8.3 as released;
`docs/upstream-issues.md` lists the ones found so far (with reproduction steps
for some, and the offending file and symbol for the rest), including the `gzip`
command built with `sprintf` into a 255-byte buffer
and passed unquoted to `system()`, the start-up name buffers that upstream
sizes at 255 bytes for names that can reach 511 characters, and the unbounded
`%s` into an 80-byte buffer in `LoadTimeSeries`.

Danu fixes such defects on its side when it can do so without changing results,
which may happen before the upstream project is able to act. A fix here is not
a fix in LISFLOOD-FP: if you run stock 8.3, assume the upstream defect is still
there. If you report something to us that turns out to be upstream's, we will
say so and record it in `docs/upstream-issues.md`; please also report it to the
LISFLOOD-FP developers.
