#!/bin/sh
# Danu: the checks that need no GPU (2026-12-12).
#
#   tests/check_backends.sh build/lisflood
#
# BIN must be the single-precision build (config.float.cmake) with OpenCL
# found at build time and an OpenCL device installed (PoCL will do).
#
#  1. ACC, FV1 and DG2 on the CPU give the bytes in tests/reference/linux_float_*.md5
#  2. ACC on the CPU reference back end (DANU_ACC_BACKEND=cpuloop) and on the
#     OpenCL back end (DANU_ACC_BACKEND=opencl, and the cuda keyword) writes
#     the same files as the stock CPU loops
#  3. FV1 and DG2 on the Danu CPU and OpenCL devices are within
#     tests/tolerances.txt of the CPU solvers (check_tolerances.py)
#  4. rain: T030 (a NetCDF rain grid) on the devices against the CPU solvers, and
#     FV1 uniform rain on a device (T01r)
#  5. tests/quick_test.sh with GPU=danu passes on the Danu CPU and OpenCL
#     devices, and both write the same files
#  6. stage sampling on the devices: a stage file with 5 points (one off the
#     grid) and one declaring no points write the rows the CPU solver writes
#     (check_stage.py), FV1 and FV2
#  7. DANU_OPENCL_DEVICE naming no device is refused, and no other device runs
#
# The parts of 2 to 7 that use the OpenCL device need one Danu will accept.
# Without it they are skipped and the rest (1, the CPU reference back end, the
# Danu CPU device) still runs.
#
# Exit status 1 if any check fails; 2 if there is no usable OpenCL device, so
# that only the CPU checks ran (no driver, no ICD loader, or a device whose
# divide and sqrt are not correctly rounded).
#
# Needs a case directory it can write to: WORK (default ./check_work).
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=$1
[ -x "$BIN" ] || { sed -n '2,28p' "$0"; exit 2; }
WORK=${WORK:-$PWD/check_work}; export WORK
CASES=fv1,T01,T02,T03,T031
# T030 reads a NetCDF rain grid: DANU_NO_NETCDF=1 leaves it out (builds without NetCDF)
RAINCASE=T030; [ -n "$DANU_NO_NETCDF" ] && RAINCASE=
fail=0
mkdir -p "$WORK"

# Danu refuses an OpenCL device whose single-precision divide and sqrt are not
# rounded like the CPU's, or whose kernels do not build, so a device being
# present is not enough: -devices prints its verdict per device. The Metal
# section of that listing carries the same line, hence the reset.
have_cl=1
if ! "$BIN" -devices | awk '/^OpenCL device/ {m=1} /^Metal device/ {m=0}
  m && /Danu can run on it/ && /yes/ {ok=1} END {exit !ok}'; then
  echo "SKIP  no OpenCL device Danu can use: only the CPU checks below run"
  have_cl=0
fi

: > "$WORK.log"
# suite "VAR=value ..." BIN LABEL SOLVERS CASES: run_suite.sh with those
# variables in its environment. They go through env(1), because whether a
# prefix assignment to a shell function reaches the commands it starts is
# unspecified in POSIX. run_suite.sh always exits 0; its RESULT lines carry
# each run's status.
suite() {
  envs=$1; shift
  out=$(env $envs "$HERE/run_suite.sh" "$@" 2>&1); echo "$out" >> "$WORK.log"
  bad=$(echo "$out" | grep '^RESULT' | grep -v ' rc=0 ' | wc -l | tr -d ' ')
  n=$(echo "$out" | grep -c '^RESULT')
  if [ "$bad" != 0 ] || [ "$n" = 0 ]; then
    echo "FAIL  run_suite.sh $2 $3: $bad of $n runs failed or none ran"
    echo "$out" | grep '^RESULT' | grep -v ' rc=0 ' | sed 's/^/      /'
    fail=1
  fi
}

# the reference is labelled LNX; GPU=none runs the stock CPU solver
suite "GPU=none" "$BIN" LNX acc $CASES
suite "GPU=none" "$BIN" LNX fv1,dg2 $CASES${RAINCASE:+,$RAINCASE}
# the stage-sampling decks (check 6): the CPU solver's .stage is the reference
suite "GPU=none" "$BIN" LNX fv1 T01s,T01s0
# the checksums are those of stock 8.3 built with glibc on x86-64 Linux: other
# platforms' maths libraries round pow and cbrt differently
if [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ]; then
  for s in acc fv1 dg2; do
    bad=$(cd "$WORK/out" && md5sum -c "$HERE/reference/linux_float_$s.md5" 2>&1 | grep -v ': OK$' | wc -l | tr -d ' ')
    if [ "$bad" = 0 ]; then echo "ok    $s CPU matches the reference checksums"
    else echo "FAIL  $s CPU: $bad reference checksums differ"; fail=1; fi
  done
else
  echo "skip  reference checksums (they are for x86-64 Linux)"
fi

same() {  # label dir-label: files of every case equal to the LNX run, bar .mass
  d=0
  for c in $(echo "$CASES" | tr , ' '); do
    for f in $(cd "$WORK/out/${c}_acc_LNX" && ls | grep -v -E '\.mass$|^run\.(par|log)$'); do
      cmp -s "$WORK/out/${c}_acc_LNX/$f" "$WORK/out/${c}_acc_$1/$f" || { echo "      $c: $f differs"; d=1; }
    done
  done
  [ $d = 0 ] && echo "ok    ACC $2 matches the CPU" || { echo "FAIL  ACC $2 differs from the CPU"; fail=1; }
}
suite "DANU_ACC_BACKEND=cpuloop GPU=none" "$BIN" CL acc $CASES
same CL "CPU reference back end"
if [ $have_cl = 1 ]; then
  suite "DANU_ACC_BACKEND=opencl GPU=none" "$BIN" OC acc $CASES
  same OC "OpenCL back end"
  suite "GPU=cuda" "$BIN" CK acc $CASES
  same CK "OpenCL back end (cuda keyword)"
  grep -q 'ACC dense loops on the OpenCL' "$WORK/out/T01_acc_CK/run.log" || { echo "FAIL  the cuda keyword did not reach OpenCL"; fail=1; }
  # the OpenCL back end as it runs on a card with its own memory (arrays copied,
  # the velocity and maxima arrays only when the CPU needs them), tested here with
  # a device that shares memory: a missed copy would give stale values. T03x turns
  # on the options that make the CPU read those arrays.
  suite "GPU=none" "$BIN" LNX acc T03x
  suite "DANU_ACC_BACKEND=opencl DANU_OPENCL_MIRROR=1 GPU=none" "$BIN" MR acc $CASES,T03x
  d=0
  for c in $(echo "$CASES,T03x" | tr , ' '); do
    for f in $(cd "$WORK/out/${c}_acc_LNX" && ls | grep -v -E '\.mass$|\.chkpnt$|^run\.(par|log)$'); do
      cmp -s "$WORK/out/${c}_acc_LNX/$f" "$WORK/out/${c}_acc_MR/$f" || { echo "      $c: $f differs"; d=1; }
    done
  done
  grep -q 'arrays copied' "$WORK/out/T01_acc_MR/run.log" || { echo "      the copying mode did not run"; d=1; }
  [ $d = 0 ] && echo "ok    ACC OpenCL with copied arrays matches the CPU (also with hazard, gauge velocities, reset, checkpoint)" || { echo "FAIL  ACC OpenCL with copied arrays differs from the CPU"; fail=1; }
  # DANU_OPENCL_DEVICE naming no device (#49): the back ends say so and decline,
  # and no other device runs: ACC drops to the CPU solver, FV1 to LF's CPU FV1.
  # Before, the value was replaced by the default device with only a notice.
  suite "DANU_ACC_BACKEND=opencl DANU_OPENCL_DEVICE=999 GPU=none" "$BIN" BD acc T01
  suite "DANU_SWE_BACKEND=opencl DANU_OPENCL_DEVICE=999 GPU=cuda" "$BIN" BD fv1 T01
  d=0
  grep -q 'DANU_OPENCL_DEVICE="999" is not a device index' "$WORK/out/T01_acc_BD/run.log" || { echo "      ACC: no message that 999 names no device"; d=1; }
  grep -q 'ACC dense loops on the OpenCL' "$WORK/out/T01_acc_BD/run.log" && { echo "      ACC ran on an OpenCL device anyway"; d=1; }
  grep -q 'DANU_OPENCL_DEVICE="999" is not a device index' "$WORK/out/T01_fv1_BD/run.log" || { echo "      FV1: no message that 999 names no device"; d=1; }
  grep -q 'Danu FV1 on OpenCL' "$WORK/out/T01_fv1_BD/run.log" && { echo "      FV1 ran on an OpenCL device anyway"; d=1; }
  # and -devices names the device the back ends take by default
  "$BIN" -devices | grep -q '^Without DANU_OPENCL_DEVICE, Danu runs on device [0-9]' || { echo "      -devices does not name the default device"; d=1; }
  [ $d = 0 ] && echo "ok    DANU_OPENCL_DEVICE=999 is refused and no other device runs; -devices names the default" || { echo "FAIL  DANU_OPENCL_DEVICE=999 was not refused"; fail=1; }
fi

# the Danu CPU device is its own back end (DANU_SWE_BACKEND=cpu): no OpenCL
devices=cpu; [ $have_cl = 1 ] && devices="cpu opencl"
for dev in $devices; do
  lab=D$dev
  suite "DANU_SWE_BACKEND=$dev GPU=cuda" "$BIN" $lab fv1,dg2 $CASES${RAINCASE:+,$RAINCASE}
  suite "DANU_SWE_BACKEND=$dev GPU=cuda" "$BIN" $lab fv1 T01r
  # the stage-sampling decks (compared below; FV1 also goes through
  # check_tolerances.py, so they run before it)
  suite "DANU_SWE_BACKEND=$dev GPU=cuda" "$BIN" $lab fv1,fv2 T01s,T01s0
  if python3 "$HERE/check_tolerances.py" "$WORK/out" LNX $lab > "$WORK/tol_$dev.txt"
  then echo "ok    FV1 and DG2 on the Danu $dev device are within tests/tolerances.txt of the CPU"
  else echo "FAIL  FV1/DG2 on the Danu $dev device are outside tests/tolerances.txt"; cat "$WORK/tol_$dev.txt"; fail=1; fi
  if GPU=danu DANU_SWE_BACKEND=$dev WORK="$WORK/q_$dev" "$HERE/quick_test.sh" "$BIN" > "$WORK/q_$dev.txt" 2>&1
  then echo "ok    quick_test on the Danu $dev device"
  else echo "FAIL  quick_test on the Danu $dev device"; cat "$WORK/q_$dev.txt"; fail=1; fi
  # stage sampling (#52): T01 with a stage file of 5 points, one off the grid
  # (T01s), and with one declaring no points (T01s0, which overran the driver's
  # sample buffer and crashed the run): every mass interval's row, laid out as
  # the CPU solver writes it, within 2 mm for FV1; FV2 and the .velocity file
  # (voutput_stage) have the same layout
  d=0
  for c in T01s T01s0; do
    python3 "$HERE/check_stage.py" "$WORK/out/${c}_fv1_LNX/humps_cp.stage" "$WORK/out/${c}_fv1_$lab/humps_cp.stage" --mm 2 > /dev/null || { echo "      $c fv1: .stage differs from the CPU solver's"; d=1; }
    python3 "$HERE/check_stage.py" "$WORK/out/${c}_fv1_LNX/humps_cp.stage" "$WORK/out/${c}_fv2_$lab/humps_cp.stage" > /dev/null || { echo "      $c fv2: .stage differs from the CPU solver's"; d=1; }
    python3 "$HERE/check_stage.py" "$WORK/out/${c}_fv1_LNX/humps_cp.velocity" "$WORK/out/${c}_fv1_$lab/humps_cp.velocity" > /dev/null || { echo "      $c fv1: .velocity differs from the CPU solver's"; d=1; }
  done
  [ $d = 0 ] && echo "ok    stage sampling on the Danu $dev device writes the CPU solver's rows (5 points, and none)" || { echo "FAIL  stage sampling on the Danu $dev device"; fail=1; }
done
if [ $have_cl = 1 ]; then
  d=0
  for r in "$WORK"/q_cpu/out/*_Q; do
    n=$(basename "$r")
    for f in $(ls "$r" | grep -v -E '^run\.(par|log)$'); do
      cmp -s "$r/$f" "$WORK/q_opencl/out/$n/$f" || { echo "      $n: $f differs"; d=1; }
    done
  done
  [ $d = 0 ] && echo "ok    FV1, FV2 and DG2: OpenCL device matches the CPU device" || { echo "FAIL  FV1/FV2/DG2 devices differ"; fail=1; }
fi

# uniform rain (FV1 on a device; 8.3's CPU FV1 ignores it): the two devices
# agree, and the volume rises by the rain: 50 to 80 to 0 mm/h over 0.2 h on the
# 2250 cells of T01, run for 600 s, adds 22.6 m3 to the 1523.2 m3 of T01
vol() { tail -1 "$WORK/out/$1/"*.mass | awk '{print $6}' | tail -1; }
d=0
agree=
if [ $have_cl = 1 ]; then
  agree="devices agree, "
  for f in $(ls "$WORK/out/T01r_fv1_Dcpu" | grep -v -E '^run\.(par|log)$'); do
    cmp -s "$WORK/out/T01r_fv1_Dcpu/$f" "$WORK/out/T01r_fv1_Dopencl/$f" || { echo "      T01r: $f differs"; d=1; }
  done
fi
v0=$(vol T01_fv1_Dcpu); v1=$(vol T01r_fv1_Dcpu)
ok=$(awk -v a="$v0" -v b="$v1" 'BEGIN{d=b-a; print (d > 22.0 && d < 23.2) ? "ok" : "bad"}')
if [ $d = 0 ] && [ "$ok" = ok ]; then echo "ok    FV1 uniform rain: ${agree}volume +$(awk -v a="$v0" -v b="$v1" 'BEGIN{printf "%.1f", b-a}') m3 (expected 22.6)"
else echo "FAIL  FV1 uniform rain (devices differ: $d; volume $v0 -> $v1)"; fail=1; fi

if [ $fail != 0 ]; then echo "CHECKS FAILED: see $WORK.log"; exit 1; fi
# nothing device-dependent could run: the same exit 2 as check_metal.sh
[ $have_cl = 1 ] || { echo "CPU CHECKS PASSED; THE OPENCL CHECKS WERE SKIPPED"; exit 2; }
echo "ALL CHECKS PASSED"
exit 0
