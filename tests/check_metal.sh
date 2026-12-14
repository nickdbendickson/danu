#!/bin/sh
# Danu: the checks for a Mac with Apple Silicon (2026-12-14).
#
#   tests/check_metal.sh build/lisflood
#
# BIN must be the single-precision build (config.float.cmake) made on the Mac.
# Writes the whole report to WORK/metal-report.txt (default ./check_metal_work)
# and prints it, so it can be pasted into an issue.
#
#  1. lisflood -devices: the Metal device and whether Danu can use it
#  2. ACC on Metal against ACC on the CPU, same machine: identical files
#  3. FV1, FV2 and DG2 on Danu's Metal device against the Danu CPU device
#     (same kernels, run on the GPU) and against the CPU solvers (within
#     tests/tolerances.txt)
#  4. quick_test.sh with GPU=danu: the CUDA step counts on the Metal device
#  5. 8.3's own Metal FV1 (cuda keyword, no Danu device named) still runs
#
# Exit status 1 if any check fails; 2 if there is no usable Metal device (the
# checks cannot run: a virtual machine without a GPU, or an Intel Mac).
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=$1
[ -x "$BIN" ] || { sed -n '2,22p' "$0"; exit 2; }
WORK=${WORK:-$PWD/check_metal_work}; export WORK
mkdir -p "$WORK"
REPORT=$WORK/metal-report.txt
CASES=fv1,T01,T02,T03,T031
# T030 reads a NetCDF rain grid: DANU_NO_NETCDF=1 leaves it out (builds without NetCDF)
RAINCASE=T030; [ -n "$DANU_NO_NETCDF" ] && RAINCASE=
fail=0
{
echo "Danu Metal check: $(date -u +%Y-%m-%dT%H:%M:%SZ), $(uname -sm), $(sw_vers -productVersion 2>/dev/null)"
"$BIN" -devices | sed -n '/^Danu GPU devices/,$p'

if ! "$BIN" -devices | awk '/^Metal device/ {m=1} m && /Danu can run on it/ && /yes/ {ok=1} END {exit !ok}'; then
  echo "SKIP  no Metal device Danu can use: nothing to check"
  exit 2
fi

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
: > "$WORK.log"

suite "GPU=none" "$BIN" CPU acc $CASES
suite "GPU=cuda" "$BIN" MTL acc $CASES
d=0
for c in $(echo "$CASES" | tr , ' '); do
  nf=0; nd=0
  for f in $(cd "$WORK/out/${c}_acc_CPU" && ls | grep -v -E '\.mass$|^run\.(par|log)$'); do
    nf=$((nf + 1))
    cmp -s "$WORK/out/${c}_acc_CPU/$f" "$WORK/out/${c}_acc_MTL/$f" || { nd=$((nd + 1)); d=1; }
  done
  [ $nd = 0 ] || echo "      $c: $nd of $nf files differ from the CPU's"
done
ran=1
grep -q "ACC dense loops on the Metal" "$WORK/out/T01_acc_MTL/run.log" || { echo "FAIL  the Metal ACC back end did not run"; ran=0; fail=1; }
if [ $ran = 1 ] && [ $d = 0 ]; then echo "ok    ACC on Metal writes the CPU's files"
elif [ $ran = 1 ]; then
  # Metal's pow may differ from the CPU's in the last bit (docs/metal-acc-plan.md), so the files
  # above can differ; the depths must still be within tests/tolerances_acc.txt of the CPU's
  if python3 "$HERE/check_tolerances.py" "$WORK/out" CPU MTL --tol "$HERE/tolerances_acc.txt" > "$WORK/tol_acc.txt"
  then echo "ok    ACC on Metal is within tests/tolerances_acc.txt of the CPU (files differ in the last bits)"; sed 's/^/      /' "$WORK/tol_acc.txt"
  else echo "FAIL  ACC on Metal is outside tests/tolerances_acc.txt"; sed 's/^/      /' "$WORK/tol_acc.txt"; fail=1; fi
fi

suite "GPU=none" "$BIN" CPU fv1,dg2 $CASES${RAINCASE:+,$RAINCASE}
suite "DANU_SWE_BACKEND=cpu GPU=cuda" "$BIN" DC fv1,dg2 $CASES${RAINCASE:+,$RAINCASE}
suite "DANU_SWE_BACKEND=metal GPU=cuda" "$BIN" DM fv1,dg2 $CASES${RAINCASE:+,$RAINCASE}
for lab in DC DM; do
  if python3 "$HERE/check_tolerances.py" "$WORK/out" CPU $lab > "$WORK/tol_$lab.txt"
  then echo "ok    FV1 and DG2 on the Danu $lab device are within tests/tolerances.txt of the CPU solvers"
  else echo "FAIL  FV1/DG2 on the Danu $lab device are outside tests/tolerances.txt"; cat "$WORK/tol_$lab.txt"; fail=1; fi
done
d=0
for c in $(echo "$CASES${RAINCASE:+,$RAINCASE}" | tr , ' '); do
  for s in fv1 dg2; do
    [ -d "$WORK/out/${c}_${s}_DC" ] || continue
    dd=0
    for f in $(cd "$WORK/out/${c}_${s}_DC" && ls | grep -v -E '^run\.(par|log)$'); do
      cmp -s "$WORK/out/${c}_${s}_DC/$f" "$WORK/out/${c}_${s}_DM/$f" || { dd=$((dd + 1)); d=1; }
    done
    [ $dd = 0 ] || echo "      ${c} ${s}: $dd files differ between the CPU device and Metal"
  done
done
[ $d = 0 ] && echo "ok    FV1 and DG2: the Metal device writes the CPU device's files" || echo "NOTE  Metal differs from the CPU device in the files above (kernels are the same; Metal rounds a few operations differently): see the tolerance checks"

if GPU=danu WORK="$WORK/q" "$HERE/quick_test.sh" "$BIN" > "$WORK/q.txt" 2>&1
then echo "ok    quick_test on the Metal device (FV1, FV2, DG2)"
else echo "FAIL  quick_test on the Metal device"; cat "$WORK/q.txt"; fail=1; fi

suite "GPU=cuda" "$BIN" M83 fv1 $CASES
n83=$(awk '$2=="T01" && $3=="fv1" {print $7}' "$WORK.log" | tail -1)
if grep -qi "metal" "$WORK/out/T01_fv1_M83/run.log"; then echo "ok    8.3's own Metal FV1 still runs ($n83)"
else echo "FAIL  8.3's Metal FV1 did not run"; fail=1; fi

[ $fail = 0 ] && echo "ALL METAL CHECKS PASSED" || echo "METAL CHECKS FAILED: see $WORK.log"
} 2>&1 | tee "$REPORT"
# the group above runs in a pipeline: the status is in the last line of the report
grep -q '^SKIP' "$REPORT" && exit 2
tail -1 "$REPORT" | grep -q "PASSED"
