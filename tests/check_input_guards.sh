#!/bin/sh
# Regression checks for the input and configuration guards fixed after the
# 2026-12 adversarial audit (source/pars.cpp, chkpnt.cpp, input.cpp). Each
# check builds a small deck from LISFLOOD-FP's own T01 case (75 x 30 cells)
# and runs it on the CPU ACC solver, WITHOUT -v: the guards must act whether
# or not verbose mode is on. A guard that must abort has to exit non-zero
# with its message; a crash (signal, status > 128 and not 255) fails the check.
#   tests/check_input_guards.sh build/lisflood
# Exit 0 if every check passed, 1 if any failed, 2 if the setup failed.
set -u
exe=${1:?usage: check_input_guards.sh path/to/lisflood}
exe=$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fail=0

ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; fail=1; }

# the T01 inputs, and its par without the solver, device and dirroot lines
mkdir -p "$work/case" "$work/out"
cp "$here"/data/UoS/T01/humps.dem "$here"/data/UoS/T01/humps_cp.wd "$work/case/"
awk '{ sub(/\r$/, ""); k = tolower($1) }
     k == "dirroot" || k == "fv1" || k == "fv2" || k == "dg2" || k == "acceleration" || k == "cuda" || k == "metal" { next }
     { print }' "$here/data/UoS/T01/humps_cp.par" > "$work/base.par"
[ -s "$work/base.par" ] || { echo "setup: could not build the base par"; exit 2; }

# deck <name> <extra par lines...>: $work/<name>.par is the base par with the
# CPU ACC solver and the extra lines; run <name> runs it (no -v) into
# $work/out/<name>, leaving the log in out.txt and the status in rc
deck() { n=$1; shift; { cat "$work/base.par"; echo acceleration; for l in "$@"; do echo "$l"; done; } > "$work/$n.par"; }
run() {
	rm -rf "$work/out/$1"; mkdir -p "$work/out/$1"
	(cd "$work/case" && "$exe" -dirroot "$work/out/$1" "$work/$1.par") > "$work/out.txt" 2>&1; rc=$?
}
# expect_abort <label> <message fragment>: the last run exited non-zero, not
# by a signal, and printed the fragment
expect_abort() {
	if [ "$rc" -ne 0 ] && { [ "$rc" -le 128 ] || [ "$rc" -eq 255 ]; } && grep -q "$2" "$work/out.txt"; then ok "$1"
	else bad "$1 (rc=$rc, wanted non-zero and '$2')"; fi
}

# --- 1. CheckParams (pars.cpp) acts without -v (issue #42) -----------------
# the base deck runs to the end on the CPU
deck plain
run plain
if [ "$rc" -eq 0 ] && [ -s "$work/out/plain/humps_cp.mass" ]; then ok "the base T01 deck runs on the CPU ACC solver"
else bad "the base T01 deck runs on the CPU ACC solver (rc=$rc)"; echo "setup: see $work/out.txt"; cat "$work/out.txt"; exit 2; fi

deck latlong latlong
run latlong; expect_abort "latlong without the subgrid model aborts without -v" "Latlong must be used with subgrid model"

deck damnosgc "damfile dam.txt" "dammask dam.mask"
run damnosgc; expect_abort "a dam file without the subgrid model aborts without -v" "Dam Mode Must be used with subgrid model"

# no acceleration here: routing is only allowed with the inertial or subgrid models
{ cat "$work/base.par"; echo routing; } > "$work/routing.par"
run routing
if [ "$rc" -eq 0 ] && grep -q "Routing disabled" "$work/out.txt"; then ok "routing without acceleration/subgrid is disabled, and says so, without -v"
else bad "routing without acceleration/subgrid is disabled, and says so, without -v (rc=$rc)"; fi

# --- 2. ReadCheckpoint (chkpnt.cpp) rejects a cut or mismatched file (#43) ---
# a checkpointed run leaves its final state in <out>/humps_cp.chkpnt; the same
# deck run again in that directory restarts from it (and ends at once)
deck chk "checkpoint 0.001"
run chk
chk=$work/out/chk/humps_cp.chkpnt
if [ "$rc" -eq 0 ] && [ -s "$chk" ]; then ok "a checkpointed run writes its checkpoint file"
else bad "a checkpointed run writes its checkpoint file (rc=$rc)"; fi
# rerun: run() would wipe the output directory, so start lisflood directly
rerun() { (cd "$work/case" && "$exe" -dirroot "$work/out/chk" "$work/chk.par") > "$work/out.txt" 2>&1; rc=$?; }
cp "$chk" "$work/chk.good"
rerun
if [ "$rc" -eq 0 ] && grep -q "Checkpoint restart" "$work/out/chk/humps_cp.mass"; then ok "an intact checkpoint restarts the run"
else bad "an intact checkpoint restarts the run (rc=$rc)"; fi
# cut in the middle of the H array: version, domain size and the solver scalars still read fine
size=$(wc -c < "$work/chk.good")
head -c $((size / 2)) "$work/chk.good" > "$chk"
rerun; expect_abort "a truncated checkpoint is rejected" "checkpoint file .* is truncated or does not match this run"
# cut inside the last field
head -c $((size - 2)) "$work/chk.good" > "$chk"
rerun; expect_abort "a checkpoint short of its last field is rejected" "checkpoint file .* is truncated or does not match this run"
# a file longer than this run's layout: the fields were written by a run with other options
{ cat "$work/chk.good"; printf '\0\0\0\0'; } > "$chk"
rerun; expect_abort "a checkpoint with bytes left over is rejected" "checkpoint file .* is longer than this run's checkpoint layout"
# a domain of another size (xsz, ysz are the 2 ints after the version words and 9 scalars):
# patch xsz to 76 in place with python, which has no endianness or long-size guesswork to do
cp "$work/chk.good" "$chk"
python3 -I - "$chk" <<'PY'
import sys, struct
p = sys.argv[1]; b = bytearray(open(p, 'rb').read())
# find the (xsz, ysz) = (75, 30) int pair that precedes the arrays
needle = struct.pack('<ii', 75, 30); i = b.find(needle); assert i > 0, "domain size not found"
b[i:i+4] = struct.pack('<i', 76); open(p, 'wb').write(b)
PY
rerun; expect_abort "a checkpoint of another domain size is rejected, exit non-zero" "checkpoint file .* holds a 76 x 30 domain"

# --- 3. LoadRiver (input.cpp) with several cross sections (#44) -------------
# The cell-size-independent chainage adjustment (on by default) looped over
# npoints reaches for npoints cross sections and read one element past the
# cp/rp arrays for the last channel cell. The over-read is heap garbage, so it
# shows up only under a sanitizer; this guards that a 4-section river across
# the domain still loads and runs with the adjustment on and off, and that the
# adjustment ran (its -v line).
cat > "$work/case/test.river" <<'RIVER'
4
 0.5 15.5  3.0 0.030  0.00 QFIX 0.5
25.5 15.5  3.0 0.030 -0.20
50.5 15.5  3.0 0.030 -0.40
74.5 15.5  3.0 0.030 -0.60 FREE -1
RIVER
deck river "riverfile test.river"
rm -rf "$work/out/river"; mkdir -p "$work/out/river"
(cd "$work/case" && "$exe" -v -dirroot "$work/out/river" "$work/river.par") > "$work/out.txt" 2>&1; rc=$?
if [ "$rc" -eq 0 ] && [ -s "$work/out/river/humps_cp.mass" ] && grep -q "4 points in channel segment" "$work/out.txt" \
   && grep -q "Cell size independent channel chainage calculations are ON" "$work/out.txt"
then ok "a river with 4 cross sections loads and runs with the chainage adjustment"
else bad "a river with 4 cross sections loads and runs with the chainage adjustment (rc=$rc)"; fi
deck riveroff "riverfile test.river" chainageoff
run riveroff
if [ "$rc" -eq 0 ] && [ -s "$work/out/riveroff/humps_cp.mass" ]; then ok "the same river runs with chainageoff"
else bad "the same river runs with chainageoff (rc=$rc)"; fi

if [ $fail -eq 0 ]; then echo "INPUT GUARD CHECKS PASSED"; else echo "INPUT GUARD CHECKS FAILED"; fi
exit $fail
