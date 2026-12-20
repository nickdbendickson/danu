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

if [ $fail -eq 0 ]; then echo "INPUT GUARD CHECKS PASSED"; else echo "INPUT GUARD CHECKS FAILED"; fi
exit $fail
