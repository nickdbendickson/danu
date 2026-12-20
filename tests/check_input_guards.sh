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
# what a kill leaves between WriteCheckpoint's fopen("wb") and its first flush: an
# empty file, or one shorter than the version word. It used to mean "starting from
# scratch" (said only with -v, exit 0) and the outputs of the run to resume were rewritten
: > "$chk"
rerun; expect_abort "an empty checkpoint is rejected" "checkpoint file .* is empty or cut short before its version word"
printf abc > "$chk"
rerun; expect_abort "a checkpoint shorter than its version word is rejected" "checkpoint file .* is empty or cut short before its version word"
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

# --- 4. LoadGauges (input.cpp) clamps a section along the axis it spans (#45) -
# T01 is motionless, so this one runs T03, the dam break over the same
# 75 x 30 cells of 1 m (60 s). Gauges 1-4 are North sections on the row at
# y = 10.5 (grid row 19): the whole row (1), its left 40 cells (2), its right 35
# cells (3), and the right part again with a section length far past the east
# edge (4). Gauges 5-8 are the same for an East section on the column at
# x = 30.5: whole column, top 12 cells, bottom 18 cells, bottom part overlong.
# With the section clamped on the right axis, 1 = 2 + 3 and 4 = 3 (cell for
# cell), likewise 5 = 6 + 7 and 8 = 7. The old clamp bounded the other axis:
# the North sections were all cut to 10 cells (row 19 + 10 = 29), so 1 = 2 and
# 3 was lost, while an East section of 9999 cells read far past its column.
cat > "$work/case/test.gauge" <<'GAUGE'
8
 0.5 10.5 N 75
 0.5 10.5 N 40
40.5 10.5 N 35
40.5 10.5 N 9999
30.5 29.5 E 30
30.5 29.5 E 12
30.5 17.5 E 18
30.5 17.5 E 9999
GAUGE
mkdir -p "$work/case3"
cp "$here"/data/UoS/T03/humps.dem "$here"/data/UoS/T03/humps_db_orig.wd "$work/case/test.gauge" "$work/case3/"
{ awk '{ sub(/\r$/, ""); k = tolower($1) }
       k == "dirroot" || k == "fv1" || k == "fv2" || k == "dg2" || k == "acceleration" || k == "cuda" || k == "metal" { next }
       { print }' "$here/data/UoS/T03/humps_db_orig.par"; echo acceleration; echo "gaugefile test.gauge"; } > "$work/gauge.par"
rm -rf "$work/out/gauge"; mkdir -p "$work/out/gauge"
(cd "$work/case3" && "$exe" -dirroot "$work/out/gauge" "$work/gauge.par") > "$work/out.txt" 2>&1; rc=$?
dis=$(ls "$work/out/gauge"/*.discharge 2>/dev/null | head -1)
if [ "$rc" -eq 0 ] && [ -n "$dis" ] && python3 -I - "$dis" <<'PY'
import sys
rows = []
for line in open(sys.argv[1]):
    f = line.split()
    if len(f) == 9:
        try: rows.append([float(x) for x in f])
        except ValueError: pass
assert len(rows) > 10, "too few gauge rows: %d" % len(rows)
bad = []
for r in rows:
    t, g1, g2, g3, g4, g5, g6, g7, g8 = r
    if abs(g1 - (g2 + g3)) > 0.002: bad.append("t=%g: N whole %g != left %g + right %g" % (t, g1, g2, g3))
    if g4 != g3: bad.append("t=%g: overlong N section %g != clamped %g" % (t, g4, g3))
    if abs(g5 - (g6 + g7)) > 0.002: bad.append("t=%g: E whole %g != top %g + bottom %g" % (t, g5, g6, g7))
    if g8 != g7: bad.append("t=%g: overlong E section %g != clamped %g" % (t, g8, g7))
# the parts the old clamp lost must carry flow at some time, or the identities say nothing
if max(abs(r[3]) for r in rows) == 0: bad.append("no flow through the right N part")
if max(abs(r[7]) for r in rows) == 0: bad.append("no flow through the bottom E part")
for b in bad[:6]: print("      " + b)
sys.exit(1 if bad else 0)
PY
then ok "gauge sections are clamped along the axis they span (whole = parts; overlong = clamped)"
else bad "gauge sections are clamped along the axis they span (rc=$rc)"; fi

# --- 5. the ACC OpenCL back end stops on a mid-run device error (#48) --------
# Needs an OpenCL device Danu accepts (the same test as check_backends.sh);
# without one this part is skipped. DANU_OPENCL_ACC_FAIL=<call> makes the back
# end treat the first mid-run OpenCL call of that name as failed, standing in
# for a driver reset or CL_OUT_OF_RESOURCES: the run must stop with a message
# and a non-zero status instead of finishing on stale arrays with exit 0.
if "$exe" -devices 2>/dev/null | awk '/^OpenCL device/ {m=1} /^Metal device/ {m=0}
     m && /Danu can run on it/ && /yes/ {ok=1} END {exit !ok}'; then
	deck ocl
	rm -rf "$work/out/ocl"; mkdir -p "$work/out/ocl"
	(cd "$work/case" && DANU_ACC_BACKEND=opencl "$exe" -dirroot "$work/out/ocl" "$work/ocl.par") > "$work/out.txt" 2>&1; rc=$?
	if [ "$rc" -eq 0 ] && grep -q "ACC dense loops on the OpenCL" "$work/out.txt" && [ -s "$work/out/ocl/humps_cp.mass" ]
	then ok "the ACC OpenCL back end runs the base deck"
	else bad "the ACC OpenCL back end runs the base deck (rc=$rc)"; fi
	for call in launch "read max"; do
		rm -rf "$work/out/ocl"; mkdir -p "$work/out/ocl"
		(cd "$work/case" && DANU_ACC_BACKEND=opencl DANU_OPENCL_ACC_FAIL="$call" "$exe" -dirroot "$work/out/ocl" "$work/ocl.par") > "$work/out.txt" 2>&1; rc=$?
		expect_abort "a failed OpenCL '$call' mid-run stops the ACC run" "OpenCL ACC: $call failed .*; results are not reliable; stopping"
	done
else
	echo "skip  ACC OpenCL error propagation: no OpenCL device Danu can use"
fi

# --- 6. CheckParam (pars.cpp) rejects adaptoff after acceleration (#46) ------
# the abort for combining the two keywords sat after handlers that return, so
# `acceleration` then `adaptoff` left acceleration and qlim both ON
{ cat "$work/base.par"; echo acceleration; echo adaptoff; echo "sim_time 1"; } > "$work/accadapt.par"
run accadapt; expect_abort "adaptoff after acceleration aborts" "Incompatible timestep functions chosen (adaptoff after acceleration)"
# the other order stays legal: acceleration clears adaptoff's flags (the suite's
# fv1 deck carries adaptoff and gets acceleration appended)
{ cat "$work/base.par"; echo adaptoff; echo acceleration; echo "sim_time 1"; } > "$work/adaptacc.par"
run adaptacc
if [ "$rc" -eq 0 ]; then ok "acceleration after adaptoff still runs"; else bad "acceleration after adaptoff still runs (rc=$rc)"; fi

# --- 7. LoadBCs (input.cpp) bounds the point-source count (#47) --------------
# the point-source arrays hold 20000 entries and nothing checked the count
bci() { awk -v n="$1" 'BEGIN { for (i = 0; i < n; i++) printf "P %.1f %.1f QFIX 0.001\n", 0.5 + i % 75, 0.5 + (i / 75) % 30 }' > "$work/case/test.bci"; }
bci 20001
deck bcimany "bcifile test.bci" "sim_time 1"
run bcimany; expect_abort "a .bci with 20001 point sources is rejected" "more than 20000 point sources"
bci 20000
run bcimany
if [ "$rc" -eq 0 ]; then ok "a .bci with 20000 point sources is accepted"; else bad "a .bci with 20000 point sources is accepted (rc=$rc)"; fi

if [ $fail -eq 0 ]; then echo "INPUT GUARD CHECKS PASSED"; else echo "INPUT GUARD CHECKS FAILED"; fi
exit $fail
