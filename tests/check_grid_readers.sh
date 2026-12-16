#!/bin/sh
# Regression checks for the grid readers behind `lisflood -compare_results`
# (source/lisflood2/file_tool.cpp): a well-formed pair of ascii grids compares fine,
# and malformed or hostile grids and over-long names are rejected with the project's
# "ERROR ... Aborting" message (exit status 255) instead of crashing or running on with
# a bad allocation. A crash (signal, status > 128 and not 255) fails the check.
#   tests/check_grid_readers.sh build/lisflood
set -u
exe=${1:?usage: check_grid_readers.sh path/to/lisflood}
exe=$(cd "$(dirname "$exe")" && pwd)/$(basename "$exe")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
fail=0

ok()  { echo "ok    $1"; }
bad() { echo "FAIL  $1"; fail=1; }

mkdir a b
printf 'ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\nNODATA_value -9999\n1 2\n3 4\n' > a/res-0000.wd
cp a/res-0000.wd b/res-0000.wd

# 1. identical well-formed grids compare cleanly
"$exe" -compare_results a b .wd > out.txt 2>&1
rc=$?
if [ $rc -eq 0 ] && grep -q 'res-0000.wd' out.txt; then ok "well-formed ascii grids compare"; else bad "well-formed ascii grids compare (rc=$rc)"; fi

# expect_abort <label> <message fragment>: last run must exit 255 with the fragment
expect_abort() {
	rc=$1; label=$2; frag=$3
	if [ "$rc" -eq 255 ] && grep -q "$frag" out.txt; then ok "$label"
	else bad "$label (rc=$rc, wanted 255 and '$frag')"; fi
}

# 2. negative ncols
printf 'ncols -5\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\nNODATA_value -9999\n1 2\n' > b/res-0000.wd
"$exe" -compare_results a b .wd > out.txt 2>&1; expect_abort $? "negative ncols rejected" "invalid grid size"

# 3. cell count that does not fit an int
printf 'ncols 70000\nnrows 70000\nxllcorner 0\nyllcorner 0\ncellsize 1\nNODATA_value -9999\n1\n' > b/res-0000.wd
"$exe" -compare_results a b .wd > out.txt 2>&1; expect_abort $? "oversized ascii grid rejected" "invalid grid size"

# 4. non-numeric ncols
printf 'ncols abc\nnrows 2\n' > b/res-0000.wd
"$exe" -compare_results a b .wd > out.txt 2>&1; expect_abort $? "non-numeric ncols rejected" "ncols is missing or not a number"

# 5. header key longer than the token buffer
{ printf 'ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\n'; head -c 5000 /dev/zero | tr '\0' 'N'; printf ' -9999\n1 2\n3 4\n'; } > b/res-0000.wd
"$exe" -compare_results a b .wd > out.txt 2>&1; expect_abort $? "overlong header key rejected" "token longer than its buffer"

# 6. binary header 65536 x 65536 whose int product wraps to 0; used to pass the length
#    check and write out of bounds. The header carries 32 bytes after the two ints, enough
#    for a double precision build (a single precision build reads 16 of them); both
#    builds must reject the size before any length check.
python3 - <<'PY2'
import struct
with open('b/res-0000.wd', 'wb') as f:
    f.write(struct.pack('<ii', 65536, 65536))
    f.write(struct.pack('<dddd', 0.0, 0.0, 1.0, -9999.0))
PY2
"$exe" -compare_results a b .wd > out.txt 2>&1; expect_abort $? "wrapped binary grid size rejected" "invalid grid size"

# 7. a later pair with a LARGER grid must not be written into the first pair's buffers
cp a/res-0000.wd b/res-0000.wd
big='ncols 6\nnrows 6\nxllcorner 0\nyllcorner 0\ncellsize 1\nNODATA_value -9999\n'
cells=$(awk 'BEGIN{for(i=0;i<36;i++) printf "%d ", i%7; print ""}')
printf "$big%s\n" "$cells" > a/res-0001.wd
cp a/res-0001.wd b/res-0001.wd
"$exe" -compare_results a b .wd > out.txt 2>&1
rc=$?
if [ $rc -eq 0 ] && grep -q 'res-0001.wd' out.txt; then ok "a larger later grid is compared without overflow"; else bad "a larger later grid is compared without overflow (rc=$rc)"; fi

# 8. the two grids of a pair differ in size
printf 'ncols 3\nnrows 3\nxllcorner 0\nyllcorner 0\ncellsize 1\nNODATA_value -9999\n1 2 3 4 5 6 7 8 9\n' > b/res-0001.wd
"$exe" -compare_results a b .wd > out.txt 2>&1; expect_abort $? "grids of different size rejected" "differ in size"
rm -f a/res-0001.wd b/res-0001.wd

# 9. maximal -compare_results / -resroot names used to overflow filename[256] in compare_grids
long=$(head -c 255 /dev/zero | tr '\0' 'p')
ext=$(head -c 400 /dev/zero | tr '\0' 'e')
"$exe" -compare_results a b ".$ext" -resroot "$long" > out.txt 2>&1
rc=$?
if [ $rc -eq 0 ]; then ok "maximal compare names do not overflow"; else bad "maximal compare names do not overflow (rc=$rc)"; fi

if [ $fail -ne 0 ]; then echo "GRID READER CHECKS FAILED"; exit 1; fi
echo "ALL GRID READER CHECKS PASSED"
