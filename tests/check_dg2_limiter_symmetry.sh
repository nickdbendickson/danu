#!/bin/sh
# Regression guard for the DG2 CPU slope limiter (dg2::stencil_minH_y).
#
# A circular dam break centred on a flat square bed is symmetric under x<->y
# transpose. With OMP_NUM_THREADS=1 (deterministic reductions) and closed
# boundaries, the slope limiter is the only code path that can break that
# symmetry. A correct limiter keeps  max|H(r,c) - H(c,r)|  at the output floor;
# the H1x/H1y y-stencil bug drives it to ~1e-3 m.
#
# Usage:
#   dg2_limiter_symmetry_test.sh <lisflood> <generateDG2DEM> <generateDG2start> [workdir] [tol]
#
# Exit 0 if symmetric within tol (default 1e-5 m), 1 if not, 2 on setup error.
set -eu

LISFLOOD=${1:?need path to lisflood}
GENDEM=${2:?need path to generateDG2DEM}
GENSTART=${3:?need path to generateDG2start}
WORK=${4:-$(mktemp -d)}
TOL=${5:-0.00001}
N=100
R=20

# Resolve path-like arguments against the invocation directory before we cd
# away: a value with a path separator is made absolute, a bare command name is
# left alone for PATH lookup. Otherwise "build/lisflood" stops resolving once
# we are inside $WORK/case and the run exits as a spurious setup error. The
# "already absolute" cases cover POSIX ("/.."), Windows drive letters ("C:/..",
# "C:\..") and UNC/root backslash paths so MSYS/Git Bash invocations are not
# mangled by prefixing the (POSIX) working directory.
abspath() {
  case "$1" in
    /* | [A-Za-z]:* | \\*) printf '%s\n' "$1" ;;
    */* | *\\*)            printf '%s\n' "$(pwd)/$1" ;;
    *)                     printf '%s\n' "$1" ;;
  esac
}
LISFLOOD=$(abspath "$LISFLOOD")
GENDEM=$(abspath "$GENDEM")
GENSTART=$(abspath "$GENSTART")
case "$WORK" in
  /* | [A-Za-z]:* | \\*) ;;
  *) WORK="$(pwd)/$WORK" ;;
esac

mkdir -p "$WORK/case" "$WORK/out"
cd "$WORK/case"

# --- build the symmetric case (flat bed = 0; centred disk of depth 1) ---
python3 -I - "$N" "$R" <<'PY'
import sys
N=int(sys.argv[1]); R=float(sys.argv[2]); c=(N-1)/2.0
def esri(path, fn):
    with open(path,'w') as f:
        f.write(f"ncols {N}\nnrows {N}\nxllcorner 0.0\nyllcorner 0.0\ncellsize 1.0\nNODATA_value -9999.0\n")
        for j in range(N):
            f.write(" ".join(f"{fn(i,j):.7f}" for i in range(N))+"\n")
esri("flat.dem.raw", lambda i,j: 0.0)
esri("flat.wd.raw",  lambda i,j: 1.0 if (i-c)**2+(j-c)**2 <= R*R else 0.0)
PY

printf 'DEMfile     flat.dem\nstartfile   flat.wd\ndg2\n' > prep.par
"$GENDEM"   prep.par >/dev/null 2>&1 || { echo "setup: generateDG2DEM failed";  exit 2; }
"$GENSTART" prep.par >/dev/null 2>&1 || { echo "setup: generateDG2start failed"; exit 2; }

# dirroot is written relative to the run directory ($WORK/case, our cwd), not as
# an absolute path: lisflood's read_string_param reads it with sscanf("%255s"),
# which stops at the first space, so an absolute $WORK containing a space would
# be silently truncated. "../out" has no space and resolves to $WORK/out.
cat > sym.par <<EOF
DEMfile     flat.dem
startfile   flat.wd
resroot     sym
dirroot     ../out
sim_time    5.0
initial_tstep 1.0
massint     5.0
saveint     5.0
fpfric      0.01
elevoff
dg2
limitslopes
EOF

OMP_NUM_THREADS=1 "$LISFLOOD" sym.par >/dev/null 2>&1 || { echo "setup: lisflood run failed"; exit 2; }

# --- measure transpose asymmetry of the final cell-mean depth ---
SNAP=$(ls "$WORK"/out/sym-*.wd 2>/dev/null | sort | tail -1)
[ -n "$SNAP" ] || { echo "setup: no depth snapshot produced"; exit 2; }

# `|| rc=$?`: under set -e a plain failing command would end the script here,
# before the FAIL verdict below could be printed (issue #50)
rc=0
python3 -I - "$SNAP" "$TOL" <<'PY' || rc=$?
import sys
lines=open(sys.argv[1]).read().split('\n')[6:]
A=[[float(x) for x in l.split()] for l in lines if l.strip()]
N=len(A); tol=float(sys.argv[2])
asym=max(abs(A[i][j]-A[j][i]) for i in range(N) for j in range(N))
print(f"max|H - H^T| = {asym:.3e} m   (tol {tol:.0e})")
sys.exit(0 if asym <= tol else 1)
PY
[ $rc -eq 0 ] && echo "PASS: DG2 limiter preserves x/y symmetry" || echo "FAIL: DG2 limiter breaks x/y symmetry (stencil_minH_y bug?)"
exit $rc
