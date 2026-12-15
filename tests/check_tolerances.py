#!/usr/bin/env python3
"""Check a run against the CPU run of the same case and solver, within the
per-case tolerance in tests/tolerances.txt.

    check_tolerances.py WORK/out REF LABEL [--tol FILE] [--print]

For every <case>_<solver>_<LABEL> run that has a <case>_<solver>_<REF> run and
a line "case solver tolerance_mm" in the tolerance file, compares the last
depth grid (.wd) and the maximum-depth grid (.max): the largest absolute
difference over cells valid in both must not exceed the tolerance. The
comparison is of the GPU or Danu-device run against the CPU build in
single precision (config.float.cmake), as FORK.md describes. Exit status 1 if
any run is over its tolerance or has no tolerance listed, if a listed case with a
reference run has no run with LABEL, or if nothing was compared; --print only prints
the measured differences, for setting a tolerance.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def read_grid(path):
    """(values, nodata) of an ASCII grid, in plain Python (no numpy needed)."""
    with open(path) as f:
        head = [next(f) for _ in range(6)]
        nd = float(head[5].split()[1]) if head[5].lower().startswith("nodata") else -9999.0
        vals = [float(x) for line in f for x in line.split()]
    return vals, nd


def worst_mm(a_path, b_path):
    a, na = read_grid(a_path)
    b, nb = read_grid(b_path)
    if len(a) != len(b):
        return float("inf")
    d = [abs(x - y) for x, y in zip(a, b) if x != na and y != nb]
    if d:
        return 1000.0 * max(d)
    # No cell is valid in both grids. If BOTH grids are entirely dry (all
    # NODATA) they agree, so pass; otherwise one has water the other lacks
    # (or their wet cells are disjoint), a real difference, so fail rather
    # than pass with 0 mm (Danu 2026-12-15).
    if any(x != na for x in a) or any(y != nb for y in b):
        return float("inf")
    return 0.0


def last(d, suffix):
    fs = sorted(f for f in os.listdir(d) if f.endswith(suffix))
    return os.path.join(d, fs[-1]) if fs else None


def measure(rdir, odir):
    res = {}
    for suffix in (".wd", ".max"):
        a, b = last(rdir, suffix), last(odir, suffix)
        if a and b:
            res[suffix] = worst_mm(a, b)
    return max(res.values()) if res else float("nan")


def main(argv):
    show = "--print" in argv
    tolf = os.path.join(HERE, "tolerances.txt")
    if "--tol" in argv:
        tolf = argv[argv.index("--tol") + 1]
    args = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--tol")]
    out, ref, label = args[:3]
    tol = {}
    if not show:
        with open(tolf) as f:
            for line in f:
                p = line.split()
                if len(p) == 3 and not line.startswith("#"):
                    tol[(p[0], p[1])] = float(p[2])
    bad = 0
    compared = 0
    # a run that wrote nothing has no directory to find: every listed case
    # that has a reference run must have a run with this label
    if not show:
        for (case, solver) in sorted(tol):
            ref_dir = os.path.join(out, "%s_%s_%s" % (case, solver, ref))
            run_dir = os.path.join(out, "%s_%s_%s" % (case, solver, label))
            if os.path.isdir(ref_dir) and not os.path.isdir(run_dir):
                print("FAIL  %-5s %-4s  no %s run (it never started or wrote no output)" % (case, solver, label))
                bad = 1
    for name in sorted(os.listdir(out)):
        if not name.endswith("_" + label):
            continue
        case, solver = name[: -len(label) - 1].rsplit("_", 1)
        rdir = os.path.join(out, "%s_%s_%s" % (case, solver, ref))
        if not os.path.isdir(rdir):
            continue
        d = measure(rdir, os.path.join(out, name))
        compared += 1
        t = tol.get((case, solver))
        if show:
            print("%s %s %.3f" % (case, solver, d))
            continue
        if t is None:
            print("FAIL  %-5s %-4s  %.3f mm, no tolerance listed" % (case, solver, d))
            bad = 1
        elif not d <= t:
            print("FAIL  %-5s %-4s  %.3f mm > %.3f mm" % (case, solver, d, t))
            bad = 1
        else:
            print("ok    %-5s %-4s  %.3f mm <= %.3f mm" % (case, solver, d, t))
    if not show and compared == 0:
        print("FAIL  nothing to compare: no <case>_<solver>_%s run has a %s run" % (label, ref))
        bad = 1
    return bad


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
