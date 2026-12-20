#!/usr/bin/env python3
"""Check the .stage (or .velocity) file of a Danu device run against the stock
CPU run of the same deck.

    check_stage.py REF DEV [--mm N] [--dt S]

Both files must have the same header (the stage list with its elevations,
"n/a" for points off the grid, and the same point count), the same number of
rows, one per mass interval, and the same column layout per row ("-" for the
points off the grid). The times of matching rows must agree within --dt seconds
(default 1: the device driver, like 8.3's CUDA solvers, writes its first row
after the first step rather than at t = 0) and, with --mm, the depths within
that many millimetres. Exit status 1 with the first difference on stderr.

Danu 2026-12-20 (#52): the device driver's sample buffer overran when the stage
file declared no points, so a deck with 0 points is checked like any other.
"""
import sys


def load(path):
    header, rows = [], []
    with open(path) as f:
        lines = [l.rstrip("\r\n") for l in f]
    i = 0
    while i < len(lines) and not lines[i].startswith("Time;"):
        header.append(lines[i])
        i += 1
    if i == len(lines):
        raise SystemExit("%s: no 'Time;' line" % path)
    header.append(lines[i])
    for l in lines[i + 1:]:
        if l.strip():
            rows.append(l.replace("-\t", " - ").split())
    return header, rows


def main(argv):
    mm = None
    dt = 1.0
    args = []
    k = 0
    while k < len(argv):
        if argv[k] == "--mm":
            mm = float(argv[k + 1]); k += 2
        elif argv[k] == "--dt":
            dt = float(argv[k + 1]); k += 2
        else:
            args.append(argv[k]); k += 1
    if len(args) != 2:
        raise SystemExit(__doc__)
    ref_h, ref_r = load(args[0])
    dev_h, dev_r = load(args[1])
    # the device driver does not know the name of the gauge file, so the
    # "locations from:" line may name it or not: compare the rest
    strip = lambda h: [l for l in h if "locations from:" not in l]
    if strip(ref_h) != strip(dev_h):
        sys.stderr.write("headers differ:\n  %s\n  %s\n" % (strip(ref_h), strip(dev_h)))
        return 1
    if len(ref_r) != len(dev_r):
        sys.stderr.write("row count differs: %d (reference) vs %d\n" % (len(ref_r), len(dev_r)))
        return 1
    ncol = int(ref_h[-1].split()[-1]) + 1   # "Time; stages 1 to N": time + N
    for n, (a, b) in enumerate(zip(ref_r, dev_r)):
        if len(a) != ncol or len(b) != ncol:
            sys.stderr.write("row %d: %d columns expected, got %d (reference) and %d\n" % (n, ncol, len(a), len(b)))
            return 1
        if abs(float(a[0]) - float(b[0])) > dt:
            sys.stderr.write("row %d: time %s vs %s\n" % (n, a[0], b[0]))
            return 1
        for c in range(1, ncol):
            if (a[c] == "-") != (b[c] == "-"):
                sys.stderr.write("row %d column %d: %s vs %s\n" % (n, c, a[c], b[c]))
                return 1
            if mm is not None and a[c] != "-" and abs(float(a[c]) - float(b[c])) * 1000.0 > mm:
                sys.stderr.write("row %d column %d: %s vs %s differ by more than %g mm\n" % (n, c, a[c], b[c], mm))
                return 1
    print("ok: %d rows of %d columns%s" % (len(ref_r), ncol, "" if mm is None else ", within %g mm" % mm))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
