#!/usr/bin/env python3
"""Time LISFLOOD-FP's test cases on the CPU solvers, Danu's devices and GPUs.

    bench.py BIN [--cases T01,T03] [--configs fv1:cpu,fv1:opencl,acc:opencl]
                 [--repeat 3] [--timeout 600] [--md FILE] [--work DIR]

A config is <solver>:<backend>:
    cpu      the stock CPU solver (GPU=none)
    devcpu   Danu's CPU device (fv1, fv2, dg2: DANU_SWE_BACKEND=cpu)
    opencl   Danu's OpenCL back end (acc: DANU_ACC_BACKEND=opencl)
    metal    Metal: Danu's back end for fv2, dg2 and acc; for fv1, 8.3's own
             Metal FV1 (the cuda keyword, no Danu device named)
    devmetal Danu's Metal device (fv1, fv2, dg2: DANU_SWE_BACKEND=metal)
    cuda     the executable's CUDA solvers (a CUDA build)

A run that takes longer than TIMEOUT seconds (default 600) is stopped and the
row says "timeout"; one slow config does not hold up the rest.

Each run is the whole lisflood process (start-up, input, output included),
repeated REPEAT times; the table gives the fastest and the median, the time
steps, and Mcell-steps/s (cells x steps / fastest time), which compares cases
of different size. Inputs come from run_suite.sh, which also makes each run's
.par file; so the numbers are for the same runs the tests check. DANU_SWE_BACKEND
and DANU_ACC_BACKEND in your environment are ignored (the config sets them);
DANU_OPENCL_DEVICE is passed through. Keep OMP
threads, power and thermal state the same between runs you compare.
"""
import os
import platform
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def env_for(solver, backend):
    e = {}
    gpu = "none"
    if backend == "cpu" and solver == "fv2":
        sys.exit("fv2 has no CPU scheme; use fv2:devcpu (Danu's CPU device) or a GPU backend")
    if backend == "cpu":
        pass
    elif backend == "devcpu":
        e["DANU_SWE_BACKEND"] = "cpu"
        gpu = "cuda"
    elif backend == "opencl":
        if solver == "acc":
            e["DANU_ACC_BACKEND"] = "opencl"
        else:
            e["DANU_SWE_BACKEND"] = "opencl"
            gpu = "cuda"
    elif backend == "metal":
        gpu = "cuda"
        if solver in ("fv2", "dg2"):
            e["DANU_SWE_BACKEND"] = "metal"
        # acc: the cuda keyword picks Metal on Apple Silicon; fv1: with no
        # Danu device named, the cuda keyword runs 8.3's own Metal FV1
    elif backend == "devmetal":
        if solver == "acc":
            sys.exit("devmetal is for fv1, fv2 and dg2; use metal for acc")
        e["DANU_SWE_BACKEND"] = "metal"
        gpu = "cuda"
    elif backend == "cuda":
        gpu = "cuda"
    else:
        sys.exit("unknown backend " + backend)
    return e, gpu


def cells(case_dir):
    for f in os.listdir(case_dir):
        if f.endswith((".dem", ".ascii", ".asc")):
            with open(os.path.join(case_dir, f)) as fh:
                try:
                    nc = int(fh.readline().split()[1])
                    nr = int(fh.readline().split()[1])
                    return nc * nr
                except (ValueError, IndexError):
                    continue
    return 0


def main(argv):
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 2
    binary = os.path.abspath(argv[0])

    def opt(name, default):
        return argv[argv.index(name) + 1] if name in argv else default

    cases = opt("--cases", "T01,T03,T031").split(",")
    configs = opt("--configs", "fv1:cpu,fv1:devcpu,fv2:devcpu,dg2:cpu,dg2:devcpu,acc:cpu").split(",")
    repeat = int(opt("--repeat", "3"))
    work = os.path.abspath(opt("--work", os.path.join(os.getcwd(), "bench_work")))
    md = opt("--md", None)
    timeout = float(opt("--timeout", "600"))

    lines = []
    lines.append("host: %s, %s, OMP_NUM_THREADS=%s" % (platform.platform(), platform.processor() or platform.machine(),
                                                          os.environ.get("OMP_NUM_THREADS", "default")))
    lines.append("")
    lines.append("| case | cells | solver | backend | fastest s | median s | steps | Mcell-steps/s |")
    lines.append("|---|---|---|---|---|---|---|---|")
    print("\n".join(lines), flush=True)
    for case in cases:
        for cfg in configs:
            solver, backend = cfg.split(":")
            print("# running %s %s:%s ..." % (case, solver, backend), file=sys.stderr, flush=True)
            extra, gpu = env_for(solver, backend)
            label = "B_%s_%s" % (solver, backend)
            # the back end is the config's alone: a DANU_*_BACKEND already in the
            # caller's environment would silently move every run to that device
            base = {k: v for k, v in os.environ.items()
                    if k not in ("DANU_SWE_BACKEND", "DANU_ACC_BACKEND")}
            env = dict(base, WORK=work, GPU=gpu, **extra)
            r = subprocess.run(["sh", os.path.join(HERE, "run_suite.sh"), binary, label, solver, case],
                               env=env, capture_output=True, text=True)
            res = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
            if not res or "rc=0" not in res[-1]:
                row = "| %s | | %s | %s | failed | | | |" % (case, solver, backend)
                print(row, flush=True)
                lines.append(row)
                continue
            out = os.path.join(work, "out", "%s_%s_%s" % (case, solver, label))
            data = os.path.join(work, "data", case)
            # run_suite.sh prints steps=- when the run left no .mass file
            steps_tok = res[-1].split("steps=")[1].strip()
            if not steps_tok.isdigit():
                row = "| %s | | %s | %s | failed (no .mass, steps=%s) | | | |" % (case, solver, backend, steps_tok)
                print(row, flush=True)
                lines.append(row)
                continue
            steps = int(steps_tok)
            times = []
            timed_out = False
            crashed = None
            for _ in range(repeat):
                t0 = time.perf_counter()
                try:
                    r2 = subprocess.run([binary, "-v", "-dirroot", out, os.path.join(out, "run.par")],
                                        cwd=data, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    break
                # a rerun that stopped early is not a time: it would be the fastest
                if r2.returncode != 0:
                    crashed = r2.returncode
                    break
                times.append(time.perf_counter() - t0)
            if crashed is not None:
                row = "| %s | | %s | %s | failed (rerun exit %d) | | | |" % (case, solver, backend, crashed)
                print(row, flush=True)
                lines.append(row)
                continue
            if timed_out or not times:
                row = "| %s | | %s | %s | timeout (> %d s) | | | |" % (case, solver, backend, int(timeout))
                print(row, flush=True)
                lines.append(row)
                continue
            n = cells(data)
            best = min(times)
            row = "| %s | %d | %s | %s | %.2f | %.2f | %d | %.1f |" % (
                case, n, solver, backend, best, statistics.median(times), steps, n * steps / best / 1e6)
            print(row, flush=True)
            lines.append(row)
    if md:
        with open(md, "w") as f:
            f.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
