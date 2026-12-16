# Agent rules

Shared rules for every coding agent in this repo (Claude Code, the Grok terminal, Grok Build). `CLAUDE.md` only imports this file, so edit the rules here.

## What this is

Danu, a fork of LISFLOOD-FP 8.3 that adds OpenCL and Metal GPU paths for ACC, FV2 and DG2. See `FORK.md` for the fork's goals. C++ source in `source/`.

## Build and test

- Build (needs CMake, plus NetCDF and libnuma on Linux):
  `cmake -S source -B build -DCMAKE_BUILD_TYPE=Release` then `cmake --build build -j4 --target lisflood generateDG2DEM generateDG2start`.
  For single precision, add `-D_CONFIG=$PWD/config.float.cmake` and build into `buildf`.
- Small CPU cases: `WORK=$PWD/work sh tests/run_suite.sh build/lisflood C1 fv1,dg2,acc fv1,T01,T02,T03,T030,T031`, then compare with `python3 tests/compare_suite.py`.
- Backend check: `tests/check_backends.sh buildf/lisflood`.

## Branches and pull requests

- Never commit to `main` or push to it. Every change lands through a pull request that PierreD reviews. Don't merge pull requests yourself.
- The folder you are working in picks your branch prefix:
  - `C:\Workspaces\agents\claude\...` uses `claude/<task>`
  - `C:\Workspaces\agents\grok-bot\...` uses `grok-bot/<task>`
  - `C:\Workspaces\agents\grok-build\...` uses `grok-build/<task>`
  - Cloud Grok Build sessions keep the `cursor/...` branch names they are given.
- Start each task from fresh `main`: `git fetch origin` then `git switch -c <prefix>/<task> origin/main`.
- Push when a piece of work is done: `git push -u origin <branch>`. Work that is only on the PC is not backed up.
- Stay in your own folder. Don't edit `C:\Workspaces\localrepo` (it stays on `main` as the source for the worktrees) or another agent's folder.

## Hygiene

- Don't commit secrets, credentials, build output, or `__pycache__` / `.pyc` files.
- Run the tests that cover what you changed before you push, and say in the pull request what you ran.
