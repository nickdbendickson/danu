#!/bin/sh
# Compile and run the OpenCL device-selection unit test (pure danu_opencl_order
# core in source/opencl/opencl_select.h). No OpenCL header or driver is needed:
# the part of the header that talks to OpenCL is only compiled after CL/cl.h.
# Exits non-zero if any assertion fails.
set -e
dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CXX=${CXX:-g++}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

echo "opencl_select unit test"
"$CXX" -std=c++14 -Wall -Wextra -O2 "$dir/test_opencl_select.cpp" -o "$out/t_select"
"$out/t_select"

echo "opencl_select unit test: passed"
