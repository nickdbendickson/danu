#!/bin/sh
# Compile and run the danu_token parser-helper unit test (pure danu_scan_token core).
# The core has no platform branch, so one compile covers every target; -D_WIN32 is also
# built for parity with the shell-quoting test and to catch any accidental platform use.
# Exits non-zero if any assertion fails.
set -e
dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CXX=${CXX:-g++}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

echo "danu_token unit test: default build"
"$CXX" -std=c++14 -Wall -Wextra -O2 "$dir/test_token.cpp" -o "$out/t_default"
"$out/t_default"

echo "danu_token unit test: -D_WIN32 build"
"$CXX" -std=c++14 -Wall -Wextra -O2 -D_WIN32 "$dir/test_token.cpp" -o "$out/t_win"
"$out/t_win"

echo "danu_token unit test: all builds passed"
