#!/bin/sh
# Compile and run the danu_shell shell-quoting unit test for both the POSIX and the
# Windows (cmd.exe) quoting branches. The Windows branch is selected with -D_WIN32
# and (via DANU_SHELL_QUOTE_ONLY in the test) needs no Windows headers, so it is
# exercised on the Linux CI runner too. Exits non-zero if any assertion fails.
set -e
dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CXX=${CXX:-g++}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

echo "danu_shell unit test: POSIX branch"
"$CXX" -std=c++14 -Wall -Wextra -O2 "$dir/test_shell_quote.cpp" -o "$out/t_posix"
"$out/t_posix"

echo "danu_shell unit test: Windows (cmd.exe) branch"
"$CXX" -std=c++14 -Wall -Wextra -O2 -D_WIN32 "$dir/test_shell_quote.cpp" -o "$out/t_win"
"$out/t_win"

echo "danu_shell unit test: all branches passed"
