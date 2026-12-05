#!/bin/bash -e
# Build bin/mfez_estimator (Linux). Run from bash/.
# Portable x86-64 binary: AVX2 (x86-64-v3) allowed, nothing newer.
# -ffp-contract=off keeps results independent of FMA availability.

cd "$(dirname "$0")"

python3 ../py/make_grid_header.py ../data/rnafold_grid_mean_var.tsv ../src/grid_data.h

# Short hash of the current commit, shown in the version string.
# Commit before building a release so the hash names the released source.
GIT_HASH=$(git -C .. rev-parse --short=7 HEAD 2> /dev/null || echo unknown)

mkdir -p ../bin
g++ -std=c++17 -O3 -march=x86-64-v3 -mtune=generic -ffp-contract=off -pthread \
	-DGIT_HASH="\"$GIT_HASH\"" \
	-Wall -Wextra \
	-static \
	-o ../bin/mfez_estimator \
	../src/main.cpp ../src/mfez.cpp

ls -l ../bin/mfez_estimator
../bin/mfez_estimator --version
