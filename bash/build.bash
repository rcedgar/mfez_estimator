#!/bin/bash -e
# Build bin/mfez_estimator (Linux). Run from bash/.
# Portable x86-64 binary: AVX2 (x86-64-v3) allowed, nothing newer.
# -ffp-contract=off keeps results independent of FMA availability.

cd "$(dirname "$0")"

python3 ../py/make_grid_header.py ../data/rnafold_grid_mean_var.tsv ../src/grid_data.h

mkdir -p ../bin
g++ -std=c++17 -O3 -march=x86-64-v3 -mtune=generic -ffp-contract=off \
	-Wall -Wextra \
	-static \
	-o ../bin/mfez_estimator \
	../src/main.cpp ../src/mfez.cpp

ls -l ../bin/mfez_estimator
