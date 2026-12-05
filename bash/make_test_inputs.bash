#!/bin/bash -e
# Make the 7-column inputs for the regression tests in ../test_output/.
# Runs RNAfold --circ on the ROD subset only if ../test_data/RODs_subset_rnafold.txt
# is missing (it is committed, so RNAfold is normally not needed).
# Run from bash/ (the script cd's there itself).

cd "$(dirname "$0")"
mkdir -p ../test_output

RNAFOLD=${RNAFOLD:-/home/bob/miniconda3/envs/std/bin/RNAfold}
FOLD=../test_data/RODs_subset_rnafold.txt
if [ ! -s $FOLD ] ; then
	echo "Running RNAfold --circ on ../test_data/RODs_subset.fa"
	$RNAFOLD --version
	$RNAFOLD --circ --noPS --jobs=8 < ../test_data/RODs_subset.fa > $FOLD
fi

# ROD subset: label length MFE NA NC NG NT from FASTA + RNAfold output.
python3 ../py/rnafold_to_7cols.py \
	../test_data/RODs_subset.fa $FOLD \
	../test_output/RODs_subset_7cols.tsv

# Control subset: columns label group class L NA NC NG NT MFE -> 7 columns.
awk -F'\t' 'NR>1 { print $1"\t"$4"\t"$9"\t"$5"\t"$6"\t"$7"\t"$8 }' \
	../test_data/controls_subset.tsv \
	> ../test_output/controls_subset_7cols.tsv

# First 1000 ROD v1.1 contigs (7-column table already).
cp ../test_data/rods_head1000_7cols.tsv ../test_output/rods_head1000_7cols.tsv
