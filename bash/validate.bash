#!/bin/bash -e
# Validation (not pass/fail): how well does predicted Z track measured Z,
# and is it a better class feature than MFE/L?
#  1. ROD subset: predicted Z vs measured shuffle Z (RNAfold --circ,
#     100 mononucleotide shuffles, from rce_assiniboine rnafold_fasta_z.py).
#  2. Control subset: holdout purity of predicted Z vs MFE/L as a 1-D
#     classifier of 17 control classes (py/compare_z_mfe_bins.py, needs
#     numpy + matplotlib).
# Run regression_test.bash first. Outputs go to ../test_output/.

cd "$(dirname "$0")"
PY=${PY:-/home/bob/miniconda3/envs/std/bin/python}

echo "=== ROD subset: predicted vs measured shuffle Z"
python3 ../py/correlate_shuffle_z.py \
	../test_data/RODs_subset_shuffle_z.tsv \
	../test_output/RODs_subset_z.tsv \
	../test_output/RODs_subset_measured_vs_predicted_z.tsv \
	| tee ../test_output/RODs_subset_z_correlation.txt

echo
echo "=== Control subset: predicted Z vs MFE/L class purity"
# Join class column with C++ Z (same row order).
paste <(cut -f1,3,4,9 ../test_data/controls_subset.tsv) \
	<(cut -f4 ../test_output/controls_subset_z.tsv | sed '1s/.*/predicted_Z/') \
	> ../test_output/controls_subset_class_z.tsv
$PY ../py/compare_z_mfe_bins.py \
	--input ../test_output/controls_subset_class_z.tsv \
	--outdir ../test_output
