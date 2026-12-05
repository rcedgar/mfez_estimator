#!/bin/bash -e
# Regenerate ../test_data/*_expected_z.tsv with the Python reference
# implementation (py/predict_z_7cols.py, needs numpy).
# Only needed if the model or test inputs change on purpose.

cd "$(dirname "$0")"
PY=${PY:-/home/bob/miniconda3/envs/std/bin/python}

bash make_test_inputs.bash

for name in rods_head1000 RODs_subset controls_subset ; do
	$PY ../py/predict_z_7cols.py \
		--input ../test_output/${name}_7cols.tsv \
		--output ../test_data/${name}_expected_z.tsv
done
