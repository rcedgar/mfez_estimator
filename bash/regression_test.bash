#!/bin/bash -e
# Build bin/mfez_estimator and check its Z output against the Python
# reference results in ../test_data/*_expected_z.tsv.
# Needs only g++ and python3 (core). Set WITH_PYTHON=1 to also rerun the
# numpy reference implementation and compare against that.

cd "$(dirname "$0")"
PY=${PY:-/home/bob/miniconda3/envs/std/bin/python}

bash build.bash
bash make_test_inputs.bash

fail=0
for name in rods_head1000 RODs_subset controls_subset ; do
	echo "=== $name"
	../bin/mfez_estimator \
		--input ../test_output/${name}_7cols.tsv \
		--output ../test_output/${name}_z.tsv
	python3 ../py/compare_z_tables.py \
		../test_data/${name}_expected_z.tsv \
		../test_output/${name}_z.tsv || fail=1
	if [ "$WITH_PYTHON" = 1 ] ; then
		$PY ../py/predict_z_7cols.py \
			--input ../test_output/${name}_7cols.tsv \
			--output ../test_output/${name}_python_z.tsv
		python3 ../py/compare_z_tables.py \
			../test_output/${name}_python_z.tsv \
			../test_output/${name}_z.tsv || fail=1
	fi
done

# Output must not depend on the number of threads.
echo "=== threads"
for t in 1 7 ; do
	../bin/mfez_estimator --threads $t \
		--input ../test_output/controls_subset_7cols.tsv \
		--output ../test_output/controls_subset_z_threads$t.tsv 2> /dev/null
	if cmp -s ../test_output/controls_subset_z.tsv ../test_output/controls_subset_z_threads$t.tsv ; then
		echo "PASS --threads $t output identical to default"
	else
		echo "FAIL --threads $t output differs"; fail=1
	fi
done

# Command-line handling: usage with no args, error on bad args.
../bin/mfez_estimator > ../test_output/usage.txt
grep -q "^Usage:" ../test_output/usage.txt || { echo "FAIL usage"; fail=1; }
if ../bin/mfez_estimator --bogus 2> ../test_output/cmdline_error.txt ; then
	echo "FAIL bad argument accepted"; fail=1
fi
grep -q "COMMAND LINE ERROR" ../test_output/cmdline_error.txt || { echo "FAIL command line error message"; fail=1; }
if ../bin/mfez_estimator --threads 0 --input x --output y 2> /dev/null ; then
	echo "FAIL --threads 0 accepted"; fail=1
fi

echo
if [ $fail = 0 ] ; then
	echo "REGRESSION TEST PASSED"
else
	echo "REGRESSION TEST FAILED"
	exit 1
fi
