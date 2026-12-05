# mfez_estimator

Predicts the RNAfold `--circ` MFE Z-score of a circular RNA from its MFE,
length and base composition, without folding shuffled sequences.

The usual Z-score folds the sequence plus ~100 mononucleotide shuffles and
computes `(MFE - mean) / sd` over the shuffles. mfez_estimator replaces the
shuffles with a null model fit to a grid of precomputed RNAfold shuffle
statistics. The grid covers lengths 240 to 6346 and base compositions in steps
of 0.125. It is hard-coded into the binary, so only the real sequence has to
be folded.

This is a C++ port of `py/predict_z_7cols.py` from the rce_assiniboine repo.
It gives the same output to all 6 printed digits on every test row.

## Usage

```
mfez_estimator --input IN.tsv --output OUT.tsv [--threads N]
```

| Option | Meaning |
|---|---|
| `--input FILE` | Headerless TSV, 7 columns: `label length MFE NA NC NG NT`. NA..NT are base counts. MFE is from `RNAfold --circ`. `-` = stdin. |
| `--output FILE` | TSV with header `label MFE length Z`. `-` = stdout. |
| `--threads N` | Worker threads, default min(cores, 10). Output does not depend on N. |
| `--version` | Show version, e.g. `mfez_estimator v1.0.a1fc2ab`. The suffix is the short git hash of the source commit. |
| `-h`, `--help` | Show usage. |

The label, MFE and length are copied unchanged from the input. Z is blank when
the length is ≤ 0, the MFE is not finite, or the predicted sd is ≤ 0. The row,
scored and thread counts go to stderr.

Speed on the 681k-row control set: 35 s with 1 thread, 4.0 s with 10, and
1.3 s with 64. Rows are read and written by the main thread in batches, in
input order. Only the Z computation runs in parallel, and each thread has its
own model workspace.

Example input row:

```
DRR000426_1011226_circle_1011226	262	-161.7	46	56	83	77
```

Output:

```
label	MFE	length	Z
DRR000426_1011226_circle_1011226	-161.7	262	-15.3008
```

## Model

The grid is `data/rnafold_grid_mean_var.tsv` (2586 rows). Each row has a
length L, base frequencies fA..fT, the number of shuffles n, and
`cmean`/`cstddev`, which are the shuffle MFE mean and sd per 100 nt.

For each query with length L and frequencies f, every grid row gets the weight

```
w = n * exp(-0.5 * (||f_grid - f||^2 / 0.0625^2 + log(L_grid/L)^2 / log(1.2)^2))
```

Rows with weights below 1e-6 of the largest weight are dropped. `cmean` and
`cstddev` are each fit by weighted least squares on 11 features: 1, fA, fC,
fG, fC·fG, fA·fT, fG·fT, 1/L, and (fC·fG)², (fA·fT)², (fG·fT)². The solver is
Householder QR followed by a Jacobi SVD, giving the minimum-norm solution with
the same rank cutoff as `numpy.linalg.lstsq(rcond=None)`. Then

```
pred_mean = cmean_hat * L / 100
pred_sd   = cstddev_hat * L / 100
Z         = (MFE - pred_mean) / pred_sd
```

## Build

```
cd bash
bash build.bash        # -> bin/mfez_estimator (static, x86-64-v3 / AVX2)
```

`build.bash` regenerates `src/grid_data.h` from `data/rnafold_grid_mean_var.tsv`
with `py/make_grid_header.py`. To change the training data, replace the TSV and
rebuild.

## Tests

```
cd bash
bash regression_test.bash                  # needs g++ and python3 only
WITH_PYTHON=1 bash regression_test.bash    # also reruns the numpy reference
bash validate.bash                         # needs numpy + matplotlib (conda env std)
```

`regression_test.bash` builds the binary, makes the inputs in `test_output/`
(`make_test_inputs.bash`), and compares the C++ Z values with the Python
reference output in `test_data/*_expected_z.tsv` (`py/compare_z_tables.py`).
It also checks that `--threads 1` and `--threads 7` give output identical to
the default, and checks the command-line handling. There are three test sets:

| Set | Rows | Source |
|---|---|---|
| `rods_head1000` | 1000 | First 1000 ROD v1.1 contigs, 7-column table |
| `RODs_subset` | 100 | `test_data/RODs_subset.fa`, folded with `RNAfold --circ` |
| `controls_subset` | 15588 | Up to 1000 per class from 17 control classes (VLEs, viroids, ssDNA viruses, human circRNAs, ...) |

The RNAfold output for the ROD subset is committed as
`test_data/RODs_subset_rnafold.txt`. If that file is missing,
`make_test_inputs.bash` reruns `RNAfold --circ` (ViennaRNA 2.4.7; override the
path with `RNAFOLD=...`). Deleting the file and rerunning reproduces it byte
for byte.

`bash/make_expected.bash` regenerates the expected outputs with the reference
implementation `py/predict_z_7cols.py`. That script is a self-contained copy
of the original numpy code.

`validate.bash` is a quality check, not a pass/fail test:

1. **Predicted vs measured Z on the ROD subset.** Measured Z
   (`test_data/RODs_subset_shuffle_z.tsv`) uses 100 shuffles folded with
   `RNAfold --circ`. Current result: Pearson r = 0.998, Spearman ρ = 0.991,
   median(predicted − measured) = −0.15.
2. **Predicted Z vs MFE/L as a 1-D class feature** on the controls subset
   (`py/compare_z_mfe_bins.py`). Bins are fit on half the data to maximize
   class-balanced recall, then scored on the other half, over 10 holdouts.
   Current result at K = 16 bins: predicted Z 0.285, MFE/L 0.400 (chance 1/17
   = 0.059). This matches the full 681k-row control set in rce_assiniboine
   (0.284 and 0.403). Writes `test_output/z_vs_mfe_purity.{tsv,png}`.

## Layout

```
bash/       build.bash, regression_test.bash, validate.bash, make_test_inputs.bash, make_expected.bash
py/         predict_z_7cols.py (numpy reference), make_grid_header.py, rnafold_to_7cols.py,
            compare_z_tables.py, correlate_shuffle_z.py, compare_z_mfe_bins.py
src/        main.cpp (CLI, I/O), mfez.cpp/.h (model, least squares), grid_data.h (generated), asserta.h
data/       rnafold_grid_mean_var.tsv (training grid)
test_data/  test inputs and expected outputs
bin/        mfez_estimator (built, not committed)
test_output/  test results (not committed)
```
