#!/usr/bin/env python3
"""Compare measured shuffle Z with mfez_estimator predicted Z (core Python only).

Measured Z (label, Z) comes from folding each sequence plus 100 mononucleotide
shuffles with RNAfold --circ (rnafold_fasta_z.py in rce_assiniboine).
Predicted Z is mfez_estimator output (label, MFE, length, Z). Rows are joined
on the label after the last '|'. Prints n, Pearson r, Spearman rho, median of
predicted - measured, and writes a joined TSV if a third path is given.

Usage: correlate_shuffle_z.py MEASURED.tsv PREDICTED.tsv [JOINED.tsv]
"""

from __future__ import annotations

import math
import statistics
import sys


def _key(label: str) -> str:
    return label.split("|")[-1]


def _read(path: str, z_col: str) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(path, "r", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\r\n").split("\t")
        li = header.index("label")
        zi = header.index(z_col)
        for line in handle:
            f = line.rstrip("\r\n").split("\t")
            if len(f) > zi and f[zi] != "":
                out[_key(f[li])] = float(f[zi])
    return out


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _pearson(x: list[float], y: list[float]) -> float:
    mx = statistics.fmean(x)
    my = statistics.fmean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy)


def main() -> None:
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    measured = _read(sys.argv[1], "Z")
    predicted = _read(sys.argv[2], "Z")
    keys = [k for k in measured if k in predicted]
    if len(keys) < 3:
        sys.exit("ERROR: fewer than 3 labels with both measured and predicted Z")
    x = [measured[k] for k in keys]
    y = [predicted[k] for k in keys]
    print(f"n={len(keys)}")
    print(f"pearson_r={_pearson(x, y):.4f}")
    print(f"spearman_rho={_pearson(_ranks(x), _ranks(y)):.4f}")
    print(f"median_predicted_minus_measured={statistics.median(b - a for a, b in zip(x, y)):.4f}")
    if len(sys.argv) == 4:
        with open(sys.argv[3], "w", encoding="utf-8", newline="\n") as out:
            out.write("label\tmeasured_Z\tpredicted_Z\n")
            for k, a, b in zip(keys, x, y):
                out.write(f"{k}\t{a:.6g}\t{b:.6g}\n")


if __name__ == "__main__":
    main()
