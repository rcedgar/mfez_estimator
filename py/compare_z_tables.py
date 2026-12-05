#!/usr/bin/env python3
"""Compare two label/MFE/length/Z tables row by row (core Python only).

Rows must be in the same order with identical label, MFE and length text.
Z must be blank in both, or both numeric with

    |z1 - z2| <= abs_tol + rel_tol * max(|z1|, |z2|)

Z is printed with 6 significant digits, so the default tolerance allows a
last-digit rounding difference. Prints a summary and exits 1 on failure.

Usage: compare_z_tables.py EXPECTED.tsv ACTUAL.tsv [--abs-tol X] [--rel-tol Y]
"""

from __future__ import annotations

import argparse
import sys


def _read(path: str) -> list[list[str]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        lines = [line.rstrip("\r\n") for line in handle]
    rows = [line.split("\t") for line in lines if line]
    if not rows or rows[0][:4] != ["label", "MFE", "length", "Z"]:
        sys.exit(f"ERROR: {path} does not start with header label MFE length Z")
    return rows[1:]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("expected")
    parser.add_argument("actual")
    parser.add_argument("--abs-tol", type=float, default=2e-5)
    parser.add_argument("--rel-tol", type=float, default=2e-5)
    args = parser.parse_args()

    expected = _read(args.expected)
    actual = _read(args.actual)
    if len(expected) != len(actual):
        print(f"FAIL row count {len(expected)} expected, {len(actual)} actual")
        sys.exit(1)

    n_identical = 0
    n_close = 0
    n_bad = 0
    max_diff = 0.0
    for line_number, (e, a) in enumerate(zip(expected, actual), start=2):
        if e[:3] != a[:3]:
            print(f"FAIL line {line_number}: label/MFE/length differ: {e[:3]} vs {a[:3]}")
            sys.exit(1)
        if e[3] == a[3]:
            n_identical += 1
            continue
        if e[3] == "" or a[3] == "":
            n_bad += 1
            print(f"MISMATCH line {line_number} {e[0]}: Z '{e[3]}' vs '{a[3]}'")
            continue
        z1 = float(e[3])
        z2 = float(a[3])
        diff = abs(z1 - z2)
        max_diff = max(max_diff, diff)
        if diff <= args.abs_tol + args.rel_tol * max(abs(z1), abs(z2)):
            n_close += 1
        else:
            n_bad += 1
            print(f"MISMATCH line {line_number} {e[0]}: Z {e[3]} vs {a[3]}")

    status = "PASS" if n_bad == 0 else "FAIL"
    print(
        f"{status} rows={len(expected)} identical={n_identical} "
        f"within_tol={n_close} mismatched={n_bad} max_abs_diff={max_diff:.3g}"
    )
    sys.exit(0 if n_bad == 0 else 1)


if __name__ == "__main__":
    main()
