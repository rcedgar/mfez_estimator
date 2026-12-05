#!/usr/bin/env python3
"""Reference Python implementation of mfez_estimator (needs numpy).

Self-contained copy of predict_z_7cols.py + the local-fit part of
mfe_pair_fit.py from the rce_assiniboine repo. The C++ binary is tested
against this script.

Input is a headerless TSV with columns label, length, MFE, NA, NC, NG, NT.
For each row, the RNAfold null model grid (data/rnafold_grid_mean_var.tsv)
is fit locally by weighted least squares. Grid row weight is

    n * exp(-0.5 * (||f - f_query||^2 / sigma_f^2 + log(L/L_query)^2 / sigma_L^2))

with sigma_f = 0.0625 and sigma_L = log(1.2). Rows with weight below 1e-6
of the maximum are dropped. Features are intercept, fA, fC, fG, fC*fG,
fA*fT, fG*fT, 1/L and the squares of the three pairing products. cmean and
cstddev are fit separately, then

    pred_mean = cmean_hat * L / 100
    pred_sd = cstddev_hat * L / 100
    Z = (MFE - pred_mean) / pred_sd

Output is label, MFE, length, Z (label, MFE and length copied as text).
Z is blank when length is not positive, MFE is not finite, or pred_sd is
not positive.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_N_FIELDS = 7
_SIGMA_COMPOSITION = 0.0625
_SIGMA_LOG_L = math.log(1.2)
_LOCAL_WEIGHT_FLOOR = 1e-6


def _die(message: str) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(1)


def _features(length, fA, fC, fG, fT) -> np.ndarray:
    pairing_cg = fC * fG
    pairing_at = fA * fT
    pairing_gt = fG * fT
    return np.column_stack(
        [
            np.ones_like(length, dtype=np.float64),
            fA,
            fC,
            fG,
            pairing_cg,
            pairing_at,
            pairing_gt,
            1.0 / length,
            pairing_cg**2,
            pairing_at**2,
            pairing_gt**2,
        ]
    )


def load_grid(path: Path) -> dict[str, np.ndarray]:
    try:
        data = np.loadtxt(path, comments="#", dtype=np.float64, ndmin=2)
    except OSError as exc:
        _die(f"ERROR: cannot read '{path}': {exc.strerror or exc}")
    except ValueError as exc:
        _die(f"ERROR: cannot parse '{path}': {exc}")
    if data.size == 0 or data.shape[1] != 10:
        _die(f"ERROR: expected 10 columns in {path}")
    return {
        "L": data[:, 0],
        "fA": data[:, 1],
        "fC": data[:, 2],
        "fG": data[:, 3],
        "fT": data[:, 4],
        "n": data[:, 5],
        "cmean": data[:, 8],
        "cstddev": data[:, 9],
    }


def _z_score(mfe: float, mean: float, sd: float) -> float | None:
    if not (math.isfinite(mfe) and math.isfinite(mean) and math.isfinite(sd) and sd > 0.0):
        return None
    return (mfe - mean) / sd


def predict(grid: dict[str, np.ndarray], features: np.ndarray, length: float, freqs, mfe):
    """Return (pred_mean, pred_sd, Z or None) for one query."""
    distance2 = sum((column - freq) ** 2 for column, freq in zip((grid["fA"], grid["fC"], grid["fG"], grid["fT"]), freqs))
    log_length = np.log(grid["L"] / length)
    raw_weight = grid["n"] * np.exp(
        -0.5 * (distance2 / _SIGMA_COMPOSITION**2 + log_length**2 / _SIGMA_LOG_L**2)
    )
    keep = raw_weight > raw_weight.max() * _LOCAL_WEIGHT_FLOOR
    weight = np.sqrt(raw_weight[keep])
    design = features[keep] * weight[:, None]
    cmean_coef = np.linalg.lstsq(design, grid["cmean"][keep] * weight, rcond=None)[0]
    csd_coef = np.linalg.lstsq(design, grid["cstddev"][keep] * weight, rcond=None)[0]
    point = _features(np.array([length]), *(np.array([f]) for f in freqs))
    pred_mean = (point @ cmean_coef).item() * length / 100.0
    pred_sd = (point @ csd_coef).item() * length / 100.0
    if mfe is None:
        return pred_mean, pred_sd, None
    return pred_mean, pred_sd, _z_score(mfe, pred_mean, pred_sd)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict Z from a 7-column MFE table (reference implementation).")
    parser.add_argument("--input", required=True, help="Headerless TSV: label length MFE NA NC NG NT")
    parser.add_argument("--output", required=True, help="TSV: label MFE length Z")
    parser.add_argument("--grid", help="RNAfold mean/variance grid (default: data/rnafold_grid_mean_var.tsv)")
    args = parser.parse_args(argv)
    grid_path = Path(args.grid) if args.grid else _ROOT / "data" / "rnafold_grid_mean_var.tsv"
    grid = load_grid(grid_path)
    features = _features(grid["L"], grid["fA"], grid["fC"], grid["fG"], grid["fT"])

    n_rows = 0
    scored = 0
    input_path = Path(args.input)
    try:
        with input_path.open("r", encoding="utf-8", newline="") as src, open(
            args.output, "w", encoding="utf-8", newline="\n"
        ) as dst:
            dst.write("label\tMFE\tlength\tZ\n")
            for line_number, line in enumerate(src, start=1):
                text = line.rstrip("\r\n")
                if not text:
                    continue
                fields = text.split("\t")
                if len(fields) != _N_FIELDS:
                    _die(f"ERROR: {input_path}:{line_number} expected {_N_FIELDS} columns")
                label, length_text, mfe_text = fields[0], fields[1], fields[2]
                try:
                    length = int(length_text)
                    counts = [int(x) for x in fields[3:]]
                    mfe = float(mfe_text)
                except ValueError:
                    _die(f"ERROR: {input_path}:{line_number} has a non-numeric length, MFE, or count")
                n_rows += 1
                z_text = ""
                if length > 0:
                    freqs = [c / float(length) for c in counts]
                    _m, _s, z = predict(grid, features, float(length), freqs, mfe if math.isfinite(mfe) else None)
                    if z is not None and math.isfinite(z):
                        z_text = f"{z:.6g}"
                        scored += 1
                dst.write(f"{label}\t{mfe_text}\t{length_text}\t{z_text}\n")
    except OSError as exc:
        _die(f"ERROR: {exc}")
    if n_rows == 0:
        _die(f"ERROR: no rows in {input_path}")
    print(f"rows {n_rows}", file=sys.stderr)
    print(f"scored {scored}", file=sys.stderr)


if __name__ == "__main__":
    main()
