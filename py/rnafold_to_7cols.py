#!/usr/bin/env python3
"""Make the mfez_estimator 7-column input from a FASTA and its RNAfold output.

Columns: label, length, MFE, NA, NC, NG, NT (headerless TSV).
label is the first token of the FASTA header. length is the sequence length.
Counts are taken after upper-casing and U -> T. MFE is the energy text from
the end of the RNAfold structure line, e.g. "-99.10". Core Python only.

Usage: rnafold_to_7cols.py SEQS.fa RNAFOLD_OUTPUT.txt OUT.tsv
"""

from __future__ import annotations

import re
import sys

_MFE_AT_END = re.compile(r"\(\s*([-+]?[0-9.]+)\s*\)\s*$")


def _read_fasta(path: str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    label = None
    parts: list[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if label is not None:
                    records.append((label, "".join(parts)))
                fields = line[1:].split()
                label = fields[0] if fields else f"record_{len(records) + 1}"
                parts = []
            else:
                parts.append(line)
    if label is not None:
        records.append((label, "".join(parts)))
    return records


def _read_rnafold(path: str) -> dict[str, str]:
    energies: dict[str, str] = {}
    label = None
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip("\r\n")
            if line.startswith(">"):
                fields = line[1:].split()
                label = fields[0] if fields else None
                continue
            found = _MFE_AT_END.search(line)
            if found and label is not None and label not in energies:
                energies[label] = found.group(1)
    return energies


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    fasta_path, fold_path, out_path = sys.argv[1:]
    records = _read_fasta(fasta_path)
    energies = _read_rnafold(fold_path)
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        for label, seq in records:
            if label not in energies:
                sys.exit(f"ERROR: no RNAfold MFE for {label} in {fold_path}")
            seq = seq.upper().replace("U", "T")
            counts = [seq.count(base) for base in "ACGT"]
            out.write("\t".join([label, str(len(seq)), energies[label]] + [str(c) for c in counts]) + "\n")
    print(f"wrote {out_path} ({len(records)} rows)")


if __name__ == "__main__":
    main()
