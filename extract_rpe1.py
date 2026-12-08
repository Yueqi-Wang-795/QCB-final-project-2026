"""Extract the human RPE-1 tables of the Cell Reports 2026 paper into slim CSVs.

Only the columns the model comparison needs are kept; the source workbooks are
10-20 MB each and are read once.
"""
from __future__ import annotations

import os

import openpyxl
import pandas as pd

SRC = os.environ.get(
    "GD_RPE1",
    "../thesis/Final Project/Cell size-dependent mRNA transcription drives proteome remodeling (2026)",
)
OUT = os.environ.get("GD_OUT", "data")


def sheet_to_frame(path: str, sheet: str) -> pd.DataFrame:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    head = [str(c) if c is not None else f"c{i}" for i, c in enumerate(rows[0])]
    return pd.DataFrame(rows[1:], columns=head)


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [
        ("mmc5.xlsx", "gene_slopes", "rpe1_mrna_slopes.csv"),
        ("mmc3.xlsx", "proteins", "rpe1_prot_slopes.csv"),
        ("mmc6.xlsx", "mRNA_half_life", "rpe1_mrna_halflife.csv"),
        ("mmc4.xlsx", "proteins", "rpe1_prot_halflife.csv"),
    ]
    for fn, sheet, out in jobs:
        df = sheet_to_frame(os.path.join(SRC, fn), sheet)
        df.to_csv(os.path.join(OUT, out), index=False)
        print("%-28s %6d rows  %s" % (out, len(df), list(df.columns)[:6]))


if __name__ == "__main__":
    main()
