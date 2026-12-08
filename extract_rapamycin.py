"""Extract the rapamycin / size-slope table of Lanz et al. 2022 (Front Cell Dev Biol).

Table 3 and Table 4 carry, per protein, the 48h/0h rapamycin log2 ratio and the
mean protein size slope measured in RPE cells.  Together they give the
quantitative form of the claim that the size response resembles the
growth-rate-inhibition response, which the model has to reproduce as a
qualitative property.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "thesis", "Final Project",
    "Delinearation of proteome changes driven by cell size and growth rate (2022)",
)
OUT = os.environ.get("GD_RPE1_OUT", "data")


def main():
    os.makedirs(OUT, exist_ok=True)
    frames = []
    for name, tag in (("Table 3.XLSX", "pc1"), ("Table 4.XLSX", "pc2")):
        d = pd.read_excel(os.path.join(SRC, name))
        d = d.rename(columns={
            "Protein (UniProtKB ID)": "entry",
            "Description": "description",
            "Mean 48h/0h Rapamycin Ratio (log2)": "rapa_log2",
            "Mean Protein Slope Value (Lanz et al. 2022)": "size_slope",
            "Weight coefficient": "weight_" + tag,
        })
        d["component"] = tag
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    for c in ("rapa_log2", "size_slope"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["rapa_log2", "size_slope"])
    path = os.path.join(OUT, "rpe1_rapamycin_size.csv")
    df.to_csv(path, index=False)

    print("rows %d  -> %s" % (len(df), path))
    print("rapa_log2  mean %+.4f sd %.4f" % (df["rapa_log2"].mean(), df["rapa_log2"].std()))
    print("size_slope mean %+.4f sd %.4f" % (df["size_slope"].mean(), df["size_slope"].std()))
    print("corr(rapa, size slope) = %+.4f"
          % np.corrcoef(df["rapa_log2"], df["size_slope"])[0, 1])
    r = np.corrcoef(df["rapa_log2"], df["size_slope"])[0, 1]
    print("share with rapa<0 and slope<0: %.3f"
          % np.mean((df["rapa_log2"] < 0) & (df["size_slope"] < 0)))
    print("share with rapa<0 and slope>0: %.3f"
          % np.mean((df["rapa_log2"] < 0) & (df["size_slope"] > 0)))
    print("r = %+.3f  -> size-driven changes are %s with the rapamycin response"
          % (r, "concordant" if r > 0 else "anti-concordant"))


if __name__ == "__main__":
    main(*sys.argv[1:])
