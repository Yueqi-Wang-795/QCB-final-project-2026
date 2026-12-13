"""Checks behind the rapamycin section: the published panel's filter against the
peptide count, and the chromatin class spreads inside that panel.

Writes out/rapa_check.txt.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import rapamycin_test as P

LINES: list[str] = []


def say(*a) -> None:
    s = " ".join(str(x) for x in a)
    LINES.append(s)
    print(s, flush=True)


def main() -> None:
    d = pd.read_csv(os.path.join(P.DATA_DIR, "l22_rapamycin.csv"))
    pc = pd.read_csv(os.path.join(P.DATA_DIR, "rpe1_rapamycin_size.csv"))
    say("table %d rows, columns %s" % (len(d), list(d.columns)))
    say("pc union %d rows, components %s"
        % (len(pc), sorted(pc["component"].dropna().unique())))
    first = d["gene"].fillna("").astype(str).str.split().str[0].fillna("")
    d["chromatin"] = first.str.contains(P.CHROMATIN, na=False).to_numpy(bool)
    d["core"] = first.str.contains(P.CORE_HISTONE, na=False).to_numpy(bool)
    inset = set(pc["entry"].dropna())

    say("--- the peptide filter against the published panel")
    for thr in range(4, 14):
        f = d[d["npep"] >= thr]
        ok = np.isfinite(f["size_slope"]) & np.isfinite(f["rapa48"])
        r = np.corrcoef(f["size_slope"][ok], f["rapa48"][ok])[0, 1]
        say("  npep>=%2d  n %5d  r %+.4f  inside the pc union %5d"
            % (thr, int(ok.sum()), r, int(f["entry"].isin(inset).sum())))
    d6 = d[d["entry"].isin(inset)]
    say("  pc union   n %5d  r %+.4f  smallest npep %d"
        % (len(d6), np.corrcoef(d6["size_slope"], d6["rapa48"])[0, 1],
           int(d6["npep"].min())))
    hi = set(d.loc[d["npep"] >= 8, "entry"])
    say("  npep>=8 rows not in the pc union %d, pc union rows below 8 peptides %d"
        % (len(hi - inset), int((~d6["entry"].isin(hi)).sum())))

    say("--- chromatin class spreads")
    for name, df in (("all 4038", d), ("panel 2225", d6)):
        for flag in ("core", "chromatin"):
            c = df[df[flag]]
            say("  %-10s %-9s N %3d  rapamycin %+.4f (sd %.4f)  size slope %+.4f (sd %.4f)"
                % (name, flag, len(c), c["rapa48"].mean(), c["rapa48"].std(ddof=1),
                   c["size_slope"].mean(), c["size_slope"].std(ddof=1)))

    say("--- the panel against the whole table, both on the same measurement")
    for name, df in (("all 4038", d), ("panel 2225", d6)):
        ok = np.isfinite(df["size_slope"]) & np.isfinite(df["rapa48"])
        say("  %-10s n %5d  rapamycin sd %.4f  size slope sd %.4f  corr %+.4f"
            % (name, int(ok.sum()), df["rapa48"][ok].std(ddof=1),
               df["size_slope"][ok].std(ddof=1),
               np.corrcoef(df["size_slope"][ok], df["rapa48"][ok])[0, 1]))

    os.makedirs("out", exist_ok=True)
    with open(os.path.join("out", "rapa_check.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
