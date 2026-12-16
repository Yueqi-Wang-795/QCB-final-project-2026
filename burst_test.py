"""Descriptive MS2 burst regressions for RAB7A and RHOA.

Five replicate estimates constrain eta. The sum of ON and OFF duration
exponents tests the symmetric switching assumption separately. Pooled
regression errors assume independent estimates and are descriptive only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import dynamics
import fit as F
import gdm
from targets import REPLICATE_DIR

DATA = Path(REPLICATE_DIR) / "l26_burst_kinetics.csv"
NBIN = 12


def _binned_slope(lx: np.ndarray, ly: np.ndarray, nbins: int = NBIN):
    """Slope of log y on log x, from quantile-binned means (robust to the heavy tails)."""
    ok = np.isfinite(lx) & np.isfinite(ly)
    lx, ly = lx[ok], ly[ok]
    if lx.size < 50:
        return np.nan, np.nan
    edges = np.quantile(lx, np.linspace(0.0, 1.0, nbins + 1))
    bx, by = [], []
    for k in range(nbins):
        m = (lx >= edges[k]) & (lx <= edges[k + 1])
        if m.sum() >= 5:
            bx.append(lx[m].mean())
            by.append(ly[m].mean())
    bx, by = np.array(bx), np.array(by)
    slope, icpt = np.polyfit(bx, by, 1)
    resid = by - (slope * bx + icpt)
    se = float(np.sqrt(np.sum(resid**2) / max(by.size - 2, 1) / np.sum((bx - bx.mean()) ** 2)))
    return float(slope), se


def measured() -> dict:
    d = pd.read_csv(DATA)
    out = {}
    for gene, sub in d.groupby("gene"):
        on = sub[sub.kind == "on"].copy()
        off = sub[sub.kind == "off"].copy()
        on["amp"] = on.auc / on.length_min
        rec = {}
        for key, df, col in (("on", on, "length_min"), ("off", off, "length_min"),
                             ("burst", on, "auc"), ("amp", on, "amp")):
            s, se = _binned_slope(np.log(df.period_avg_nuc_vol_um3.to_numpy()),
                                  np.log(df[col].to_numpy()))
            rec[key] = s
            rec[key + "_se"] = se
        # per-track pairing for the period ON+OFF
        g_on = on.groupby(["rep", "id"]).agg(lon=("length_min", "mean"),
                                    lv=("period_avg_nuc_vol_um3", "mean"))
        g_off = off.groupby(["rep", "id"]).agg(loff=("length_min", "mean"))
        j = g_on.join(g_off, how="inner")
        s, se = _binned_slope(np.log(j.lv.to_numpy()), np.log(j.lon.to_numpy() + j.loff.to_numpy()))
        rec["period"] = s
        rec["period_se"] = se
        rec["on_times_off"] = rec["on"] + rec["off"]
        rec["on_off_se"] = float(np.hypot(rec["on_se"], rec["off_se"]))
        rec["on_off_z"] = rec["on_times_off"] / rec["on_off_se"]
        rec["on_off_ratio"] = abs(rec["on"] / rec["off"])
        rec["eta"] = rec["burst"] / rec["on"] - 1.0
        # delta method on eta = burst/on - 1, with the two slopes independent
        rec["eta_se"] = float(np.hypot(rec["burst_se"] / rec["on"],
                                       rec["burst"] * rec["on_se"] / rec["on"] ** 2))
        rec["n_on"] = int(len(on))
        rec["n_off"] = int(len(off))
        rec["n_tracks"] = int(len(j))
        # eta per replicate: the delta-method error above is a within-sample error
        # on one pooled regression, so it cannot see the between-replicate spread
        # that is the real uncertainty of a single gene's eta
        reps = []
        for rname, rsub in sub.groupby("rep"):
            ron = rsub[rsub.kind == "on"]
            son, _ = _binned_slope(np.log(ron.period_avg_nuc_vol_um3.to_numpy()),
                                   np.log(ron.length_min.to_numpy()))
            sbu, _ = _binned_slope(np.log(ron.period_avg_nuc_vol_um3.to_numpy()),
                                   np.log(ron.auc.to_numpy()))
            roff = rsub[rsub.kind == "off"]
            soff, _ = _binned_slope(np.log(roff.period_avg_nuc_vol_um3.to_numpy()),
                                    np.log(roff.length_min.to_numpy()))
            reps.append({"off": soff, "on_times_off": son + soff, "rep": str(rname), "n_on": int(len(ron)), "on": son,
                         "burst": sbu, "eta": sbu / son - 1.0})
        rec["eta_by_rep"] = reps
        rec["eta_rep_mean"] = float(np.mean([r["eta"] for r in reps]))
        rec["eta_rep_sd"] = float(np.std([r["eta"] for r in reps], ddof=1))
        out[gene] = rec
    return out


def predicted(par: gdm.Params, n_genes: int = 3000, seed: int = 0,
              vmin: float = 0.6, vmax: float = 2.4) -> dict:
    """Model exponents of the burst quantities with respect to cell volume."""
    rng = np.random.default_rng(seed)
    grp = np.array(["other"] * n_genes, dtype=object)
    g = gdm.draw_genes(par, grp, rng)
    v = np.exp(np.linspace(np.log(vmin), np.log(vmax), 9))
    b = dynamics.burst_scaling(par, g, v)
    ex = dict(b["exponents"])
    ex["on_times_off"] = ex["on"] + ex["off"]
    ex["amp_over_on"] = ex["amp"] - ex["on"]
    ex["eta"] = float(par.eta)
    ex["period_gene_q"] = np.quantile(b["exponents_gene"]["period"], [0.05, 0.5, 0.95]).tolist()
    ex["on_gene_q"] = np.quantile(b["exponents_gene"]["on"], [0.05, 0.5, 0.95]).tolist()
    return ex


def main(path: str = "fit_local.json", n_genes: int = 3000) -> dict:
    _, par = F.load_json(path)
    meas = measured()
    pred = predicted(par, n_genes=n_genes)

    print("Symmetric switching predicts zero for the sum of duration exponents.")
    print("Nuclear volume, binned log regressions. Replicates are shown separately.")
    for gene, row in meas.items():
        print(f"{gene} pooled ON + OFF = {row['on_times_off']:+.4f}")
        for rep in row["eta_by_rep"]:
            print(f"  {rep['rep']} ON {rep['on']:+.4f} OFF {rep['off']:+.4f} "
                  f"sum {rep['on_times_off']:+.4f} eta {rep['eta']:.4f}")
    print(f"Model eta = {par.eta:.4f}. Burst estimates constrain the reference fit.")
    print("The ratio is unstable when the ON slope approaches zero.")
    print("Pooled bin errors do not quantify uncertainty across experiments.")
    return {"measured": meas, "predicted": pred}


if __name__ == "__main__":
    main(*sys.argv[1:])
