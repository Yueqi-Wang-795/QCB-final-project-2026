"""Descriptive MS2 burst regressions for RAB7A and RHOA.

Estimate the switching timescale separately for each reporter. The
replicate holdout tests the exponent sum, not the two individual slopes.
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


def infer_eta(on, off, amplitude):
    """At n=2 the log slope of free machinery is half the duration contrast."""
    hx = (on - off) / 2
    if not np.isfinite(hx) or abs(hx) < 1e-8:
        raise ValueError("duration slopes do not identify the amplitude elasticity")
    return float(amplitude / hx)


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
        rec["eta"] = infer_eta(rec["on"], rec["off"], rec["amp"])
        rec["n_on"] = int(len(on))
        rec["n_off"] = int(len(off))
        rec["n_tracks"] = int(len(j))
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
                         "burst": sbu, "eta": infer_eta(son, soff, sbu - son)})
        rec["eta_by_rep"] = reps
        rec["eta_rep_mean"] = float(np.mean([r["eta"] for r in reps]))
        rec["eta_rep_sd"] = float(np.std([r["eta"] for r in reps], ddof=1))
        out[gene] = rec
    return out


def holdout(rows):
    """Leave out one replicate and average the others of the same gene."""
    cases = []
    for gene, row in rows.items():
        reps = row["eta_by_rep"]
        if len(reps) < 2:
            raise ValueError("at least two replicates required per reporter")
        for i, rep in enumerate(reps):
            pred = np.mean([a["on_times_off"] for j, a in enumerate(reps) if j != i])
            cases.append(dict(gene=gene, rep=rep["rep"], predicted=float(pred),
                              measured=rep["on_times_off"]))
    y = np.array([c["measured"] for c in cases])
    p = np.array([c["predicted"] for c in cases])
    return dict(cases=cases, rmse=float(np.mean((p-y)**2)**0.5),
                zero_rmse=float(np.mean(y**2)**0.5))


def predicted(par: gdm.Params, zeta: float, n_genes: int = 3000, seed: int = 0,
              vmin: float = 0.6, vmax: float = 2.4) -> dict:
    """Shared-pool prediction conditional on a measured timescale exponent."""
    rng = np.random.default_rng(seed)
    grp = np.array(["other"] * n_genes, dtype=object)
    g = gdm.draw_genes(par, grp, rng)
    v = np.exp(np.linspace(np.log(vmin), np.log(vmax), 9))
    b = dynamics.burst_scaling(par, g, v, zeta=zeta)
    ex = dict(b["exponents"])
    ex["on_times_off"] = ex["on"] + ex["off"]
    ex["zeta"] = float(zeta)
    ex["eta"] = float(par.eta)
    ex["period_gene_q"] = np.quantile(b["exponents_gene"]["period"], [0.05, 0.5, 0.95]).tolist()
    ex["on_gene_q"] = np.quantile(b["exponents_gene"]["on"], [0.05, 0.5, 0.95]).tolist()
    return ex


def main(path: str = "fit_local.json", n_genes: int = 3000) -> dict:
    _, par = F.load_json(path)
    meas = measured()
    pred = {g: predicted(par, row["on_times_off"], n_genes=n_genes)
            for g, row in meas.items()}
    cv = holdout(meas)
    print(f"Replicate RMSE of duration exponent sum {cv['rmse']:.4f}, zero baseline {cv['zero_rmse']:.4f}")
    for gene, row in meas.items():
        print(f"{gene} calibrated zeta {row['on_times_off']:+.4f}, "
              f"observed ON/OFF {row['on']:+.4f}/{row['off']:+.4f}, "
              f"model {pred[gene]['on']:+.4f}/{pred[gene]['off']:+.4f}")
        for rep in row["eta_by_rep"]:
            print(f"  {rep['rep']} ON {rep['on']:+.4f} OFF {rep['off']:+.4f} "
                  f"sum {rep['on_times_off']:+.4f} eta {rep['eta']:.4f}")
    print(f"Model eta = {par.eta:.4f}. Reference parameters held fixed.")
    print("The ratio is unstable when ON and OFF slopes approach each other.")
    print("Pooled bin errors do not quantify uncertainty across experiments.")
    return {"measured": meas, "predicted": pred, "holdout": cv}


if __name__ == "__main__":
    main(*sys.argv[1:])
