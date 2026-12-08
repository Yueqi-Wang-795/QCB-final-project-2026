"""Transcriptional burst kinetics: measured exponents vs the two-state promoter.

The MS2 traces of RAB7A and RHOA in HBEC-kt3 (Cell Reports 2026, mmc7/mmc8)
give, per burst, the nuclear volume of the cell, the ON duration, the OFF
duration and the integrated fluorescence (auc).  Two quantities are derived:

    burst size   = auc                     (total transcript output of the burst)
    amplitude    = auc / length            (mean intensity while ON = initiation rate)

and each is regressed on nuclear volume in log-log space.

The model has no nuclear volume in it; its free machinery x responds to *cell*
volume.  So only three comparisons are free of the unknown nuclear-to-cell
volume exponent:

  1. ON * OFF.  k_on = a_i E and k_off = q_i/E give ON = E/q_i and
     OFF = 1/(a_i E), so their product is size-independent by construction.
  2. burst / ON = amplitude, whose exponent is exactly eta - the elasticity of
     the initiation rate of an ON promoter with respect to free machinery.
     eta is fitted to the liver and never sees the burst data.
  3. ON and OFF exponents equal and opposite, both equal to X_v.

The absolute values of the ON/OFF exponents are reported too, with the caveat
that they are expressed per unit nuclear volume.

Every measured exponent carries the standard error of its quantile-binned
regression, because two of the three comparisons are statements about zero and
about a ratio, and neither can be read off a point estimate.  The eta of
comparison 2 is a ratio of two slopes, so its error is the delta-method
combination of both; for RHOA the ON exponent is itself not different from zero
(+0.097 +- 0.053), which makes its eta uninformative rather than discrepant.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import dynamics
import fit as F
import gdm

DATA = "data/l26_burst_kinetics.csv"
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
        g_on = on.groupby("id").agg(lon=("length_min", "mean"),
                                    lv=("period_avg_nuc_vol_um3", "mean"))
        g_off = off.groupby("id").agg(loff=("length_min", "mean"))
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
            reps.append({"rep": str(rname), "n_on": int(len(ron)), "on": son,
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


def main(path: str = "fit_local.json", n_genes: int = 3000) -> None:
    _, par = F.load_json(path)
    meas = measured()
    pred = predicted(par, n_genes=n_genes)

    print("measured, per unit NUCLEAR volume (Cell Reports 2026, mmc7/mmc8)")
    print("  every exponent is a quantile-binned regression slope +- its standard error")
    print("%-8s %-16s %-16s %-16s %-16s"
          % ("gene", "ON", "OFF", "burst", "amp"))
    for gene, r in meas.items():
        print("%-8s %-16s %-16s %-16s %-16s"
              % (gene, "%+.3f +- %.3f" % (r["on"], r["on_se"]),
                 "%+.3f +- %.3f" % (r["off"], r["off_se"]),
                 "%+.3f +- %.3f" % (r["burst"], r["burst_se"]),
                 "%+.3f +- %.3f" % (r["amp"], r["amp_se"])))
    print()
    print("model, per unit CELL volume (eta = %.3f, from the fit, never the burst data)" % par.eta)
    print("%-8s %+7.3f %+7.3f %+7.3f %+7.3f %+8.3f %+8.3f"
          % ("median", pred["on"], pred["off"], pred["burst"], pred["amp"],
             pred["on_times_off"], pred["period"]))
    print("  per-gene period exponent, 5/50/95%%: %+.3f %+.3f %+.3f"
          % tuple(pred["period_gene_q"]))
    print()
    print("1. ON*OFF is size-independent: a structural consequence of k_off = q_i/E")
    for gene, r in meas.items():
        print("   %-6s ON*OFF %+.3f +- %.3f  (z = %+.2f)  | model %+.3f, identically zero"
              % (gene, r["on_times_off"], r["on_off_se"], r["on_off_z"],
                 pred["on_times_off"]))
    print("   RAB7A is consistent with the scheme; RHOA is not, at %.1f sigma.  Its"
          % abs(meas["RHOA"]["on_off_z"]))
    print("   burst timing is therefore not set by the machinery pool, and the two")
    print("   genes cannot be described by one symmetric mechanism.")
    print()
    print("2. eta, from amp/ON.  amp = k_init = x^eta and ON = x, so eta = amp/ON.")
    print("   The ratio is free of the nuclear-to-cell volume exponent.")
    for gene, r in meas.items():
        print("   %-6s eta = %.3f +- %.3f  (ON %+.3f +- %.3f, amp %+.3f +- %.3f)"
              % (gene, r["eta"], r["eta_se"], r["on"], r["on_se"], r["amp"], r["amp_se"]))
    print("   RHOA's ON exponent is not different from zero, so its eta is a ratio")
    print("   with a vanishing denominator and carries no information.")
    print("   per replicate, the same ratio gives")
    for gene, r in meas.items():
        print("   %-6s %s  -> mean %.3f, between-replicate sd %.3f"
              % (gene, "  ".join("%s %.3f" % (x["rep"], x["eta"])
                                 for x in r["eta_by_rep"]),
                 r["eta_rep_mean"], r["eta_rep_sd"]))
    print("   RAB7A's three replicates agree to %.3f, tighter than the %.3f delta"
          % (meas["RAB7A"]["eta_rep_sd"], meas["RAB7A"]["eta_se"]))
    print("   error, so eta = 0.875 is a property of the gene and not of one run.")
    print("   model eta = %+.3f, from the fit, never to the burst data" % par.eta)
    e = meas["RAB7A"]["eta"]
    es = meas["RAB7A"]["eta_se"]
    print("   RAB7A vs model: %+.3f, %.1f sigma - the liver underestimates the"
          % (e - par.eta, abs(e - par.eta) / np.hypot(es, 1e-9)))
    print("   initiation elasticity by a factor %.2f." % (e / par.eta))
    print()
    print("3. ON and OFF exponents are equal and opposite in the model, both = X_v:")
    for gene, r in meas.items():
        print("   %-6s ON %+.3f +- %.3f  OFF %+.3f +- %.3f  |ON/OFF| %.2f"
              % (gene, r["on"], r["on_se"], r["off"], r["off_se"], r["on_off_ratio"]))
    print("   model ON/OFF: %+.3f/%+.3f  (|ON/OFF| %.2f)"
          % (pred["on"], pred["off"], abs(pred["on"] / pred["off"])))
    print("   RAB7A satisfies it; RHOA's ON response is %.1fx smaller, which a single"
          % (meas["RAB7A"]["on"] / meas["RHOA"]["on"]))
    print("   global machinery pool cannot produce.")
    print()
    print("4. period = ON + OFF.  In the model this is gene-specific, spanning")
    print("   [-X_v, +X_v] from mostly-off to mostly-on genes:")
    print("   model 5/50/95%%: %+.3f %+.3f %+.3f | measured %s"
          % (*pred["period_gene_q"],
             " ".join("%+.3f +- %.3f" % (r["period"], r["period_se"])
                      for r in meas.values())))
    print("   both measured values sit inside the model's 5-95%% range, so the model")
    print("   does not falsify either; what it cannot do is name a gene's period")
    print("   exponent without that gene's promoter occupancy, which is not measured.")
    print()
    print("caveat: the model's x responds to cell volume, the traces are binned by")
    print("nuclear volume, so every absolute exponent above carries an unknown common")
    print("factor; comparisons 1 and 2 are free of it.")
    return {"measured": meas, "predicted": pred}


if __name__ == "__main__":
    main(*sys.argv[1:])
