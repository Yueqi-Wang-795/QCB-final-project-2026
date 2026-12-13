# -*- coding: utf-8 -*-
"""Recompute the saved kl_sd walk's step shares from its parameter vectors.

    python kl_walk.py

The walk is the answer to the step-ordering question: RPE-1 puts the protein
degradation step first in the protein volume slope, and the delivered model can
only do that with a protein degradation spread.  Each row is one point of the
walk - kl_sd held at a grid value, the other parameters re-optimised on the
joint objective - and the three shares are the mRNA degradation share of the
mRNA volume slope, the mRNA degradation share of the protein volume slope and
the protein degradation share of the protein volume slope.  kl_walk.json keeps
each current-model fit's full theta and losses, so the derived shares can be
rebuilt without the original scan directories.  Vectors from the superseded
rho_kl-to-promoter model are not interchangeable and are excluded.  liver and
total remain the saved fit values; amp_scan.py independently rescores liver
from every retained theta.  Covariances and their order identity are evaluated
within each 24-draw batch before averaging across three batches.
"""
from __future__ import annotations

import io
import json

import numpy as np

import fit as F
import step_contributions as SC

OUT = "kl_walk.json"
# each share is a ratio of covariances over 24 gene draws, so an ordering it
# implies is only worth reporting if it survives two further 24-draw batches
SEEDS = (SC.SEED, SC.SEED + 101, SC.SEED + 202)
KEYS = (("mrna_step_mrna_deg", "m_steps", "mrna_deg", "m"),
        ("prot_step_mrna_deg", "a_steps", "mrna_deg", "a"),
        ("prot_step_prot_deg", "a_steps", "prot_deg", "a"))


def shares(par: F.Params, group: np.ndarray) -> dict:
    rpe = SC.model_liver(par, group, rpe1_only=True)["rpe1"]
    out = {
        "mrna_step_shares": {k: SC.share(rpe["m_steps"][k], rpe["m"])
                             for k in SC.MRNA_STEPS},
        "prot_step_shares": {k: SC.share(rpe["a_steps"][k], rpe["a"])
                             for k in SC.STEPS},
        "sd_m": float(rpe["m"].std(ddof=1)),
        "sd_a": float(rpe["a"].std(ddof=1)),
        "sd_kd": float(rpe["kd"].std(ddof=1)),
        "sd_kl": float(rpe["kl"].std(ddof=1)),
    }
    vals = {name: [] for name, _, _, _ in KEYS}
    cov_names = ("cov_kd_a", "cov_kl_a", "cov_kd_m", "cov_kl_T",
                 "cov_kd_T", "cov_kl_other", "cov_kd_other")
    covs = {name: [] for name in cov_names}
    residuals = []
    for seed in SEEDS:
        r = rpe if seed == SC.SEED else SC.model_liver(
            par, group, seed=seed, rpe1_only=True)["rpe1"]
        for name, steps, step, tot in KEYS:
            vals[name].append(SC.share(r[steps][step], r[tot]))
        kd, kl, a = r["kd"], r["kl"], r["a"]
        T = r["a_steps"]["translation"]
        other = r["m"] - r["m_steps"]["mrna_deg"]
        cov = {
            "cov_kd_a": float(np.cov(-kd, a)[0, 1]),
            "cov_kl_a": float(np.cov(-kl, a)[0, 1]),
            "cov_kd_m": float(-kd.var(ddof=1)),
            "cov_kl_T": float(np.cov(kl, T)[0, 1]),
            "cov_kd_T": float(np.cov(kd, T)[0, 1]),
            "cov_kl_other": float(np.cov(kl, other)[0, 1]),
            "cov_kd_other": float(np.cov(kd, other)[0, 1]),
        }
        for name in cov_names:
            covs[name].append(cov[name])
        residuals.append(
            cov["cov_kl_a"] - cov["cov_kd_a"]
            - (kl.var(ddof=1) - kd.var(ddof=1)
               - cov["cov_kl_T"] + cov["cov_kd_T"]
               + cov["cov_kd_other"] - cov["cov_kl_other"]))
    for name, v in vals.items():
        out[name] = float(np.mean(v))
        out[name + "_sd"] = float(np.std(v, ddof=1))
    margin = [p - q for p, q in zip(vals["prot_step_prot_deg"],
                                    vals["prot_step_mrna_deg"])]
    out["prot_flip_margin"] = float(np.mean(margin))
    out["prot_flip_margin_min"] = float(np.min(margin))
    # Close covariances and their identity within each batch before averaging.
    for name, v in covs.items():
        out[name] = float(np.mean(v))
    out["order_residual"] = float(np.mean(residuals))
    out["order_residual_max"] = float(np.max(np.abs(residuals)))
    if out["order_residual_max"] > 1e-8:
        raise RuntimeError("step covariance identity failed: %.3g"
                           % out["order_residual_max"])
    return out


def main() -> None:
    df, _ex, _nm = F.load()
    group = df["group"].to_numpy()
    rows = []
    with io.open(OUT, encoding="utf-8") as f:
        records = json.load(f)
    for rec in records:
        par = F.unpack(np.array(rec["theta"], float))
        row = {
            "id": rec["id"],
            "layout": F.LAYOUT,
            "theta": [float(v) for v in rec["theta"]],
            "kl_sd": float(par.kl_sd),
            "rho_kl_kd": float(par.rho_kl_kd),
            "kd_sd": float(par.kd_sd),
            "eta": float(par.eta),
            "liver": float(rec["liver"]),
            "total": float(rec["total"]),
            "done": bool(rec.get("done", False)),
            "damping": rec["damping"],
            "occupancy": rec.get("occupancy", {}),
        }
        row.update(shares(par, group))
        rows.append(row)
        print("%-10s kl %.3f rho %+.3f kd_sd %.4f liver %.4f total %.4f  "
              "%.3f / %+.3f / %+.3f  margin %+.4f (min %+.4f)"
              % (row["id"], row["kl_sd"], row["rho_kl_kd"], row["kd_sd"],
                 row["liver"], row["total"], row["mrna_step_mrna_deg"],
                 row["prot_step_mrna_deg"], row["prot_step_prot_deg"],
                 row["prot_flip_margin"], row["prot_flip_margin_min"]),
              flush=True)
    with io.open(OUT, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1, default=float)
    print("%s: %d rows" % (OUT, len(rows)))


if __name__ == "__main__":
    main()
