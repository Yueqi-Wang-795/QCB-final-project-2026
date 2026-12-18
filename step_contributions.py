# -*- coding: utf-8 -*-
"""Which step of gene expression carries the P/V response, and does the model's
ordering of those steps agree with a variance analysis of the data.

The steady state is a product of six factors, so log2 p_tilde is a sum of six
pieces

    log2 p_tilde = log2 s                  gene dosage, the P of P/V
                 + eta log2(x/x0) + log2 theta    transcription, machinery pool
                 + log2 rho                       translation, ribosome pool
                 - kd log2 v_tilde                mRNA degradation
                 - kl log2 v_tilde                protein degradation
                 - log2 v_tilde                   dilution

The dilution in that list is the 1/V of the concentration, not the growth
dilution of a dividing cell: the decomposition is taken in the mu -> 0
convention every delivered prediction uses, where turnover is degradation
alone.  dilution.py carries the growth term and shows what it costs.

The published P/V exponent is the no-intercept regression of the four liver
group means on log2(P/V), which is a linear functional, so every gene's exponent
is the sum of the exponents of its six pieces and the variance of the exponent
partitions exactly as Cov(k_piece, k)/Var(k).  Nothing here is fitted.

The data side has two halves, because the liver measures the P/V response but
not the steps, and RPE-1 measures the steps but only a volume response.

    liver   one-way variance analysis of the P/V exponent on the five classes,
            which is the only step-free structure the liver can supply
    RPE-1   per-gene mRNA degradation elasticity, protein degradation
            elasticity, mRNA volume slope and protein volume slope, which is
            what makes a step-level variance partition possible at all

In RPE-1 the genome is fixed, so P/V reduces to 1/V and the P/V exponent is
minus the volume slope.  A global sign flip leaves every variance share
unchanged, but this checks only the fixed-ploidy slice of the response.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import fit as F
import gdm
import targets as T
import turnover_prior as TP
from gdm import LIVER_P, LIVER_V, P0, V0

N_DRAW = 24
SEED = 20261207
RPE1_RATIO = 3342.0 / 1541.0
DATA_DIR = os.environ.get("GD_RPE1_OUT", "data")

STEPS = ("dosage", "transcription", "translation", "mrna_deg", "prot_deg",
         "dilution")
MRNA_STEPS = ("dosage", "transcription", "mrna_deg", "dilution")
CLASSES = ("histone", "ribosome", "mitoribosome", "mitochondrion", "other")


def log2_pv() -> np.ndarray:
    """The published predictor, log2(P/P0) - log2(V/V0) of the four populations."""
    return np.log2(LIVER_P / P0) - np.log2(LIVER_V / V0)


def pv_exponent(y: np.ndarray) -> np.ndarray:
    """No-intercept regression on log2(P/V), the estimator of gd.slopes.collapse_residuals."""
    x = log2_pv()
    return (y @ x) / float(x @ x)


def pieces(par: gdm.Params, g: gdm.Genes, v_tilde: float, s: float,
           ref: dict, base: dict) -> tuple[dict, dict]:
    """The six pieces of log2(p_tilde/p_tilde_ref) and the four of
    log2(m_tilde/m_tilde_ref) at one condition."""
    st = gdm.steady(par, g, v_tilde, s, ref)
    lv, ls = np.log2(v_tilde), np.log2(s)
    dna = g.dna
    out = {
        "dosage": np.where(dna, (g.k - par.dil_c) * ls, ls),
        "transcription": np.where(
            dna, 0.0,
            par.eta * np.log2(st["x"] / ref["x0"])
            + np.log2(st["theta"] / base["theta"])),
        "translation": np.where(dna, 0.0, np.log2(st["rho"] / base["rho"])),
        "mrna_deg": np.where(dna, 0.0, -g.kd * lv),
        "prot_deg": np.where(dna, 0.0, -g.kl * lv),
        "dilution": np.where(dna, -(g.k + par.dil_c) * lv, -lv),
    }
    mrna = {
        "dosage": ls,
        "transcription": np.where(
            dna, np.nan,
            par.eta * np.log2(st["x"] / ref["x0"])
            + np.log2(st["theta"] / base["theta"])),
        "mrna_deg": np.where(dna, np.nan, -g.kd * lv),
        "dilution": np.where(dna, np.nan, -lv),
    }
    return out, mrna


def check_decomposition(par: gdm.Params, g: gdm.Genes) -> None:
    """The six pieces must add up to log2(p_tilde/p_tilde_ref) and the four to
    log2(m_tilde/m_tilde_ref)."""
    ref = gdm.reference_state(par, g)
    base = gdm.steady(par, g, 1.0, 1.0, ref)
    for v_tilde, s in ((LIVER_V[1] / V0, LIVER_P[1] / P0), (LIVER_V[3] / V0, LIVER_P[3] / P0)):
        st = gdm.steady(par, g, v_tilde, s, ref)
        pc, pm = pieces(par, g, v_tilde, s, ref, base)
        tot = sum(pc[k] for k in STEPS)
        err = np.max(np.abs(tot - np.log2(st["p_tilde"] / base["p_tilde"])))
        assert err < 1e-10, err
        tot_u = sum(pm[k] for k in MRNA_STEPS)
        m = ~g.dna
        err_u = np.max(np.abs(tot_u[m] - np.log2(st["m_tilde"][m] / base["m_tilde"][m])))
        assert err_u < 1e-10, err_u


def model_liver(par: gdm.Params, group: np.ndarray, n_draw: int = N_DRAW,
                seed: int = SEED, rpe1_only: bool = False) -> dict:
    """Per-class P/V exponent, split by step, over the four liver populations."""
    acc = {c: {k: [] for k in STEPS} for c in CLASSES}
    acc_tot = {c: [] for c in CLASSES}
    acc_rpe = {"m": [], "a": [], "kd": [], "kl": [], "group": [],
               "m_steps": {k: [] for k in MRNA_STEPS},
               "a_steps": {k: [] for k in STEPS}}
    for r in range(n_draw):
        rng = np.random.default_rng(seed + r)
        g = gdm.draw_genes(par, group, rng)
        ref = gdm.reference_state(par, g)
        base = gdm.steady(par, g, 1.0, 1.0, ref)
        if not rpe1_only:
            cols = {k: np.zeros((g.n, 4)) for k in STEPS}
            for j, (v_tilde, s) in enumerate(zip(LIVER_V / V0, LIVER_P / P0)):
                pc, _ = pieces(par, g, float(v_tilde), float(s), ref, base)
                for k in STEPS:
                    cols[k][:, j] = pc[k]
            ks = {k: pv_exponent(cols[k]) for k in STEPS}
            tot = sum(ks[k] for k in STEPS)
            for c in CLASSES:
                m = g.group == c
                if not m.any():
                    continue
                for k in STEPS:
                    acc[c][k].append(ks[k][m])
                acc_tot[c].append(tot[m])
        # the RPE-1 volume range, same genes, no ploidy change
        pc1, pm1 = pieces(par, g, 1.0, 1.0, ref, base)
        pc2, pm2 = pieces(par, g, RPE1_RATIO, 1.0, ref, base)
        den = np.log2(RPE1_RATIO)
        free = ~g.dna
        mslope = sum(pm2[k] - pm1[k] for k in MRNA_STEPS) / den
        aslope = sum(pc2[k] - pc1[k] for k in STEPS) / den
        for k in MRNA_STEPS:
            x = np.broadcast_to(np.asarray((pm2[k] - pm1[k]) / den, dtype=float),
                                (g.n,))
            acc_rpe["m_steps"][k].append(x[free])
        for k in STEPS:
            x = np.broadcast_to(np.asarray((pc2[k] - pc1[k]) / den, dtype=float),
                                (g.n,))
            acc_rpe["a_steps"][k].append(x[free])
        acc_rpe["m"].append(mslope[free])
        acc_rpe["a"].append(aslope[free])
        acc_rpe["kd"].append(g.kd[free])
        acc_rpe["kl"].append(g.kl[free])
        acc_rpe["group"].append(g.group[free])

    rpe = {k: np.concatenate(v) for k, v in acc_rpe.items()
           if k not in ("m_steps", "a_steps")}
    for name, keys in (("m_steps", MRNA_STEPS), ("a_steps", STEPS)):
        rpe[name] = {k: np.concatenate(acc_rpe[name][k]) for k in keys}
    if rpe1_only:
        return {"rpe1": rpe}

    out = {}
    for c in CLASSES:
        tot = np.concatenate(acc_tot[c])
        rec = {"N": int(tot.size), "mean": float(tot.mean()),
               "sd": float(tot.std(ddof=1)), "steps": {}}
        for k in STEPS:
            x = np.concatenate(acc[c][k])
            rec["steps"][k] = {
                "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
                "share": float(np.cov(x, tot)[0, 1] / tot.var(ddof=1))}
        rec["share_sum"] = float(sum(rec["steps"][k]["share"] for k in STEPS))
        tr = np.concatenate(acc[c]["transcription"])
        tl = np.concatenate(acc[c]["translation"])
        rec["corr_transcription_translation"] = (float(np.corrcoef(tr, tl)[0, 1])
                                                   if tr.std() and tl.std() else None)
        out[c] = rec
    # the class-level variance analysis of the model's own exponent
    allk = np.concatenate([np.concatenate(acc_tot[c]) for c in CLASSES])
    allg = np.concatenate([np.full(np.concatenate(acc_tot[c]).size, c)
                           for c in CLASSES])
    grand = allk.mean()
    between = sum(int((allg == c).sum()) * (allk[allg == c].mean() - grand) ** 2
                  for c in CLASSES)
    out["_vartheta2_class"] = float(between / ((allk - grand) ** 2).sum())
    ordinary = [c for c in CLASSES if c != "histone"]
    target = np.concatenate([np.concatenate(acc_tot[c]) for c in ordinary])
    pooled = {k: share(np.concatenate([np.concatenate(acc[c][k]) for c in ordinary]), target)
              for k in STEPS}
    return {"classes": out, "rpe1": rpe, "nonhistone_shares": pooled}


def model_observed(par: gdm.Params, group: np.ndarray, nm: dict,
                   n_draw: int = N_DRAW, seed: int = SEED + 1000) -> dict:
    """The class statistics of the model after the measurement noise of the experiment.

    The published exponent carries the error of the four contrasts, which inflates
    the within-class spread and therefore deflates the between-class share, so the
    noise-free vartheta2 is not comparable with the measured one.
    """
    acc = {c: [] for c in CLASSES}
    for r in range(n_draw):
        rng = np.random.default_rng(seed + r)
        g = gdm.draw_genes(par, group, rng)
        Y = gdm.log2c_matrix(par, g)
        u = rng.uniform(0.0, 1.0, g.n)
        sc = T.scale_from_uniform(u, *nm["noise_tail"])
        Yn = gdm.add_measurement_noise(Y, nm["tau"], nm["nu"], rng, scale=sc)
        k = pv_exponent(Yn)
        for c in CLASSES:
            m = g.group == c
            acc[c].append(k[m])
    out = {"classes": {}}
    allk = np.concatenate([np.concatenate(acc[c]) for c in CLASSES])
    allg = np.concatenate([np.full(np.concatenate(acc[c]).size, c) for c in CLASSES])
    grand = allk.mean()
    between = sum(int((allg == c).sum()) * (allk[allg == c].mean() - grand) ** 2
                  for c in CLASSES)
    out["vartheta2_class"] = float(between / ((allk - grand) ** 2).sum())
    out["grand_mean"] = float(grand)
    out["grand_sd"] = float(allk.std(ddof=1))
    for c in CLASSES:
        x = np.concatenate(acc[c])
        out["classes"][c] = {"N": int(x.size), "mean": float(x.mean()),
                             "sd": float(x.std(ddof=1))}
    return out


def data_liver(df: pd.DataFrame) -> dict:
    """Class means of the published P/V exponent and the one-way variance analysis."""
    k = df["k_genome"].to_numpy(float)
    grp = df["group"].to_numpy()
    out = {"classes": {}, "anova": {}}
    for c in CLASSES:
        m = (grp == c) & np.isfinite(k)
        out["classes"][c] = {"N": int(m.sum()), "mean": float(k[m].mean()),
                             "sd": float(k[m].std(ddof=1))}
    ok = np.isfinite(k)
    groups = [k[(grp == c) & ok] for c in CLASSES]
    Fst, pv = stats.f_oneway(*groups)
    grand = k[ok].mean()
    ss_between = sum(g.size * (g.mean() - grand) ** 2 for g in groups)
    ss_total = float(((k[ok] - grand) ** 2).sum())
    out["anova"] = {"F": float(Fst), "p_val": float(pv),
                    "vartheta2": float(ss_between / ss_total),
                    "N": int(ok.sum()), "grand_mean": float(grand),
                    "grand_sd": float(k[ok].std(ddof=1))}
    # the same analysis on the two additive exponents, for orientation
    for name, col in (("a_size", "a_size"), ("b_ploidy", "b_ploidy")):
        y = df[col].to_numpy(float)
        o = np.isfinite(y)
        gs = [y[(grp == c) & o] for c in CLASSES]
        f2, p2 = stats.f_oneway(*gs)
        gr = y[o].mean()
        out["anova"][name] = {
            "F": float(f2), "p_val": float(p2),
            "vartheta2": float(sum(g.size * (g.mean() - gr) ** 2 for g in gs)
                          / ((y[o] - gr) ** 2).sum())}
    return out


def _mean_of_replicates(*cols) -> np.ndarray:
    """Row mean of the replicate elasticities, NaN where no replicate is measurable."""
    st = np.vstack([np.asarray(c, float) for c in cols])
    cnt = np.isfinite(st).sum(axis=0)
    return np.where(cnt > 0, np.nansum(st, axis=0) / np.maximum(cnt, 1), np.nan)


def data_rpe1(*, short_lived=True) -> dict:
    """Per-gene steps and volume slopes in RPE-1, the only place they are measured."""
    m = pd.read_csv(os.path.join(DATA_DIR, "rpe1_mrna_slopes.csv"))
    h = pd.read_csv(os.path.join(DATA_DIR, "rpe1_mrna_halflife.csv"))
    e1 = TP.elasticity(h["half_life_PTRE_CCND1_dox_rep1"],
                       h["half_life_PTRE_shCCND1_dox_rep1"])
    e2 = TP.elasticity(h["half_life_PTRE_CCND1_dox_rep2"],
                       h["half_life_PTRE_shCCND1_dox_rep2"])
    h = h.assign(kd=_mean_of_replicates(e1, e2))
    mm = m.merge(h[["gene", "kd"]], left_on="Gene", right_on="gene", how="inner")
    mm = mm[np.isfinite(mm["kd"]) & np.isfinite(mm["avg_slope_log2"])]

    p = pd.read_csv(os.path.join(DATA_DIR, "rpe1_prot_slopes.csv"))
    hp = pd.read_csv(os.path.join(DATA_DIR, "rpe1_prot_halflife.csv"))
    keep = (hp["average_small_t50"] < 12.0).to_numpy()
    f1 = TP.elasticity(hp["T50_rep1_small"], hp["T50_rep1_large"])
    f2 = TP.elasticity(hp["T50_rep2_small"], hp["T50_rep2_large"])
    hp = hp.assign(kl=_mean_of_replicates(f1, f2))
    if short_lived:
        hp = hp[keep]
    pp = p.merge(hp[["Protein", "kl"]], on="Protein", how="inner")
    pp = pp[np.isfinite(pp["kl"]) & np.isfinite(pp["Slope_g1_avg"])]

    gm = pd.read_csv(os.path.join(DATA_DIR, "rpe1_gene_map.csv"))
    gm["Gene"] = gm["Gene names"].astype(str).str.split().str[0]
    both = (m.merge(gm[["Protein", "Gene"]], left_on="Gene", right_on="Gene",
                    how="inner")
             .merge(p, on="Protein", how="inner"))
    both = both[np.isfinite(both["avg_slope_log2"]) & np.isfinite(both["Slope_g1_avg"])]

    # Require all four observables for the same gene, keeping the pre-existing
    # small-cell protein T50 < 12 h criterion. No imputation across subsets.
    complete = (both.merge(mm[["Gene", "kd"]], on="Gene", validate="1:1")
                .merge(pp[["Protein", "kl"]], on="Protein", validate="1:1"))
    # measurement error of the published averages, from the replicates, so the
    # variance partition can be reported against the deconvolved spread too
    d4 = m[["log2_slope_d4_rep1", "log2_slope_d4_rep2"]].to_numpy(float)
    d5 = m[["log2_slope_d5_rep1", "log2_slope_d5_rep2"]].to_numpy(float)
    sw2 = float(np.nanmean(((d4[:, 0] - d4[:, 1]) ** 2
                            + (d5[:, 0] - d5[:, 1]) ** 2) / 4.0))
    a4, a5 = d4.mean(axis=1), d5.mean(axis=1)
    sb2 = max(0.0, float(np.nanmean((a4 - a5) ** 2) / 2.0) - sw2 / 2.0)
    err_mrna2 = sw2 / 4.0 + sb2 / 2.0
    r1 = p[["Slope_g1_rep1", "Slope_g1_rep2"]].to_numpy(float)
    err_prot2 = float(np.nanmean((r1[:, 0] - r1[:, 1]) ** 2) / 2.0) / 2.0

    out = {
        "mrna": {"N": int(len(mm)), "kd": mm["kd"].to_numpy(float),
                 "m": mm["avg_slope_log2"].to_numpy(float),
                 "err2": err_mrna2},
        "prot": {"N": int(len(pp)), "kl": pp["kl"].to_numpy(float),
                 "a": pp["Slope_g1_avg"].to_numpy(float),
                 "err2": err_prot2},
        "matched": {"N": int(len(both)),
                    "m": both["avg_slope_log2"].to_numpy(float),
                    "a": both["Slope_g1_avg"].to_numpy(float)},
        "complete": {"m": complete.avg_slope_log2.to_numpy(float),
                     "a": complete.Slope_g1_avg.to_numpy(float),
                     "kd": complete.kd.to_numpy(float), "kl": complete.kl.to_numpy(float)},
        "kd_reliability": TP.mrna_deconvolved(),
        "kl_reliability": TP.protein_deconvolved(),
    }
    return out


def share(x: np.ndarray, y: np.ndarray) -> float:
    """Cov(x, y)/Var(y), the exact additive share of x in the variance of y."""
    return float(np.cov(x, y)[0, 1] / y.var(ddof=1))


def matched_partition(rpe, data, n_boot=10000, seed=SEED):
    """Signed contributions to protein slope variance at fixed ploidy.

    Assume steady state and volume-independent gene dosage. Constants drop
    out of covariances. RNA and protein synthesis terms in the data are
    residuals, not direct rate measurements. The simulated population is
    unselected and is not a one-to-one fit to the short-lived proteins.
    """
    keys = ("transcription", "translation", "prot_deg", "mrna_deg")
    complete = data["complete"]
    m, a, kd, kl = (complete[k] for k in ("m", "a", "kd", "kl"))
    terms = np.column_stack([m + kd + 1, a - m + kl, -kl, -kd])
    np.testing.assert_allclose(terms.sum(axis=1) - 1, a, atol=1e-12)
    model = np.array([share(rpe["a_steps"][k], rpe["a"]) for k in keys])
    observed = np.array([share(col, a) for col in terms.T])
    # Resample whole genes to preserve cross-step dependence within a gene.
    ix = np.random.default_rng(seed).integers(len(a), size=(n_boot, len(a)))
    centered = a[ix] - a[ix].mean(axis=1, keepdims=True)
    ss = np.sum(centered**2, axis=1)
    boot = np.einsum("ij,ijk->ik", centered, terms[ix]) / ss[:, None]
    order = np.argsort(-np.abs(model))
    ranking = np.argsort(-np.abs(boot), axis=1)
    return {"N": len(a), "n_boot": n_boot, "seed": seed,
            "model": dict(zip(keys, model)), "data": dict(zip(keys, observed)),
            "data_ci95": dict(zip(keys, np.quantile(boot, [.025, .975], axis=0).T.tolist())),
            "model_order_abs": [keys[j] for j in order],
            "data_order_abs": [keys[j] for j in np.argsort(-np.abs(observed))],
            "rank_match_frequency": float(np.mean((ranking == order).all(axis=1))),
            "first_two_frequency": float(np.mean((ranking[:, :2] == order[:2]).all(axis=1))),
            "mrna_channel_full": share(data["matched"]["m"], data["matched"]["a"]),
            "mrna_channel_model": share(rpe["m"], rpe["a"])}


def partition(rpe: dict, data: dict) -> dict:
    """The same step-level variance partition on the model and on the data."""
    out = {}
    # --- mRNA degradation in the mRNA volume slope -----------------------
    kd_m, m_m = rpe["kd"], rpe["m"]
    kd_d, m_d = data["mrna"]["kd"], data["mrna"]["m"]
    rel = data["kd_reliability"]["reliability_mean"]
    slope_d = float(np.polyfit(kd_d, m_d, 1)[0])
    out["mrna_deg"] = {
        "model_share": share(-kd_m, m_m),
        "model_sd_kd": float(kd_m.std(ddof=1)),
        "model_sd_m": float(m_m.std(ddof=1)),
        "model_slope_on_kd": float(np.polyfit(kd_m, m_m, 1)[0]),
        "data_share": share(-kd_d, m_d),
        "data_share_deconvolved": float(np.cov(kd_d, m_d)[0, 1] * -1.0
                                        / max(1e-12, m_d.var(ddof=1)
                                              - data["mrna"]["err2"])),
        "data_sd_kd": float(kd_d.std(ddof=1)),
        "data_sd_m": float(m_d.std(ddof=1)),
        "data_sd_m_true": float(np.sqrt(max(0.0, m_d.var(ddof=1)
                                            - data["mrna"]["err2"]))),
        "data_N": int(kd_d.size),
        "data_slope_on_kd": slope_d,
        "data_reliability_of_kd": float(rel),
        # the model's prediction for the *measured* slope, which carries the
        # measurement error of kd: slope_meas = -Var(kd_true)/Var(kd_meas)
        "predicted_measured_slope": float(-(kd_m.std(ddof=1) ** 2)
                                          / kd_d.var(ddof=1)),
        "predicted_measured_cov": float(-(kd_m.std(ddof=1) ** 2)),
        "data_cov": float(np.cov(kd_d, m_d)[0, 1]),
        "data_cov_se": float(np.sqrt(m_d.var(ddof=1) * kd_d.var(ddof=1)
                                     / kd_d.size)),
        "data_corr": float(np.corrcoef(kd_d, m_d)[0, 1]),
        "data_p_val": float(stats.pearsonr(kd_d, m_d)[1]),
        # the degradation spread the data imply if the model's structure holds
        "implied_sd_kd": float(np.sqrt(max(0.0, -np.cov(kd_d, m_d)[0, 1]))),
    }
    # --- protein degradation in the protein volume slope -----------------
    kl_m, a_m = rpe["kl"], rpe["a"]
    kl_d, a_d = data["prot"]["kl"], data["prot"]["a"]
    out["prot_deg"] = {
        "model_share": share(-kl_m, a_m),
        "model_sd_kl": float(kl_m.std(ddof=1)),
        "data_share": share(-kl_d, a_d),
        "data_share_deconvolved": float(np.cov(kl_d, a_d)[0, 1] * -1.0
                                        / max(1e-12, a_d.var(ddof=1)
                                              - data["prot"]["err2"])),
        "data_sd_kl": float(kl_d.std(ddof=1)),
        "data_sd_a": float(a_d.std(ddof=1)),
        "data_sd_a_true": float(np.sqrt(max(0.0, a_d.var(ddof=1)
                                            - data["prot"]["err2"]))),
        "data_N": int(kl_d.size),
        "data_slope_on_kl": float(np.polyfit(kl_d, a_d, 1)[0]),
        "data_corr": float(np.corrcoef(kl_d, a_d)[0, 1]),
        "data_p_val": float(stats.pearsonr(kl_d, a_d)[1]),
        "data_reliability_of_kl": float(data["kl_reliability"]["reliability_mean"]),
        "implied_sd_kl": float(np.sqrt(max(0.0, -np.cov(kl_d, a_d)[0, 1]))),
        "deconvolved_sd_kl": float(data["kl_reliability"]["sd_true_variance"]),
    }
    # --- the protein minus mRNA difference, which is translation + protein degradation
    d_m = a_m - m_m
    md, ad = data["matched"]["m"], data["matched"]["a"]
    dd = ad - md
    out["translation_channel"] = {
        "model_sd_diff": float(d_m.std(ddof=1)),
        "data_sd_diff": float(dd.std(ddof=1)),
        "model_sd_m_matched": float(m_m.std(ddof=1)),
        "data_sd_m_matched": float(md.std(ddof=1)),
        "data_sd_a_matched": float(ad.std(ddof=1)),
    }
    # --- the model's own step ordering on the same volume range -----------
    out["model_mrna_step_shares"] = {k: share(rpe["m_steps"][k], rpe["m"])
                                     for k in MRNA_STEPS}
    out["model_prot_step_shares"] = {k: share(rpe["a_steps"][k], rpe["a"])
                                     for k in STEPS}
    out["model_mrna_step_mean"] = {k: float(rpe["m_steps"][k].mean())
                                   for k in MRNA_STEPS}
    out["model_prot_step_mean"] = {k: float(rpe["a_steps"][k].mean())
                                   for k in STEPS}
    return out


def main(path: str = "fit_joint.json") -> None:
    _, par = F.load_json(path)
    df, _ex, nm = F.load()
    group = df["group"].to_numpy()
    rng = np.random.default_rng(SEED)
    check_decomposition(par, gdm.draw_genes(par, group, rng))
    mod = model_liver(par, group)
    obs = model_observed(par, group, nm)
    dl = data_liver(df)
    dr = data_rpe1()
    part = partition(mod["rpe1"], dr)
    part["matched_protein_variance"] = matched_partition(mod["rpe1"], dr)
    part["sensitivity_all_half_lives"] = matched_partition(
        mod["rpe1"], data_rpe1(short_lived=False))
    print("Fixed-ploidy RPE-1, four matched observables. Synthesis terms inferred.")
    print(part["matched_protein_variance"])

    rep = {"params_from": path, "eta": float(par.eta),
           "model_liver_nonhistone_shares": mod["nonhistone_shares"],
           "model_liver": mod["classes"], "model_observed": obs,
           "data_liver": dl, "rpe1": part}
    stem = os.path.splitext(os.path.basename(path))[0].replace("fit_", "")
    with open("step_contributions_%s.json" % stem, "w") as f:
        json.dump(rep, f, indent=1, default=float, allow_nan=False)

    print("P/V exponent k = sum over steps, no-intercept regression on log2(P/V)")
    print("%-14s %8s %8s %8s %8s %8s %8s %8s"
          % ("class", "k data", "k model", "dosage", "transcr", "transl",
             "mRNAdeg", "protdeg"))
    for c in CLASSES:
        d, mo = dl["classes"][c], mod["classes"][c]
        st = mo["steps"]
        print("%-14s %+8.3f %+8.3f %+8.3f %+8.3f %+8.3f %+8.3f %+8.3f"
              % (c, d["mean"], mo["mean"], st["dosage"]["mean"],
                 st["transcription"]["mean"], st["translation"]["mean"],
                 st["mrna_deg"]["mean"], st["prot_deg"]["mean"]))
    print("  dilution adds %+.3f to every non-chromatin gene and is not shown"
          % mod["classes"]["other"]["steps"]["dilution"]["mean"])
    print()
    print("spread of k inside each class, data against model")
    print("%-14s %8s %8s %8s %8s %8s %8s %8s"
          % ("class", "sd data", "sd model", "sd obs", "sd dos", "sd transcr",
             "sd transl", "sd mRNAdeg"))
    for c in CLASSES:
        d, mo = dl["classes"][c], mod["classes"][c]
        st = mo["steps"]
        print("%-14s %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f"
              % (c, d["sd"], mo["sd"], obs["classes"][c]["sd"], st["dosage"]["sd"],
                 st["transcription"]["sd"], st["translation"]["sd"],
                 st["mrna_deg"]["sd"]))
    print()
    print("share of the variance of k carried by each step, model")
    print("%-14s %8s %8s %8s %8s %8s %8s %8s"
          % ("class", "dosage", "transcr", "transl", "mRNAdeg", "protdeg",
             "dilut", "r(tr,tl)"))
    for c in CLASSES:
        mo = mod["classes"][c]
        st = mo["steps"]
        print("%-14s %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f %8.3f"
              % (c, st["dosage"]["share"], st["transcription"]["share"],
                 st["translation"]["share"], st["mrna_deg"]["share"],
                 st["prot_deg"]["share"], st["dilution"]["share"],
                 mo["corr_transcription_translation"] if mo["corr_transcription_translation"] is not None else np.nan))
    print("  the shares sum to one by construction, a negative share means the")
    print("  step is anti-correlated with the rest")
    print()
    print("liver one-way variance analysis of k on the five classes")
    a = dl["anova"]
    print("  data  F %.1f  p_val %.2e  vartheta2 %.4f  N %d  grand mean %+.3f  sd %.3f"
          % (a["F"], a["p_val"], a["vartheta2"], a["N"], a["grand_mean"], a["grand_sd"]))
    print("  model vartheta2 %.4f noise free, %.4f with the measurement noise,"
          " grand sd %.3f"
          % (mod["classes"]["_vartheta2_class"], obs["vartheta2_class"], obs["grand_sd"]))
    print("  vartheta2 of a_size %.3f, of b_ploidy %.3f"
          % (a["a_size"]["vartheta2"], a["b_ploidy"]["vartheta2"]))
    print()
    print("RPE-1 step partition, model against data")
    md = part["mrna_deg"]
    print("  mRNA degradation in the mRNA volume slope")
    print("    model share %.3f  sd(kd) %.3f  sd(m) %.3f  slope of m on kd %.3f"
          % (md["model_share"], md["model_sd_kd"], md["model_sd_m"],
             md["model_slope_on_kd"]))
    print("    data  share %.3f  deconvolved %.3f  N %d  sd(kd) %.3f  sd(m) %.3f"
          "  sd(m) true %.3f"
          % (md["data_share"], md["data_share_deconvolved"], md["data_N"],
             md["data_sd_kd"], md["data_sd_m"], md["data_sd_m_true"]))
    print("    data slope of m on kd %+.3f  corr %+.3f  p_val %.2e  cov %+.4f +- %.4f"
          % (md["data_slope_on_kd"], md["data_corr"], md["data_p_val"],
             md["data_cov"], md["data_cov_se"]))
    print("    the model predicts cov %+.4f and, through the %.3f reliability of"
          % (md["predicted_measured_cov"], md["data_reliability_of_kd"]))
    print("    the measured kd, a measured slope of %+.3f"
          % md["predicted_measured_slope"])
    print("    the data imply sd(kd) %.3f if the model's structure holds, against"
          % md["implied_sd_kd"])
    print("    the %.3f prior the model uses" % md["model_sd_kd"])
    pd_ = part["prot_deg"]
    print("  protein degradation in the protein volume slope")
    print("    model share %.3f  sd(kl) %.3f"
          % (pd_["model_share"], pd_["model_sd_kl"]))
    print("    data  share %.3f  deconvolved %.3f  N %d  sd(kl) %.3f  sd(a) %.3f"
          "  sd(a) true %.3f"
          % (pd_["data_share"], pd_["data_share_deconvolved"], pd_["data_N"],
             pd_["data_sd_kl"], pd_["data_sd_a"], pd_["data_sd_a_true"]))
    print("    data slope of a on kl %+.3f  corr %+.3f  p_val %.3f  reliability %.3f"
          % (pd_["data_slope_on_kl"], pd_["data_corr"], pd_["data_p_val"],
             pd_["data_reliability_of_kl"]))
    print("    the data imply sd(kl) %.3f, the half-life deconvolution gives %.3f"
          % (pd_["implied_sd_kl"], pd_["deconvolved_sd_kl"]))
    tc = part["translation_channel"]
    print("  translation channel, protein slope minus mRNA slope")
    print("    model sd %.3f   data sd %.3f" % (tc["model_sd_diff"], tc["data_sd_diff"]))
    print("    matched mRNA slope sd, model %.3f, data %.3f"
          % (tc["model_sd_m_matched"], tc["data_sd_m_matched"]))
    print("    matched protein slope sd, data %.3f" % tc["data_sd_a_matched"])
    print()
    print("the model's own step ordering on the RPE-1 volume range")
    print("  mRNA volume slope, mean %+.3f, sd %.3f"
          % (float(np.mean(mod["rpe1"]["m"])), float(mod["rpe1"]["m"].std(ddof=1))))
    for k in MRNA_STEPS:
        print("    %-14s mean %+.3f  share of variance %.3f"
              % (k, part["model_mrna_step_mean"][k],
                 part["model_mrna_step_shares"][k]))
    print("  protein volume slope, mean %+.3f, sd %.3f"
          % (float(np.mean(mod["rpe1"]["a"])), float(mod["rpe1"]["a"].std(ddof=1))))
    for k in STEPS:
        print("    %-14s mean %+.3f  share of variance %.3f"
              % (k, part["model_prot_step_mean"][k],
                 part["model_prot_step_shares"][k]))


if __name__ == "__main__":
    main(*sys.argv[1:])
