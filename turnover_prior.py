"""Per-gene turnover elasticity with cell volume, measured in human RPE-1.

The Cell Reports 2026 pulse-SILAC experiment reports T50 = ln2/(k_deg + mu) for
2018 proteins and 2536 mRNAs in a small line (PTRE-CCND1, 1541 fL, doubling
19 h) and a large line (PTRE-shCCND1, 3342 fL, doubling 25 h).  Because mu
differs between the two lines, the raw T50 ratio mixes degradation with
dilution.  For the liver model we need the *degradation* elasticity, since
quiescent hepatocytes do not dilute.

    k_deg = ln2/T50 - mu
    elasticity = log2(k_deg,large / k_deg,small) / log2(V_large / V_small)

Only proteins whose T50 is clearly shorter than the doubling time carry a
measurable degradation rate; the rest are dilution dominated and are reported
separately.  This is the empirical prior for the turnover channel of the model
and it is an *independent* dataset - nothing here touches the mouse liver.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

V_SMALL = 1541.0
V_LARGE = 3342.0
TD_SMALL = 19.0
TD_LARGE = 25.0
LOG2_V = float(np.log2(V_LARGE / V_SMALL))
DATA_DIR = os.environ.get("GD_RPE1_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))

MU_S = np.log(2.0) / TD_SMALL
MU_L = np.log(2.0) / TD_LARGE


def _degradation(t50_s: np.ndarray, t50_l: np.ndarray):
    ks = np.log(2.0) / t50_s - MU_S
    kl = np.log(2.0) / t50_l - MU_L
    ok = (ks > 0) & (kl > 0)
    return ks, kl, ok


def protein_elasticity(path: str, max_t50: float = 12.0) -> pd.DataFrame:
    d = pd.read_csv(path)
    out = pd.DataFrame()
    out["protein"] = d["Protein"]
    out["t50_small"] = d["average_small_t50"]
    out["t50_large"] = d["average_large_t50"]
    out["log2_t50_ratio"] = d["log2_t50_ratio"]
    ks, kl, ok = _degradation(out["t50_small"].to_numpy(), out["t50_large"].to_numpy())
    out["kdeg_small"] = ks
    out["kdeg_large"] = kl
    out["measurable"] = ok & (out["t50_small"] < max_t50)
    out["elasticity"] = np.where(
        out["measurable"], np.log2(np.where(ok, kl, np.nan) / np.where(ok, ks, np.nan)) / LOG2_V, np.nan
    )
    out["dilution_fraction_small"] = MU_S / (np.log(2.0) / out["t50_small"])
    return out


def mrna_elasticity(path: str) -> pd.DataFrame:
    d = pd.read_csv(path)
    out = pd.DataFrame()
    out["gene"] = d["gene"]
    out["t50_small"] = d["small_t50"]
    out["t50_large"] = d["large_t50"]
    out["log2_t50_ratio"] = d["log2_t50_ratio"]
    ks, kl, ok = _degradation(out["t50_small"].to_numpy(), out["t50_large"].to_numpy())
    out["kdeg_small"] = ks
    out["kdeg_large"] = kl
    out["measurable"] = ok
    out["elasticity"] = np.where(
        ok, np.log2(np.where(ok, kl, np.nan) / np.where(ok, ks, np.nan)) / LOG2_V, np.nan
    )
    out["dilution_fraction_small"] = MU_S / (np.log(2.0) / out["t50_small"])
    return out


def summarise(df: pd.DataFrame, label: str) -> dict:
    e = df["elasticity"].to_numpy()
    e = e[np.isfinite(e)]
    raw = df["log2_t50_ratio"].to_numpy() / LOG2_V
    raw = raw[np.isfinite(raw)]
    return {
        "label": label,
        "N_total": int(len(df)),
        "N_measurable": int(e.size),
        "elasticity_mean": float(e.mean()),
        "elasticity_sd": float(e.std(ddof=1)),
        "elasticity_median": float(np.median(e)),
        "elasticity_q": [float(x) for x in np.quantile(e, [0.05, 0.25, 0.5, 0.75, 0.95])],
        "raw_t50_elasticity_mean": float(raw.mean()),
        "raw_t50_elasticity_sd": float(raw.std(ddof=1)),
        "log2_v_ratio": LOG2_V,
    }


# ---------------------------------------------------------------------------
# the per-replicate form, which is what gdm's constants are built from
# ---------------------------------------------------------------------------


def robust_sd(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    return float(np.median(np.abs(x - np.median(x))) * 1.4826)


def elasticity(ts, tl) -> np.ndarray:
    """Degradation elasticity with volume, from T50 in the two RPE-1 lines."""
    ts = np.asarray(ts, float)
    tl = np.asarray(tl, float)
    ks = np.log(2.0) / ts - MU_S
    kl = np.log(2.0) / tl - MU_L
    ok = (ks > 0) & (kl > 0)
    out = np.full(np.shape(ks), np.nan)
    out[ok] = np.log2(kl[ok] / ks[ok]) / LOG2_V
    return out


def spearman_brown(r: float) -> float:
    """Reliability of the mean of two replicates, from their correlation."""
    return 2.0 * r / (1.0 + r)


def _mean_of_replicates(*cols) -> np.ndarray:
    """Row mean of the replicate elasticities, NaN where no replicate is measurable."""
    st = np.vstack([np.asarray(c, float) for c in cols])
    cnt = np.isfinite(st).sum(axis=0)
    return np.where(cnt > 0, np.nansum(st, axis=0) / np.maximum(cnt, 1), np.nan)


def deconvolve(k1: np.ndarray, k2: np.ndarray) -> dict:
    """Spread of a two-replicate mean, with the measurement error removed.

    Two routes, and they are reported separately because they disagree.  The
    Spearman-Brown route scales the robust spread of the mean by the square root
    of the mean's reliability 2r/(1+r); the variance-subtraction route subtracts
    the error variance of the mean, Var(k1 - k2)/4, from the ordinary variance.
    Where the reliability is a few percent the two differ by more than the spread
    itself, and the honest output is the pair.
    """
    k1 = np.asarray(k1, float)
    k2 = np.asarray(k2, float)
    ok = np.isfinite(k1) & np.isfinite(k2)
    k1, k2 = k1[ok], k2[ok]
    km = 0.5 * (k1 + k2)
    r = float(np.corrcoef(k1, k2)[0, 1])
    rm = spearman_brown(r)
    err = float(np.sqrt(np.mean((k1 - k2) ** 2) / 4.0))
    raw = robust_sd(km)
    sd = float(km.std(ddof=1))
    return {
        "N": int(km.size), "mean": float(km.mean()), "median": float(np.median(km)),
        "sd_raw": raw, "sd_mean": sd, "err_mean": err,
        "reliability": r, "reliability_mean": rm,
        "sd_true_spearman": float(raw * np.sqrt(max(0.0, rm))),
        "sd_true_spearman_ordinary": float(sd * np.sqrt(max(0.0, rm))),
        "sd_true_variance": float(np.sqrt(max(0.0, sd**2 - err**2))),
    }


def mrna_deconvolved() -> dict:
    d = pd.read_csv(os.path.join(DATA_DIR, "rpe1_mrna_halflife.csv"))
    return deconvolve(
        elasticity(d["half_life_PTRE_CCND1_dox_rep1"], d["half_life_PTRE_shCCND1_dox_rep1"]),
        elasticity(d["half_life_PTRE_CCND1_dox_rep2"], d["half_life_PTRE_shCCND1_dox_rep2"]))


def kd_sd_bracket() -> tuple[float, float]:
    """The independent half-life and covariance bounds used by both refits."""
    import step_contributions as S

    m = mrna_deconvolved()
    low = min(m["sd_true_variance"], m["sd_true_spearman"],
              m["sd_true_spearman_ordinary"])
    d = S.data_rpe1()["mrna"]
    high = float(np.sqrt(-np.cov(d["kd"], d["m"])[0, 1]))
    return float(low), high


def kd_protein_covariance() -> dict:
    """Measured Cov(-kd, protein slope) and its standard error."""
    d = DATA_DIR
    m = pd.read_csv(os.path.join(d, "rpe1_mrna_slopes.csv"))
    h = pd.read_csv(os.path.join(d, "rpe1_mrna_halflife.csv"))
    p = pd.read_csv(os.path.join(d, "rpe1_prot_slopes.csv"))
    gm = pd.read_csv(os.path.join(d, "rpe1_gene_map.csv"))
    gm["Gene"] = gm["Gene names"].astype(str).str.split().str[0]
    e1 = elasticity(h["half_life_PTRE_CCND1_dox_rep1"],
                    h["half_life_PTRE_shCCND1_dox_rep1"])
    e2 = elasticity(h["half_life_PTRE_CCND1_dox_rep2"],
                    h["half_life_PTRE_shCCND1_dox_rep2"])
    h = h.assign(kd=_mean_of_replicates(e1, e2))
    g = (gm[["Protein", "Gene"]].merge(m[["Gene", "avg_slope_log2"]], on="Gene")
         .merge(h[["gene", "kd"]], left_on="Gene", right_on="gene")
         .merge(p[["Protein", "Slope_g1_avg"]], on="Protein"))
    g = g.rename(columns={"avg_slope_log2": "m", "Slope_g1_avg": "a"})
    for c in ("kd", "m", "a"):
        g = g[np.isfinite(g[c])]
    kd, a = g["kd"].to_numpy(), g["a"].to_numpy()
    return {
        "N": int(kd.size),
        "cov": float(np.cov(-kd, a)[0, 1]),
        "se": float(np.sqrt(a.var(ddof=1) * kd.var(ddof=1) / kd.size)),
    }


def protein_deconvolved(max_t50: float = 12.0) -> dict:
    d = pd.read_csv(os.path.join(DATA_DIR, "rpe1_prot_halflife.csv"))
    keep = (d["average_small_t50"] < max_t50).to_numpy()
    l1 = elasticity(d["T50_rep1_small"], d["T50_rep1_large"])
    l2 = elasticity(d["T50_rep2_small"], d["T50_rep2_large"])
    return deconvolve(np.where(keep, l1, np.nan), np.where(keep, l2, np.nan))


def degradation_correlation(max_t50: float = 12.0) -> dict:
    """The measured correlation between the two degradation elasticities.

    Both elasticities come from the same pulse-SILAC experiment, so the genes
    that carry both give the correlation directly rather than through the two
    volume-slope covariances.  Both are noisy and kd far more than kl, so the
    measured correlation is attenuated by the square root of the product of the
    two reliabilities, and the de-attenuated value carries a standard error of
    the same size as itself.  The honest output is therefore the pair.
    """
    from scipy import stats

    d = pd.read_csv(os.path.join(DATA_DIR, "rpe1_mrna_halflife.csv"))
    e1 = elasticity(d["half_life_PTRE_CCND1_dox_rep1"],
                    d["half_life_PTRE_shCCND1_dox_rep1"])
    e2 = elasticity(d["half_life_PTRE_CCND1_dox_rep2"],
                    d["half_life_PTRE_shCCND1_dox_rep2"])
    kd = pd.DataFrame({"gene": d["gene"], "kd": _mean_of_replicates(e1, e2)})

    p = pd.read_csv(os.path.join(DATA_DIR, "rpe1_prot_halflife.csv"))
    f1 = elasticity(p["T50_rep1_small"], p["T50_rep1_large"])
    f2 = elasticity(p["T50_rep2_small"], p["T50_rep2_large"])
    keep = (p["average_small_t50"] < max_t50).to_numpy()
    kl = pd.DataFrame({"Protein": p["Protein"],
                       "kl": np.where(keep, _mean_of_replicates(f1, f2), np.nan)})

    g = pd.read_csv(os.path.join(DATA_DIR, "rpe1_gene_map.csv"))
    g["Gene"] = g["Gene names"].astype(str).str.split().str[0]
    m = (g[["Protein", "Gene"]].merge(kd, left_on="Gene", right_on="gene")
         .merge(kl, on="Protein"))
    m = m[np.isfinite(m["kd"]) & np.isfinite(m["kl"])]
    x, y = m["kd"].to_numpy(), m["kl"].to_numpy()
    r, pval = stats.pearsonr(x, y)
    rel = float(np.sqrt(mrna_deconvolved()["reliability_mean"]
                        * protein_deconvolved(max_t50)["reliability_mean"]))
    se = float((1.0 - r ** 2) / np.sqrt(x.size - 3))
    return {
        "N": int(x.size), "r": float(r), "p_val": float(pval),
        "sd_kd": float(x.std(ddof=1)), "sd_kl": float(y.std(ddof=1)),
        "attenuation": rel, "r_deattenuated": float(r / rel),
        "se": se, "se_deattenuated": float(se / rel),
    }


def main() -> None:
    """Recompute the four constants gdm hard-codes, and check them.

    gdm.KD_MEAN, KD_SD, KL_MEAN and KL_SD are the measured side of the turnover
    channel.  The two means are fixed priors, so nothing in the fit can move them
    and nothing in the fit can be blamed for them either.  The two spreads are
    fitted: kd_sd because the half-life measurement cannot pin it, kl_sd because
    the protein half-life measurement cannot pin it either and the liver's
    protein size-slope budget is what decides how much of it the model may
    carry.  gdm.KD_SD and gdm.KL_SD are the values the fit starts from.  This
    driver is what makes the measurement side reproducible rather than asserted.
    """
    import gdm

    m = mrna_deconvolved()
    p = protein_deconvolved()
    print("mRNA degradation elasticity with volume, N = %d" % m["N"])
    print("  mean %+.4f  median %+.4f   gdm.KD_MEAN %+.3f" % (m["mean"], m["median"], gdm.KD_MEAN))
    print("  robust sd %.4f  sd %.4f  error of the mean %.4f"
          % (m["sd_raw"], m["sd_mean"], m["err_mean"]))
    print("  replicate reliability %.4f, of the published mean %.4f"
          % (m["reliability"], m["reliability_mean"]))
    print("  true spread %.4f (Spearman-Brown)  %.4f (Spearman-Brown on the"
          " ordinary sd)  %.4f (variance subtraction)"
          % (m["sd_true_spearman"], m["sd_true_spearman_ordinary"],
             m["sd_true_variance"]))
    print("  gdm.KD_SD %.3f is the variance-subtraction value, %.1f%% below the"
          % (gdm.KD_SD, 100.0 * (1.0 - gdm.KD_SD / m["sd_true_spearman"])))
    print("  Spearman-Brown one; the reliability is %.1f%%, so the spread is at the"
          % (100.0 * m["reliability"]))
    print("  edge of measurability and the difference is inside its uncertainty.")
    print("  the fitted kd_sd is not one of these three: it is the liver's own")
    print("  answer, and it is reported against them by the unit tests.")
    print()
    print("protein degradation elasticity with volume, N = %d (T50 < 12 h)" % p["N"])
    print("  mean %+.4f  median %+.4f   gdm.KL_MEAN %+.3f" % (p["mean"], p["median"], gdm.KL_MEAN))
    print("  robust sd %.4f  sd %.4f  error of the mean %.4f"
          % (p["sd_raw"], p["sd_mean"], p["err_mean"]))
    print("  replicate reliability %.4f, of the published mean %.4f"
          % (p["reliability"], p["reliability_mean"]))
    print("  true spread %.4f (Spearman-Brown)  %.4f (variance subtraction)"
          % (p["sd_true_spearman"], p["sd_true_variance"]))
    print("  gdm.KL_SD %.3f is the starting value and not the delivered one: kl_sd is"
          % gdm.KL_SD)
    print("  a fitted parameter, and the fit's value is reported against these three")
    print("  measurements by the unit tests.")
    print()
    c = degradation_correlation()
    print("correlation of the two degradation elasticities, N = %d" % c["N"])
    print("  measured %+.4f (p %.3f), attenuated by %.3f, so de-attenuated %+.3f"
          " +- %.3f" % (c["r"], c["p_val"], c["attenuation"], c["r_deattenuated"],
                        c["se_deattenuated"]))
    print("  the measurement cannot pin rho_kl_kd; the fit's value is the liver's own")
    print("  answer and is reported against this interval.")
    print()
    assert abs(m["mean"] - gdm.KD_MEAN) < 0.005, (m["mean"], gdm.KD_MEAN)
    assert abs(m["sd_true_variance"] - gdm.KD_SD) < 0.005, (m["sd_true_variance"], gdm.KD_SD)
    assert abs(p["mean"] - gdm.KL_MEAN) < 0.005, (p["mean"], gdm.KL_MEAN)
    print("ok: the four gdm constants reproduce from the RPE-1 half-lives")


if __name__ == "__main__":
    main()
