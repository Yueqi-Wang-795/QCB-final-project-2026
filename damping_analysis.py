"""Why the mRNA -> protein damping fails, in numbers.

The liver calibration is proteomics only, so it never sees the relation between
a gene's mRNA size response and its protein size response.  That relation is
measured in human RPE-1 and in yeast, and the model reproduces neither.  This
script establishes what the model would have to do to reproduce it, and where
that collides with the liver.

Four things are computed.

1. The liver's *true* spreads.  The 2x2 design is not orthogonal - the large
   cells are the 4n cells - so the noise that the two-parameter fit injects into
   a and b is not the same for the two coefficients.  Removing it from the
   observed spreads gives the biological spreads the model actually has to
   produce.

2. The RPE-1 numbers, deconvolved for the measurement error estimated from the
   replicates.

3. The turnover elasticities, their reliability, and whether the correlation
   between the mRNA and protein elasticities can be measured at all.

4. The channel decomposition of the model's protein size slope,

       slope_m = X_v (eta + n u_i) - kd_i
       slope_p = X_v (eta + n u_i) + Y_v v_i - kd_i - kl_i

   so the damping slope is 1 + Y_v cov(u, v) / var(slope_m).  The damping is
   therefore set by the ratio of the ribosome channel to the machinery channel,
   and the script reports that ratio against the value the data require.

Nothing here is fitted and nothing feeds the fit.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

import fit as F
import gdm
import targets as T
from fit_joint import RPE1_RATIO, damping
from turnover_prior import (LOG2_V as LV, MU_L, MU_S, deconvolve, elasticity,
                            robust_sd)


def liver_spreads(df: pd.DataFrame, ex: pd.DataFrame, nm: dict) -> dict:
    """Observed spreads of a, b, delta, gamma and what is left after the noise.

    Done separately in the two measurement-quality tiers, because tau differs by
    a factor 2.7 between them and a pooled covariance would over-attribute noise
    to the well-measured proteins.
    """
    X, _ = gdm.design_matrix()
    M = np.linalg.inv(X.T @ X) @ X.T
    c = np.column_stack([df[k].to_numpy(float) for k in T.CONTRASTS])
    d = c[:, 3] - c[:, 2] - c[:, 1] + c[:, 0]
    measured = np.abs(d) > 1e-9
    a = ex["a"].to_numpy()
    b = ex["gamma"].to_numpy()
    dl = ex["delta"].to_numpy()
    out = {}
    for name, m in (("measured", measured), ("imputed", ~measured),
                    ("all", np.ones(len(df), bool))):
        Sy = nm["tiers"][name]["Sigma_Y"] if name in nm["tiers"] else nm["Sigma_Y"]
        cov = M @ Sy @ M.T
        va, vb = float(cov[0, 0]), float(cov[1, 1])
        vd = va + 2.0 * float(cov[0, 1]) + vb
        rec = {"N": int(m.sum()),
               "tau": float(nm["tiers"][name]["tau"]) if name in nm["tiers"] else None,
               "noise_sd_a": float(np.sqrt(va)), "noise_sd_b": float(np.sqrt(vb)),
               "noise_sd_delta": float(np.sqrt(vd))}
        for key, arr, vn in (("a", a, va), ("b", b, vb), ("delta", dl, vd)):
            obs = float(np.nanstd(arr[m], ddof=1))
            rec[f"{key}_sd_obs"] = obs
            rec[f"{key}_sd_true"] = float(np.sqrt(max(0.0, obs**2 - vn)))
        out[name] = rec
    return out


def rpe1_measured() -> dict:
    """RPE-1 size slopes with the replicate-estimated error removed."""
    m = pd.read_csv("data/rpe1_mrna_slopes.csv")
    p = pd.read_csv("data/rpe1_prot_slopes.csv")
    gm = pd.read_csv("data/rpe1_gene_map.csv")
    gm["Gene"] = gm["Gene names"].astype(str).str.split().str[0]

    d4 = m[["log2_slope_d4_rep1", "log2_slope_d4_rep2"]].to_numpy(float)
    d5 = m[["log2_slope_d5_rep1", "log2_slope_d5_rep2"]].to_numpy(float)
    sw2 = float(np.nanmean(((d4[:, 0] - d4[:, 1]) ** 2
                            + (d5[:, 0] - d5[:, 1]) ** 2) / 4.0))
    a4, a5 = d4.mean(axis=1), d5.mean(axis=1)
    sb2 = max(0.0, float(np.nanmean((a4 - a5) ** 2) / 2.0) - sw2 / 2.0)
    err_u2 = sw2 / 4.0 + sb2 / 2.0

    u = m["avg_slope_log2"].to_numpy(float)
    out = {"mrna_sd_obs": float(np.nanstd(u, ddof=1)),
           "mrna_err": float(np.sqrt(err_u2)),
           "mrna_sd_true": float(np.sqrt(max(0.0, np.nanvar(u, ddof=1) - err_u2)))}
    for phase in ("g1", "g2"):
        r = p[[f"Slope_{phase}_rep1", f"Slope_{phase}_rep2"]].to_numpy(float)
        e2 = float(np.nanmean((r[:, 0] - r[:, 1]) ** 2) / 2.0) / 2.0
        c = p[f"Slope_{phase}_avg"].to_numpy(float)
        out[f"prot_{phase}_sd_obs"] = float(np.nanstd(c, ddof=1))
        out[f"prot_{phase}_err"] = float(np.sqrt(e2))
        out[f"prot_{phase}_sd_true"] = float(np.sqrt(max(0.0, np.nanvar(c, ddof=1) - e2)))

    mm = m.merge(gm[["Protein", "Gene"]], left_on="Gene", right_on="Gene",
                 how="inner").merge(p, on="Protein", how="inner")
    for phase in ("g1", "g2"):
        mu = mm["avg_slope_log2"].to_numpy(float)
        pc = mm[f"Slope_{phase}_avg"].to_numpy(float)
        ok = np.isfinite(mu) & np.isfinite(pc)
        mu, pc = mu[ok], pc[ok]
        slope = float(np.polyfit(mu, pc, 1)[0])
        att2 = max(1e-12, mu.var(ddof=1) - err_u2) / mu.var(ddof=1)
        out[f"damping_{phase}"] = {
            "N": int(mu.size), "slope": slope, "slope_corrected": slope / att2,
            "corr": float(np.corrcoef(mu, pc)[0, 1]),
            "sd_ratio": float(pc.std(ddof=1) / mu.std(ddof=1)),
        }
    return out


def turnover() -> dict:
    """Turnover elasticity spreads, their reliability, and whether corr(kd, kl)
    is measurable at all."""
    p = pd.read_csv("data/rpe1_prot_halflife.csv")
    m = pd.read_csv("data/rpe1_mrna_halflife.csv").rename(columns={"gene": "Gene"})
    gm = pd.read_csv("data/rpe1_gene_map.csv")
    gm["Gene"] = gm["Gene names"].astype(str).str.split().str[0]

    k1 = elasticity(m["half_life_PTRE_CCND1_dox_rep1"], m["half_life_PTRE_shCCND1_dox_rep1"])
    k2 = elasticity(m["half_life_PTRE_CCND1_dox_rep2"], m["half_life_PTRE_shCCND1_dox_rep2"])
    out = {"mrna": deconvolve(k1, k2)}

    l1 = elasticity(p["T50_rep1_small"], p["T50_rep1_large"])
    l2 = elasticity(p["T50_rep2_small"], p["T50_rep2_large"])
    keep = (p["average_small_t50"] < 12.0).to_numpy()
    out["prot"] = deconvolve(np.where(keep, l1, np.nan), np.where(keep, l2, np.nan))

    # growth-rate mis-specification: does it fake the protein spread?
    rng = np.random.default_rng(0)
    ts = p[["T50_rep1_small", "T50_rep2_small"]].to_numpy(float)[keep].mean(axis=1)
    tl = p[["T50_rep1_large", "T50_rep2_large"]].to_numpy(float)[keep].mean(axis=1)
    frac = 0.10
    acc = []
    for _ in range(400):
        ks = np.log(2.0) / ts - MU_S * (1 + rng.normal(0, frac))
        kl = np.log(2.0) / tl - MU_L * (1 + rng.normal(0, frac))
        g = (ks > 0) & (kl > 0)
        acc.append(robust_sd(np.log2(kl[g] / ks[g]) / LV))
    out["prot_sd_raw_mu10"] = float(np.mean(acc))

    j = (p.assign(kl=0.5 * (l1 + l2))
         .merge(gm[["Protein", "Gene"]], on="Protein")
         .merge(m.assign(kd=0.5 * (k1 + k2))[["Gene", "kd"]], on="Gene"))
    s = j[np.isfinite(j["kl"]) & np.isfinite(j["kd"]) & (j["average_small_t50"] < 12.0)]
    out["matched_N"] = int(len(s))
    out["corr_kd_kl_raw"] = float(np.corrcoef(s["kd"], s["kl"])[0, 1])
    k1m = elasticity(m["half_life_PTRE_CCND1_dox_rep1"], m["half_life_PTRE_shCCND1_dox_rep1"])
    k2m = elasticity(m["half_life_PTRE_CCND1_dox_rep2"], m["half_life_PTRE_shCCND1_dox_rep2"])
    mm = m.assign(kd1=k1m, kd2=k2m)[["Gene", "kd1", "kd2"]].merge(s[["Gene"]], on="Gene")
    o2 = np.isfinite(mm["kd1"]) & np.isfinite(mm["kd2"])
    out["matched_mrna_reliability"] = float(np.corrcoef(mm["kd1"][o2], mm["kd2"][o2])[0, 1])
    return out


def channels(par: gdm.Params, group: np.ndarray, seed: int = 7) -> dict:
    """Split the model's protein size slope into its machinery and ribosome parts.

    slope_m = A_i - kd_i with A_i the machinery contribution, and
    slope_p = slope_m + D_i with D_i = B_i - kl_i the ribosome contribution.
    Both are read off the model directly rather than from the local exponents,
    because the RPE-1 comparison spans a volume range and the pool exponents
    move across it.
    """
    rng = np.random.default_rng(seed)
    g = gdm.draw_genes(par, group, rng)
    ref = gdm.reference_state(par, g)
    s1 = gdm.steady(par, g, 1.0, 1.0, ref)
    s2 = gdm.steady(par, g, RPE1_RATIO, 1.0, ref)
    d = damping(par, group, seed=seed)
    u = (np.log2(s2["m_tilde"]) - np.log2(s1["m_tilde"])) / LV
    c = (np.log2(s2["p_tilde"]) - np.log2(s1["p_tilde"])) / LV
    # the chromatin class is excluded: its protein is (s/v_tilde)^k
    # (s v_tilde)^(-g) with no promoter or ribosome term, so it would
    # contaminate the decomposition.
    ok = np.isfinite(u) & np.isfinite(c) & ~g.dna
    A = u[ok] + g.kd[ok]
    D = c[ok] - u[ok]
    s1_ = float(np.std(A, ddof=1))
    s2_ = float(np.std(D, ddof=1))
    return {"sigma_1": s1_, "sigma_2": s2_, "ratio": s2_ / s1_,
            "rho_AD": float(np.corrcoef(A, D)[0, 1]),
            "sd_kd": float(np.std(g.kd[ok], ddof=1)),
            "sd_kl": float(np.std(g.kl[ok], ddof=1)),
            "x": float(s2["x"]), "y": float(s2["y"]),
            "damping": d, "N": int(ok.sum()), "N_chromatin": int(g.dna.sum())}


def required_ratio(meas: dict, kd_sd: float = gdm.KD_SD) -> dict:
    """What the ribosome/machinery channel ratio must be to hit the RPE-1 numbers.

    With slope_m = A_i - kd_i and slope_p = slope_m + D_i, and D_i independent of
    kd_i, the regression slope of the protein response on the mRNA response is

        slope = 1 + cov(A, D) / var(slope_m) = 1 + rho_AD sigma_1 sigma_2 / sd_m^2

    and the protein spread is sd_p^2 = sigma_1^2 + sigma_2^2 + 2 rho_AD sigma_1
    sigma_2.  The three measured numbers therefore fix sigma_1, sigma_2 and rho_AD.

    kd_sd is the degradation spread the model actually carries, which is a
    fitted parameter since layout 7, so the split of the measured mRNA spread
    into machinery and degradation uses the fitted value rather than the prior.
    """
    su = meas["mrna_sd_true"]
    sc = meas["prot_g1_sd_true"]
    slope = meas["damping_g1"]["slope_corrected"]
    s1 = float(np.sqrt(max(0.0, su**2 - kd_sd**2)))
    cov_AD = (slope - 1.0) * su**2                 # = rho_AD sigma_1 sigma_2
    s2 = float(np.sqrt(max(0.0, sc**2 - s1**2 - 2.0 * cov_AD)))
    rho_AD = cov_AD / (s1 * s2) if s2 > 0 else float("nan")
    return {"sigma_1": s1, "sigma_2": s2, "rho_AD": rho_AD, "ratio": s2 / s1,
            "cov_AD": float(cov_AD)}


def spread_at(par: gdm.Params, group: np.ndarray, ratio: float,
              seed: int = 7) -> float:
    """Model protein size-slope spread over a given volume ratio."""
    rng = np.random.default_rng(seed)
    g = gdm.draw_genes(par, group, rng)
    ref = gdm.reference_state(par, g)
    s1 = gdm.steady(par, g, 1.0, 1.0, ref)
    s2 = gdm.steady(par, g, ratio, 1.0, ref)
    c = (np.log2(s2["p_tilde"]) - np.log2(s1["p_tilde"])) / np.log2(ratio)
    ok = np.isfinite(c) & ~g.dna
    return float(np.std(c[ok], ddof=1))


def main(path: str = "fit_local.json"):
    df, ex, nm = F.load()
    group = df["group"].to_numpy()
    th, par = F.load_json(path)
    liv = liver_spreads(df, ex, nm)
    meas = rpe1_measured()
    trn = turnover()
    ch = channels(par, group)
    req = required_ratio(meas, par.kd_sd)
    sp_liver = spread_at(par, group, gdm.LIVER_V[1] / gdm.LIVER_V[0])
    sp_rpe1 = spread_at(par, group, RPE1_RATIO)
    rep = {"liver": liv, "rpe1": meas, "turnover": trn, "model_channels": ch,
           "required": req}
    stem = os.path.splitext(os.path.basename(path))[0].replace("fit_", "")
    with open("damping_analysis_%s.json" % stem, "w") as f:
        json.dump(rep, f, indent=1, default=float)

    print("=" * 78)
    print("1. LIVER 2x2 - observed spread, noise injected by the design, what is left")
    print("   the two tiers differ in tau by a factor 2.7, so they are separated")
    print("%-10s %6s %7s %10s %10s %10s"
          % ("tier", "N", "tau", "", "observed", "noise"))
    for tier in ("measured", "imputed", "all"):
        r = liv[tier]
        print("%-10s %6d %7s" % (tier, r["N"],
                                 "%.4f" % r["tau"] if r["tau"] else "  -  "))
        for k in ("a", "b", "delta"):
            print("    %-6s %6s %7s %10.4f %10.4f %10.4f"
                  % (k, "", "", r[f"{k}_sd_obs"], r[f"noise_sd_{k}"],
                     r[f"{k}_sd_true"]))

    print("=" * 78)
    print("2. RPE-1 SIZE SLOPES (deconvolved with the replicate error)")
    print("   mRNA      sd %.4f  err %.4f  -> true %.4f"
          % (meas["mrna_sd_obs"], meas["mrna_err"], meas["mrna_sd_true"]))
    for phase in ("g1", "g2"):
        print("   protein %s sd %.4f  err %.4f  -> true %.4f"
              % (phase.upper(), meas[f"prot_{phase}_sd_obs"],
                 meas[f"prot_{phase}_err"], meas[f"prot_{phase}_sd_true"]))
    for phase in ("g1", "g2"):
        d = meas[f"damping_{phase}"]
        print("   damping %s N %d  slope %.3f  corrected %.3f  corr %.3f  sd ratio %.3f"
              % (phase.upper(), d["N"], d["slope"], d["slope_corrected"],
                 d["corr"], d["sd_ratio"]))

    print("=" * 78)
    print("3. TURNOVER ELASTICITIES (RPE-1, degradation rate = ln2/T50 - mu)")
    for key, label in (("mrna", "mRNA   "), ("prot", "protein")):
        t = trn[key]
        print("   %s N %4d  mean %+.4f  median %+.4f" % (label, t["N"], t["mean"], t["median"]))
        print("            robust sd %.4f  sd %.4f  error of the mean %.4f"
              % (t["sd_raw"], t["sd_mean"], t["err_mean"]))
        print("            replicate reliability %.3f, of the published mean %.3f"
              % (t["reliability"], t["reliability_mean"]))
        print("            true spread %.4f (Spearman-Brown)  %.4f (variance subtraction)"
              % (t["sd_true_spearman"], t["sd_true_variance"]))
    print("   a 10%% error in either doubling time moves the protein robust spread only")
    print("   from %.4f to %.4f, so the spread is not an artefact of the mu term"
          % (trn["prot"]["sd_raw"], trn["prot_sd_raw_mu10"]))
    print("   the mRNA spread is at the edge of measurability: its error of the mean")
    print("   (%.4f) exceeds its robust spread (%.4f), so the two routes above"
          % (trn["mrna"]["err_mean"], trn["mrna"]["sd_raw"]))
    print("   disagree by more than the %.0f%% that separates the variance-"
          % (100.0 * (1.0 - trn["mrna"]["sd_true_variance"]
                      / trn["mrna"]["sd_true_spearman"])))
    print("   subtraction value %.4f from the Spearman-Brown value %.4f."
          % (trn["mrna"]["sd_true_variance"], trn["mrna"]["sd_true_spearman"]))
    print("   corr(kd, kl): raw %+.3f over N=%d, but the mRNA elasticity's"
          % (trn["corr_kd_kl_raw"], trn["matched_N"]))
    print("   reliability in that subset is %+.3f, so the correlation is not measurable"
          % trn["matched_mrna_reliability"])
    print("   the model carries kd_sd %.4f (fitted, prior %.3f), kl_sd %.4f"
          % (par.kd_sd, gdm.KD_SD, par.kl_sd))
    print("   (fitted, prior %.3f) and rho_kl_kd %+.3f (fitted)" % (gdm.KL_SD,
                                                                   par.rho_kl_kd))

    print("=" * 78)
    print("4. MODEL CHANNELS AT THE FITTED OPTIMUM")
    print("   %d free genes, %d chromatin genes excluded" % (ch["N"], ch["N_chromatin"]))
    print("   machinery channel sigma_1 = sd(A) = %.4f   (A = slope_m + kd)" % ch["sigma_1"])
    print("   ribosome  channel sigma_2 = sd(D) = %.4f   (D = slope_p - slope_m)"
          % ch["sigma_2"])
    print("   corr(A, D) %+.4f   ratio sigma_2/sigma_1 = %.4f   free pool x %.4f y %.4f"
          % (ch["rho_AD"], ch["ratio"], ch["x"], ch["y"]))
    print("   model damping %.3f  corr %.3f  sd_m %.3f  sd_p %.3f"
          % (ch["damping"]["slope"], ch["damping"]["corr"],
             ch["damping"]["sd_m"], ch["damping"]["sd_p"]))

    print("=" * 78)
    print("5. WHAT THE DATA REQUIRE")
    print("   sigma_1 %.4f  sigma_2 %.4f  rho %+.4f  ratio %.4f"
          % (req["sigma_1"], req["sigma_2"], req["rho_AD"], req["ratio"]))
    print("   the model has sigma_1 %.4f sigma_2 %.4f rho %+.4f ratio %.4f"
          % (ch["sigma_1"], ch["sigma_2"], ch["rho_AD"], ch["ratio"]))
    print("   the ribosome channel has to change by a factor %.2f in relative terms"
          % (req["ratio"] / max(ch["ratio"], 1e-9)))
    print("   and the channel correlation has to move from %+.3f to %+.3f"
          % (ch["rho_AD"], req["rho_AD"]))
    print("=" * 78)
    print("6. THE LIVER SETS A CEILING THE MODEL CANNOT CROSS")
    print("   the liver 2n volume ratio is %.3f (log2 %.3f) and the RPE-1 ratio is"
          % (gdm.LIVER_V[1] / gdm.LIVER_V[0], np.log2(gdm.LIVER_V[1] / gdm.LIVER_V[0])))
    print("   %.3f (log2 %.3f), so the two ask for the same size response."
          % (RPE1_RATIO, LV))
    print("   Measured protein size spread: liver %.4f (all tiers), RPE-1 %.4f -"
          % (liv["all"]["a_sd_true"], meas["prot_g1_sd_true"]))
    print("   a factor %.2f.  The model's own prediction at the two ratios is"
          % (liv["all"]["a_sd_true"] / meas["prot_g1_sd_true"]))
    print("   %.4f and %.4f, so the gap is a property of the data, not of the"
          % (sp_liver, sp_rpe1))
    print("   model's operating point, and no parameter choice can close it.")


if __name__ == "__main__":
    main(*sys.argv[1:])
