"""The growth-dilution term the delivered steady state leaves out, in numbers.

gdm.steady solves the mu -> 0 mass balance: production over volume times
degradation alone.  That is exact for the quiescent hepatocyte the model is
calibrated on, and it is the convention every delivered prediction uses.  A
growing cell also dilutes, and the two RPE-1 lines the size slopes are measured
across do not grow at the same rate - the small line divides in ~19 h and the
large one in ~25 h (Cell Reports 2026, STAR Methods) - so the dilution rate
itself falls with volume at

    k_mu = log2(mu_large / mu_small) / log2(V_large / V_small) = -0.354,

as large as the whole measured spread of the mRNA size slope (0.405).  The
concentration steady state of a growing cell is production over volume times
TOTAL turnover, so the term is not optional:

    slope_i = ... - f_i kd_i - (1 - f_i) k_mu,   f_i = delta_i / (delta_i + mu)

with f_i the degradation fraction, 0.75 for the median mRNA and 0 for the
median protein.  gdm.steady carries the term (varrho_m and varrho_p, both
zero by default) and this script evaluates it with the measured half-lives.

Three things are computed.

1. The measured side: the dilution elasticity, the degradation fractions, and
   the mean total-turnover elasticity against the degradation elasticity the
   model uses.

2. The model with the term off and on, over the RPE-1 volume range and growth
   ratio, in both the absolute and the data's normalised convention.  The term
   divides out of the normalised means but not out of the damping triple, which
   it moves by more than the tolerance the damping target carries.  That gap is
   the protein degradation channel and it closes when kl_sd = 0.

3. The growth channel the term does not cover.  The pools' own response to a
   growth difference is calibrated on rapamycin, where only the products
   alpha_g log2 g, beta_g log2 g and sd_xi log2 g are identified and the split
   between an elasticity and the dose is arbitrary.  Carrying the channel to
   RPE-1's growth difference scales those products by the ratio of the two
   doses, and that ratio is a free choice of the fit rather than an
   extrapolation distance.  The transfer still has to assume the response is
   linear in the log growth rate, and carried through linearly it injects an
   mRNA slope spread outside the measurement.  That is why the delivered RPE-1
   and yeast predictions are made at fixed growth rate.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

import fit as F
import gdm
import rpe1_test as R
import targets as T
from turnover_prior import (DATA_DIR, LOG2_V, MU_L, MU_S, TD_LARGE, TD_SMALL,
                            V_LARGE, V_SMALL)

RPE1_RATIO = V_LARGE / V_SMALL
GROWTH = MU_L / MU_S
K_MU = float(np.log2(GROWTH) / LOG2_V)
VARRHO_CAP = 1.0e9


def halflife_ratios() -> dict:
    """Dilution-to-degradation rate ratios at the small-cell reference.

    varrho = mu / (ln2/T50 - mu) for each measured transcript and protein.  A gene
    whose half-life is the doubling time has no measurable degradation rate, so
    varrho is capped at VARRHO_CAP, where the turnover factor is exactly the growth ratio.
    """
    m = pd.read_csv(os.path.join(DATA_DIR, "rpe1_mrna_halflife.csv"))
    p = pd.read_csv(os.path.join(DATA_DIR, "rpe1_prot_halflife.csv"))
    ts_m = m[["half_life_PTRE_CCND1_dox_rep1",
              "half_life_PTRE_CCND1_dox_rep2"]].to_numpy(float).mean(axis=1)
    ts_p = p[["T50_rep1_small", "T50_rep2_small"]].to_numpy(float).mean(axis=1)
    out = {"N_mrna": int(len(m)), "N_prot": int(len(p))}
    for key, ts, n in (("mrna", ts_m, out["N_mrna"]), ("prot", ts_p, out["N_prot"])):
        k = np.log(2.0) / ts - MU_S
        ok = np.isfinite(k) & (k > 0)
        out[key] = {
            "N": n, "N_measurable": int(ok.sum()),
            "varrho": np.minimum(np.where(ok, MU_S / np.maximum(k, 1e-12), np.inf),
                            VARRHO_CAP),
            "varrho_median_measurable": float(np.median((MU_S / k)[ok])),
            "f_median": float(np.median(np.where(ok, k / (k + MU_S), 0.0))),
            "f_mean": float(np.mean(np.where(ok, k / (k + MU_S), 0.0))),
            "t50_median": float(np.nanmedian(ts)),
        }
    # the total-turnover elasticity the half-lives measure directly, against the
    # degradation elasticity the model carries.  T50 is ln2 over the rate, so the
    # rate elasticity is the half-life elasticity with the sign flipped
    for key, ts, tl in (("mrna", ts_m, m[["half_life_PTRE_shCCND1_dox_rep1",
                                          "half_life_PTRE_shCCND1_dox_rep2"]]
                        .to_numpy(float).mean(axis=1)),
                        ("prot", ts_p, p[["T50_rep1_large", "T50_rep2_large"]]
                         .to_numpy(float).mean(axis=1))):
        tot = -np.log2(tl / ts) / LOG2_V
        out[key]["total_elasticity_mean"] = float(np.nanmean(tot))
        out[key]["total_elasticity_sd"] = float(np.nanstd(tot, ddof=1))
    return out


def growth_channel(par: gdm.Params, group: np.ndarray, n_rep: int = 4,
                   seed: int = 11) -> dict:
    """The rapamycin-calibrated growth channel, carried to RPE-1's growth ratio.

    The rapamycin calibration identifies three products against four statistics,
    so the split between the elasticities and the dose is a flat direction of
    the fit.  The products carried to RPE-1's growth ratio are the rapamycin
    products times the ratio of the two doses, which is a free choice of the fit
    and not an extrapolation distance.  The transfer still has to assume the
    response is linear in the log growth rate, and the script reports what that
    assumption costs at the split the fit lands on.
    """
    import rapamycin_test as P

    meas = P.measured()
    genes = P.draw_set(par, group, n_rep, seed)
    res = P.fit_channel(par, genes, meas, "fig6c_rapa48")
    dose = res["dose_log2"]
    scale = float(np.log2(GROWTH) / dose)
    par2 = gdm.copy_params(par, alpha_g=res["alpha_g"], beta_g=res["beta_g"],
                           sd_xi=res["sd_xi"])
    out = {"dose_log2": float(dose), "scale": scale,
           "alpha_g": res["alpha_g"], "beta_g": res["beta_g"],
           "sd_xi": res["sd_xi"],
           "products": {"alpha_g_log2g": res["alpha_g"] * dose,
                        "beta_g_log2g": res["beta_g"] * dose,
                        "sd_xi_log2g": res["sd_xi"] * dose},
           "at_rpe1": {"alpha_g_log2g": res["alpha_g"] * np.log2(GROWTH),
                       "beta_g_log2g": res["beta_g"] * np.log2(GROWTH),
                       "sd_xi_log2g": res["sd_xi"] * np.log2(GROWTH)}}
    out["pred"] = R.predicted(par2, group, RPE1_RATIO, growth=GROWTH)
    out["pred_dilution_only"] = R.predicted(par, group, RPE1_RATIO,
                                            growth=GROWTH)
    return out


def main(path: str = "fit_joint.json"):
    _, par = F.load_json(path)
    group = T.load_table(T.DATA)["group"].to_numpy()
    hl = halflife_ratios()
    meas = R.measured()
    off = R.predicted(par, group, RPE1_RATIO)
    on = R.predicted(par, group, RPE1_RATIO, growth=GROWTH,
                     varrho_m=hl["mrna"]["varrho"], varrho_p=hl["prot"]["varrho"])
    flat = gdm.copy_params(par, kl_sd=0.0)
    off0 = R.predicted(flat, group, RPE1_RATIO)
    on0 = R.predicted(flat, group, RPE1_RATIO, growth=GROWTH,
                      varrho_m=hl["mrna"]["varrho"], varrho_p=hl["prot"]["varrho"])
    gc = growth_channel(par, group)
    rep = {"k_mu": K_MU, "growth_ratio": GROWTH, "halflife": {
               k: {kk: vv for kk, vv in v.items() if kk != "varrho"}
               for k, v in hl.items() if isinstance(v, dict)},
           "off": off, "on": on, "measured": meas,
           "kl_sd_zero": {"off": off0["damping"], "on": on0["damping"]},
           "growth_channel": {k: v for k, v in gc.items() if k != "pred"}}
    rep["growth_channel"]["pred"] = gc["pred"]
    rep["growth_channel"]["pred_dilution_only"] = gc["pred_dilution_only"]
    with open("dilution.json", "w") as f:
        json.dump(rep, f, indent=1, default=float)

    print("=" * 78)
    print("1. THE MEASURED SIDE")
    print("   doubling time %.0f h small, %.0f h large; volume %.0f -> %.0f fL"
          % (TD_SMALL, TD_LARGE, V_SMALL, V_LARGE))
    print("   growth ratio %.4f over log2 volume %.4f, so the dilution elasticity"
          % (GROWTH, LOG2_V))
    print("   k_mu = %.4f, against a measured mRNA slope spread of %.4f"
          % (K_MU, meas["mrna_sd_true"]))
    for key, label in (("mrna", "mRNA   "), ("prot", "protein")):
        h = hl[key]
        print("   %s N %4d, measurable %4d, median T50 %.2f h, degradation fraction"
              % (label, h["N"], h["N_measurable"], h["t50_median"]))
        print("            median %.3f mean %.3f, unmeasurable counted as pure dilution;"
              % (h["f_median"], h["f_mean"]))
        print("            median varrho among the measurable %.3f" % h["varrho_median_measurable"])
        print("            total-turnover elasticity %+.4f (sd %.4f), the model"
              % (h["total_elasticity_mean"], h["total_elasticity_sd"]))
        print("            carries the degradation elasticity instead")
    print("   the median protein half-life is the doubling time, so its")
    print("   degradation rate is not measurable and it is pure dilution")

    print("=" * 78)
    print("2. THE MODEL OVER THE RPE-1 RANGE, TERM OFF AND ON")
    print("%-26s %9s %9s %9s %9s %9s"
          % ("", "mRNA", "mRNA sd", "prot", "prot sd", "slope"))
    for name, d in (("mu -> 0 (delivered)", off), ("measured dilution", on)):
        print("%-26s %+9.4f %9.4f %+9.4f %9.4f %9.4f"
              % (name, d["mrna"]["mean"], d["mrna"]["sd"], d["prot"]["mean"],
                 d["prot"]["sd"], d["damping"]["slope"]))
    print("%-26s %+9.4f %9.4f %+9.4f %9.4f %9.4f"
          % ("data", meas["mrna"]["mean"], meas["mrna_sd_true"],
             meas["prot_g1"]["mean"], meas["prot_g1"]["sd_true"],
             meas["damping_g1"]["slope_corrected"]))
    print("   in the data's normalised convention, which is the only one the")
    print("   measured means can be read in")
    print("%-26s %9s %9s %9s %9s %9s"
          % ("", "mRNA", "", "prot", "", "corr"))
    for name, d in (("mu -> 0 (delivered)", off), ("measured dilution", on)):
        print("%-26s %+9.4f %9s %+9.4f %9s %9.4f"
              % (name, d["tpm"]["mean"], "", d["tmt"]["mean"], "",
                 d["damping"]["corr"]))
    print("%-26s %+9.4f %9s %+9.4f %9s %9.4f"
          % ("data", meas["mrna"]["mean"], "", meas["prot_g1"]["mean"], "",
             meas["damping_g1"]["corr_true"]))
    print("   the term divides out of the normalised means, which move by %.4f"
          % (on["tpm"]["mean"] - off["tpm"]["mean"]))
    print("   and %.4f, but not out of the damping: the slope moves by %+.4f,"
          % (on["tmt"]["mean"] - off["tmt"]["mean"],
             on["damping"]["slope"] - off["damping"]["slope"]))
    print("   the correlation by %+.4f and the spread ratio by %+.4f, the first two"
          % (on["damping"]["corr"] - off["damping"]["corr"],
             on["damping"]["sd_ratio"] - off["damping"]["sd_ratio"]))
    print("   outside the %.3f tolerance the damping target carries"
          % 0.025)
    print("   the gap is the protein degradation channel: at kl_sd = 0 the same"
          " comparison")
    print("   moves the slope by %+.4f and the correlation by %+.4f"
          % (on0["damping"]["slope"] - off0["damping"]["slope"],
             on0["damping"]["corr"] - off0["damping"]["corr"]))

    print("=" * 78)
    print("3. THE GROWTH CHANNEL THE TERM DOES NOT COVER")
    print("   rapamycin identifies three products at dose log2 g = %.4f"
          % gc["dose_log2"])
    for k, v in gc["products"].items():
        print("     %-16s %+.4f" % (k, v))
    print("   RPE-1's growth difference is %.4f, which is %.2f of that dose; the"
          % (np.log2(GROWTH), gc["scale"]))
    print("   dose is a flat direction of the fit, so the ratio is not a distance")
    for k, v in gc["at_rpe1"].items():
        print("     %-16s %+.4f" % (k, v))
    p = gc["pred"]
    print("   carried through linearly the model gives mRNA slope sd %.4f against"
          % p["mrna"]["sd"])
    print("   the measured %.4f, and the damping slope %.3f against %.3f"
          % (meas["mrna_sd_true"], p["damping"]["slope"],
             meas["damping_g1"]["slope_corrected"]))
    print("   the extrapolation is excluded by a factor %.2f on the spread, which"
          % (p["mrna"]["sd"] / meas["mrna_sd_true"]))
    print("   is why the delivered RPE-1 and yeast predictions are made at fixed")
    print("   growth rate and the dilution term alone is reported here")
    print("=" * 78)


if __name__ == "__main__":
    main(*sys.argv[1:])
