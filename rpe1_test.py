"""Out-of-sample test on human RPE-1 (Cell Reports 2026) and yeast (Lanz 2024).

The model is calibrated on the mouse liver 2x2 only.  Nothing here is fitted.
The liver fit fixes dimensionless properties of the regulatory network -- how
much machinery and how many ribosomes a cell holds relative to its own
promoters and messages -- so a different cell type is evaluated on its *own*
volume scale: v_tilde = 1 is that cell type's smallest cell and v_tilde is the volume
relative to it.  Anchoring every cell type to the hepatocyte volume instead
would make the prediction an artefact of absolute size, because the promoter
thresholds are fixed in units of the reference machinery pool and the response
therefore drifts as the pool grows.

The two distributions are comparable because the model separates the two
modalities:

    mRNA      m_tilde_i ~ theta_i * v_tilde^(-1 - kd_i)
    protein   p_tilde_i ~ theta_i * rho_i * v_tilde^(-1 - kd_i - kl_i)

so the translation step adds exactly  v_i * Y_v - kl_i  to the protein slope.
The prediction is therefore that the protein slope distribution is the mRNA
slope distribution widened by the ribosome pool, and the size of that widening
is fixed by the liver fit.

The measured slopes carry their own error, which is estimated here from the
replicates rather than assumed: the RPE-1 mRNA slopes come from 2 days x 2
replicates and the protein slopes from 2 replicates per cell-cycle phase, and
the yeast protein slopes from 3 experiments, so the error of the published
averages is known and is removed before the spreads are compared.  The yeast
mRNA slopes have no published replicate, so their spread is reported as
measured.  The same replicate structure gives the error of the regression of
the protein slope on the mRNA slope, which measures how much of the mRNA size
response survives translation.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

import gdm
import fit as F
import targets as T
from gdm import Params

V_SMALL_FL = 1541.0
V_LARGE_FL = 3342.0
RPE1_RATIO = V_LARGE_FL / V_SMALL_FL
YEAST_RATIO = 3.13          # large/small gate of the G1 arrest time course
DATA_DIR = os.environ.get("GD_RPE1_OUT", "data")


def _clean(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def _stats(x) -> dict:
    x = _clean(x)
    q = np.quantile(x, [0.05, 0.25, 0.50, 0.75, 0.95])
    return {"N": int(x.size), "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "q05": float(q[0]), "q25": float(q[1]), "q50": float(q[2]),
            "q75": float(q[3]), "q95": float(q[4])}


def _deconvolved(x, err2: float) -> float:
    """Spread of the underlying signal once the known measurement error is removed."""
    x = _clean(x)
    return float(np.sqrt(max(0.0, x.var(ddof=1) - err2)))


def _damping(mrna, prot, err_mrna2: float, err_prot2: float = 0.0) -> dict:
    """How much of the mRNA size response survives at the protein level.

    The regression slope is attenuated by the mRNA measurement error by the
    squared attenuation factor (errors-in-variables), so it is reported both as
    measured and corrected.  The correlation is reported raw and corrected for
    the error in both variables.

    The three corrected numbers are reported together because they are only
    meaningful together: slope_p = corr_true * sd_ratio_true.  They are all
    computed on the matched gene set - the genes that have both an mRNA and a
    protein slope - whose spreads are narrower than the full sets'.  Quoting a
    deconvolved spread from the full mRNA set next to one from the full protein
    set, as if they were the regression's own, breaks that identity.
    """
    m = np.asarray(mrna, dtype=float)
    p = np.asarray(prot, dtype=float)
    ok = np.isfinite(m) & np.isfinite(p)
    m, p = m[ok], p[ok]
    b = np.polyfit(m, p, 1)
    r = float(np.corrcoef(m, p)[0, 1])
    vm, vp = m.var(ddof=1), p.var(ddof=1)
    cov = r * np.sqrt(vm * vp)
    att = np.sqrt(max(1e-12, vm - err_mrna2)) / np.sqrt(vm)
    vm_t, vp_t = max(0.0, vm - err_mrna2), max(0.0, vp - err_prot2)
    return {"N": int(m.size), "slope": float(b[0]), "intercept": float(b[1]),
            "corr": r, "sd_ratio": float(np.sqrt(vp / vm)),
            "slope_corrected": float(b[0] / att**2), "attenuation": float(att),
            "sd_m_true": float(np.sqrt(vm_t)), "sd_p_true": float(np.sqrt(vp_t)),
            "sd_ratio_true": float(np.sqrt(vp_t / vm_t)) if vm_t > 0 else float("nan"),
            "corr_true": (float(cov / np.sqrt(vm_t * vp_t))
                          if vm_t > 0 and vp_t > 0 else float("nan"))}


# ---------------------------------------------------------------------------
# measured
# ---------------------------------------------------------------------------


def measured() -> dict:
    m = pd.read_csv(os.path.join(DATA_DIR, "rpe1_mrna_slopes.csv"))
    p = pd.read_csv(os.path.join(DATA_DIR, "rpe1_prot_slopes.csv"))
    gm = pd.read_csv(os.path.join(DATA_DIR, "rpe1_gene_map.csv"))
    gm["Gene"] = gm["Gene names"].astype(str).str.split().str[0]

    d4 = m[["log2_slope_d4_rep1", "log2_slope_d4_rep2"]].to_numpy(float)
    d5 = m[["log2_slope_d5_rep1", "log2_slope_d5_rep2"]].to_numpy(float)
    sw2 = float(np.nanmean(((d4[:, 0] - d4[:, 1]) ** 2
                            + (d5[:, 0] - d5[:, 1]) ** 2) / 4.0))
    a4, a5 = d4.mean(axis=1), d5.mean(axis=1)
    sb2 = max(0.0, float(np.nanmean((a4 - a5) ** 2) / 2.0) - sw2 / 2.0)
    err_mrna2 = sw2 / 4.0 + sb2 / 2.0

    out = {"mrna": _stats(m["avg_slope_log2"]),
           "mrna_err": float(np.sqrt(err_mrna2)),
           "mrna_sd_true": _deconvolved(m["avg_slope_log2"], err_mrna2)}
    err_prot = {}
    for phase in ("g1", "g2"):
        r = p[[f"Slope_{phase}_rep1", f"Slope_{phase}_rep2"]].to_numpy(float)
        e2 = float(np.nanmean((r[:, 0] - r[:, 1]) ** 2) / 2.0) / 2.0
        err_prot[phase] = e2
        col = f"Slope_{phase}_avg"
        out[f"prot_{phase}"] = _stats(p[col])
        out[f"prot_{phase}"]["err"] = float(np.sqrt(e2))
        out[f"prot_{phase}"]["sd_true"] = _deconvolved(p[col], e2)

    mm = m.merge(gm[["Protein", "Gene"]], left_on="Gene", right_on="Gene",
                 how="inner").merge(p, on="Protein", how="inner")
    out["matched_N"] = int(len(mm))
    for phase in ("g1", "g2"):
        out[f"damping_{phase}"] = _damping(mm["avg_slope_log2"],
                                           mm[f"Slope_{phase}_avg"], err_mrna2,
                                           err_prot[phase])
    return out


def yeast_measured() -> dict:
    """Yeast size slopes from Lanz 2024.

    The published yeast mRNA slope is a single number per gene: the supplementary
    tables give no mRNA replicates, so its measurement error cannot be estimated
    and the mRNA spread is reported as measured.  The protein slope *is*
    replicated - Exp #1 and the mean of Exp #2 and #3 - and the published mean is
    the equal-weight average of the three experiments, so its error follows from
    the disagreement of Exp #1 with the mean of the other two.
    """
    d = pd.read_csv(os.path.join(DATA_DIR, "l24_yeast_protein_vs_mrna.csv"))
    m = pd.read_csv(os.path.join(DATA_DIR, "l24_yeast_linear_model.csv"))
    x = pd.to_numeric(d["Mean_mRNA_slope"], errors="coerce").to_numpy(float)
    y = pd.to_numeric(d["Mean_protein_slope"], errors="coerce").to_numpy(float)
    p1 = pd.to_numeric(m["Protein slope (Exp #1)"], errors="coerce").to_numpy(float)
    p23 = pd.to_numeric(m["Mean Protein Slope (Exp #2 and #3)"],
                        errors="coerce").to_numpy(float)
    ok = np.isfinite(p1) & np.isfinite(p23)
    # Var(p1 - p23) = s2 + s2/2, and the published mean averages three experiments
    s2 = float(np.mean((p1[ok] - p23[ok]) ** 2)) * 2.0 / 3.0
    e2 = s2 / 3.0
    out = {"mrna": _stats(x), "prot": _stats(y), "mrna_err": float("nan"),
           "mrna_sd_true": float("nan")}
    # the mRNA slope has no replicate, so only the protein side is deconvolved
    out["damping"] = _damping(x, y, 0.0, e2)
    out["prot"]["err"] = float(np.sqrt(e2))
    out["prot"]["sd_true"] = _deconvolved(y, e2)
    out["prot_err"] = float(np.sqrt(e2))
    return out


# ---------------------------------------------------------------------------
# predicted
# ---------------------------------------------------------------------------


def tpm_slopes(m1, m2, denom: float) -> np.ndarray:
    """mRNA slopes in the convention the data use.

    The paper's mRNA slope is the slope of log2 TPM, and TPM is the transcript's
    share of the transcriptome, m_i / sum_j m_j.  The volume cancels in that
    ratio, so the slope of log2 TPM is the concentration slope minus the slope
    of the total mRNA concentration.  Any uniform shift of the transcriptome
    between two conditions is divided out, which is why the measured mean slope
    cannot be read as an absolute concentration response.
    """
    return ((np.log2(m2) - np.log2(m1)) / denom
            - np.log2(np.nansum(m2) / np.nansum(m1)) / denom)


def tmt_slopes(p1, p2, denom: float) -> np.ndarray:
    """Protein slopes in the convention the data use.

    Each TMT channel is divided by the mean of its own peptide intensities, so
    the protein slope loses the slope of that mean in the same way the mRNA
    slope loses the total.
    """
    return ((np.log2(p2) - np.log2(p1)) / denom
            - np.log2(np.nanmean(p2) / np.nanmean(p1)) / denom)


def predicted(par: Params, group: np.ndarray, ratio: float, n_rep: int = 12,
              seed: int = 7, growth: float = 1.0, varrho_m=None, varrho_p=None) -> dict:
    """Model slopes over a volume range of `ratio`, diploid, no free parameter.

    v_tilde runs from 1, the cell type's own smallest cell, to `ratio`.  growth is the
    growth rate of the large condition relative to the small one and varrho_m, varrho_p the
    dilution-to-degradation rate ratios of gdm.steady; all three default to the
    mu -> 0 limit every delivered prediction uses, and dilution.py supplies the
    measured RPE-1 values to say what that limit costs.

    Both the absolute and the data's normalised convention are returned, because
    the measured means are normalised and the absolute ones are not comparable
    to them.
    """
    v_tilde1, v_tilde2 = 1.0, float(ratio)
    denom = np.log2(v_tilde2 / v_tilde1)
    acc = {"mrna": [], "prot": [], "tpm": [], "tmt": []}
    for r in range(n_rep):
        rng = np.random.default_rng(seed + r)
        g = gdm.draw_genes(par, group, rng)
        ref = gdm.reference_state(par, g)
        if varrho_m is None:
            s1 = gdm.steady(par, g, v_tilde1, 1.0, ref)
            s2 = gdm.steady(par, g, v_tilde2, 1.0, ref, growth)
        else:
            i = rng.integers(0, len(varrho_m), g.n)
            j = rng.integers(0, len(varrho_p), g.n)
            s1 = gdm.steady(par, g, v_tilde1, 1.0, ref, 1.0, varrho_m[i], varrho_p[j])
            s2 = gdm.steady(par, g, v_tilde2, 1.0, ref, growth, varrho_m[i], varrho_p[j])
        m1, m2, p1, p2 = s1["m_tilde"], s2["m_tilde"], s1["p_tilde"], s2["p_tilde"]
        acc["mrna"].append((np.log2(m2) - np.log2(m1)) / denom)
        acc["prot"].append((np.log2(p2) - np.log2(p1)) / denom)
        acc["tpm"].append(tpm_slopes(m1, m2, denom))
        acc["tmt"].append(tmt_slopes(p1, p2, denom))
    mr = np.concatenate(acc["mrna"])
    pr = np.concatenate(acc["prot"])
    out = {k: _stats(v) for k, v in (("mrna", mr), ("prot", pr),
                                     ("tpm", np.concatenate(acc["tpm"])),
                                     ("tmt", np.concatenate(acc["tmt"])))}
    out["damping"] = _damping(mr, pr, 0.0)
    out["growth"] = float(growth)
    return out


def main(path: str = "fit_local.json"):
    _, par = F.load_json(path)
    df = T.load_table(T.DATA)
    group = df["group"].to_numpy()
    meas = measured()
    pred = predicted(par, group, RPE1_RATIO)
    ymeas = yeast_measured()
    ypred = predicted(par, group, YEAST_RATIO)
    rep = {"rpe1": {"measured": meas, "predicted": pred, "ratio": RPE1_RATIO},
           "yeast": {"measured": ymeas, "predicted": ypred, "ratio": YEAST_RATIO}}
    stem = os.path.splitext(os.path.basename(path))[0].replace("fit_", "")
    with open("rpe1_test_%s.json" % stem, "w") as f:
        json.dump(rep, f, indent=1)

    print("size slopes; v_tilde = 1 is each cell type's own smallest cell, diploid")
    print("%-10s %-8s %7s %8s %8s %8s %8s %8s"
          % ("modality", "source", "N", "mean", "sd", "sd_true", "q25", "q75"))
    rows = [("RPE-1", "mrna", "data", meas["mrna"], meas.get("mrna_sd_true")),
            ("RPE-1", "mrna", "model", pred["mrna"], pred["mrna"]["sd"]),
            ("RPE-1", "prot", "data", meas["prot_g1"], meas["prot_g1"].get("sd_true")),
            ("RPE-1", "prot", "model", pred["prot"], pred["prot"]["sd"]),
            ("yeast", "mrna", "data", ymeas["mrna"], None),
            ("yeast", "mrna", "model", ypred["mrna"], ypred["mrna"]["sd"]),
            ("yeast", "prot", "data", ymeas["prot"], ymeas["prot"].get("sd_true")),
            ("yeast", "prot", "model", ypred["prot"], ypred["prot"]["sd"])]
    for sysname, mod, src, d, sdt in rows:
        print("%-10s %-8s %7d %+8.3f %8.3f %8.3f %+8.3f %+8.3f"
              % (sysname + " " + mod, src, d["N"], d["mean"], d["sd"],
                 sdt if sdt is not None else float("nan"), d["q25"], d["q75"]))
    print("  error of the published averages: RPE-1 mRNA %.3f, RPE-1 protein %.3f, "
          "yeast protein %.3f" % (meas["mrna_err"], meas["prot_g1"]["err"],
                                  ymeas["prot_err"]))
    print("  the yeast mRNA slope has no published replicate, so its spread and its")
    print("  regression slope below are not deconvolved (upper bounds on the spread)")
    print()
    print("the means are not comparable as printed: TPM divides out the total mRNA and")
    print("each TMT channel its own mean intensity, so the measured mean carries no")
    print("global concentration response and the model's absolute mean does.  In the")
    print("data's convention the model's means are")
    for sysname, pr_ in (("RPE-1", pred), ("yeast", ypred)):
        print("    %-6s mRNA %+.4f  protein %+.4f" % (sysname, pr_["tpm"]["mean"],
                                                      pr_["tmt"]["mean"]))
    print("  against the measured %+.4f and %+.4f (RPE-1), %+.4f and %+.4f (yeast)"
          % (meas["mrna"]["mean"], meas["prot_g1"]["mean"],
             ymeas["mrna"]["mean"], ymeas["prot"]["mean"]))
    print("  the misses in the data's convention are mRNA %.3f and protein %.3f"
          " (RPE-1), mRNA %.3f and protein %.3f (yeast), against published"
          " errors of %.3f and %.3f"
          % (pred["tpm"]["mean"] - meas["mrna"]["mean"],
             pred["tmt"]["mean"] - meas["prot_g1"]["mean"],
             ypred["tpm"]["mean"] - ymeas["mrna"]["mean"],
             ypred["tmt"]["mean"] - ymeas["prot"]["mean"],
             meas["mrna_err"], meas["prot_g1"]["err"]))
    print("  and in the absolute convention mRNA %.3f and protein %.3f (RPE-1),"
          " mRNA %.3f and protein %.3f (yeast)"
          % (pred["mrna"]["mean"] - meas["mrna"]["mean"],
             pred["prot"]["mean"] - meas["prot_g1"]["mean"],
             ypred["mrna"]["mean"] - ymeas["mrna"]["mean"],
             ypred["prot"]["mean"] - ymeas["prot"]["mean"]))
    print("  the model's means are over its own gene set, the published ones over")
    print("  the measured proteins, so the mean is comparable only up to that")
    print("  difference; the mRNA sign is not, because the model's TPM mean is")
    print("  already above the measurement at alpha_V = 0")
    print()
    print("mRNA -> protein size-slope transfer (protein slope regressed on mRNA slope)")
    print("%-22s %7s %8s %8s %8s %8s %9s %10s"
          % ("source", "N", "slope", "slope_p", "corr", "sd_ratio",
             "corr_true", "ratio_true"))
    for name, d in (("RPE-1 G1 data", meas["damping_g1"]),
                    ("RPE-1 G2 data", meas["damping_g2"]),
                    ("RPE-1 model", pred["damping"]),
                    ("yeast data", ymeas["damping"]),
                    ("yeast model", ypred["damping"])):
        print("%-22s %7d %8.3f %8.3f %8.3f %8.3f %9.3f %10.3f"
              % (name, d["N"], d["slope"], d["slope_corrected"], d["corr"],
                 d["sd_ratio"], d["corr_true"], d["sd_ratio_true"]))
    print("  slope_p = corr_true * ratio_true on the matched gene set, with the")
    print("  measurement error removed from both variables; the model rows carry")
    print("  no error, so their two triples coincide")


if __name__ == "__main__":
    main(*sys.argv[1:])
