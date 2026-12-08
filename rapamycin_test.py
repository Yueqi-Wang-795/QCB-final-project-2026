"""Rapamycin: the growth-rate channel, tested on 4038 human proteins.

Zatulovskiy et al. 2022 (Front. Cell Dev. Biol. 10:980721) treated RPE-1 cells
with 20 nM rapamycin and measured the proteome at 0, 24 and 48 h.  Their central
finding is that rapamycin "decreases the cellular growth rate and has only a
minimal effect on cell size", yet "large cell size and mTOR inhibition, both of
which lower the growth rate of a cell, remodel the proteome in similar ways" -
while "histones and other chromatin components are diluted in large cells
independently of the growth rate".

That is a statement about the *structure* of the model, and a size-only model
cannot produce it.  Growth rate enters through the two pool sizes,

    E_tot ~ V^alpha_V P^alpha_P g^alpha_g,   R_tot ~ V^beta_V P^beta_P g^beta_g,

so the machinery response to growth is proportional to its response to volume,
X_g = (alpha_g/alpha_V) X_v, and through the gene's own mTORC1 elasticity xi_i,

    gexp_i = (eta + n u_i) X_g + v_i Y_g + xi_i.

The xi_i term is not optional.  Without it gexp_i = (eta + n u_i) X_g + v_i Y_g
is an exact linear functional of the two channel variables, so every gene's
rapamycin response is fixed by the same two numbers that set its size response
and the correlation between the two cannot be moved off what those two
directions allow: the best fit reaches 0.85 against 0.46 measured (0.51 with
both measurement errors removed), at a loss of 187.  With xi_i the loss is 2.1
and the correlation 0.48.  xi_i is zero at g = 1, so it cannot touch the liver or
any other experiment where growth is not manipulated.  The genome-titrated class
gets gexp = 0 identically, with no free parameter at all.

Fitted here: alpha_g, beta_g, the spread sd_xi and the rapamycin dose.  The
model sees them only through the three products alpha_g*log2(g),
beta_g*log2(g) and sd_xi*log2(g), so the split between an elasticity and the
dose is arbitrary and only the products are reported.  Three identified
combinations against four statistics leaves the calibration over-determined by
one, and its residual 2.77 is a goodness of fit on that one degree of freedom:
the mean is matched exactly and the three shape statistics are each about one
tolerance off - sd 0.260 against 0.239, corr 0.487 against 0.462, slope 0.414
against 0.444.  Everything about which genes respond, and how much, comes from
the liver fit.

The out-of-sample content is therefore: the 24 h timepoint, predicted with the
dose as the only free scalar against four statistics; the size-slope mean and
spread, which are not fitted at all; the correlation between the size and
rapamycin responses with both measurement errors removed, which is not the
correlation that was fitted; and the chromatin class, which has no free
parameter.
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import pandas as pd
from dataclasses import replace
from scipy.optimize import minimize

import fit as F
import gdm
import targets as T

DATA_DIR = os.environ.get("GD_RPE1_OUT", "data")
V_RATIO = 3342.0 / 1541.0     # the RPE-1 small/large volume ratio of the 2026 paper

# The published 'histone' flag is mouse.  In this human table the chromatin
# class is rebuilt from gene names: the core histones and their variants, the
# HP1/CBX family, CENP-B and the HMGN nucleosome-binding proteins.  Chromatin
# remodellers, chaperones and histone-modifying enzymes are deliberately
# excluded - they are not stoichiometric components and are not genome-titrated.
CHROMATIN = re.compile(
    r"^(?:H1-\d|H2A[ZX]?\d*|H2BC?\d+|H3C\d+|H4C\d+|MACROH2A\d|CBX\d|CENPB|HMGN[12])$",
    re.I)
CORE_HISTONE = re.compile(r"^(?:H1-\d|H2A[ZX]?\d*|H2BC?\d+|H3C\d+|H4C\d+|MACROH2A\d)$", re.I)


def measured() -> dict:
    d = pd.read_csv(os.path.join(DATA_DIR, "l22_rapamycin.csv"))
    # str.split().str[0] is NaN for the rows with no gene name at all
    first = d["gene"].fillna("").astype(str).str.split().str[0].fillna("")
    d["chromatin"] = first.str.contains(CHROMATIN, na=False).to_numpy(bool)
    d["core"] = first.str.contains(CORE_HISTONE, na=False).to_numpy(bool)
    out = {"N": int(len(d)), "N_chromatin": int(d.chromatin.sum()),
           "N_core": int(d.core.sum())}
    for key, col in (("rapa48", "rapa48"), ("rapa24", "rapa24")):
        x = d[col].to_numpy(float)
        a = d["size_slope"].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(a)
        b = np.polyfit(a[ok], x[ok], 1)
        rec = {"mean": float(x[ok].mean()), "sd": float(x[ok].std(ddof=1)),
               "corr": float(np.corrcoef(a[ok], x[ok])[0, 1]),
               "slope": float(b[0]), "intercept": float(b[1]), "N": int(ok.sum())}
        for flag in ("chromatin", "core"):
            ch = d[flag].to_numpy(bool) & ok
            rec[flag + "_mean"] = float(x[ch].mean())
            rec[flag + "_sd"] = float(x[ch].std(ddof=1))
            rec[flag + "_a"] = float(a[ch].mean())
        out[key] = rec
    out["size_slope"] = {"mean": float(d.size_slope.mean()),
                         "sd": float(d.size_slope.std(ddof=1))}
    out["a"] = d["size_slope"].to_numpy(float)
    out["x48"] = d["rapa48"].to_numpy(float)
    out["x24"] = d["rapa24"].to_numpy(float)
    for h in ("h24", "h48"):
        e1 = np.log2(d[h + "_e1"] / d.h0_e1)
        e2 = np.log2(d[h + "_e2"] / d.h0_e2)
        out[h + "_err"] = float(np.sqrt(np.nanmean((e1 - e2) ** 2) / 2.0 / 2.0))
    return out


def draw_set(par: gdm.Params, group: np.ndarray, n_rep: int, seed: int = 11):
    """Gene draws, fixed across the fit: alpha_g and beta_g do not touch them.

    xi is drawn at unit spread and rescaled inside simulate, so that fitting
    sd_xi does not redraw the rest of the proteome.
    """
    base = gdm.copy_params(par, sd_xi=1.0)
    return [gdm.draw_genes(base, group, np.random.default_rng(seed + r))
            for r in range(n_rep)]


def simulate(par: gdm.Params, genes: list, dose_log2: float,
             ratio: float = V_RATIO) -> dict:
    """Model size slope and rapamycin response for a synthetic proteome.

    rapa_i = log2 p_tilde(v_tilde = 1, growth = 2^dose)
             - log2 p_tilde(v_tilde = 1, growth = 1), and the size slope is
    the log2 concentration ratio across the RPE-1 volume range at
    growth = 1.  Both are evaluated on the same genes, so their joint
    distribution is the prediction.  dose_log2 is negative: rapamycin lowers the
    growth rate.
    """
    gr = 2.0 ** dose_log2
    A, Rr, D = [], [], []
    for g0 in genes:
        g = replace(g0, xi=g0.xi * par.sd_xi)
        ref = gdm.reference_state(par, g)
        c1 = gdm.steady(par, g, 1.0, 1.0, ref, 1.0)["p_tilde"]
        c2 = gdm.steady(par, g, ratio, 1.0, ref, 1.0)["p_tilde"]
        cg = gdm.steady(par, g, 1.0, 1.0, ref, gr)["p_tilde"]
        A.append((np.log2(c2) - np.log2(c1)) / np.log2(ratio))
        Rr.append(np.log2(cg) - np.log2(c1))
        D.append(g.dna)
    a = np.concatenate(A)
    x = np.concatenate(Rr)
    dna = np.concatenate(D)
    b = np.polyfit(a, x, 1)
    return {"a": a, "rapa": x, "dna": dna, "mean": float(x.mean()),
            "sd": float(x.std(ddof=1)),
            "corr": float(np.corrcoef(a, x)[0, 1]), "slope": float(b[0]),
            "intercept": float(b[1]),
            "a_mean": float(a.mean()), "a_sd": float(a.std(ddof=1)),
            "chromatin_mean": float(x[dna].mean()),
            "chromatin_a": float(a[dna].mean())}


SCALE = {"sd": 0.02, "corr": 0.03, "slope": 0.03, "mean": 0.02}


def fit_channel(par: gdm.Params, genes: list, meas: dict, key: str = "rapa48",
                fit_shape: bool = True) -> dict:
    """Fit alpha_g, beta_g, sd_xi and the dose to the distributional statistics.

    With fit_shape=False only the dose is fitted, which is how the 24 h
    timepoint is predicted from the 48 h fit.
    """
    m = meas[key]

    def unpack(z):
        if fit_shape:
            return (float(z[0]), float(z[1]), -float(np.exp(z[2])),
                    float(np.exp(z[3])))
        return par.alpha_g, par.beta_g, -float(np.exp(z[0])), par.sd_xi

    def loss(z):
        ag, bg, dose, sxi = unpack(z)
        p = gdm.copy_params(par, alpha_g=ag, beta_g=bg, sd_xi=sxi)
        s = simulate(p, genes, dose)
        return sum(((s[k] - m[k]) / SCALE[k]) ** 2 for k in SCALE)

    starts = ((0.3, 0.5, -0.7, -1.0), (0.8, 0.2, -0.7, -0.3),
              (0.1, 1.2, -0.2, -1.5), (1.0, 1.0, -1.2, -0.5))
    if not fit_shape:
        starts = ((-0.7,), (-0.2,), (-1.2,), (-1.6,))
    best = None
    for z0 in starts:
        r = minimize(loss, np.array(z0), method="Nelder-Mead",
                     options={"maxiter": 800, "xatol": 1e-3, "fatol": 1e-4})
        if best is None or r.fun < best.fun:
            best = r
    # Four scalars against four statistics, so the minimum is at zero and
    # whatever is left is the simplex stalling on a flat direction.  Restart
    # from the best vertex with tight tolerances until it stops improving.
    for _ in range(6):
        r = minimize(loss, best.x, method="Nelder-Mead",
                     options={"maxiter": 2000, "xatol": 1e-7, "fatol": 1e-9})
        if r.fun >= best.fun - 1e-6:
            break
        best = r
    ag, bg, dose, sxi = unpack(best.x)
    p = gdm.copy_params(par, alpha_g=ag, beta_g=bg, sd_xi=sxi)
    return {"alpha_g": ag, "beta_g": bg, "sd_xi": sxi, "dose_log2": dose,
            "loss": float(best.fun), "sim": simulate(p, genes, dose), "params": p}


def size_slope_error() -> float:
    """Measurement error of a two-replicate mean protein size slope in RPE-1.

    The Lanz 2022 slope in Table 1 is the average of two replicate experiments
    and its replicates are not published, so the error is taken from the RPE-1
    size-sorted experiment of the 2026 paper, which is the same measurement on
    the same cell line with the same number of replicates.
    """
    p = os.path.join(DATA_DIR, "rpe1_prot_slopes.csv")
    if not os.path.exists(p):
        return float("nan")
    d = pd.read_csv(p)
    out = []
    for ph in ("g1", "g2"):
        r = d[[f"Slope_{ph}_rep1", f"Slope_{ph}_rep2"]].to_numpy(float)
        ok = np.isfinite(r).all(axis=1)
        out.append(np.mean((r[ok, 0] - r[ok, 1]) ** 2) / 2.0 / 2.0)
    return float(np.sqrt(np.mean(out)))


def corrected_corr(a: np.ndarray, x: np.ndarray, err_a: float, err_x: float) -> float:
    """Correlation between the underlying signals, with the known errors removed."""
    sa2 = a.var(ddof=1) - err_a**2
    sx2 = x.var(ddof=1) - err_x**2
    if sa2 <= 0 or sx2 <= 0:
        return float("nan")
    return float(np.corrcoef(a, x)[0, 1] * np.sqrt(a.var(ddof=1) * x.var(ddof=1))
                 / np.sqrt(sa2 * sx2))


def _row(name, d):
    return "%-22s %+9.4f %9.4f %+9.4f %+9.4f" % (name, d["mean"], d["sd"],
                                                 d["corr"], d["slope"])


def main(path: str = "fit_local.json", n_rep: int = 4):
    _, par = F.load_json(path)
    df = T.load_table(T.DATA)
    group = df["group"].to_numpy()
    meas = measured()
    genes = draw_set(par, group, n_rep)
    res = fit_channel(par, genes, meas, "rapa48")
    sim, m48 = res["sim"], meas["rapa48"]
    ea = size_slope_error()

    print("rapamycin 48 h, RPE-1, %d proteins (Zatulovskiy et al. 2022 Table 1)" % meas["N"])
    lg = res["dose_log2"]
    print("calibration: alpha_g, beta_g, sd_xi and the dose, but the model sees")
    print("  only the three products, so the split between an elasticity and the")
    print("  dose is arbitrary and only the products are identified:")
    print("  alpha_g*log2(g) = %+.4f   beta_g*log2(g) = %+.4f   sd_xi*log2(g) = %+.4f"
          % (res["alpha_g"] * lg, res["beta_g"] * lg, res["sd_xi"] * lg))
    print("  three identified combinations against four statistics, so the")
    print("  calibration is over-determined by one and its residual (%.3f) is a"
          % res["loss"])
    print("  goodness of fit on that degree of freedom, not optimiser convergence.")
    print("  alpha_g*log2(g)/alpha_V = %+.4f is the machinery channel's share of"
          % (res["alpha_g"] * lg / par.alpha_V))
    print("  the fitted regression slope %+.4f; the rest is the ribosome channel"
          % res["sim"]["slope"])
    print("  and xi.  log2(g) = %+.4f is the arbitrary split, not a result."
          % lg)
    print()
    print("%-22s %9s %9s %9s %9s" % ("48 h", "mean", "sd", "corr", "slope"))
    print(_row("measured", m48))
    print(_row("model", sim))
    print("  size slope, not fitted: measured mean %+.4f sd %.4f | model mean %+.4f sd %.4f"
          % (meas["size_slope"]["mean"], meas["size_slope"]["sd"],
             sim["a_mean"], sim["a_sd"]))
    print("  measurement error: size slope %.4f, rapamycin ratio %.4f"
          % (ea, meas["h48_err"]))
    print("  correlation with both errors removed: measured %+.4f | model %+.4f"
          % (corrected_corr(meas["a"], meas["x48"], ea, meas["h48_err"]), sim["corr"]))
    print()
    print("chromatin, no free parameter: the genome-titrated class has gexp = 0")
    print("  %-16s N=%2d  rapamycin %+.4f (sd %.4f)   size slope %+.4f"
          % ("core histones", meas["N_core"], m48["core_mean"], m48["core_sd"], m48["core_a"]))
    print("  %-16s N=%2d  rapamycin %+.4f (sd %.4f)   size slope %+.4f"
          % ("+HP1/CENPB/HMGN", meas["N_chromatin"], m48["chromatin_mean"],
             m48["chromatin_sd"], m48["chromatin_a"]))
    print("  %-16s       rapamycin %+.4f               size slope %+.4f"
          % ("model", sim["chromatin_mean"], sim["chromatin_a"]))
    print("  whole proteome: rapamycin %+.4f (measured %+.4f); the chromatin class is"
          % (sim["mean"], m48["mean"]))
    print("  diluted by size but not by rapamycin, which is the 2022 paper's point")
    print()
    print("24 h timepoint: dose refitted, alpha_g and beta_g held at the 48 h values")
    res24 = fit_channel(res["params"], genes, meas, "rapa24", fit_shape=False)
    s24, m24 = res24["sim"], meas["rapa24"]
    print("  dose %.3f (growth x%.3f) vs 48 h dose %.3f; the elasticities are held"
          % (res24["dose_log2"], 2.0 ** res24["dose_log2"], res["dose_log2"]))
    print("  fixed, so the dose ratio 24h/48h = %.3f is the identified quantity"
          % (res24["dose_log2"] / res["dose_log2"]))
    print("%-22s %9s %9s %9s %9s" % ("24 h", "mean", "sd", "corr", "slope"))
    print(_row("measured", m24))
    print(_row("model", s24))
    print()
    print("internal consistency of the data, independent of the model: the 24 h and")
    print("48 h responses should be scaled copies of each other")
    print("  sd ratio 24h/48h %.3f | slope ratio %.3f | corr %.3f vs %.3f"
          % (m24["sd"] / m48["sd"], m24["slope"] / m48["slope"],
             m24["corr"], m48["corr"]))
    print("  measurement error of the published ratios: 24 h %.3f, 48 h %.3f"
          % (meas["h24_err"], meas["h48_err"]))
    return {"measured": meas, "fit48": res, "fit24": res24}


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "fit_local.json",
         int(args[1]) if len(args) > 1 else 4)
