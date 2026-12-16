"""Rapamycin: the growth-rate channel, tested on the human RPE-1 proteome.

Zatulovskiy et al. 2022 (Front. Cell Dev. Biol. 10:980721) treated RPE-1 cells
with 20 nM rapamycin and measured the proteome at 0, 24 and 48 h.  Their central
finding is that rapamycin "decreases the cellular growth rate and has only a
minimal effect on cell size", yet "large cell size and mTOR inhibition, both of
which lower the growth rate of a cell, remodel the proteome in similar ways" -
while "histones and other chromatin components are diluted in large cells
independently of the growth rate".

Two panels come out of that paper and only one of them is the panel the 2024
paper plots.  Its Fig. 3B correlates the size slope with the 48 h response over
all 4038 proteins of the table, r = 0.46.  Its Fig. 6B is a principal component
analysis of the two experiments over 2225 proteins with at least 8 peptides
each, and the 2024 paper re-plots the size-slope correlation on that set as the
right half of its Fig. 6c with r = 0.53.  The set is recovered here as the union
of the two principal-component tables the 2022 paper published: n = 2225,
r = +0.5279.  The eight-peptide condition is necessary but not sufficient, on its
own it gives 2532 proteins at r = +0.5291, 307 of them outside the panel, while
no panel member has fewer than eight peptides.  The fit below therefore targets
the 2225-protein panel, and the 4038-protein panel is reported against the same
model output without a refit.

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
directions allow: the best fit reaches +0.8760 against +0.5279 measured, at a
loss of 138.7.  With xi_i the loss is 7.398 and the correlation +0.5658.  xi_i
is zero at g = 1, so it cannot touch the liver or any other experiment where
growth is not manipulated.  The genome-titrated class gets gexp = 0 identically,
with no free parameter at all.

Fitted here: alpha_g, beta_g, the spread sd_xi and the rapamycin dose.  The
model sees them only through the three products alpha_g*log2(g),
beta_g*log2(g) and sd_xi*log2(g), so the split between an elasticity and the
dose is arbitrary and only the products are reported.  Three identified
combinations against four statistics leaves the calibration over-determined by
one, and its residual 7.398 (7.089 on the joint solution) is a goodness of fit
on that one degree of freedom, not optimiser convergence.

That residual has a closed form.  The three shape statistics of a panel are
locked together by slope = corr * sd_x / sd_a, and sd_a is not fitted here: the
model gives 0.3166 against the panel's 0.2302, the liver-versus-RPE-1
size-response spread gap documented in section 7 of MODEL.md.  With sd_a 1.375
times too wide, matching the measured sd and corr forces a slope of 0.3705 where
the panel has 0.5094, and matching the measured slope and corr forces an sd of
0.3055 where the panel has 0.2222.  The optimiser splits the difference: mean
exact, sd 0.2591 against 0.2222, corr +0.5658 against +0.5279, slope +0.4630
against +0.5094.  Removing both measurement errors from the data gives +0.5727,
which the noiseless model matches at +0.5658, so the coupling between the two
responses is right and only their absolute spreads are off.
The full table contains the calibration panel. The complementary entries
test sensitivity to protein selection in the same experiment. At 24 hours
the dose is re-estimated.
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

DATA_DIR = T.REPLICATE_DIR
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


def _stats(d: pd.DataFrame, col: str) -> dict:
    x = d[col].to_numpy(float)
    a = d["size_slope"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(a)
    b = np.polyfit(a[ok], x[ok], 1)
    rec = {"mean": float(x[ok].mean()), "sd": float(x[ok].std(ddof=1)),
           "corr": float(np.corrcoef(a[ok], x[ok])[0, 1]),
           "slope": float(b[0]), "intercept": float(b[1]), "N": int(ok.sum()),
           "a": a, "x": x}
    for flag in ("chromatin", "core"):
        ch = d[flag].to_numpy(bool) & ok
        rec[flag + "_mean"] = float(x[ch].mean()) if ch.any() else None
        rec[flag + "_sd"] = float(x[ch].std(ddof=1)) if ch.sum() > 1 else None
        rec[flag + "_a"] = float(a[ch].mean()) if ch.any() else None
        rec[flag + "_n"] = int(ch.sum())
    return rec


def _rep_err(d: pd.DataFrame, h: str) -> float:
    e1 = np.log2(d[h + "_e1"] / d.h0_e1)
    e2 = np.log2(d[h + "_e2"] / d.h0_e2)
    return float(np.sqrt(np.nanmean((e1 - e2) ** 2) / 2.0 / 2.0))


def measured() -> dict:
    d = pd.read_csv(os.path.join(DATA_DIR, "l22_rapamycin.csv"))
    # str.split().str[0] is NaN for the rows with no gene name at all
    first = d["gene"].fillna("").astype(str).str.split().str[0].fillna("")
    d["chromatin"] = first.str.contains(CHROMATIN, na=False).to_numpy(bool)
    d["core"] = first.str.contains(CORE_HISTONE, na=False).to_numpy(bool)
    pc = pd.read_csv(os.path.join(DATA_DIR, "rpe1_rapamycin_size.csv"))
    inside = d["entry"].isin(pc["entry"].dropna())
    d6, remaining = d.loc[inside], d.loc[~inside]
    if d["entry"].isna().any() or not len(d6) or not len(remaining):
        raise ValueError("Expected identified entries inside and outside the calibration panel")
    out = {"N": int(len(d)), "N_chromatin": int(d.chromatin.sum()),
           "N_core": int(d.core.sum()), "N6": int(len(d6))}
    for key, col in (("rapa48", "rapa48"), ("rapa24", "rapa24")):
        out[key] = _stats(d, col)
        out["fig6c_" + key] = _stats(d6, col)
        out["remaining_" + key] = _stats(remaining, col)
    out["size_slope"] = {"mean": float(d.size_slope.mean()),
                         "sd": float(d.size_slope.std(ddof=1)),
                         "mean6": float(d6.size_slope.mean()),
                         "sd6": float(d6.size_slope.std(ddof=1))}
    for h in ("h24", "h48"):
        out[h + "_err"] = _rep_err(d, h)
        out[h + "_err6"] = _rep_err(d6, h)
    return out


def draw_set(par: gdm.Params, group: np.ndarray, n_rep: int, seed: int = 11):
    """Gene draws, fixed across the fit: alpha_g and beta_g do not touch them.

    xi is drawn at unit spread and rescaled inside simulate, so that fitting
    sd_xi does not redraw the rest of the proteome.
    """
    base = gdm.copy_params(par, sd_xi=1.0)
    return [gdm.draw_genes(base, group, np.random.default_rng(seed + r))
            for r in range(n_rep)]


def _untreated(par, genes, ratio):
    """At growth=1 the growth exponents and xi cancel for every draw."""
    rows = []
    for gene in genes:
        ref = gdm.reference_state(par, gene)
        small = gdm.steady(par, gene, 1.0, 1.0, ref, 1.0)["p_tilde"]
        large = gdm.steady(par, gene, ratio, 1.0, ref, 1.0)["p_tilde"]
        baseline = np.log2(small)
        rows.append((gene, ref, baseline, (np.log2(large) - baseline) / np.log2(ratio)))
    return rows


def simulate(par: gdm.Params, genes: list, dose_log2: float,
             ratio: float = V_RATIO, *, _baseline=None) -> dict:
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
    rows = _untreated(par, genes, ratio) if _baseline is None else _baseline
    for g0, ref, log_small, size_slope in rows:
        g = replace(g0, xi=g0.xi * par.sd_xi)
        cg = gdm.steady(par, g, 1.0, 1.0, ref, gr)["p_tilde"]
        A.append(size_slope)
        Rr.append(np.log2(cg) - log_small)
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
                fit_shape: bool = True, use_xi: bool = True) -> dict:
    """Fit alpha_g, beta_g, sd_xi and the dose to the distributional statistics.

    With fit_shape=False only the dose is fitted, which is how the 24 h
    timepoint is predicted from the 48 h fit.  With use_xi=False the per-gene
    mTORC1 elasticity is switched off, which is the structural check that the
    growth channel cannot be carried by the two pool sizes alone.
    """
    m = meas[key]
    baseline = _untreated(par, genes, V_RATIO)

    def unpack(z):
        if fit_shape:
            sxi = float(np.exp(z[3])) if use_xi else 0.0
            return (float(z[0]), float(z[1]), -float(np.exp(z[2])), sxi)
        return par.alpha_g, par.beta_g, -float(np.exp(z[0])), par.sd_xi

    def loss(z):
        ag, bg, dose, sxi = unpack(z)
        p = gdm.copy_params(par, alpha_g=ag, beta_g=bg, sd_xi=sxi)
        s = simulate(p, genes, dose, _baseline=baseline)
        return sum(((s[k] - m[k]) / SCALE[k]) ** 2 for k in SCALE)

    starts = ((0.3, 0.5, -0.7, -1.0), (0.8, 0.2, -0.7, -0.3),
              (0.1, 1.2, -0.2, -1.5), (1.0, 1.0, -1.2, -0.5))
    if not fit_shape:
        starts = ((-0.7,), (-0.2,), (-1.2,), (-1.6,))
    elif not use_xi:
        starts = tuple(s[:3] for s in starts)
    best = None
    for z0 in starts:
        r = minimize(loss, np.array(z0), method="Nelder-Mead",
                     options={"maxiter": 800, "xatol": 1e-3, "fatol": 1e-4})
        if best is None or r.fun < best.fun:
            best = r
    # Refine the optimum. Only three products are identifiable at 48 h.
    for _ in range(6):
        r = minimize(loss, best.x, method="Nelder-Mead",
                     options={"maxiter": 2000, "xatol": 1e-7, "fatol": 1e-9})
        if r.fun >= best.fun - 1e-6:
            break
        best = r
    ag, bg, dose, sxi = unpack(best.x)
    p = gdm.copy_params(par, alpha_g=ag, beta_g=bg, sd_xi=sxi)
    return {"alpha_g": ag, "beta_g": bg, "sd_xi": sxi, "dose_log2": dose,
            "loss": float(best.fun), "sim": simulate(p, genes, dose, _baseline=baseline), "params": p}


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
    res = fit_channel(par, genes, meas, "fig6c_rapa48")
    sim, m48 = res["sim"], meas["fig6c_rapa48"]
    ea = size_slope_error()

    print("rapamycin 48 h, RPE-1, the published panel of %d proteins" % meas["N6"])
    print("  (the 2024 paper's Fig. 6c right panel, re-plotted from the 2022 paper's")
    print("  Fig. 6B principal component analysis)")
    lg = res["dose_log2"]
    print("calibration: alpha_g, beta_g, sd_xi and the dose, but the model sees")
    print("  only the three products, so the split between an elasticity and the")
    print("  dose is arbitrary and only the products are identified:")
    print("  alpha_g*log2(g) = %+.4f   beta_g*log2(g) = %+.4f   sd_xi*log2(g) = %+.4f"
          % (res["alpha_g"] * lg, res["beta_g"] * lg, res["sd_xi"] * lg))
    print("  Descriptive loss on four related summaries: %.3f" % res["loss"])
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
          % (meas["size_slope"]["mean6"], meas["size_slope"]["sd6"],
             sim["a_mean"], sim["a_sd"]))
    print("  measurement error: size slope %.4f, rapamycin ratio %.4f"
          % (ea, meas["h48_err6"]))
    print("  correlation with both errors removed: measured %+.4f | model %+.4f"
          % (corrected_corr(m48["a"], m48["x"], ea, meas["h48_err6"]), sim["corr"]))
    print()
    remaining = meas["remaining_rapa48"]
    print("Same experiment, %d entries outside the calibration panel" % remaining["N"])
    print(_row("outside panel", remaining))
    print(_row("model", sim))
    print("All %d entries, INCLUDING the calibration panel" % meas["N"])
    print(_row("measured", meas["rapa48"]))
    print(_row("model", sim))
    print("  size slope, not fitted: measured mean %+.4f sd %.4f"
          % (meas["size_slope"]["mean"], meas["size_slope"]["sd"]))
    print("  correlation with both errors removed: measured %+.4f"
          % corrected_corr(meas["rapa48"]["a"], meas["rapa48"]["x"], ea,
                           meas["h48_err"]))
    print()
    print("without xi the growth channel has to be carried by the two pool sizes")
    res0 = fit_channel(par, genes, meas, "fig6c_rapa48", use_xi=False)
    print("  alone: loss %.1f, corr %+.4f against %+.4f measured"
          % (res0["loss"], res0["sim"]["corr"], m48["corr"]))
    print()
    print("chromatin, no free parameter: the genome-titrated class has gexp = 0")
    print("  %-16s N=%2d  rapamycin %+.4f (sd %.4f)   size slope %+.4f"
          % ("core histones", m48["core_n"], m48["core_mean"], m48["core_sd"], m48["core_a"]))
    print("  %-16s N=%2d  rapamycin %+.4f (sd %.4f)   size slope %+.4f"
          % ("+HP1/CENPB/HMGN", m48["chromatin_n"], m48["chromatin_mean"],
             m48["chromatin_sd"], m48["chromatin_a"]))
    print("  %-16s       rapamycin %+.4f               size slope %+.4f"
          % ("model", sim["chromatin_mean"], sim["chromatin_a"]))
    print("  whole proteome: rapamycin %+.4f (measured %+.4f); the chromatin class is"
          % (sim["mean"], m48["mean"]))
    print("  diluted by size but not by rapamycin, which is the 2022 paper's point")
    print()
    print("24 h timepoint: dose refitted, alpha_g and beta_g held at the 48 h values")
    res24 = fit_channel(res["params"], genes, meas, "fig6c_rapa24", fit_shape=False)
    s24, m24 = res24["sim"], meas["fig6c_rapa24"]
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
          % (meas["h24_err6"], meas["h48_err6"]))
    return {"measured": meas, "fit48": res, "fit24": res24, "fit48_noxi": res0}


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "fit_local.json",
         int(args[1]) if len(args) > 1 else 4)
