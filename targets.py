"""Targets of the hard constraint: mouse liver 2x2 (size x ploidy).

Everything here is computed from the published Supplementary Table 1 with the
identical estimator used by genome_dilution/src/gd/slopes.py, so the model
output can be compared one to one.

The measurement model deserves care.  The four group means are *reconstructed*
from four measured log2 contrasts:

    y_small2n = 0                                   (reference)
    y_large2n = C1          large(2N)/small(2N)
    y_small4n = C3          4N(small)/2N(small)
    y_large4n = C3 + C2     4N(small)/2N(small) + large(4N)/small(4N)

The errors have two components, and both are estimated from the data rather
than assumed; see noise_model().  Neither is calibrated on the residual of the
additive fit, because that residual *is* the size x ploidy interaction, so
calibrating on it would make the interaction a tautology rather than a
prediction.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy import stats, special
from scipy.optimize import differential_evolution

from gdm import R_SIZE_4N, design_matrix

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("GD_DATA", os.path.join(ROOT, "liver", "hepatocyte_exponents.csv"))
REPLICATE_DIR = os.environ.get("GD_RPE1_OUT", os.path.join(ROOT, "data"))

_TAIL_CACHE: dict = {}

CONTRASTS = [
    "large (2N) / small (2N)",
    "large (4N) / small (4N)",
    "4N (small) / 2N (small)",
    "4N (large) / 2N (large)",
]

# A (group, tier) cell estimates tau from a difference of two covariances, which
# needs a few dozen proteins before the sign stops flipping.  Cells with fewer
# than MIN_CELL proteins keep the tier value.  Above that the cell estimate is
# combined with the tier value on the log scale: the sampling variance of
# log tau^2 is var(tau^2)/tau^4, the prior is a unit variance - the between-class
# spread of tau^2 is taken to be a factor e - and the weight on the cell is
# 1/(1 + rel_se^2).  That leaves the 11 measured histones, whose relative
# standard error is 3.0, almost exactly at the tier value, and lets the 49
# measured mitoribosomes, relative error 0.38, speak for themselves.
MIN_CELL = 10


def load_table(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.copy()
    # The published 'histone' flag is the UniProt keyword, which also catches
    # histone methyltransferases (Ehmt2, Setd7).  Those are enzymes, not
    # chromatin proteins, and they must not define the genome-titrated class.
    enzyme = df["Gene name"].isin(["Ehmt2", "Setd7"])
    df.loc[enzyme & (df["group"] == "histone"), "group"] = "other"
    return df


def reconstruct(df: pd.DataFrame) -> np.ndarray:
    """The four group means (log2, relative to small 2n) for every protein."""
    c1 = df[CONTRASTS[0]].to_numpy(float)
    c2 = df[CONTRASTS[1]].to_numpy(float)
    c3 = df[CONTRASTS[2]].to_numpy(float)
    y = np.zeros((len(df), 4))
    y[:, 1] = c1
    y[:, 2] = c3
    y[:, 3] = c3 + c2
    return y


def exponents_from_table(df: pd.DataFrame) -> pd.DataFrame:
    X, _ = design_matrix()
    Y = reconstruct(df)
    beta, *_ = np.linalg.lstsq(X, Y.T, rcond=None)
    resid = Y - (X @ beta).T
    out = pd.DataFrame(index=df.index)
    out["a"] = beta[0]
    out["b"] = beta[1]
    out["gamma"] = beta[1]
    out["delta"] = beta[0] + beta[1]
    out["resid_rms"] = np.sqrt(np.nanmean(resid**2, axis=1))
    out["group"] = df["group"].to_numpy()
    return out


def noise_model(df: pd.DataFrame) -> dict:
    """Measurement-error covariance of the four liver contrasts.

    Two components, both estimated from the data:

    nu   per-contrast error, from the cycle the four published contrasts have to
         close.  For the true group means C4 = C3 + C2 - C1 exactly, so the
         left-over is pure error.

    tau  per-population error of a sorted cell population's mean.  The small 2n
         population is the denominator of three of the four contrasts, so its
         error is shared and does not average out.  It shows up as a positive
         covariance between the 2n size contrast and both 4n points, and as an
         equal-and-opposite covariance between the two size contrasts and the
         ploidy contrast:

             cov(C1, C3) = k1 K + tau^2
             cov(C2, C3) = k2 K - tau^2

         whose sum and difference solve for tau and K without ever touching the
         size x ploidy interaction.  K is not cov(a, b): the 4n small cells are
         1.95x the volume of the 2n small cells, so C3 = a*0.966 + b and
         K = 0.966 var(a) + cov(a, b).  Only tau is used downstream.

    The proteins split into two quality tiers.  For 32% of them the fourth
    contrast was imputed upstream and the cycle closes exactly, so nu cannot be
    read off them; they are also the poorly measured ones, with every spread
    1.5-2.3x larger.  tau is therefore estimated separately in each tier and nu
    is taken from the tier where the cycle is informative.  The two tiers then
    agree on what is left of the interaction - 0.049 and 0.048 - although their
    tau differs by a factor 2.7, which is the check that the noise model is
    right rather than merely flexible.

    The interaction is an internal diagnostic. Its noise-only
    spread is sqrt(kI @ Sigma_Y @ kI) and it accounts for about 97% of the observed contrast (SD 0.337).

    tau is not one number per tier either.  The tier average is dominated by the
    3933 cytosolic proteins, and the two ribosome classes are measured far more
    precisely than that: tau is 0.037 for the cytosolic ribosome and 0.077 for
    the mitoribosome against 0.100 for the rest.  Each (group, tier) cell
    therefore gets its own tau, shrunk towards its tier value with a prior
    weight of N0 proteins so that the cells that cannot determine it - the 16
    histones, whose confidence interval for tau runs from 0 to 0.09 - keep the
    tier value instead of chasing noise.  The shrinkage is what makes the
    mitoribosome ploidy spread reachable at all: its observed spread, 0.185, is
    below the tier-average noise floor of 0.249, so with one tau per tier no
    parameter vector can reproduce it.
    """
    X, _ = design_matrix()
    c = np.column_stack([df[k].to_numpy(float) for k in CONTRASTS])
    d = c[:, 3] - c[:, 2] - c[:, 1] + c[:, 0]
    measured = np.abs(d) > 1e-9
    nu2 = float(np.mean(d[measured] ** 2) / 4.0)
    l1 = X[1, 0] - X[0, 0]
    l2 = X[3, 0] - X[2, 0]
    grp = df["group"].to_numpy()

    def cell_tau2(m: np.ndarray) -> tuple[float, float]:
        n = int(m.sum())
        S = np.cov(c[m].T)
        # C1 = a*l1, C2 = a*l2 and C3 = a*(X20 - X00) + b, so the biological part
        # of cov(C1, C3) is l1*K_cal and of cov(C2, C3) is l2*K_cal, with
        # K_cal = (X20 - X00)*var(a) + cov(a, b).  K_cal is not cov(a, b) alone: the 4n
        # small cells are 1.95x the volume of the 2n small cells, so the ploidy
        # contrast also carries a size change.
        K_cal = float((S[0, 2] + S[1, 2]) / (l1 + l2))
        t2 = max(float(((S[0, 2] - S[1, 2]) - (l1 - l2) * K_cal) / 2.0), 0.0)
        v02 = (S[0, 0] * S[2, 2] + S[0, 2] ** 2) / n
        v12 = (S[1, 1] * S[2, 2] + S[1, 2] ** 2) / n
        c12 = (S[0, 1] * S[2, 2] + S[0, 2] * S[1, 2]) / n
        var = (l2**2 * v02 + l1**2 * v12 - 2 * l1 * l2 * c12) / (l1 + l2) ** 2
        return t2, float(var)

    tau = np.zeros(len(df))
    nu = np.full(len(df), np.sqrt(nu2))
    tiers = {}
    cells = {}
    for name, m in (("measured", measured), ("imputed", ~measured)):
        t2, _ = cell_tau2(m)
        S = np.cov(c[m].T)
        tiers[name] = {"N": int(m.sum()), "tau": float(np.sqrt(t2)),
                       "nu": float(np.sqrt(nu2)),
                       "K_cal": float((S[0, 2] + S[1, 2]) / (l1 + l2)),
                       "Sigma_Y": _sigma_y(t2, nu2)}
        prior = 1.0
        for g in sorted(set(grp)):
            mg = m & (grp == g)
            n = int(mg.sum())
            if n == 0:
                continue
            if n >= MIN_CELL:
                raw, var = cell_tau2(mg)
                rel = np.sqrt(var) / max(raw, t2)
                w = prior / (prior + rel**2)
                t2g = float(np.exp(w * np.log(max(raw, 1e-12))
                                  + (1.0 - w) * np.log(t2)))
                n2g = nu2
                if name == "measured":
                    v = float(np.var(d[mg], ddof=1) / 4.0)
                    raw_nu = float(np.mean(d[mg] ** 2) / 4.0)
                    wn = prior / (prior + v / (n * max(raw_nu, nu2)))
                    n2g = float(np.exp(wn * np.log(max(raw_nu, 1e-12))
                                       + (1.0 - wn) * np.log(nu2)))
            else:
                raw, w, t2g, n2g = t2, 0.0, t2, nu2
            tau[mg] = np.sqrt(t2g)
            nu[mg] = np.sqrt(n2g)
            cells[f"{g}/{name}"] = {
                "N": n, "tau_raw": float(np.sqrt(raw)), "tau": float(np.sqrt(t2g)),
                "weight": float(w), "nu": float(np.sqrt(n2g))}

    tau2 = float(np.mean(tau ** 2))
    nu2_mean = float(np.mean(nu ** 2))
    Sigma_Y = _sigma_y(tau2, nu2_mean)
    M = np.linalg.inv(X.T @ X) @ X.T
    cov_ab = M @ Sigma_Y @ M.T
    cov_dg = np.array(
        [
            [cov_ab[0, 0] + 2 * cov_ab[0, 1] + cov_ab[1, 1], cov_ab[0, 1] + cov_ab[1, 1]],
            [cov_ab[0, 1] + cov_ab[1, 1], cov_ab[1, 1]],
        ]
    )
    k_int = np.array([0.0, -R_SIZE_4N, -1.0, 1.0])
    tail = noise_tail()
    return {
        "tau": tau,
        "nu": nu,
        "tiers": tiers,
        "cells": cells,
        "Sigma_Y": Sigma_Y,
        "cov_ab": cov_ab,
        "cov_delta_gamma": cov_dg,
        "sd_a": float(np.sqrt(cov_ab[0, 0])),
        "sd_b": float(np.sqrt(cov_ab[1, 1])),
        "sd_delta": float(np.sqrt(cov_dg[0, 0])),
        "sd_gamma": float(np.sqrt(cov_dg[1, 1])),
        "corr_ab_err": float(cov_ab[0, 1] / np.sqrt(cov_ab[0, 0] * cov_ab[1, 1])),
        "interaction_noise_sd": float(np.sqrt(k_int @ Sigma_Y @ k_int)),
        "tail": tail,
        "noise_tail": (tail["pi1"], tail["pi2"], tail["phi1"], tail["phi2"]),
    }


def noise_tail() -> dict:
    """Shape of MS proteomics per-gene error, from replicate differences.

    The difference between two replicates of the same quantity on the same
    genes contains no biology at all, so its shape is the shape of the
    measurement error.  Three such differences are available and all three are
    heavy-tailed:

        yeast protein size slope, exp 1 - mean(exp 2, 3)   N = 2375
        RPE-1 protein size slope G1, rep 1 - rep 2         N = 1617
        RPE-1 protein size slope G2, rep 1 - rep 2         N = 1617

    A Gaussian noise model predicts P(|z| > 3) = 0.0027; the three give 0.0156,
    0.0167 and 0.0155, and the liver exponents themselves give 0.0152 (a), 0.0160
    (gamma) and 0.0186 (delta).  The excess tail in the liver is therefore
    measurement error of the same magnitude, not biology - and the model's own
    biology cannot produce a tail at all, because gamma_i is a bounded function
    of u_i in [0, n] and v_i in [0, 1].

    The tail is modelled as a three-point scale contamination: a fraction pi1 of
    the genes carry a scale phi1, a fraction pi2 carry a larger scale phi2 and the
    rest carry 1.  For a scale mixture the exceedance probabilities and the
    fourth moment are both exact functions of the mixing weights and scales, so
    nothing here is simulated:

        sigma_j = s_j / sqrt(sum_j p_j s_j^2)      unit second moment
        P(|z| > t) = sum_j p_j 2 Phi(-t / sigma_j)
        kurtosis  = sum_j p_j s_j^4 / (sum_j p_j s_j^2)^2

    Note the unit of the last line.  It is the kurtosis of the *scale* s, so a
    replicate difference, which is a normal with that scale, has kurtosis three
    times that.  The fit below compares 3 * kurtosis against the measured
    replicate kurtosis.

    Four parameters fitted to the three replicate differences simultaneously
    reproduce P(|z| > 2), P(|z| > 3), P(|z| > 4) *and* the kurtosis in all
    three, at 10.15 against 7.95, 11.55 and 18.46 measured.  Two points cannot:
    with three exceedance probabilities and one kurtosis the two-point model is
    over-determined and loses on both, giving P(|z| > 2) 0.0424 against
    0.0433-0.0507 measured and kurtosis 7.63 against 7.95-18.46.  The fourth
    moment is not a cosmetic statistic here, because the liver exponents are
    built from the same per-gene errors and their kurtosis is a diagnostic.

    A Student-t scale fits the same data with 3.1-3.9 degrees of freedom.  Its
    variance is finite - nu/(nu-2), so 2.2 at nu = 3.5 - so variance is not the
    reason to prefer the contamination.  Boundedness is: the contamination caps
    every gene's scale at phi2, whereas a t with nu ~ 3.5 has polynomial tails and
    one gene can then dominate a small functional class.
    """
    if _TAIL_CACHE:
        return dict(_TAIL_CACHE)
    out = {}
    frames = []
    p = os.path.join(REPLICATE_DIR, "l24_yeast_linear_model.csv")
    d = pd.read_csv(p)
    frames.append(("yeast", pd.to_numeric(d["Protein slope (Exp #1)"], errors="coerce"),
                   pd.to_numeric(d["Mean Protein Slope (Exp #2 and #3)"], errors="coerce")))
    p = os.path.join(REPLICATE_DIR, "rpe1_prot_slopes.csv")
    d = pd.read_csv(p)
    for ph in ("g1", "g2"):
        frames.append((f"rpe1_{ph}",
                       pd.to_numeric(d[f"Slope_{ph}_rep1"], errors="coerce"),
                       pd.to_numeric(d[f"Slope_{ph}_rep2"], errors="coerce")))
    diffs = []
    for name, a, b in frames:
        m = np.isfinite(a) & np.isfinite(b)
        x = (a - b)[m].to_numpy(float)
        diffs.append((name, x))
        z = (x - x.mean()) / x.std(ddof=1)
        out[name] = {
            "N": int(x.size),
            "kurtosis": float(stats.kurtosis(x, fisher=False)),
            "p_gt2": float(np.mean(np.abs(z) > 2.0)),
            "p_gt3": float(np.mean(np.abs(z) > 3.0)),
            "p_gt4": float(np.mean(np.abs(z) > 4.0)),
            "t_df": float(stats.t.fit(x)[0]),
        }

    def tails(x):
        z = (x - x.mean()) / x.std(ddof=1)
        return np.array([np.mean(np.abs(z) > 2.0), np.mean(np.abs(z) > 3.0),
                         np.mean(np.abs(z) > 4.0)])

    T = np.array([2.0, 3.0, 4.0])
    target = [(tails(x), float(stats.kurtosis(x, fisher=False))) for _, x in diffs]

    def mixture(pi1, pi2, phi1, phi2):
        pp = np.array([1.0 - pi1 - pi2, pi1, pi2])
        s = np.array([1.0, phi1, phi2])
        m2 = float(np.sum(pp * s ** 2))
        m4 = float(np.sum(pp * s ** 4))
        return pp, s / np.sqrt(m2), m4 / m2 ** 2

    def tails_an(pi1, pi2, phi1, phi2):
        pp, sg, _ = mixture(pi1, pi2, phi1, phi2)
        return np.sum(pp[:, None] * 2.0 * special.ndtr(-T[None, :] / sg[:, None]), axis=0)

    def kurt_an(pi1, pi2, phi1, phi2):
        return mixture(pi1, pi2, phi1, phi2)[2]

    def loss(th):
        pi1, pi2, phi1, phi2 = th
        if pi1 + pi2 >= 0.99:
            return 1e6
        # Evaluate the shared mixture once per optimizer step.
        pp, sg, fourth = mixture(pi1, pi2, phi1, phi2)
        acc = np.sum(pp[:, None] * 2.0 * special.ndtr(-T[None, :] / sg[:, None]), axis=0)
        ku = 3.0 * fourth
        tot = 0.0
        for t, kk in target:
            tot += float(np.sum(((acc - t) / t) ** 2)) + ((ku - kk) / kk) ** 2
        return tot

    r = differential_evolution(
        loss, [(1e-5, 0.4), (1e-6, 0.1), (1.05, 6.0), (1.05, 30.0)],
        seed=0, tol=1e-8, maxiter=600, popsize=25)
    pi1, pi2, phi1, phi2 = (float(v) for v in r.x)
    out["pi1"] = pi1
    out["pi2"] = pi2
    out["phi1"] = phi1
    out["phi2"] = phi2
    out["loss"] = float(r.fun)
    out["kurtosis"] = 3.0 * kurt_an(pi1, pi2, phi1, phi2)
    out["tails"] = tails_an(pi1, pi2, phi1, phi2)
    _TAIL_CACHE.update(out)
    return dict(out)


def scale_from_uniform(u: np.ndarray, pi1: float, pi2: float,
                       phi1: float, phi2: float) -> np.ndarray:
    """Per-gene noise multiplier: pi2 of the genes carry phi2, pi1 carry phi1."""
    u = np.asarray(u, dtype=float)
    return np.where(u < pi2, phi2, np.where(u < pi1 + pi2, phi1, 1.0))


def _sigma_y(tau2: float, nu2: float) -> np.ndarray:
    """Covariance of the reconstructed group means.

    large 2n carries a2 - a1 + nu1, small 4n carries a3 - a1 + nu3 and large 4n
    carries a4 - a1 + nu2 + nu3, with a1..a4 the population errors and nu1..nu3
    the per-contrast errors; the small 2n reference is fixed at zero.
    """
    return np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 2 * tau2 + nu2, tau2, tau2],
            [0.0, tau2, 2 * tau2 + nu2, tau2 + nu2],
            [0.0, tau2, tau2 + nu2, 2 * tau2 + 2 * nu2],
        ]
    )


def redundancy(df: pd.DataFrame) -> np.ndarray:
    """Model-free per-gene noise estimate from the four published contrasts.

    The four contrasts satisfy C4 = C3 + C2 - C1 for the true group means, so
    the left-over is pure measurement error with variance 4*sigma_i^2.  For
    about a third of the proteins one contrast was imputed and the left-over is
    exactly zero, so this is an upper bound on how well the noise can be pinned
    down gene by gene.
    """
    c1 = df[CONTRASTS[0]].to_numpy(float)
    c2 = df[CONTRASTS[1]].to_numpy(float)
    c3 = df[CONTRASTS[2]].to_numpy(float)
    c4 = df[CONTRASTS[3]].to_numpy(float)
    return 0.5 * (c4 - c3 - c2 + c1)
