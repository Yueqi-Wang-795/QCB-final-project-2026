"""Scorecard: fitted vs predicted, plus the cross-axis out-of-sample test.

Two kinds of numbers are reported.

*Fitted* - the 35 aggregate statistics that fit.py was allowed to see.
*Predicted* - everything else: kurtosis, the 1/99% quantiles, sign shares, the
group standard deviations of delta, corr(a, b), the R^2 structure, the collapse
slope, and the cross-axis extrapolation.

The cross-axis test is the strongest one.  Each gene's promoter threshold is
calibrated so that the model reproduces the *size* response inside the 2n
populations, and the model then predicts the *ploidy* response inside the 4n
populations with no further freedom.  The genome-dilution baseline predicts the
same quantity with one free parameter per gene, so beating it means the
mechanism carries information the hypothesis does not.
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
from gdm import GROUPS, LIVER_P, LIVER_V, Params, V0

FITTED = ["gamma_mean", "gamma_sd", "delta_mean", "delta_sd", "corr_delta_gamma"]


def load():
    df = T.load_table(T.DATA)
    ex = T.exponents_from_table(df)
    nm = T.noise_model(df)
    return df, ex, nm


def r2_structure(Y: np.ndarray) -> dict:
    """Median R^2 of the full, genome-only and size-only models.

    Two conventions are reported.  The centred one is what a regression R^2
    normally means and is what the model has always been scored against.  The
    uncentred one is the pipeline's own: genome_dilution/scripts/03 computes R^2
    with respect to zero because the concentrations are relative to a reference
    condition, which is why the same table gives 0.953 / 0.693 / 0.617 there and
    0.916 / 0.460 / 0.341 here.  Only the centred row is a comparison, since both
    sides of it use the same convention.
    """
    X, _ = gdm.design_matrix()
    lv = X[:, 0]
    lp = X[:, 1]
    gcol = (lp - lv).reshape(-1, 1)
    scol = lv.reshape(-1, 1)
    Yc = Y - Y.mean(axis=1, keepdims=True)
    ss_tot = np.nansum(Yc**2, axis=1)
    ss_tot0 = np.nansum(np.asarray(Y, float) ** 2, axis=1)

    def r2(design, tot):
        beta, *_ = np.linalg.lstsq(design, Y.T, rcond=None)
        res = Y - (design @ beta).T
        return 1.0 - np.nansum(res**2, axis=1) / np.where(tot > 0, tot, np.nan)

    full = r2(X, ss_tot)
    gen = r2(gcol, ss_tot)
    siz = r2(scol, ss_tot)
    full0 = r2(X, ss_tot0)
    gen0 = r2(gcol, ss_tot0)
    siz0 = r2(scol, ss_tot0)
    return {
        "r2_full_median": float(np.nanmedian(full)),
        "r2_genome_median": float(np.nanmedian(gen)),
        "r2_size_median": float(np.nanmedian(siz)),
        "genome_wins": float(np.nanmean(gen > siz)),
        "r2_full_median_unc": float(np.nanmedian(full0)),
        "r2_genome_median_unc": float(np.nanmedian(gen0)),
        "r2_size_median_unc": float(np.nanmedian(siz0)),
        "genome_wins_unc": float(np.nanmean(gen0 > siz0)),
    }


def cross_prediction(log2c: np.ndarray) -> dict:
    """Fig. 1e,f of Lanz 2024, stated as three spreads and one mirror correlation.

    Small 2n (775 fL) and small 4n (1514 fL) differ twofold in volume and have
    almost the same genome concentration, 1/775 against 2/1514, while small 4n
    (1514 fL) and large 2n (1677 fL) have almost the same volume and a 2.215-fold
    different genome concentration.  If the ploidy-to-size ratio drives the
    proteome, the first contrast must be narrow and the second wide, and the
    second must be the mirror image of the 2n size contrast.
    """
    Y = np.asarray(log2c, float)
    c1 = Y[:, 1]                      # large 2n / small 2n, volume x2.164
    c3 = Y[:, 2]                      # small 4n / small 2n, volume x1.954
    d = c3 - c1                       # small 4n / large 2n, volume x0.903
    ok = np.isfinite(c1) & np.isfinite(c3)
    c1, c3, d = c1[ok], c3[ok], d[ok]
    return {
        "xp_sd_c1": float(np.std(c1, ddof=1)),
        "xp_sd_c3": float(np.std(c3, ddof=1)),
        "xp_sd_same_size": float(np.std(d, ddof=1)),
        "xp_mirror_corr": float(np.corrcoef(d, c1)[0, 1]),
        "xp_mirror_slope": float(np.polyfit(c1, d, 1)[0]),
        "xp_mean_c3": float(c3.mean()),
        "xp_mean_same_size": float(d.mean()),
    }


def resid_rms_stats(log2c: np.ndarray) -> dict:
    """Spread of the residual of the two-parameter fit, split by residual size.

    This is a *shape* check, not an identification.  The 2x2 design with a zero
    reference leaves exactly one non-trivial residual direction and it is the
    interaction contrast, so resid_rms is proportional to |interaction| and the
    quartiles below are quartiles of the interaction itself.  Grouping by it
    therefore cannot tell measurement error from biology - any heavy-tailed
    interaction, noisy or real, produces the same monotone pattern.  What the
    comparison does test is whether the model's interaction has the same tail
    shape as the observed one.
    """
    X, _ = gdm.design_matrix()
    beta, *_ = np.linalg.lstsq(X, log2c.T, rcond=None)
    resid = log2c - (X @ beta).T
    rms = np.sqrt(np.nanmean(resid**2, axis=1))
    c1 = log2c[:, 1]
    c2 = log2c[:, 3] - log2c[:, 2]
    inter = c2 - gdm.R_SIZE_4N * c1
    q = np.nanquantile(rms, [0.25, 0.5, 0.75])
    out = {
        "resid_rms_median": float(np.nanmedian(rms)),
        "resid_rms_q": [float(x) for x in np.nanquantile(rms, [0.05, 0.25, 0.5, 0.75, 0.95])],
    }
    for name, lo, hi in (("best", 0.0, q[0]), ("q2", q[0], q[1]),
                         ("q3", q[1], q[2]), ("worst", q[2], np.inf)):
        m = (rms >= lo) & (rms < hi)
        out[f"i_sd_{name}"] = float(np.std(inter[m], ddof=1))
        out[f"ratio_{name}"] = float(np.std(c2[m], ddof=1) / np.std(c1[m], ddof=1))
        out[f"corr_c1_c2_{name}"] = float(np.corrcoef(c1[m], c2[m])[0, 1])
    return out


def collapse_slope(a: np.ndarray, b: np.ndarray) -> dict:
    m = np.isfinite(a) & np.isfinite(b)
    sl = np.polyfit(-a[m], b[m], 1)
    return {
        "slope_b_on_minus_a": float(sl[0]),
        "intercept": float(sl[1]),
        "r": float(np.corrcoef(-a[m], b[m])[0, 1]),
    }


def model_stats(par: Params, group: np.ndarray, tau, nu, seed: int,
                noise_tail: tuple | None = None) -> dict:
    rng = np.random.default_rng(seed)
    g = gdm.draw_genes(par, group, rng)
    Y = gdm.log2c_matrix(par, g)
    u = rng.uniform(size=group.size)
    scale = None if noise_tail is None else T.scale_from_uniform(u, *noise_tail)
    Yn = gdm.add_measurement_noise(Y, tau, nu, rng, scale=scale)
    e = gdm.exponents(Yn)
    gamma, delta, a = e["gamma"], e["delta"], e["a"]
    out = {
        "gamma_mean": float(gamma.mean()),
        "gamma_sd": float(gamma.std(ddof=1)),
        "delta_mean": float(delta.mean()),
        "delta_sd": float(delta.std(ddof=1)),
        "corr_delta_gamma": float(np.corrcoef(delta, gamma)[0, 1]),
        "gamma_kurt": float(pd.Series(gamma).kurt() + 3.0),
        "delta_kurt": float(pd.Series(delta).kurt() + 3.0),
        "gamma_neg": float(np.mean(gamma < 0)),
        "delta_pos": float(np.mean(delta > 0)),
        "corr_a_b": float(np.corrcoef(a, gamma)[0, 1]),
        "a_mean": float(a.mean()),
        "a_sd": float(a.std(ddof=1)),
        "gamma_q": [float(x) for x in np.quantile(gamma, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])],
        "delta_q": [float(x) for x in np.quantile(delta, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])],
        "group": {},
    }
    out.update(F.contrast_stats(Yn))
    out.update(resid_rms_stats(Yn))
    for name in GROUPS:
        m = group == name
        if not m.any():
            continue
        out["group"][name] = {
            "gamma_mean": float(gamma[m].mean()),
            "gamma_sd": float(gamma[m].std(ddof=1)),
            "delta_mean": float(delta[m].mean()),
            "delta_sd": float(delta[m].std(ddof=1)),
            "a_mean": float(a[m].mean()),
            "a_sd": float(a[m].std(ddof=1)),
        }
    out.update(r2_structure(Yn))
    out.update(collapse_slope(a, gamma))
    out.update(cross_prediction(Yn))
    return out, e, g


def cross_axis(par: Params, group: np.ndarray, ex: pd.DataFrame,
               tau: np.ndarray, nu: np.ndarray, seed: int = 99,
               mode: str = "ml", sig2_extra: float = 0.0) -> dict:
    """Calibrate one promoter threshold per gene on the 2n axis, predict the 4n axis.

    The calibration is a mean-field fixed point.  Holding the two pools at the
    values they take for the current threshold vector, the 2n response of gene i
    is

        d2_i = A_i + log2 theta(x2, w_i) - log2 theta(x1, w_i)

    with A_i collecting everything that does not depend on the threshold: the
    initiation-rate elasticity eta*log2(x2/x1), the ploidy ratio, the ribosome
    occupancy ratio and the dilution term.  The promoter part is monotone
    increasing in lnw_i and spans [0, n*log2(x2/x1)].

    Two calibrations are available and they bracket the answer.

    mode="ml" takes the root of the likelihood: the threshold that reproduces
    d2_obs exactly.  It fits the 2n axis for most genes, but d2_obs carries
    measurement error of variance 2 tau_i^2 + nu_i^2 and the root absorbs all of
    it.  The promoter term is then extrapolated onto the 4n axis, where it is
    amplified by the ratio of the two promoter spans, so the absorbed noise comes
    back amplified and the 4n prediction is too wide.

    mode="map" takes the posterior mode instead, shrinking towards the prior
    lnw ~ N(mu_g, sd_g^2).  That is the right thing to do against a noisy
    observation, but the residual also carries model misspecification - the
    drawn kd_i, kl_i and ribosome occupancy are not the gene's own - so the
    shrinkage is calibrated to the measurement noise alone and over-shrinks.

    Neither is the mechanism's fault: the forward model, with no per-gene
    calibration at all, reproduces the amplification of the size response
    between 2n and 4n (see amplification()).  What fails is assigning a
    threshold to an individual gene from its 2n size response, because that
    response is not a clean readout of the threshold.
    """
    rng = np.random.default_rng(seed)
    g = gdm.draw_genes(par, group, rng)
    obs = T.reconstruct(T.load_table(T.DATA))
    d2_obs = obs[:, 1] - obs[:, 0]          # large 2n - small 2n
    d4_obs = obs[:, 3] - obs[:, 2]          # large 4n - small 4n

    v2 = LIVER_V[1] / V0
    v4 = LIVER_V[3] / V0
    s2 = LIVER_P[1] / LIVER_P[0]
    s4 = LIVER_P[3] / LIVER_P[2]

    def states(lnw):
        gg = gdm.Genes(group=g.group, lnw=lnw, lnk=g.lnk, demand=g.demand,
                       kd=g.kd, kl=g.kl, dna=g.dna, k=g.k, xi=g.xi)
        r = gdm.reference_state(par, gg)
        return (gg, r, gdm.steady(par, gg, 1.0, 1.0, r),
                gdm.steady(par, gg, v2, s2, r))

    lnw = g.lnw.copy()
    free = ~g.dna
    mu = np.array([par.mu_lnw.get(k, par.mu_lnw["other"]) for k in g.group])
    sd = np.array([gdm.group_sd(par, k) for k in g.group])
    # the 2n size contrast carries a population error on both ends plus one
    # per-contrast error; this is the variance a posterior mode must not absorb.
    # sig2_extra adds a gene-independent misspecification variance on top, for
    # the part of the residual that is not the gene's own measurement error.
    sig2 = 2.0 * np.asarray(tau, float) ** 2 + np.asarray(nu, float) ** 2 + sig2_extra
    zgrid = np.linspace(-5.0, 5.0, 201)
    grid = mu[:, None] + sd[:, None] * zgrid[None, :]
    W = np.exp(par.n * grid)
    for _ in range(40):
        _, _, a, b = states(lnw)
        x1, y1, x2, y2 = a["x"], a["y"], b["x"], b["y"]
        A = (par.eta * np.log2(x2 / x1) + np.log2(s2)
             + np.log2(b["rho"]) - np.log2(a["rho"])
             - (1.0 + g.kd + g.kl) * np.log2(v2))
        if mode == "ml":
            lo = np.full(g.n, -40.0)
            hi = np.full(g.n, 40.0)
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                t2 = gdm._theta(x2, mid, par.n)
                t1 = gdm._theta(x1, mid, par.n)
                up = (A + np.log2(t2) - np.log2(t1)) < d2_obs
                lo = np.where(up, mid, lo)
                hi = np.where(up, hi, mid)
            lnw = 0.5 * lnw + 0.5 * (0.5 * (lo + hi))
            # A gene whose observed response is outside the reachable interval
            # runs to the bracket and stays there.  Left unbounded it would sit
            # at lnw = -40 with theta = 1, demand chi*s of the pool per gene and
            # drive the machinery solver to zero, so the whole fixed point
            # collapses.  The bracket is the model's own prior support, mu +- 5
            # sd, and the genes that hit it are reported rather than absorbed.
            lnw = np.clip(lnw, mu - 5.0 * sd, mu + 5.0 * sd)
        else:
            d = np.log2((x1**par.n + W) / (x2**par.n + W))
            cost = ((d2_obs[:, None] - A[:, None] - d) ** 2 / sig2[:, None]
                    + zgrid[None, :] ** 2)
            lnw = 0.5 * lnw + 0.5 * grid[np.arange(g.n), np.argmin(cost, axis=1)]
    lnw_fit = lnw
    clamped = (np.abs(lnw_fit - mu) >= 5.0 * sd - 1e-6)
    _, _, a_f, b_f = states(lnw_fit)
    promo_range = float(par.n * np.log2(b_f["x"] / a_f["x"]))
    promo_mean = float(np.mean(np.log2(b_f["theta"][free] / a_f["theta"][free])))

    gg, r, c_small2, c_large2 = states(lnw_fit)
    c_large4 = np.log2(gdm.steady(par, gg, v4, s4, r)["p_tilde"])
    c_small4 = np.log2(gdm.steady(par, gg, LIVER_V[2] / V0, LIVER_P[2] / LIVER_P[0], r)["p_tilde"])
    d4_model = c_large4 - c_small4
    d2_model = np.log2(c_large2["p_tilde"]) - np.log2(c_small2["p_tilde"])

    X, _ = gdm.design_matrix()
    lv, lp = X[:, 0], X[:, 1]
    k_gen = d2_obs / (-(lv[1] - lv[0]))
    d4_genome = k_gen * (-(lv[3] - lv[2]) + (lp[3] - lp[2]))

    m = np.isfinite(d4_obs) & np.isfinite(d4_model) & np.isfinite(d4_genome)
    ok = m & free & (np.abs(d2_model - d2_obs) < 0.05)
    return {
        "N": int(m.sum()),
        "rmse_model": float(np.sqrt(np.mean((d4_model[m] - d4_obs[m]) ** 2))),
        "rmse_genome": float(np.sqrt(np.mean((d4_genome[m] - d4_obs[m]) ** 2))),
        "r_model": float(np.corrcoef(d4_model[m], d4_obs[m])[0, 1]),
        "r_genome": float(np.corrcoef(d4_genome[m], d4_obs[m])[0, 1]),
        "bias_model": float(np.mean(d4_model[m] - d4_obs[m])),
        "bias_genome": float(np.mean(d4_genome[m] - d4_obs[m])),
        "rmse_2n_fit": float(np.sqrt(np.mean((d2_model[m] - d2_obs[m]) ** 2))),
        "sd_obs": float(d4_obs[m].std(ddof=1)),
        "sd_model": float(d4_model[m].std(ddof=1)),
        "sd_genome": float(d4_genome[m].std(ddof=1)),
        "share_calibrated": float(ok.sum() / max(int((m & free).sum()), 1)),
        "share_clamped": float(clamped[m & free].mean()),
        "promoter_range": promo_range,
        "promoter_mean": promo_mean,
        "rmse_model_calibrated": float(np.sqrt(np.mean((d4_model[ok] - d4_obs[ok]) ** 2))),
        "rmse_genome_calibrated": float(np.sqrt(np.mean((d4_genome[ok] - d4_obs[ok]) ** 2))),
        "r_model_calibrated": float(np.corrcoef(d4_model[ok], d4_obs[ok])[0, 1]),
        "r_genome_calibrated": float(np.corrcoef(d4_genome[ok], d4_obs[ok])[0, 1]),
    }


def cross_axis_transfer(par: Params, group: np.ndarray, tau: np.ndarray,
                        nu: np.ndarray, seed: int = 1000) -> dict:
    """Predict the 4n size response without assigning a per-gene parameter.

    cross_axis fails because it asks the wrong question.  It tries to read a
    gene's promoter threshold off its 2n size response, but at the delivered
    point the noise-free 2n contrast correlates with the promoter threshold at
    only r = 0.837, so the threshold explains 70% of its variance and the rest
    is the gene's own ribosome occupancy, degradation elasticity, demand and
    copy number, none of which the calibration is allowed to touch.  The
    threshold is therefore not identified, and the extra misspecification
    variance the scan adds cannot rescue it - at the right end of the grid the
    4n rmse is still 1.48 times the zero model's.

    The model's own noise-free 2n-to-4n map does not need the threshold.  It is
    a per-class straight line

        c2 = slope_g * c1 + icpt_g

    with r = 0.99 inside every class, because the ploidy change moves the two
    pools by a class-level amount.  The only per-gene unknown is the gene's own
    noise-free c1, and that has a proper posterior mean: the class prior from
    the model draw, the gene's own measurement variance 2 tau_i^2 + nu_i^2, and
    the observed c1.  Predicting c2 = slope_g * E[c1 | c1_obs] + icpt_g is then
    the minimum-variance predictor the model allows, and it is not a fit to the
    4n axis - the slope, the intercept and the prior all come from the fitted
    liver parameters.

    The genome baseline uses the same shape with slope R_SIZE_4N and no
    shrinkage, which is the volume-span ratio the pure (P/V)^k law implies.  It
    is therefore a special case of this predictor with a wrong slope and no
    shrinkage, and the model should be able to beat it.

    What this test does and does not isolate.  The global parameters were fitted
    to the full 2x2, so they have seen the 4n axis; what is held out here is the
    *per-gene* assignment.  The baseline gets one free parameter per gene and no
    global information at all, so the comparison is not symmetric, and it is the
    same asymmetry the likelihood and posterior-mode modes already carry.  The
    result to read is that the mechanism's per-class transfer beats a per-gene
    free parameter, not that the model predicts an unseen ploidy from scratch.
    """
    rng = np.random.default_rng(seed)
    g = gdm.draw_genes(par, group, rng)
    Y = gdm.log2c_matrix(par, g)
    c1n = Y[:, 1] - Y[:, 0]
    c2n = Y[:, 3] - Y[:, 2]

    obs = T.reconstruct(T.load_table(T.DATA))
    c1_obs = obs[:, 1] - obs[:, 0]
    c2_obs = obs[:, 3] - obs[:, 2]
    e2 = 2.0 * np.asarray(tau, float) ** 2 + np.asarray(nu, float) ** 2

    pred = np.full(len(group), np.nan)
    classes = {}
    for name in GROUPS:
        mm = group == name
        if not mm.any():
            continue
        sl, ic = np.polyfit(c1n[mm], c2n[mm], 1)
        mu = float(c1n[mm].mean())
        s2 = float(c1n[mm].var(ddof=1))
        shrink = s2 / (s2 + e2[mm])
        c1hat = mu + shrink * (c1_obs[mm] - mu)
        pred[mm] = sl * c1hat + ic
        classes[name] = {"slope": float(sl), "intercept": float(ic),
                         "prior_mean": mu, "prior_sd": float(np.sqrt(s2)),
                         "shrink": float(np.mean(shrink))}

    R = gdm.R_SIZE_4N
    gen = R * c1_obs
    m = np.isfinite(c1_obs) & np.isfinite(c2_obs) & np.isfinite(pred)
    return {
        "N": int(m.sum()),
        "rmse_model": float(np.sqrt(np.mean((pred[m] - c2_obs[m]) ** 2))),
        "rmse_genome": float(np.sqrt(np.mean((gen[m] - c2_obs[m]) ** 2))),
        "r_model": float(np.corrcoef(pred[m], c2_obs[m])[0, 1]),
        "r_genome": float(np.corrcoef(gen[m], c2_obs[m])[0, 1]),
        "bias_model": float(np.mean(pred[m] - c2_obs[m])),
        "bias_genome": float(np.mean(gen[m] - c2_obs[m])),
        "sd_obs": float(c2_obs[m].std(ddof=1)),
        "sd_model": float(pred[m].std(ddof=1)),
        "sd_genome": float(gen[m].std(ddof=1)),
        "classes": classes,
    }


def amplification(par: Params, group: np.ndarray, tau, nu, df: pd.DataFrame,
                  tail: tuple, n_rep: int = 24, seed: int = 1000) -> dict:
    """How much more variable the size response is in 4n than in 2n cells.

    c1 is the 2n size contrast and spans K1 of log2 volume; c2 is the 4n size
    contrast and spans R_SIZE_4N = 0.8362 as much.  The ratio of their spreads,
    corrected for that span, is the amplification of the size response by
    ploidy.  It is a distributional quantity, so it needs no per-gene
    calibration at all, which makes it the clean test of the mechanism's ploidy
    response - unlike cross_axis, whose calibration has to invert a noisy
    observation.
    """
    X, _ = gdm.design_matrix()
    span = float(np.log((X[3, 0] - X[2, 0]) / (X[1, 0] - X[0, 0])))

    def amp(c1, c2):
        return float(np.log(c2.std(ddof=1) / c1.std(ddof=1)) - span)

    obs = T.reconstruct(df)
    out = {"amp_obs": amp(obs[:, 1], obs[:, 3] - obs[:, 2]),
           "sd_c1_obs": float(obs[:, 1].std(ddof=1)),
           "sd_c2_obs": float((obs[:, 3] - obs[:, 2]).std(ddof=1))}
    acc = []
    for i in range(n_rep):
        rng = np.random.default_rng(seed + i)
        g = gdm.draw_genes(par, group, rng)
        Y = gdm.log2c_matrix(par, g)
        u = rng.uniform(size=group.size)
        Yn = gdm.add_measurement_noise(
            Y, tau, nu, rng, scale=T.scale_from_uniform(u, *tail))
        acc.append((amp(Yn[:, 1], Yn[:, 3] - Yn[:, 2]),
                    float(Yn[:, 1].std(ddof=1)),
                    float((Yn[:, 3] - Yn[:, 2]).std(ddof=1))))
    a = np.array(acc)
    out["amp_model"] = float(a[:, 0].mean())
    out["amp_model_sd"] = float(a[:, 0].std(ddof=1))
    out["sd_c1_model"] = float(a[:, 1].mean())
    out["sd_c2_model"] = float(a[:, 2].mean())
    return out


def report(par: Params, n_rep: int = 48) -> dict:
    df, ex, nm = load()
    group = df["group"].to_numpy()
    tgt = {}
    g = ex["gamma"].to_numpy()
    d = ex["delta"].to_numpy()
    a = ex["a"].to_numpy()
    tgt["gamma_mean"] = float(np.nanmean(g))
    tgt["gamma_sd"] = float(np.nanstd(g, ddof=1))
    tgt["delta_mean"] = float(np.nanmean(d))
    tgt["delta_sd"] = float(np.nanstd(d, ddof=1))
    tgt["corr_delta_gamma"] = float(np.corrcoef(d, g)[0, 1])
    tgt["gamma_kurt"] = float(pd.Series(g).kurt() + 3.0)
    tgt["delta_kurt"] = float(pd.Series(d).kurt() + 3.0)
    tgt["gamma_neg"] = float(np.nanmean(g < 0))
    tgt["delta_pos"] = float(np.nanmean(d > 0))
    tgt["corr_a_b"] = float(np.corrcoef(a, g)[0, 1])
    tgt["a_mean"] = float(np.nanmean(a))
    tgt["a_sd"] = float(np.nanstd(a, ddof=1))
    tgt["gamma_q"] = [float(x) for x in np.nanquantile(g, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])]
    tgt["delta_q"] = [float(x) for x in np.nanquantile(d, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])]
    tgt["group"] = {}
    for name, sub in ex.groupby("group"):
        tgt["group"][name] = {
            "gamma_mean": float(sub["gamma"].mean()),
            "gamma_sd": float(sub["gamma"].std(ddof=1)),
            "delta_mean": float(sub["delta"].mean()),
            "delta_sd": float(sub["delta"].std(ddof=1)),
            "a_mean": float(sub["a"].mean()),
            "a_sd": float(sub["a"].std(ddof=1)),
        }
    obs = T.reconstruct(df)
    tgt.update(F.contrast_stats(obs))
    tgt.update(resid_rms_stats(obs))
    tgt.update(r2_structure(obs))
    tgt.update(collapse_slope(a, g))
    tgt.update(cross_prediction(obs))

    tail = nm["noise_tail"]
    reps = [model_stats(par, group, nm["tau"], nm["nu"], 1000 + i, tail)[0]
            for i in range(n_rep)]
    agg = {}
    for k in reps[0]:
        if k == "group":
            continue
        vals = [r[k] for r in reps]
        if isinstance(vals[0], list):
            agg[k] = [float(np.mean([v[i] for v in vals])) for i in range(len(vals[0]))]
        else:
            agg[k] = float(np.mean(vals))
            agg[k + "_sd"] = float(np.std(vals, ddof=1))
    agg["group"] = {}
    for name in GROUPS:
        if name not in reps[0]["group"]:
            continue
        agg["group"][name] = {
            k: float(np.mean([r["group"][name][k] for r in reps]))
            for k in reps[0]["group"][name]
        }
    agg["cross_axis"] = cross_axis(par, group, ex, nm["tau"], nm["nu"], mode="ml")
    agg["cross_axis_map"] = cross_axis(par, group, ex, nm["tau"], nm["nu"],
                                       mode="map")
    agg["cross_axis_transfer"] = cross_axis_transfer(par, group, nm["tau"],
                                                     nm["nu"])
    agg["amplification"] = amplification(par, group, nm["tau"], nm["nu"], df,
                                         nm["noise_tail"])
    return {"data": tgt, "model": agg, "noise": {
        "tiers": nm["tiers"],
        "interaction_noise_sd": nm["interaction_noise_sd"],
        "redundancy_rms": float(np.sqrt(np.mean(T.redundancy(df) ** 2))),
        "tail": nm["tail"],
    }}


def main(path: str = "fit_local.json"):
    _, par = F.load_json(path)
    rep = report(par)
    out = os.path.splitext(os.path.basename(path))[0] + "_scorecard.json"
    with open(out, "w") as f:
        json.dump(rep, f, indent=1,
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))

    d, m = rep["data"], rep["model"]
    print("=" * 78)
    print("FITTED (35 aggregate statistics, 23 parameters)")
    print("%-28s %10s %10s %8s" % ("statistic", "data", "model", "z"))
    for k in FITTED:
        z = (m[k] - d[k]) / (0.02 if "mean" in k or "sd" in k else 0.04)
        print("%-28s %10.4f %10.4f %8.2f" % (k, d[k], m[k], z))
    for name in GROUPS:
        for k in ("gamma_mean", "delta_mean"):
            z = (m["group"][name][k] - d["group"][name][k]) / 0.05
            print("%-28s %10.4f %10.4f %8.2f" % (f"{name}.{k}", d["group"][name][k], m["group"][name][k], z))
        k = "gamma_sd"
        z = (m["group"][name][k] - d["group"][name][k]) / 0.03
        print("%-28s %10.4f %10.4f %8.2f" % (f"{name}.{k}", d["group"][name][k], m["group"][name][k], z))

    print("=" * 78)
    print("PREDICTED (never used in the fit)")
    for k in ["gamma_kurt", "delta_kurt", "gamma_neg", "delta_pos", "corr_a_b",
              "a_mean", "a_sd", "r2_full_median", "r2_genome_median",
              "r2_size_median", "genome_wins", "slope_b_on_minus_a",
              "i_sd", "corr_c1_c2", "corr_c1_c3", "corr_c2_c3",
              "resid_rms_median"]:
        print("%-28s %10.4f %10.4f" % (k, d[k], m[k]))
    print("the same R^2 with the total sum of squares taken about zero, which is")
    print("the convention of genome_dilution/scripts/03 and of the published table")
    for k in ["r2_full_median_unc", "r2_genome_median_unc", "r2_size_median_unc",
              "genome_wins_unc"]:
        print("%-28s %10.4f %10.4f" % (k, d[k], m[k]))
    print("interaction tail shape (quartiles of |interaction| itself - a shape")
    print("check only: the residual space is one-dimensional and is the interaction)")
    for name in ("best", "q2", "q3", "worst"):
        print("  %-6s i_sd data %.3f model %.3f | ratio data %.3f model %.3f | "
              "corr data %.3f model %.3f"
              % (name, d[f"i_sd_{name}"], m[f"i_sd_{name}"],
                 d[f"ratio_{name}"], m[f"ratio_{name}"],
                 d[f"corr_c1_c2_{name}"], m[f"corr_c1_c2_{name}"]))
    print("gamma quantiles  data", [round(x, 3) for x in d["gamma_q"]])
    print("                 model", [round(x, 3) for x in m["gamma_q"]])
    print("delta quantiles  data", [round(x, 3) for x in d["delta_q"]])
    print("                 model", [round(x, 3) for x in m["delta_q"]])
    print("group sd of delta (held out)")
    for name in GROUPS:
        print("  %-14s delta sd data %.3f model %.3f" % (
            name, d["group"][name]["delta_sd"], m["group"][name]["delta_sd"]))
    print("chromatin class: a spread is a prediction, only the gamma spread is fitted")
    for name in ("histone",):
        print("  %-14s a mean data %.3f model %.3f | a sd data %.3f model %.3f"
              % (name, d["group"][name]["a_mean"], m["group"][name]["a_mean"],
                 d["group"][name]["a_sd"], m["group"][name]["a_sd"]))
    print("=" * 78)
    print("CROSS-PREDICTION (Fig. 1e,f: same genome concentration, different size)")
    print("  %-46s %10s %10s" % ("", "data", "model"))
    for k, lab in (("xp_sd_c1", "sd 2n large / 2n small (G /2.164)"),
                   ("xp_sd_c3", "sd 4n small / 2n small (G x1.024)"),
                   ("xp_sd_same_size", "sd 4n small / 2n large (G x2.215)"),
                   ("xp_mirror_corr", "corr of the last with the 2n size contrast"),
                   ("xp_mirror_slope", "slope of the last on the 2n size contrast"),
                   ("xp_mean_c3", "mean 4n small / 2n small"),
                   ("xp_mean_same_size", "mean 4n small / 2n large")):
        print("  %-46s %10.4f %10.4f" % (lab, d[k], m[k]))
    print("  the same-genome-concentration contrast is the narrow one and the")
    print("  same-size contrast is the wide one, and the wide one is the mirror")
    print("  image of the 2n size contrast")
    print("=" * 78)
    print("SIZE-RESPONSE AMPLIFICATION BY PLOIDY (distributional, no calibration)")
    am = m["amplification"]
    print("  4n/2n spread ratio per unit log2 volume: data %.3f  model %.3f"
          % (np.exp(am["amp_obs"]), np.exp(am["amp_model"])))
    print("  sd of the size contrast: data c1 %.4f c2 %.4f | model c1 %.4f c2 %.4f"
          % (am["sd_c1_obs"], am["sd_c2_obs"], am["sd_c1_model"], am["sd_c2_model"]))
    print("  the mechanism gets the direction of the amplification without any")
    print("  per-gene fit and only a part of its size; what it cannot do is")
    print("  assign a threshold to an individual gene")
    print("=" * 78)
    print("CROSS-AXIS OUT-OF-SAMPLE (calibrate on 2n, predict 4n)")
    for label, key in (("maximum likelihood", "cross_axis"),
                       ("posterior mode", "cross_axis_map")):
        ca = m[key]
        print("  %s calibration" % label)
        for k in ("rmse_model", "rmse_genome", "r_model", "r_genome",
                  "sd_obs", "sd_model", "sd_genome", "rmse_2n_fit",
                  "share_calibrated", "share_clamped", "promoter_range",
                  "promoter_mean"):
            print("    %-16s %s" % (k, ca[k]))
    ct = m["cross_axis_transfer"]
    print("  class transfer function, no per-gene parameter")
    for k in ("rmse_model", "rmse_genome", "r_model", "r_genome",
              "sd_obs", "sd_model", "sd_genome", "bias_model", "bias_genome"):
        print("    %-16s %s" % (k, ct[k]))
    for name, c in ct["classes"].items():
        print("    %-14s slope %8.4f icpt %8.4f prior %8.4f +- %.4f shrink %.4f"
              % (name, c["slope"], c["intercept"], c["prior_mean"],
                 c["prior_sd"], c["shrink"]))


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
