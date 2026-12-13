"""Fit the global parameters of the two-pool model to the mouse liver 2x2.

Design rules that keep the fit honest
-------------------------------------
* Only *aggregate* statistics are fitted: the five group means of gamma, the
  five group means of delta, the five group standard deviations of gamma, the
  four overall moments (mean/sd of gamma and delta), corr(delta, gamma), and
  five quantiles (5/25/50/75/95%) of each of a, gamma and delta.  That is 35
  numbers for 23 parameters, so the problem is still strongly over-determined
  and the quantiles are a genuine shape constraint rather than a free lunch.
  The chromatin class carries only two parameters of its own - the spread of its
  genome-titration exponent and its dilution along the joint volume x ploidy
  axis - because chromatin proteins are titrated by the genome: the mean
  titration exponent is exactly 1, so the class predicts a = -1 and b = +1 with
  no free parameter, and the measured -1.033 and +0.886 are the check.
* Per-gene parameters are never fitted.  They are drawn from priors whose
  location is either fixed by an independent dataset (mRNA degradation
  elasticity from human RPE-1, demand spread and error tail from the yeast and
  RPE-1 expression data) or is the group identity itself.  Their spreads are
  fitted, with one exception: kl_sd is fitted together with rho_kl_kd, the
  correlation of the protein degradation elasticity with the mRNA degradation
  elasticity, because the liver's protein size-slope budget refuses an
  independent kl spread while the RPE-1 covariance of the protein volume slope
  with kl demands one.  kd_sd is
  fitted because the half-life measurement cannot pin it - at 8.4% reliability
  its three estimators give 0.110, 0.126 and 0.148 - while the RPE-1 regression
  of the mRNA volume slope on the degradation elasticity implies 0.211, so the
  liver is the only thing that can arbitrate.
* Everything else - kurtosis, the extreme 1/99% quantiles, the share of
  negative gamma, the group standard deviations of delta, corr(a, b), the R^2
  structure, the collapse slope, the compartment structure, the size x ploidy
  interaction and the cross-axis prediction - is held out and reported as a
  prediction.
* Measurement noise is estimated from the data, not from the residual of the
  additive fit.  Calibrating it on that residual is a tautology: the 2x2 design
  with a zero reference leaves exactly one non-trivial residual direction, and
  it is the interaction contrast, so any noise model scaled to reproduce
  resid_rms reproduces the interaction exactly for every parameter vector.  The
  two noise components are instead taken from the cycle the four published
  contrasts have to close and from the covariance of the size contrasts with
  the ploidy contrast; see targets.noise_model.  The tail of the error is taken
  from replicate differences in two other datasets; see targets.noise_tail.
  The interaction then becomes a genuine out-of-sample check, and it comes out
  at 0.334 predicted against 0.337 observed.
* Common random numbers are used inside the optimiser so the objective is
  deterministic; the final numbers are re-checked on independent seeds.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import gdm
import targets as T
from gdm import GROUPS, Params

SEED_GENES = 20261203
SEED_NOISE = 111
# The measurement model is averaged over eight noise realisations per gene.  With
# one realisation the 70-protein mitoribosome class carries a sampling error of
# 0.03 on its gamma spread - the same size as the tolerance the class is fitted
# to - so the optimiser would be fitting a particular draw rather than the
# population value the data estimate.
N_NOISE = 8

FIT_KEYS = [
    "gamma_mean",
    "gamma_sd",
    "delta_mean",
    "delta_sd",
    "corr_delta_gamma",
]
QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)
QKEYS = [f"{v}_q{int(q * 100):02d}" for v in ("a", "gamma", "delta") for q in QUANTILES]
# The size x ploidy interaction is *not* fitted.  It is a prediction of the
# measurement model, whose parameters come from the contrast cycle and from the
# size/ploidy covariances and never from the interaction itself.
CKEYS = ["i_sd", "corr_c1_c2", "corr_c1_c3", "corr_c2_c3"]
# The heights of the three contrasts.  They are not exponents, so none of the
# 35 fitted statistics sees them, and the cross-axis transfer test is biased by
# whatever the model gets wrong here.
MEAN_KEYS = ["c1_mean", "c2_mean", "c3_mean"]
# The spreads of the two size contrasts.  The ploidy amplification of the size
# response is the ratio of the two corrected for the volume span, so it is a
# statement about these two numbers and about nothing else, and no fitted
# statistic sees them either.
SPREAD_KEYS = ["c1_sd", "c2_sd"]
FIT_KEYS = FIT_KEYS + QKEYS
# The group means pin the class location mu_lnw; the group standard deviations
# pin the class spread, which is the one place where the model needs a
# class-specific number: the measured spread of gamma runs over a factor 2.3
# across the five classes, and a single genome-wide spread cannot produce that.
# The group *delta* standard deviations stay held out.
GROUP_KEYS = ["gamma_mean", "delta_mean", "gamma_sd"]
FITTED_GROUPS = ("ribosome", "mitoribosome", "mitochondrion", "other", "histone")

TOL = {
    "gamma_mean": 0.02,
    "gamma_sd": 0.02,
    "delta_mean": 0.02,
    "delta_sd": 0.02,
    "corr_delta_gamma": 0.04,
    "group": 0.05,
    "group_sd": 0.03,
    "quantile": 0.05,
    "c1_mean": 0.02,
    "c2_mean": 0.02,
    "c3_mean": 0.02,
    "c1_sd": 0.02,
    "c2_sd": 0.02,
}


def load():
    df = T.load_table(T.DATA)
    ex = T.exponents_from_table(df)
    nm = T.noise_model(df)
    return df, ex, nm


def contrast_stats(log2c: np.ndarray) -> dict:
    """Size response at 2n, size response at 4n, ploidy response, and their
    interaction.  The additive model forces i_sd to vanish and corr_c1_c2 to 1.

    The three means are reported because nothing else in the protocol sees them:
    the fitted statistics are all exponents, and an exponent is a slope over a
    span, so a model can reproduce every fitted moment and still put the 2n and
    the 4n size response at the wrong height.
    """
    c1 = log2c[:, 1]
    c2 = log2c[:, 3] - log2c[:, 2]
    c3 = log2c[:, 2]
    return {
        "i_sd": float(np.std(c2 - gdm.R_SIZE_4N * c1, ddof=1)),
        "corr_c1_c2": float(np.corrcoef(c1, c2)[0, 1]),
        "corr_c1_c3": float(np.corrcoef(c1, c3)[0, 1]),
        "corr_c2_c3": float(np.corrcoef(c2, c3)[0, 1]),
        "c1_mean": float(np.mean(c1)),
        "c2_mean": float(np.mean(c2)),
        "c3_mean": float(np.mean(c3)),
        "c1_sd": float(np.std(c1, ddof=1)),
        "c2_sd": float(np.std(c2, ddof=1)),
    }


def data_targets(ex: pd.DataFrame, df: pd.DataFrame) -> dict:
    g = ex["gamma"].to_numpy()
    d = ex["delta"].to_numpy()
    a = ex["a"].to_numpy()
    out = {
        "gamma_mean": float(np.nanmean(g)),
        "gamma_sd": float(np.nanstd(g, ddof=1)),
        "delta_mean": float(np.nanmean(d)),
        "delta_sd": float(np.nanstd(d, ddof=1)),
        "corr_delta_gamma": float(np.corrcoef(d, g)[0, 1]),
        "gamma_kurt": float(pd.Series(g).kurt() + 3.0),
        "delta_kurt": float(pd.Series(d).kurt() + 3.0),
        "gamma_neg": float(np.nanmean(g < 0)),
        "delta_pos": float(np.nanmean(d > 0)),
        "corr_a_b": float(np.corrcoef(a, g)[0, 1]),
        "a_mean": float(np.nanmean(a)),
        "a_sd": float(np.nanstd(a, ddof=1)),
        "gamma_q": [float(x) for x in np.nanquantile(g, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])],
        "delta_q": [float(x) for x in np.nanquantile(d, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])],
        "group": {},
    }
    for name, arr in (("a", a), ("gamma", g), ("delta", d)):
        for q, val in zip(QUANTILES, np.nanquantile(arr, QUANTILES)):
            out[f"{name}_q{int(q * 100):02d}"] = float(val)
    out.update(contrast_stats(T.reconstruct(df)))
    for name, sub in ex.groupby("group"):
        out["group"][name] = {
            "N": int(len(sub)),
            "gamma_mean": float(sub["gamma"].mean()),
            "gamma_sd": float(sub["gamma"].std(ddof=1)),
            "delta_mean": float(sub["delta"].mean()),
            "delta_sd": float(sub["delta"].std(ddof=1)),
        }
    return out


def unpack(theta: np.ndarray) -> Params:
    """Map the optimiser vector onto Params (log-parameterised where positive).

    The turnover *locations* are not in the vector: kd_mean and kl_mean are
    measured in human RPE-1 and enter through gdm.KD_MEAN / gdm.KL_MEAN.  Their
    spreads are treated like every other prior spread - entry 20 is the spread of
    the mRNA degradation elasticity, entry 21 the spread of the protein
    degradation elasticity and entry 22 the arctanh of its correlation with the
    mRNA degradation elasticity.
    Entries 15-17 are the class-specific multipliers of the promoter-threshold
    spread, with 'other' as the reference class, entry 18 is the spread of the
    genome-titration exponent of the chromatin class and entry 19 its dilution
    along the joint volume x ploidy axis.
    """
    chi, psi, sd_lnw, sd_lnk = np.exp(theta[0:4])
    alpha_V, alpha_P, beta_V, beta_P = theta[4:8]
    mu = theta[8:12]
    rho = float(np.tanh(theta[12])) if theta.size > 12 else 0.0
    kappa = float(np.exp(theta[13])) if theta.size > 13 else 0.0
    eta = float(theta[14]) if theta.size > 14 else 0.0
    mult = np.exp(theta[15:18]) if theta.size > 17 else np.ones(3)
    sd_k = float(theta[18]) if theta.size > 18 else 0.0
    dil_c = float(theta[19]) if theta.size > 19 else 0.0
    kd_sd = float(theta[20]) if theta.size > 20 else gdm.KD_SD
    kl_sd = float(theta[21]) if theta.size > 21 else gdm.KL_SD
    rho_kl_kd = float(np.tanh(theta[22])) if theta.size > 22 else 0.0
    return Params(
        chi=float(chi),
        psi=float(psi),
        sd_lnw=float(sd_lnw),
        sd_lnk=float(sd_lnk),
        alpha_V=float(alpha_V),
        alpha_P=float(alpha_P),
        beta_V=float(beta_V),
        beta_P=float(beta_P),
        rho_wk=rho,
        kappa=kappa,
        eta=eta,
        mu_lnw={
            "other": float(mu[0]),
            "mitochondrion": float(mu[1]),
            "ribosome": float(mu[2]),
            "mitoribosome": float(mu[3]),
            "histone": float(mu[0]),
        },
        sd_lnw_group={
            "other": 1.0,
            "histone": 1.0,
            "mitochondrion": float(mult[0]),
            "ribosome": float(mult[1]),
            "mitoribosome": float(mult[2]),
        },
        sd_k=sd_k,
        dil_c=dil_c,
        kd_sd=kd_sd,
        kl_sd=kl_sd,
        rho_kl_kd=rho_kl_kd,
    )


def pack(par: Params) -> np.ndarray:
    g = par.sd_lnw_group
    return np.array(
        [
            np.log(par.chi),
            np.log(par.psi),
            np.log(par.sd_lnw),
            np.log(par.sd_lnk),
            par.alpha_V,
            par.alpha_P,
            par.beta_V,
            par.beta_P,
            par.mu_lnw["other"],
            par.mu_lnw["mitochondrion"],
            par.mu_lnw["ribosome"],
            par.mu_lnw["mitoribosome"],
            np.arctanh(np.clip(par.rho_wk, -0.999, 0.999)),
            np.log(max(par.kappa, 1e-8)),
            par.eta,
            np.log(g.get("mitochondrion", 1.0)),
            np.log(g.get("ribosome", 1.0)),
            np.log(g.get("mitoribosome", 1.0)),
            par.sd_k,
            par.dil_c,
            par.kd_sd,
            par.kl_sd,
            np.arctanh(np.clip(par.rho_kl_kd, -0.999, 0.999)),
        ]
    )


LAYOUT = 8

# Physical bounds on the optimiser vector.  They are part of the model, not a
# regulariser: without them the optimiser reaches several targets by walking into
# corners that are not a cell.  The mitochondrial threshold runs to mu_lnw = 39.5,
# which puts that whole group at a duty cycle of 4e-36 - permanently off - and
# eta goes to 4.03, four times the burst-imaging value.  The class multipliers of
# sd_lnw run to 1.5e-32, which says the class has no promoter-threshold spread at
# all; the lower bound of 0.1 keeps a class ten times tighter than the genome
# average, which is already a strong claim, without letting the fit declare a
# class exactly uniform.
THETA_BOUNDS = (
    [(np.log(0.2), np.log(50.0))] * 2        # ln chi, ln psi
    + [(np.log(0.05), np.log(3.0))] * 2      # ln sd_lnw, ln sd_lnk
    + [(0.0, 1.5), (-0.5, 0.5)]              # alpha_V, alpha_P
    + [(0.0, 1.5), (-0.5, 0.5)]              # beta_V, beta_P
    + [(-3.0, 3.0)] * 4                      # mu_lnw x 4
    + [(-2.5, 2.5)]                          # arctanh rho_wk
    + [(np.log(1e-8), 0.0)]                  # ln kappa
    + [(0.0, 3.0)]                           # eta
    + [(np.log(0.1), np.log(10.0))] * 3      # ln class multipliers of sd_lnw
    + [(0.0, 0.6)]                           # sd_k
    + [(0.0, 0.4)]                           # dil_c
    + [(0.0, 0.35)]                          # kd_sd
    + [(0.0, 0.5)]                           # kl_sd
    + [(-2.5, 2.5)]                          # arctanh rho_kl_kd
)


def lower() -> np.ndarray:
    return np.array([b[0] for b in THETA_BOUNDS])


def upper() -> np.ndarray:
    return np.array([b[1] for b in THETA_BOUNDS])


def migrate_theta(theta, layout: int | None = None) -> np.ndarray:
    """Bring a theta vector written by an older layout into the current one.

    layout 1: [ln chi, ln psi, ln sd_lnw, ln sd_lnk, ln kl_sd, a_V, a_P, b_V,
              b_P, kl_mean, mu x4] and optionally [arctanh rho, ln kappa]
    layout 2: the same without the two turnover slots, i.e. 14 entries
    layout 3: layout 2 plus eta, i.e. 15 entries
    layout 4: layout 3 plus the three class multipliers of sd_lnw, i.e. 18
    layout 5: layout 4 plus sd_k, the spread of the chromatin titration exponent
    layout 6: layout 5 plus dil_c, the joint-axis dilution of the chromatin class
    layout 7: layout 6 plus kd_sd, the spread of the mRNA degradation elasticity
    layout 8: layout 7 plus kl_sd, the spread of the protein degradation
              elasticity, and arctanh rho_kl_kd, its correlation with the
              mRNA degradation elasticity
    """
    th = np.asarray(theta, dtype=float)
    if layout is None:
        # 14 and 16 are the only ambiguous sizes (layout 1 may or may not carry
        # the turnover slots), so they keep their historical reading; every other
        # size is unambiguous and a 21-vector is layout 7.
        layout = {14: 2, 15: 3, 16: 1, 18: 4, 19: 5}.get(th.size, 6)
    if layout == 1:
        rho = th[14] if th.size == 16 else 0.0
        kappa = th[15] if th.size == 16 else np.log(1e-8)
        th = np.concatenate([th[0:4], th[5:9], th[10:14], [rho, kappa]])
    if th.size == 14:
        th = np.concatenate([th, [0.0]])
    if th.size == 15:
        th = np.concatenate([th, np.zeros(3)])
    if th.size == 18:
        th = np.concatenate([th, [0.0]])
    if th.size == 19:
        th = np.concatenate([th, [0.0]])
    if th.size == 20:
        th = np.concatenate([th, [gdm.KD_SD]])
    if th.size == 21:
        th = np.concatenate([th, [gdm.KL_SD, 0.0]])
    return th


def load_json(path: str) -> tuple[np.ndarray, Params]:
    """Read a fitted theta from disk and bring it into the current layout."""
    with open(path) as f:
        blob = json.load(f)
    th = migrate_theta(blob["theta"], blob.get("layout"))
    return th, unpack(th)


class Objective:
    def __init__(self, group: np.ndarray, tau: np.ndarray, nu: np.ndarray,
                 eta_fixed: float | None = None, noise_tail: tuple | None = None,
                 kl_fixed: float | None = None):
        self.group = np.asarray(group)
        self.tau = np.asarray(tau, dtype=float)
        self.nu = np.asarray(nu, dtype=float)
        self.eta_fixed = eta_fixed
        self.kl_fixed = kl_fixed
        self.base = np.random.default_rng(SEED_GENES)
        self.noise_rng = np.random.default_rng(SEED_NOISE)
        self.z = self.base.normal(size=(self.group.size, 7))
        self.eps = self.noise_rng.normal(size=(self.group.size, 7, N_NOISE))
        self.u = self.noise_rng.uniform(size=self.group.size)
        self.scale = (None if noise_tail is None
                      else T.scale_from_uniform(self.u, *noise_tail))

    def genes(self, par: Params) -> gdm.Genes:
        """Genes from fixed standard normal draws, so the objective is smooth."""
        z = self.z
        lnw = np.empty(self.group.size)
        for name in GROUPS:
            m = self.group == name
            if not m.any():
                continue
            mu = par.mu_lnw.get(name, par.mu_lnw.get("other", 0.0))
            lnw[m] = mu + gdm.group_sd(par, name) * z[m, 0]
        lnk = par.sd_lnk * (par.rho_wk * z[:, 0]
                             + np.sqrt(1.0 - par.rho_wk**2) * z[:, 1])
        d = np.exp(par.sd_lndemand * z[:, 2])
        demand = d / d.sum()
        kd = par.kd_mean + par.kd_sd * z[:, 3]
        kl = par.kl_mean + par.kl_sd * (par.rho_kl_kd * z[:, 3]
                                        + np.sqrt(1.0 - par.rho_kl_kd**2) * z[:, 4])
        xi = par.sd_xi * z[:, 5]
        k = 1.0 + par.sd_k * z[:, 6]
        return gdm.Genes(
            group=self.group,
            lnw=lnw,
            lnk=lnk,
            demand=demand,
            kd=kd,
            kl=kl,
            dna=self.group == "histone",
            k=k,
            xi=xi,
        )

    def model_stats(self, par: Params) -> dict:
        g = self.genes(par)
        Y = gdm.log2c_matrix(par, g)
        gam, del_, aa, cs = [], [], [], []
        for k in range(N_NOISE):
            Yn = gdm.add_measurement_noise(Y, self.tau, self.nu, self.noise_rng,
                                           eps=self.eps[:, :, k],
                                           scale=self.scale)
            e = gdm.exponents(Yn)
            gam.append(e["gamma"])
            del_.append(e["delta"])
            aa.append(e["a"])
            cs.append(contrast_stats(Yn))
        gamma = np.concatenate(gam)
        delta = np.concatenate(del_)
        a = np.concatenate(aa)
        grp = np.tile(self.group, N_NOISE)
        out = {
            "gamma_mean": float(gamma.mean()),
            "gamma_sd": float(gamma.std(ddof=1)),
            "delta_mean": float(delta.mean()),
            "delta_sd": float(delta.std(ddof=1)),
            "corr_delta_gamma": float(np.corrcoef(delta, gamma)[0, 1]),
            "group": {},
        }
        for name, arr in (("a", a), ("gamma", gamma), ("delta", delta)):
            for q, val in zip(QUANTILES, np.quantile(arr, QUANTILES)):
                out[f"{name}_q{int(q * 100):02d}"] = float(val)
        for k in CKEYS + MEAN_KEYS + SPREAD_KEYS:
            out[k] = float(np.mean([c[k] for c in cs]))
        for name in GROUPS:
            m = grp == name
            if not m.any():
                continue
            out["group"][name] = {
                "gamma_mean": float(gamma[m].mean()),
                "delta_mean": float(delta[m].mean()),
                "gamma_sd": float(gamma[m].std(ddof=1)),
            }
        return out

    def __call__(self, theta: np.ndarray) -> float:
        par = unpack(theta)
        if self.eta_fixed is not None:
            par = gdm.copy_params(par, eta=self.eta_fixed)
        if self.kl_fixed is not None:
            par = gdm.copy_params(par, kl_sd=self.kl_fixed)
        if not np.isfinite(par.chi) or par.sd_lnw < 1e-3 or par.sd_lnk < 1e-3:
            return 1e9
        try:
            ms = self.model_stats(par)
        except (FloatingPointError, ValueError):
            return 1e9
        s = score(ms, self.tgt)
        # A parameter vector that drives a pool to zero produces NaN rather than
        # an exception, and Powell cannot recover from a NaN objective.
        return s if np.isfinite(s) else 1e9

    def set_targets(self, tgt: dict):
        self.tgt = tgt


def score(ms: dict, tgt: dict) -> float:
    s = 0.0
    for k in FIT_KEYS:
        tol = TOL["quantile"] if k in QKEYS else TOL[k]
        s += ((ms[k] - tgt[k]) / tol) ** 2
    for name in FITTED_GROUPS:
        if name not in ms["group"] or name not in tgt["group"]:
            continue
        for k in GROUP_KEYS:
            tol = TOL["group_sd"] if k.endswith("_sd") else TOL["group"]
            s += ((ms["group"][name][k] - tgt["group"][name][k]) / tol) ** 2
    return float(s)


def fit(obj: Objective, starts: list[np.ndarray], maxiter: int = 4000):
    best = None
    for i, x0 in enumerate(starts):
        r = minimize(obj, np.clip(x0, lower(), upper()), method="Powell",
                     bounds=THETA_BOUNDS,
                     options={"maxiter": maxiter, "ftol": 1e-6, "xtol": 1e-5})
        print(f"  start {i}: loss {r.fun:.3f}", flush=True)
        if best is None or r.fun < best.fun:
            best = r
    return best


def default_starts() -> list[np.ndarray]:
    base = Params(
        chi=2.0, psi=3.0, sd_lnw=1.2, sd_lnk=1.0, alpha_V=0.7, alpha_P=0.0,
        beta_V=0.7, beta_P=0.0,
        mu_lnw={"other": 0.0, "mitochondrion": 0.0, "ribosome": 0.0, "mitoribosome": 0.0},
    )
    out = [pack(base)]
    rng = np.random.default_rng(5)
    for _ in range(5):
        out.append(pack(base) + rng.normal(0, 0.5, size=len(out[0])))
    return [np.clip(x, lower(), upper()) for x in out]


def main():
    df, ex, nm = load()
    tgt = data_targets(ex, df)
    for name, t in nm["tiers"].items():
        print("noise %-8s N=%4d  tau %.4f  nu %.4f" % (name, t["N"], t["tau"], t["nu"]))
    print("       interaction predicted from noise alone %.4f"
          % nm["interaction_noise_sd"])
    for name, t in nm["tail"].items():
        if not isinstance(t, dict):
            continue
        print("tail  %-9s N=%5d  kurtosis %6.2f  P(|z|>3) %.4f  t df %.2f"
              % (name, t["N"], t["kurtosis"], t["p_gt3"], t["t_df"]))
    print("       contamination fitted to the three: pi1 %.4f  pi2 %.5f  phi1 %.3f"
          "  phi2 %.3f  kurtosis %.2f  (loss %.4f)"
          % (nm["noise_tail"][0], nm["noise_tail"][1], nm["noise_tail"][2],
             nm["noise_tail"][3], nm["tail"]["kurtosis"], nm["tail"]["loss"]))
    obj = Objective(df["group"].to_numpy(), nm["tau"], nm["nu"],
                    noise_tail=nm["noise_tail"])
    obj.set_targets(tgt)
    x0 = default_starts()
    print("initial loss %.2f" % obj(x0[0]))
    best = fit(obj, x0)
    par = unpack(best.x)
    print("best loss %.3f" % best.fun)
    print(par)
    with open("fit_local.json", "w") as f:
        json.dump(
            {
                "loss": float(best.fun),
                "layout": LAYOUT,
                "theta": [float(x) for x in best.x],
                "params": {
                    "chi": par.chi, "psi": par.psi, "sd_lnw": par.sd_lnw,
                    "sd_lnk": par.sd_lnk, "kl_sd": par.kl_sd, "alpha_V": par.alpha_V,
                    "alpha_P": par.alpha_P, "beta_V": par.beta_V, "beta_P": par.beta_P,
                    "kl_mean": par.kl_mean, "mu_lnw": par.mu_lnw,
                    "sd_lnw_group": par.sd_lnw_group,
                    "kd_mean": par.kd_mean, "kd_sd": par.kd_sd, "n": par.n,
                    "eta": par.eta, "sd_xi": par.sd_xi,
                    "sd_k": par.sd_k, "dil_c": par.dil_c,
                    "sd_lndemand": par.sd_lndemand,
                },
                "tau": [float(x) for x in np.unique(nm["tau"])],
                "nu": float(nm["nu"][0]),
                "noise_tail": list(nm["noise_tail"]),
                "targets": tgt,
            },
            f,
            indent=1,
        )


if __name__ == "__main__":
    main()
