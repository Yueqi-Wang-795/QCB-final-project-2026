"""Two-pool model of proteome scaling in mammalian cells.

Motivation
----------
Lanz et al. 2024 describe a protein's concentration exponent with

    log2 p_tilde = a*log2(V/V0) + b*log2(P/P0),

and the genome-dilution hypothesis predicts a = -b.  Real data have a != -b, so
instead of fitting a and b per gene we ask which biophysical mechanism
generates them.  Two finite pools are shared by all genes.

1. Transcription machinery.  A promoter cycles between OFF and ON with
   k_on = a_i*E and k_off = q_i/E, where E is the number of free machinery
   molecules.  The duty cycle is therefore

       theta_i = E^n / (E^n + w_i^n),   n = 2 exactly for this two-state scheme,

   and because the pool is finite

       E + P * sum_i theta_i = E_tot,   E_tot ~ V^alpha_V * P^alpha_P.

   The initiation rate of an ON promoter also depends on the machinery,
   k_init ~ E^eta, so the transcript production rate is E^eta * theta_i and not
   theta_i alone.  MS2 burst imaging of RAB7A and RHOA in HBEC-kt3 (Cell
   Reports 2026) measures both halves separately: the ON time scales as
   V_n^0.56 and the mean intensity during a burst as V_n^0.49, so the
   initiation rate scales as V_n^0.49 while the duty cycle does the rest.
   eta is fitted on the liver rather than set from those numbers, and it lands
   at 0.96 against 0.92 +- 0.10 from the five replicate estimates the burst
   data provide, so the burst kinetics are an out-of-sample check on it.

2. Ribosomes.  Translation of transcript i runs at Lam_i*m_i*R/(R+K_i) with R
   the free ribosome pool,

       R + sum_i Lam_i*m_i*R/(R+K_i) = R_tot,   R_tot ~ V^beta_V * P^beta_P.

3. The genome as a scaffold.  Chromatin proteins are titrated by the DNA they
   bind: nucleosome assembly fixes the amount of histone per genome, so their
   concentration follows the genome concentration directly,

       p_tilde_i ~ (P/V)^k_i * (P*V)^(-g)   (no pool term, no turnover elasticity),

   where k_i is one for the class on average - a nucleosome is one DNA turn per
   histone octamer - and carries the gene-to-gene spread of the titration, and g
   is the class's dilution along the joint volume x ploidy axis.  They neither
   draw on the two pools nor feed back into them.  With g = 0 the class is
   exactly genome-titrated: a = -k_i, b = +k_i and delta = 0.  The liver 2x2
   says g = 0.07: the 16 measured chromatin proteins have a mean delta of
   -0.147 +- 0.034, i.e. their concentration falls 10% short of pure titration
   when volume and ploidy double together.

Turnover rates may themselves depend on volume,

    delta_i = delta_i0 * V^kd_i   (mRNA),   lambda_i = lambda_i0 * V^kl_i  (protein),

with kd_i measured independently in human RPE-1 (Cell Reports 2026) and kl_i
taken from the same experiment, where the degradation rate of the 131 proteins
short-lived enough to resolve it is size-independent.

Concentrations are per cell volume, p_tilde_i = p_i / V, so

    p_tilde_i  ~  (P/V) * E^eta * theta_i * rho_i / (delta_i * lambda_i)
         =  s * (x/x0)^eta * theta_i * rho_i * v_tilde^(-1 - kd_i - kl_i).

That is the mu -> 0 mass balance, exact for the quiescent hepatocyte the model
is calibrated on and the convention every delivered prediction uses.  A cell
that grows at rate mu also dilutes, and the concentration steady state is then
production over volume times TOTAL turnover; steady() carries that as two rate
ratios varrho_m and varrho_p, both zero by default, and dilution.py evaluates the term
with the measured RPE-1 half-lives.

Analytic limits (used as checks in test_limits.py)
--------------------------------------------------
With both pools tightly loaded the free machinery fraction falls as
x ~ s^((alpha_P-1)/n) and the free ribosome fraction as y ~ 1/(1 + sum M_i/K_i).
Then, with u_i = 1 - theta_i and v_i = 1 - rho_i,

    b_i = gamma_i = 1 - (eta/n + u_i)*(1 - alpha_P) - v_i,
    a_i + b_i = delta_i = (eta/n + u_i)*(alpha_P + alpha_V - 1)
                            + v_i*(beta_P + beta_V - 1) - kd_i - kl_i.

gamma_i spans [-1, 1] for alpha_P = 0, so the ribosome pool is what makes
negative genome-concentration exponents possible at all; the transcription pool
alone is bounded below by alpha_P.  The pool terms of delta_i are one-sided
(they all have the same sign), so the *spread* of delta_i has to come from
turnover - which is why the measured kd_i matters.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

LIVER_V = np.array([775.0, 1677.0, 1514.0, 2887.0])   # fL
LIVER_P = np.array([1.0, 1.0, 2.0, 2.0])
LIVER_NAMES = ("small 2n", "large 2n", "small 4n", "large 4n")
V0 = 775.0
P0 = 1.0

GROUPS = ("histone", "ribosome", "mitoribosome", "mitochondrion", "other")

# Ratio of the two size contrasts.  An additive model y = a*lv + b*lp forces
# the size response at 4n to be exactly this much smaller than at 2n, and to be
# perfectly correlated with it.  The liver data violate both, so the size x
# ploidy interaction is a target of the fit.
R_SIZE_4N = float(np.log2(LIVER_V[3] / LIVER_V[2]) / np.log2(LIVER_V[1] / LIVER_V[0]))

# Turnover elasticity with volume, measured in human RPE-1 (turnover_prior.py).
# The Cell Reports 2026 pulse-SILAC experiment reports T50 in a small line
# (1541 fL, doubling 19 h) and a large line (3342 fL, doubling 25 h); the
# degradation rate is ln2/T50 - mu and the elasticity is its log2 ratio over
# the log2 volume ratio.  Both locations are held fixed, not fitted.
#
# mRNA: 2497 genes, mean -0.119, median -0.113.  The spread is at the edge of
# measurability.  The robust spread of the published mean is 0.434, its ordinary
# spread 0.510, and the paired-replicate error of that mean is 0.498 - larger
# than the robust spread and only just below the ordinary one.  The replicate
# correlation is 0.044, so the reliability of one measurement is 4.4% and of the
# published mean 2r/(1+r) = 8.4%.  Two standard routes then disagree: Spearman-
# Brown gives 0.434*sqrt(0.084) = 0.126, variance subtraction gives
# sqrt(0.510^2 - 0.498^2) = 0.111.  KD_SD is the second, the direct estimator.
# Unlike the locations, kd_sd is fitted.  The half-life measurement cannot pin
# it, but a second and independent handle exists: the mRNA volume slope carries
# -kd, so the covariance of the measured slope with the measured elasticity is
# minus the true variance of the elasticity.  Over 2421 genes that covariance is
# -0.0444, implying a spread of 0.211 that is free of replicate error entirely.
# The fit has to land inside the interval [0.111, 0.211] those two measurements
# span, which is why kd_sd is a fitted parameter and not a prior.
#
# protein: only 131 of 2018 proteins have a T50 short enough to resolve a
# degradation rate at all, because k_deg = ln2/T50 - mu is a difference of two
# nearly equal numbers.  Their mean is +0.030 +- 0.056, i.e. zero, which is the
# paper's own conclusion that turnover is mostly stable across cell size.  Their
# robust spread is 0.516, the error of the published mean 0.473 and the
# replicate reliability 0.298 (0.460 for the mean), so the deconvolved spread is
# 0.349 by Spearman-Brown and 0.428 by variance subtraction, and the covariance
# of the protein volume slope with the elasticity gives a third estimate of
# 0.304.  kl_sd is fitted as well, and what bounds it is the liver's own
# deconvolved protein size-slope spread of 0.3043: that variance of 0.0926 has
# to hold the mRNA degradation spread, the protein degradation spread and the
# machinery channel together, so an independent kl spread of 0.304 would take
# the whole budget before anything else had taken any of it.  The two channels
# are not independent, though.  Both turnover elasticities enter a and delta
# with the same sign, and the liver's delta spread is 0.245, so the two channels
# have to compensate: the variance of delta is
#
#     var(d) = var(M_d) + sd(kd)^2 + sd(kl)^2 + 2 cov(kd, kl)
#              - 2 cov(M_d, kd) - 2 cov(M_d, kl),
#
# and a negative cov(kd, kl) is what pays for sd(kl)^2.  rho_kl_kd is that
# correlation and is fitted; kl is drawn around the same standard normal that
# generates kd.  The measurement cannot pin it: over the 75 genes that carry both
# elasticities the correlation is +0.059 (p 0.61), which de-attenuates to
# +0.303 +- 0.599, so the liver's budget is what asks for a negative value.  The
# RPE-1 covariances are the other handle, and they are what the kl_sd walk is
# held to: the mRNA side is reproduced by cov(mslope, kd) = -0.0444 +- 0.0043
# being -sd(kd)^2, and the protein side by
#
#     cov(-kd, a) = (mRNA degradation share of a) * var(a),
#
# because the measurement error of kd is independent of the slope.
KD_MEAN = -0.119
KD_SD = 0.111
KL_MEAN = 0.030
KL_SD = 0.0

# Spread of log expression across genes, measured in the yeast dataset of the
# 2024 paper (data/l24_yeast_protein_vs_mrna.csv, Average_TPM_value, N = 3483):
# sd(ln TPM) = 1.194.  The translational demand weights are drawn with this
# spread; the value is measured, not fitted.
SD_LN_TPM = 1.194


@dataclass
class Params:
    # --- transcription machinery pool -------------------------------
    chi: float = 2.0           # promoters per machinery unit at reference
    n: float = 2.0             # fixed by the two-state promoter scheme
    alpha_V: float = 0.7       # E_tot ~ V^alpha_V
    alpha_P: float = 0.0       # E_tot ~ P^alpha_P
    alpha_g: float = 0.0       # E_tot ~ growth^alpha_g
    mu_lnw: dict = field(default_factory=dict)
    sd_lnw: float = 1.2        # spread of promoter thresholds
    sd_lnw_group: dict = field(default_factory=dict)  # per-class multiplier of sd_lnw
    eta: float = 0.0            # initiation rate while ON ~ free machinery^eta
    sd_xi: float = 0.0         # spread of the per-gene growth elasticity of initiation
    # --- ribosome pool ----------------------------------------------
    psi: float = 3.0           # total ribosome demand / pool at reference
    beta_V: float = 0.7        # R_tot ~ V^beta_V
    beta_P: float = 0.0        # R_tot ~ P^beta_P
    beta_g: float = 0.0        # R_tot ~ growth^beta_g
    sd_lnk: float = 1.0        # spread of ribosome affinity thresholds
    rho_wk: float = 0.0        # correlation of promoter and ribosome thresholds
    kappa: float = 0.0         # self-competition of a gene's mRNAs for ribosomes
    # --- turnover elasticity ---------------------------------------
    kd_mean: float = KD_MEAN   # mRNA, fixed from Cell Reports 2026
    kd_sd: float = KD_SD
    kl_mean: float = KL_MEAN   # protein, fixed from Cell Reports 2026
    kl_sd: float = KL_SD
    rho_kl_kd: float = 0.0     # correlation of kl with kd, the two turnover channels
    # --- expression spread -----------------------------------------
    sd_lndemand: float = SD_LN_TPM
    sd_k: float = 0.0         # spread of the genome-titration exponent
    dil_c: float = 0.0        # joint volume x ploidy dilution of the chromatin class


@dataclass
class Genes:
    """Per-gene parameters of one synthetic proteome."""

    group: np.ndarray
    lnw: np.ndarray      # promoter threshold, ln(w_i/E0)
    lnk: np.ndarray      # ribosome threshold, ln(K_i/R0)
    demand: np.ndarray   # relative translational demand, sums to 1
    kd: np.ndarray       # mRNA degradation elasticity
    kl: np.ndarray       # protein degradation elasticity
    dna: np.ndarray      # chromatin proteins titrated by the genome
    k: np.ndarray        # genome-titration exponent of a chromatin protein
    xi: np.ndarray       # per-gene growth elasticity of the initiation rate

    @property
    def n(self) -> int:
        return self.group.size


def group_sd(par: "Params", name: str) -> float:
    """Promoter-threshold spread of one functional class."""
    return par.sd_lnw * par.sd_lnw_group.get(name, 1.0)


def draw_genes(par: Params, group: np.ndarray, rng: np.random.Generator) -> Genes:
    g = np.asarray(group)
    dna = g == "histone"
    lnw = np.empty(g.size)
    z0 = rng.normal(0.0, 1.0, g.size)
    for name in GROUPS:
        m = g == name
        if not m.any():
            continue
        mu = par.mu_lnw.get(name, par.mu_lnw.get("other", 0.0))
        lnw[m] = mu + group_sd(par, name) * z0[m]
    z1 = rng.normal(0.0, 1.0, g.size)
    lnk = par.sd_lnk * (par.rho_wk * z0 + np.sqrt(1.0 - par.rho_wk**2) * z1)
    d = np.exp(rng.normal(0.0, par.sd_lndemand, g.size))
    demand = d / d.sum()
    z3 = rng.normal(0.0, 1.0, g.size)
    kd = par.kd_mean + par.kd_sd * z3
    z4 = rng.normal(0.0, 1.0, g.size)
    kl = par.kl_mean + par.kl_sd * (par.rho_kl_kd * z3
                                    + np.sqrt(1.0 - par.rho_kl_kd**2) * z4)
    xi = rng.normal(0.0, 1.0, g.size) * par.sd_xi
    k = 1.0 + par.sd_k * rng.normal(0.0, 1.0, g.size)
    return Genes(group=g, lnw=lnw, lnk=lnk, demand=demand, kd=kd, kl=kl,
                 dna=dna, k=k, xi=xi)


# ---------------------------------------------------------------------------
# steady state
# ---------------------------------------------------------------------------


def _theta(x: float, lnw: np.ndarray, n: float) -> np.ndarray:
    """Duty cycle of every promoter for a given free-machinery level x."""
    w = np.exp(n * (np.log(x) - lnw))
    return w / (1.0 + w)


def _solve_machinery(par: Params, g: Genes, rhs: float, s: float) -> float:
    """Solve x + chi*s*mean(theta(x)) = rhs for x in (0, rhs].

    Only genes that draw on the pool are counted; chromatin proteins are
    titrated by the genome and never bind the transcription machinery.
    """
    free = ~g.dna
    lo, hi = rhs * 1e-9, rhs
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        th = _theta(mid, g.lnw, par.n)
        if mid + par.chi * s * th[free].mean() > rhs:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _self_sequestration(demand: np.ndarray, kappa: float) -> np.ndarray:
    """Ribosomes held by a gene's own mRNAs, in units of an average gene's demand.

    A gene's mRNAs do not sit in an infinite bath: they draw on the same pool
    as every other message, so a gene that makes a lot of mRNA lowers the
    ribosome concentration its own messages see.  kappa is the strength of that
    self-competition; kappa = 0 recovers the independent-threshold model.
    """
    if kappa <= 0.0:
        return np.zeros_like(demand)
    scale = float(demand[demand > 0.0].mean())
    return kappa * demand / scale


def _solve_ribosome(demand: np.ndarray, lnk: np.ndarray, rhs: float,
                    kappa: float = 0.0) -> float:
    """Solve y + sum_i M_i*y/(y+K_i+S_i) = rhs for y in (0, rhs]."""
    K = np.exp(lnk) + _self_sequestration(demand, kappa)
    lo, hi = rhs * 1e-11, rhs
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid + float(np.sum(demand * mid / (mid + K))) > rhs:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _rho(y: float, demand: np.ndarray, lnk: np.ndarray, kappa: float = 0.0) -> np.ndarray:
    """Fraction of each gene's mRNAs that is being translated."""
    return y / (y + np.exp(lnk) + _self_sequestration(demand, kappa))


def reference_state(par: Params, g: Genes) -> dict:
    """Steady state at the reference condition v_tilde = 1, s = 1."""
    x = _solve_machinery(par, g, 1.0, 1.0)
    th0 = _theta(x, g.lnw, par.n)
    return {"x0": x, "theta0": th0}


def steady(par: Params, g: Genes, v_tilde: float, s: float, ref: dict,
           growth: float = 1.0, varrho_m: float = 0.0,
           varrho_p: float = 0.0) -> dict:
    """Steady state at relative size v_tilde, relative ploidy s and growth rate `growth`.

    growth is the mTORC1-dependent growth rate (protein synthesis per unit
    volume), held at 1 in every experiment where it is not manipulated.  It
    enters through the two pool sizes and through the gene's own initiation
    elasticity xi_i, and it has no effect on the genome-titrated class at all -
    which is what Zatulovskiy et al. 2022 report for histones and other
    chromatin components.

    Without xi the growth response of every gene would be an exact linear
    function of its size response, because both are built from the same two
    channel variables u_i and v_i; the measured correlation between the two is
    only 0.46, so a gene-specific mTORC1 sensitivity is required.  xi_i is zero
    at growth = 1, so it cannot touch any experiment where growth is not
    manipulated.

    varrho_m and varrho_p are the dilution-to-degradation rate ratios at the reference
    condition, for mRNA and protein.  The concentration steady state of a
    growing cell is production over volume times *total* turnover, so

        m_tilde_i = init s theta_i / (v_tilde (delta0_i v_tilde^kd_i + mu))
        p_tilde_i = init s theta_i rho_i / (v_tilde (delta0_i v_tilde^kd_i + mu)
                                      (Lambda0_i v_tilde^kl_i + mu) / Lambda0_i)

    and turn = (v_tilde^k + growth varrho)/(1 + varrho) puts that in the model's units, where
    turn = 1 at the reference condition.  Both default to zero, which is the
    mu -> 0 limit: exact for the quiescent hepatocyte the model is calibrated
    on, and the convention every delivered prediction uses.  dilution.py
    evaluates the term with the measured RPE-1 half-lives.

    The varrho > 0 branch is the steady state of a cell that grows at rate mu, where
    the amount itself grows at mu and the concentration is production over
    volume times total turnover.  The integrator in dynamics.py solves the
    fixed-volume problem, where the amounts relax to production over
    degradation alone, so it reproduces the varrho = 0 branch and only that one.
    """
    rhs = v_tilde ** par.alpha_V * s ** par.alpha_P * growth ** par.alpha_g
    x = _solve_machinery(par, g, rhs, s)
    theta = _theta(x, g.lnw, par.n)
    # initiation rate of an ON promoter scales with the free machinery, and with
    # the growth rate through the gene's own mTORC1 elasticity xi_i
    init = (x / ref["x0"]) ** par.eta * growth ** g.xi

    turn_m = (v_tilde ** g.kd + growth * varrho_m) / (1.0 + varrho_m)
    turn_p = (v_tilde ** g.kl + growth * varrho_p) / (1.0 + varrho_p)
    M = par.psi * g.demand * init * (s * theta) / (ref["theta0"] * turn_m)
    M = np.where(g.dna, 0.0, M)
    rhs_r = v_tilde ** par.beta_V * s ** par.beta_P * growth ** par.beta_g
    y = _solve_ribosome(M, g.lnk, rhs_r, par.kappa)
    rho = _rho(y, M, g.lnk, par.kappa)

    p_tilde = init * s * theta * rho / (v_tilde * turn_m * turn_p)
    p_tilde = np.where(g.dna, (s / v_tilde) ** g.k * (s * v_tilde) ** (-par.dil_c), p_tilde)
    # mRNA concentration, the quantity the RPE-1 mRNA size slope measures
    m_tilde = init * s * theta / (v_tilde * turn_m)
    m_tilde = np.where(g.dna, np.nan, m_tilde)
    return {"x": x, "theta": theta, "y": y, "rho": rho, "M": M, "p_tilde": p_tilde,
            "m_tilde": m_tilde, "init": init, "turn_m": turn_m, "turn_p": turn_p}


def log2c_matrix(par: Params, g: Genes) -> np.ndarray:
    """Noise-free log2 relative concentration in the four liver conditions."""
    ref = reference_state(par, g)
    out = np.empty((g.n, 4))
    for j, (v_tilde, s) in enumerate(zip(LIVER_V / V0, LIVER_P / P0)):
        out[:, j] = np.log2(steady(par, g, v_tilde, s, ref)["p_tilde"])
    out -= out[:, :1]
    return out


# ---------------------------------------------------------------------------
# the paper's estimator, applied to model output
# ---------------------------------------------------------------------------


def design_matrix() -> tuple[np.ndarray, list[str]]:
    lv = np.log2(LIVER_V / V0)
    lp = np.log2(LIVER_P / P0)
    return np.column_stack([lv, lp]), list(LIVER_NAMES)


def exponents(log2c: np.ndarray) -> dict:
    """Fit a_size and b_ploidy exactly as genome_dilution.src.gd.slopes does."""
    X, _ = design_matrix()
    Y = np.asarray(log2c, dtype=float)
    beta, *_ = np.linalg.lstsq(X, Y.T, rcond=None)
    resid = Y - (X @ beta).T
    ss_tot = np.nansum((Y - Y.mean(axis=1, keepdims=True)) ** 2, axis=1)
    ss_res = np.nansum(resid**2, axis=1)
    return {
        "a": beta[0],
        "b": beta[1],
        "gamma": beta[1],
        "delta": beta[0] + beta[1],
        "resid_rms": np.sqrt(ss_res / 4.0),
        "r2": 1.0 - ss_res / np.where(ss_tot > 0, ss_tot, np.nan),
    }


def simulate(par: Params, g: Genes) -> dict:
    Y = log2c_matrix(par, g)
    e = exponents(Y)
    e["log2c"] = Y
    return e


# ---------------------------------------------------------------------------
# measurement noise, reproducing the contrast-chain structure of the experiment
# ---------------------------------------------------------------------------


def add_measurement_noise(
    log2c: np.ndarray, tau: np.ndarray | float, nu: np.ndarray | float,
    rng: np.random.Generator, eps: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> np.ndarray:
    """Re-derive the four group means from four noisy contrasts.

    The experiment does not measure the four group means; it measures four
    log2 ratios between four sorted cell populations and chains them:

        large 2n = C1,  small 4n = C3,  large 4n = C3 + C2

    Two errors enter.  Each population mean carries its own error tau, and
    because the small 2n population is the denominator of three of the four
    contrasts that error is shared:

        C1 error  a2 - a1 + nu1
        C2 error  a4 - a3 + nu2
        C3 error  a3 - a1 + nu3

    with a1..a4 the population errors and nu1..nu3 the per-contrast errors.
    eps, when supplied, holds seven standard normal draws per gene in that
    order.  tau may be one value per gene because the liver proteins fall into
    two measurement-quality tiers; see targets.noise_model.

    scale, when supplied, is a per-gene multiplier of all seven draws.  A gene
    that is badly measured is badly measured in every contrast, so the heavy
    tail of proteomics error sits at the level of the gene, not of the
    individual contrast; targets.noise_tail measures it from replicate
    differences.  The multiplier is normalised to unit mean square so that the
    second moments - which are what the noise model is calibrated on - are
    untouched.
    """
    n = log2c.shape[0]
    if eps is None:
        eps = rng.normal(0.0, 1.0, size=(n, 7))
    if scale is not None:
        scale = np.asarray(scale, dtype=float)
        eps = eps * (scale / np.sqrt(np.mean(scale ** 2))).reshape(-1, 1)
    a = eps[:, 0:4] * np.asarray(tau, dtype=float).reshape(-1, 1)
    v = eps[:, 4:7] * np.asarray(nu, dtype=float).reshape(-1, 1)
    c1 = log2c[:, 1] + (a[:, 1] - a[:, 0]) + v[:, 0]
    c2 = (log2c[:, 3] - log2c[:, 2]) + (a[:, 3] - a[:, 2]) + v[:, 1]
    c3 = log2c[:, 2] + (a[:, 2] - a[:, 0]) + v[:, 2]
    out = np.zeros_like(log2c)
    out[:, 1] = c1
    out[:, 2] = c3
    out[:, 3] = c3 + c2
    return out


def simulate_observed(
    par: Params, g: Genes, tau: float, nu: float, rng: np.random.Generator
) -> dict:
    Y = log2c_matrix(par, g)
    Yn = add_measurement_noise(Y, tau, nu, rng)
    e = exponents(Yn)
    e["log2c_clean"] = Y
    e["log2c"] = Yn
    return e


def copy_params(par: Params, **kw) -> Params:
    return replace(par, **kw)


# ---------------------------------------------------------------------------
# closed-form local exponents
# ---------------------------------------------------------------------------


def analytic_exponents(par: Params, g: Genes, v_tilde: float = 1.0, s: float = 1.0,
                       growth: float = 1.0) -> dict:
    """Local partial derivatives of log p_tilde_i at (v_tilde, s, growth), and the pool responses.

    With kappa = 0 the two pool constraints differentiate in closed form, with
    Phi the bound-to-free machinery ratio,

        dln x/dln s|_v = [alpha_P + (alpha_P-1)*Phi] / (1 + chi*s*<theta>_x)
        dln x/dln v_tilde|_s = alpha_V*(1 + Phi)              / (1 + chi*s*<theta>_x)
        dln x/dln g    = alpha_g*(1 + Phi)              / (1 + chi*s*<theta>_x)

        dln y/dln s|_v = [beta_P*rhs_r - sum M_j rho_j (1 + (eta+n u_j) X_s)] / D
        dln y/dln v_tilde|_s = [beta_V*rhs_r - sum M_j rho_j ((eta+n u_j) X_v - kd_j)] / D
        dln y/dln g    = [beta_g*rhs_r - sum M_j rho_j (eta+n u_j) X_g] / D
        D = y + sum M_j rho_j v_j

    and therefore

        gamma_i = dln p_tilde_i/dln s|_v = 1 + (eta + n u_i) X_s + v_i Y_s
        delta_i = dln p_tilde_i/dln v_tilde|_G = (eta + n u_i)(X_s + X_v) + v_i (Y_s + Y_v)
                                     - kd_i - kl_i
        gexp_i  = dln p_tilde_i/dln g    = (eta + n u_i) X_g + v_i Y_g + xi_i

    The eta term is the initiation rate of an ON promoter, which scales with the
    free machinery; eta = 0 recovers the model in which only the duty cycle
    responds.

    Growth enters through the pool sizes, so the machinery response to growth is
    proportional to its response to volume, X_g = (alpha_g/alpha_V) X_v.  That
    proportionality is why a pure growth-rate manipulation - rapamycin -
    remodels the proteome in the same direction as a size increase
    (Zatulovskiy et al. 2022).  The gene-specific part xi_i is what keeps the two
    responses from being the same response: with xi = 0 the correlation between
    them is 1 in the noise-free model, against 0.46 measured.

    The sign of the machinery contribution to delta_i is set by the loading
    Phi, not by alpha_V + alpha_P alone, so delta_i is *not* one-sided.

    Self-competition (kappa > 0) makes rho_i depend on the gene's own demand,
    which couples the two constraints, so the pool responses and the exponents
    are obtained by central differences of the steady state instead.
    """
    ref = reference_state(par, g)
    st = steady(par, g, v_tilde, s, ref, growth)
    x, theta, y, rho, M = st["x"], st["theta"], st["y"], st["rho"], st["M"]
    free = ~g.dna
    u = 1.0 - theta
    vr = 1.0 - rho

    if par.kappa > 0.0:
        h = 1e-5
        def _logc(vv, ss, gg):
            return np.log(steady(par, g, vv, ss, ref, gg)["p_tilde"])
        def _logxy(vv, ss, gg):
            q = steady(par, g, vv, ss, ref, gg)
            return np.log(q["x"]), np.log(q["y"])
        lc_v = (_logc(v_tilde * np.exp(h), s, growth)
                - _logc(v_tilde * np.exp(-h), s, growth)) / (2.0 * h)
        lc_s = (_logc(v_tilde, s * np.exp(h), growth)
                - _logc(v_tilde, s * np.exp(-h), growth)) / (2.0 * h)
        lc_g = (_logc(v_tilde, s, growth * np.exp(h))
                - _logc(v_tilde, s, growth * np.exp(-h))) / (2.0 * h)
        lx_v = (_logxy(v_tilde * np.exp(h), s, growth)[0]
                - _logxy(v_tilde * np.exp(-h), s, growth)[0]) / (2.0 * h)
        lx_s = (_logxy(v_tilde, s * np.exp(h), growth)[0]
                - _logxy(v_tilde, s * np.exp(-h), growth)[0]) / (2.0 * h)
        lx_g = (_logxy(v_tilde, s, growth * np.exp(h))[0]
                - _logxy(v_tilde, s, growth * np.exp(-h))[0]) / (2.0 * h)
        ly_v = (_logxy(v_tilde * np.exp(h), s, growth)[1]
                - _logxy(v_tilde * np.exp(-h), s, growth)[1]) / (2.0 * h)
        ly_s = (_logxy(v_tilde, s * np.exp(h), growth)[1]
                - _logxy(v_tilde, s * np.exp(-h), growth)[1]) / (2.0 * h)
        ly_g = (_logxy(v_tilde, s, growth * np.exp(h))[1]
                - _logxy(v_tilde, s, growth * np.exp(-h))[1]) / (2.0 * h)
        delta = np.where(g.dna, -2.0 * par.dil_c, lc_v + lc_s)
        gamma = np.where(g.dna, g.k - par.dil_c, lc_s)
        return {"gamma": gamma, "delta": delta, "a": delta - gamma,
                "gexp": np.where(g.dna, 0.0, lc_g),
                "X_s": lx_s, "X_v": lx_v, "X_g": lx_g,
                "Y_s": ly_s, "Y_v": ly_v, "Y_g": ly_g,
                "Phi": par.chi * s * float(theta[free].mean()) / x,
                "Psi_r": float(np.sum(M * rho)) / y,
                "theta": theta, "rho": rho}

    theta_x = float(np.mean((par.n * u * theta / x)[free]))
    bound = par.chi * s * float(theta[free].mean())
    Phi = bound / x
    denom = 1.0 + par.chi * s * theta_x
    X_s = (par.alpha_P + (par.alpha_P - 1.0) * Phi) / denom
    X_v = par.alpha_V * (1.0 + Phi) / denom
    X_g = par.alpha_g * (1.0 + Phi) / denom

    rhs_r = v_tilde ** par.beta_V * s ** par.beta_P * growth ** par.beta_g
    D = y + float(np.sum(M * rho * vr))
    load_s = float(np.sum(M * rho * (1.0 + (par.eta + par.n * u) * X_s)))
    load_v = float(np.sum(M * rho * ((par.eta + par.n * u) * X_v - g.kd)))
    load_g = float(np.sum(M * rho * ((par.eta + par.n * u) * X_g + g.xi)))
    Y_s = (par.beta_P * rhs_r - load_s) / D
    Y_v = (par.beta_V * rhs_r - load_v) / D
    Y_g = (par.beta_g * rhs_r - load_g) / D

    gamma = 1.0 + (par.eta + par.n * u) * X_s + vr * Y_s
    delta = (par.eta + par.n * u) * (X_s + X_v) + vr * (Y_s + Y_v) - g.kd - g.kl
    gexp = (par.eta + par.n * u) * X_g + vr * Y_g + g.xi
    gamma = np.where(g.dna, g.k - par.dil_c, gamma)
    delta = np.where(g.dna, -2.0 * par.dil_c, delta)
    gexp = np.where(g.dna, 0.0, gexp)
    a = delta - gamma
    return {
        "gamma": gamma,
        "delta": delta,
        "a": a,
        "gexp": gexp,
        "X_s": X_s,
        "X_v": X_v,
        "X_g": X_g,
        "Y_s": Y_s,
        "Y_v": Y_v,
        "Y_g": Y_g,
        "Phi": Phi,
        "Psi_r": float(np.sum(M * rho)) / y,
        "theta": theta,
        "rho": rho,
    }

