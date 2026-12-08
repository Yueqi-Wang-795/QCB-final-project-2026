"""ODE version of the two-pool model, in real time and molecule units.

The steady-state solver in gdm.py is what the liver 2x2 comparison needs, but
the model is a dynamical system and several of the published datasets are
time-resolved.  Here the same model is integrated:

    dm_i/dt = k_i * P * theta_i(E) * (E/E_0)^eta - delta_i(V) * m_i
    dp_i/dt = Lam_i * m_i * rho_i(R)             - lambda_i(V) * p_i
    dV/dt   = mu(t) * V

with the two pools slaved to the instantaneous state because their relaxation
(milliseconds to minutes) is fast compared with the cell cycle.  Rates use the
half-lives measured in human RPE-1 (Cell Reports 2026): mRNA T50 = 4.75 h,
protein T50 = 21.3 h, so delta_0 = 0.146 /h and lambda_0 = 0.0325 /h.

Turnover rates carry the volume elasticity measured in turnover_prior.py,
delta_i = delta_0 * (V/V_0)^kd_i and lambda_i = lambda_0 * (V/V_0)^kl_i, so the
time course is not a free fit: the only thing the integrator adds is the
trajectory of V(t).

Three published observations are checked here.

1. Growth-rate independence.  Lanz et al. show that proteome remodeling is
   driven by cell size and not by growth rate.  In this model mu(t) enters only
   through dV/dt, so at fixed V(t) the proteome is exactly independent of mu.
   That is a structural prediction, not a fit.
2. The Cell Reports 2026 time course, where CCND1 manipulation moves the cells
   from 2655 fL to 1541 fL (small line) or 3342 fL (large line) over five days.
3. Burst kinetics.  The two-state promoter with k_on = a_i*E and k_off = q_i/E
   predicts ON ~ E, OFF ~ 1/E and therefore ON*OFF independent of size, which
   is what the measured exponents (ON ~ V_n^0.56, OFF ~ V_n^-0.50) say.

The integrator solves the fixed-volume problem: the amounts relax to production
over degradation alone, so its fixed point is the varrho_m = varrho_p = 0 branch of
gdm.steady and nothing else.  The varrho > 0 branch of gdm.steady is the steady
state of a cell that grows at rate mu, where the amount itself grows at mu and
never reaches a fixed point of these equations; dilution.py evaluates that
branch with the measured half-lives.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

import gdm
from gdm import Genes, Params

T50_MRNA_H = 4.75
T50_PROT_H = 21.3
# Deconvolved log spread of the half-lives in the same experiment.  The raw log
# spread is 0.475 (mRNA, N=2536) and 0.328 (protein, N=2018) with replicate
# reliabilities 0.732 and 0.838, so the true spreads are 0.406 and 0.300.  With
# one half-life for every gene the lag of a volume ramp is identical for every
# gene, which makes the delivered response a constant multiple of the steady
# state; the measured spread is what makes the shortfall gene-specific.
SD_LN_T50_MRNA = 0.406
SD_LN_T50_PROT = 0.300
DELTA0 = float(np.log(2.0) / T50_MRNA_H)
LAMBDA0 = float(np.log(2.0) / T50_PROT_H)

V_REF_FL = 2655.0   # Cell Reports 2026 day-0 volume


def draw_half_lives(n: int, rng, sd_ln_mrna: float = SD_LN_T50_MRNA,
                    sd_ln_prot: float = SD_LN_T50_PROT):
    """Per-gene half-lives drawn from the measured RPE-1 distribution."""
    return (T50_MRNA_H * np.exp(sd_ln_mrna * rng.normal(size=n)),
            T50_PROT_H * np.exp(sd_ln_prot * rng.normal(size=n)))


@dataclass
class Rates:
    k: np.ndarray      # transcripts per hour per ON promoter per ploidy unit
    lam: np.ndarray    # proteins per hour per mRNA at full ribosome occupancy
    delta0: np.ndarray
    lambda0: np.ndarray


def build_rates(par: Params, g: Genes, m_ref: np.ndarray, p_ref: np.ndarray,
                t50_mrna=None, t50_prot=None) -> Rates:
    """Choose production rates so that (V_0, P_0) is the reference steady state."""
    ref = gdm.reference_state(par, g)
    theta0 = ref["theta0"]
    st = gdm.steady(par, g, 1.0, 1.0, ref)
    rho0 = st["rho"]
    delta0 = (np.full(g.n, DELTA0) if t50_mrna is None
              else np.log(2.0) / np.asarray(t50_mrna, float))
    lambda0 = (np.full(g.n, LAMBDA0) if t50_prot is None
               else np.log(2.0) / np.asarray(t50_prot, float))
    k = delta0 * m_ref / theta0
    lam = lambda0 * p_ref / (m_ref * rho0)
    return Rates(k=k, lam=lam, delta0=delta0, lambda0=lambda0)


def reference_rates(par: Params, g: Genes, t50_mrna=None, t50_prot=None) -> Rates:
    """Rates that make the reference condition (v_tilde = s = growth = 1) a steady state.

    The ribosome demand of gene i in the reference steady state is psi*demand_i,
    so with m_ref = 1 the translation rate is lam_i = psi*demand_i and the
    reference protein amount is lam_i*rho0_i/lambda_0.  Choosing the rates this
    way rather than passing arbitrary molecule numbers is what makes the
    integrated steady state carry the same ribosome demand as gdm.steady, and it
    holds for any per-gene lambda_0 because p_ref carries the same factor.

    The two do not agree gene by gene in absolute terms, and cannot: gdm.steady
    carries no per-gene production rate, so its p_tilde_i is relative to gene i's own
    reference, while the integrator carries molecules.  The constant between
    them is psi*demand_i/(lambda_0*theta0_i), and what ode_test checks is that
    it does not depend on the condition.
    """
    ref = gdm.reference_state(par, g)
    st = gdm.steady(par, g, 1.0, 1.0, ref, 1.0)
    m_ref = np.ones(g.n)
    lambda0 = (np.full(g.n, LAMBDA0) if t50_prot is None
               else np.log(2.0) / np.asarray(t50_prot, float))
    p_ref = par.psi * g.demand * st["rho"] / lambda0
    p_ref = np.where(g.dna, 1.0, p_ref)
    return build_rates(par, g, m_ref, p_ref, t50_mrna, t50_prot)


def _pools(par: Params, g: Genes, v_tilde: float, s: float, m: np.ndarray, ref: dict,
           rates: Rates, growth: float = 1.0):
    """Slaved pool state and the resulting production rates."""
    rhs = v_tilde ** par.alpha_V * s ** par.alpha_P * growth ** par.alpha_g
    x = gdm._solve_machinery(par, g, rhs, s)
    theta = gdm._theta(x, g.lnw, par.n)
    init = (x / ref["x0"]) ** par.eta * growth ** g.xi
    # Ribosome demand in pool units.  With reference_rates, lam_i = psi*demand_i
    # and m_i = s*theta_i*init_i/(theta0_i*v_tilde^kd_i), so lam_i*m_i is exactly the
    # demand gdm.steady uses - no renormalisation is needed or allowed, because
    # the total demand has to be free to change with v_tilde if the ribosome pool is
    # to be loaded at all.
    M = np.where(g.dna, 0.0, rates.lam * m)
    rhs_r = v_tilde ** par.beta_V * s ** par.beta_P * growth ** par.beta_g
    y = gdm._solve_ribosome(M, g.lnk, rhs_r, par.kappa)
    rho = gdm._rho(y, M, g.lnk, par.kappa)
    return theta, rho, x, y, init


def integrate(
    par: Params,
    g: Genes,
    rates: Rates,
    v_of_t,
    s_of_t,
    t_end: float,
    n_out: int = 200,
    m0: np.ndarray | None = None,
    p0: np.ndarray | None = None,
    growth: float = 1.0,
    v0: float = 1.0,
    s0: float = 1.0,
    method: str = "RK45",
    rtol: float = 1e-6,
    atol: float = 1e-8,
):
    """Integrate the ODE system and return concentrations on a time grid.

    V(t) and P(t) are prescribed, so mu(t) never appears: the growth rate only
    determines how fast V(t) moves, never the proteome at a given V.  The mTORC1
    channel is the separate constant `growth`, which rescales the two pools.

    Chromatin proteins are not integrated: their concentration is an algebraic
    function of the genome concentration, p_tilde_i = (s/v_tilde)^k_i (s v_tilde)^(-g), so
    p_i(t) = s(t)^(k_i - g) v_tilde(t)^(1 - k_i - g) and p_tilde_i = p_i / V follows
    directly, with g the class's dilution along the joint volume x ploidy axis.

    Without m0/p0 the initial condition is the steady state at (v0, s0).
    """
    free = np.flatnonzero(~g.dna)
    Nf = free.size
    gf = gdm.Genes(group=g.group[free], lnw=g.lnw[free], lnk=g.lnk[free],
                   demand=g.demand[free],
                   kd=g.kd[free], kl=g.kl[free], dna=np.zeros(Nf, bool),
                   k=g.k[free], xi=g.xi[free])
    rf = Rates(k=rates.k[free], lam=rates.lam[free],
               delta0=rates.delta0[free], lambda0=rates.lambda0[free])
    ref = gdm.reference_state(par, gf)
    if m0 is None or p0 is None:
        # m depends only on the machinery pool, which depends only on (v_tilde, s,
        # growth), so the first call already gives the exact steady-state m; rho
        # depends on the ribosome demand, which depends on m, so it needs a
        # second call with that m rather than with a placeholder.
        th, _, _, _, init = _pools(par, gf, v0, s0, np.ones(Nf), ref, rf, growth)
        m0 = rf.k * s0 * th * init * v0 ** (-gf.kd) / rf.delta0
        _, rh, _, _, _ = _pools(par, gf, v0, s0, m0, ref, rf, growth)
        p0 = rf.lam * m0 * rh / (rf.lambda0 * v0 ** gf.kl)
    y0 = np.concatenate([m0, p0])

    def rhs(t, y):
        m = y[:Nf]
        p = y[Nf:]
        v_tilde = float(v_of_t(t))
        s = float(s_of_t(t))
        theta, rho, _, _, init = _pools(par, gf, v_tilde, s, m, ref, rf, growth)
        delta = rf.delta0 * v_tilde ** gf.kd
        lam = rf.lambda0 * v_tilde ** gf.kl
        dm = rf.k * s * theta * init - delta * m
        dp = rf.lam * m * rho - lam * p
        return np.concatenate([dm, dp])

    t_eval = np.linspace(0.0, t_end, n_out)
    # The rates are 0.03-0.15 /h, so the system is not stiff on any time scale
    # that matters here; an explicit method avoids a dense numerical Jacobian
    # over thousands of genes, which is what makes the full proteome tractable.
    sol = solve_ivp(rhs, (0.0, t_end), y0, method=method, t_eval=t_eval,
                    rtol=rtol, atol=atol)
    V = np.array([float(v_of_t(t)) for t in sol.t])
    S = np.array([float(s_of_t(t)) for t in sol.t])
    m = np.full((g.n, sol.t.size), np.nan)
    p = np.full((g.n, sol.t.size), np.nan)
    m[free] = sol.y[:Nf]
    p[free] = sol.y[Nf:]
    # chromatin proteins: the concentration law p_tilde = (s/v_tilde)^k_i (s v_tilde)^(-g) is
    # algebraic, so the amount is p = p_tilde * v_tilde = s^(k_i - g) v_tilde^(1 - k_i - g).  The
    # v_tilde^(1 - k_i) factor is what makes the class's volume exponent -k_i rather
    # than -1; without it the integrator disagrees with gdm.steady by
    # (1 - k_i) log2 v_tilde for every gene away from pure titration.
    kd = g.k[g.dna] - par.dil_c
    kv = 1.0 - g.k[g.dna] - par.dil_c
    p[g.dna] = S[None, :] ** kd[:, None] * V[None, :] ** kv[:, None]
    m[g.dna] = np.nan
    return {"t": sol.t, "V": V, "S": S, "m": m, "p": p, "m_tilde": m / V, "p_tilde": p / V,
            "free": free, "success": sol.success, "message": sol.message}


# ---------------------------------------------------------------------------
# published trajectories
# ---------------------------------------------------------------------------


def volume_ramp(v_tilde_start: float, v_tilde_end: float, t_end: float, t_lag: float = 0.0):
    """Smooth exponential approach of the volume from v_tilde_start to v_tilde_end."""
    def f(t):
        if t <= t_lag:
            return v_tilde_start
        x = (t - t_lag) / max(t_end - t_lag, 1e-9)
        x = min(x, 1.0)
        return v_tilde_start * (v_tilde_end / v_tilde_start) ** (x * x * (3 - 2 * x))
    return f


def burst_scaling(par: Params, g: Genes, v_grid: np.ndarray) -> dict:
    """ON time, OFF time, burst size and amplitude predicted by the promoter scheme.

    k_on = a_i*E and k_off = q_i/E, so the duty cycle is theta_i = E^2/(E^2+w_i^2)
    with w_i^2 = q_i/a_i.  ON duration is 1/k_off = E/q_i and OFF duration is
    1/k_on = 1/(a_i E); their product is independent of E, so ON and OFF scale
    with equal and opposite exponents for every gene.  The initiation rate while
    ON scales as E^eta, so the burst size is E^eta*ON and the mean intensity
    during a burst - what the MS2 traces measure as auc/length - is E^eta.

    The period ON+OFF is *not* invariant: it is E/q_i + 1/(a_i E), which falls as
    1/E for a gene that is mostly off and rises as E for a gene that is mostly
    on, so the burst frequency response is gene-specific even though the ON and
    OFF responses are not.

    Returns the per-gene arrays (genes x volumes) under "on_g" etc. and their
    medians under "on" etc.
    """
    free = ~g.dna
    w2 = np.exp(2.0 * g.lnw[free])            # q_i/a_i in units of E_0^2
    nv = v_grid.size
    on_g = np.empty((free.sum(), nv))
    off_g = np.empty_like(on_g)
    amp_g = np.empty_like(on_g)
    theta_g = np.empty_like(on_g)
    for j, v_tilde in enumerate(v_grid):
        ref = gdm.reference_state(par, g)
        st = gdm.steady(par, g, float(v_tilde), 1.0, ref)
        x = st["x"]
        on_g[:, j] = x / np.sqrt(w2)          # proportional to E/q_i
        off_g[:, j] = np.sqrt(w2) / x         # proportional to 1/(a_i E)
        amp_g[:, j] = x ** par.eta
        theta_g[:, j] = st["theta"][free]
    burst_g = amp_g * on_g
    period_g = on_g + off_g
    out = {"v_tilde": v_grid, "on_g": on_g, "off_g": off_g, "burst_g": burst_g,
           "amp_g": amp_g, "period_g": period_g, "theta_g": theta_g}
    for k in ("on", "off", "burst", "amp", "period", "theta"):
        out[k] = np.median(out[k + "_g"], axis=0) if k != "theta" else out[k + "_g"].mean(axis=0)
    lv = np.log(v_grid)
    out["exponents"] = {
        k: float(np.polyfit(lv, np.log(out[k]), 1)[0])
        for k in ("on", "off", "burst", "amp", "period")
    }
    out["exponents_gene"] = {
        k: np.polyfit(lv, np.log(out[k + "_g"]).T, 1)[0]
        for k in ("on", "off", "burst", "amp", "period")
    }
    return out
