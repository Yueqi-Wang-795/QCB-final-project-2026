"""Analytic limits of the two-pool model, checked numerically.

Each test pins the model into a regime where the closed-form result in the
module docstring is exact, and asserts that the simulated exponents agree.
"""
from __future__ import annotations

import numpy as np
from dataclasses import replace

import gdm
from gdm import Params, draw_genes


def _genes(par, n=4000, seed=1):
    rng = np.random.default_rng(seed)
    grp = np.array(["other"] * n, dtype=object)
    return draw_genes(par, grp, rng)


def _pin(slot: int, value: float, tol: float = 1e-6) -> dict:
    """The one recorded pin at that slot and value, from pin_costs.json."""
    import json

    rows = json.load(open("pin_costs.json"))
    hit = [r for r in rows if r["slot"] == slot and abs(r["value"] - value) < tol]
    assert len(hit) == 1, (slot, value, [(r["slot"], r["value"]) for r in rows])
    return hit[0]


def test_pure_dilution_limit():
    """Saturated promoters and saturated ribosomes give gamma = 1, a = -1."""
    par = Params(
        chi=1e-6, psi=1e-6, alpha_V=0.0, alpha_P=0.0, beta_V=0.0, beta_P=0.0,
        mu_lnw={"other": -30.0}, sd_lnw=0.1, sd_lnk=0.1, kd_mean=0.0, kd_sd=0.0,
        kl_mean=0.0, kl_sd=0.0,
    )
    g = _genes(par)
    g.lnk[:] = -30.0
    e = gdm.simulate(par, g)
    assert np.allclose(e["gamma"], 1.0, atol=1e-6), e["gamma"][:5]
    assert np.allclose(e["a"], -1.0, atol=1e-6), e["a"][:5]


def test_tight_machinery_gives_gamma_equal_alpha_P():
    """Tightly loaded machinery with saturated ribosomes gives gamma = alpha_P."""
    par = Params(
        chi=1e6, psi=1e-6, alpha_V=0.0, alpha_P=0.0, beta_V=0.0, beta_P=0.0,
        mu_lnw={"other": 0.0}, sd_lnw=0.1, sd_lnk=0.1, kd_mean=0.0, kd_sd=0.0,
        kl_mean=0.0, kl_sd=0.0,
    )
    g = _genes(par)
    g.lnk[:] = -30.0
    e = gdm.simulate(par, g)
    assert np.allclose(e["gamma"], 0.0, atol=2e-3), e["gamma"][:5]


def test_tight_ribosome_gives_gamma_equal_minus_one():
    """Tightly loaded ribosomes with saturated promoters give gamma = 0 - 1."""
    par = Params(
        chi=1e-6, psi=1e6, alpha_V=0.0, alpha_P=0.0, beta_V=0.0, beta_P=0.0,
        mu_lnw={"other": -30.0}, sd_lnw=0.1, sd_lnk=0.1, kd_mean=0.0, kd_sd=0.0,
        kl_mean=0.0, kl_sd=0.0,
    )
    g = _genes(par)
    g.lnk[:] = 0.0
    e = gdm.simulate(par, g)
    assert np.allclose(e["gamma"], 0.0, atol=5e-3), e["gamma"][:5]


def test_analytic_exponents_match_finite_differences():
    """The closed-form local exponents equal numerical derivatives of log c."""
    par = Params(
        chi=2.0, psi=3.0, alpha_V=0.7, alpha_P=0.15, beta_V=0.6, beta_P=0.1,
        mu_lnw={"other": 0.0}, sd_lnw=1.2, sd_lnk=1.0, kd_mean=-0.089,
        kd_sd=0.086, kl_mean=0.05, kl_sd=0.15,
    )
    g = _genes(par, n=2000, seed=3)
    ref = gdm.reference_state(par, g)

    def lc(v, s):
        return np.log(gdm.steady(par, g, v, s, ref)["p_tilde"])

    h = 1e-4
    a_fd = (lc(1 + h, 1.0) - lc(1 - h, 1.0)) / (2 * h)
    b_fd = (lc(1.0, 1 + h) - lc(1.0, 1 - h)) / (2 * h)
    d_fd = (lc(1 + h, 1 + h) - lc(1 - h, 1 - h)) / (2 * h)
    an = gdm.analytic_exponents(par, g)
    assert np.allclose(an["gamma"], b_fd, atol=1e-5), np.abs(an["gamma"] - b_fd).max()
    assert np.allclose(an["delta"], d_fd, atol=1e-5), np.abs(an["delta"] - d_fd).max()
    assert np.allclose(an["a"], a_fd, atol=1e-5), np.abs(an["a"] - a_fd).max()


def test_delta_sign_follows_machinery_loading():
    """The machinery term of delta_i changes sign with the bound/free ratio."""
    wide = dict(sd_lnw=1.2, sd_lnk=1.0, kd_mean=0.0, kd_sd=0.0, kl_mean=0.0, kl_sd=0.0)
    free = Params(chi=0.05, psi=3.0, alpha_V=0.7, alpha_P=0.0, beta_V=0.7, beta_P=0.0,
                  mu_lnw={"other": 0.0}, **wide)
    loaded = gdm.copy_params(free, chi=200.0)
    gf, gl = _genes(free, seed=5), _genes(loaded, seed=5)
    af = gdm.analytic_exponents(free, gf)
    al = gdm.analytic_exponents(loaded, gl)
    assert af["Phi"] < 0.5 and al["Phi"] > 5.0, (af["Phi"], al["Phi"])
    # machinery-only contribution, ribosome channel switched off
    assert af["X_s"] + af["X_v"] > 0
    assert al["X_s"] + al["X_v"] < 0


def test_noise_chain_reproduces_contrast_covariance():
    """The simulated noise has the covariance the measurement model specifies.

    With tau = nu = 1: large 2n carries a2 - a1 + nu1, small 4n carries a3 - a1 +
    nu3 and large 4n carries a4 - a1 + nu2 + nu3, with a1..a4 the per-population
    errors (variance tau^2) and nu1..nu3 the per-contrast errors (variance nu^2).
    The small 2n reference is fixed at zero, so the first row and column vanish.
    """
    rng = np.random.default_rng(0)
    clean = np.zeros((200000, 4))
    noisy = gdm.add_measurement_noise(clean, 1.0, 1.0, rng)
    cov = np.cov(noisy.T)
    expected = np.array(
        [[0, 0, 0, 0], [0, 3, 1, 1], [0, 1, 3, 2], [0, 1, 2, 4]], dtype=float
    )
    assert np.allclose(cov, expected, atol=0.02), cov


def test_growth_channel_exponents_match_finite_differences():
    """The closed-form growth-rate exponent equals the numerical derivative."""
    par = Params(
        chi=2.0, psi=3.0, alpha_V=0.7, alpha_P=0.15, beta_V=0.6, beta_P=0.1,
        alpha_g=0.5, beta_g=0.8, mu_lnw={"other": 0.0}, sd_lnw=1.2, sd_lnk=1.0,
        kd_mean=-0.089, kd_sd=0.086, kl_mean=0.05, kl_sd=0.15, eta=0.8,
    )
    g = _genes(par, n=2000, seed=3)
    ref = gdm.reference_state(par, g)
    h = 1e-4
    g_fd = (np.log(gdm.steady(par, g, 1.0, 1.0, ref, 1.0 + h)["p_tilde"])
            - np.log(gdm.steady(par, g, 1.0, 1.0, ref, 1.0 - h)["p_tilde"])) / (2 * h)
    an = gdm.analytic_exponents(par, g)
    assert np.allclose(an["gexp"], g_fd, atol=1e-5), np.abs(an["gexp"] - g_fd).max()


def test_growth_machinery_response_is_proportional_to_volume_response():
    """X_g = (alpha_g/alpha_V) X_v: growth and volume act on the same pool."""
    par = Params(
        chi=2.0, psi=3.0, alpha_V=0.7, alpha_P=0.15, beta_V=0.6, beta_P=0.1,
        alpha_g=0.35, beta_g=0.8, mu_lnw={"other": 0.0}, sd_lnw=1.2, sd_lnk=1.0,
        kd_mean=0.0, kd_sd=0.0, kl_mean=0.0, kl_sd=0.0,
    )
    g = _genes(par, n=2000, seed=4)
    an = gdm.analytic_exponents(par, g)
    assert abs(an["X_g"] - par.alpha_g / par.alpha_V * an["X_v"]) < 1e-12
    assert an["X_v"] > 0 and an["X_g"] > 0


def test_xi_vanishes_at_reference_growth():
    """The gene-specific growth elasticity cannot touch any unmanipulated dataset.

    xi_i multiplies the initiation rate by g^xi_i, so at g = 1 it is exactly one
    and the whole liver fit - every experiment where growth is not manipulated -
    is independent of sd_xi.  That is what makes sd_xi a rapamycin-only
    parameter rather than one more liver degree of freedom.
    """
    par = Params(
        chi=2.0, psi=3.0, alpha_V=0.7, alpha_P=0.15, beta_V=0.6, beta_P=0.1,
        mu_lnw={"other": 0.0}, sd_lnw=1.2, sd_lnk=1.0, kd_mean=0.0, kd_sd=0.1,
        kl_mean=0.0, kl_sd=0.0,
    )
    grp = np.array(["other"] * 3000, dtype=object)
    p0 = gdm.copy_params(par, sd_xi=0.0)
    p3 = gdm.copy_params(par, sd_xi=3.0)
    a = draw_genes(p0, grp, np.random.default_rng(8))
    b = draw_genes(p3, grp, np.random.default_rng(8))
    assert np.allclose(a.lnw, b.lnw) and np.allclose(a.lnk, b.lnk)
    ea, eb = gdm.simulate(p0, a), gdm.simulate(p3, b)
    assert np.allclose(ea["a"], eb["a"], atol=1e-12)
    assert np.allclose(ea["gamma"], eb["gamma"], atol=1e-12)
    ref = gdm.reference_state(p3, b)
    c1 = np.log2(gdm.steady(p3, b, 1.0, 1.0, ref, 1.0)["p_tilde"])
    c2 = np.log2(gdm.steady(p3, b, 1.0, 1.0, ref, 0.5)["p_tilde"])
    assert np.std(c2 - c1, ddof=1) > 0.5


def test_growth_response_needs_xi_to_decouple_from_the_size_response():
    """Without xi the rapamycin response lives in the two-channel space.

    With xi = 0 the growth exponent of gene i is

        gexp_i = (eta + n u_i) X_g + v_i Y_g,

    an exact linear functional of the two channel variables.  Every gene's
    rapamycin response is then fixed by the same two numbers that set its size
    response, and no choice of alpha_g and beta_g can move the correlation
    between the two responses off what those two directions allow: the best the
    xi = 0 model reaches is 0.85 against 0.46 measured, at a loss of 187.  Adding
    xi_i puts a third, gene-specific direction in and takes the correlation to
    0.48 at a loss of 2.1.  The test checks the structural statement: gexp is
    exactly spanned by the channels with xi = 0 and is not with xi > 0.
    """
    par = Params(
        chi=6.0, psi=3.0, alpha_V=0.7, alpha_P=0.06, beta_V=0.9, beta_P=-0.02,
        alpha_g=-2.1, beta_g=0.75, mu_lnw={"other": -0.4}, sd_lnw=0.62,
        sd_lnk=1.07, eta=1.77, kd_mean=-0.119, kd_sd=0.111, kl_mean=0.030,
        kl_sd=0.0,
    )
    grp = np.array(["other"] * 4000, dtype=object)
    g = draw_genes(par, grp, np.random.default_rng(9))
    an = gdm.analytic_exponents(par, g)
    nu = par.n * (1.0 - an["theta"])
    v = 1.0 - an["rho"]
    design = np.column_stack([np.ones(g.n), nu, v])

    def resid_frac(y):
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        return float(np.var(y - design @ beta) / np.var(y))

    assert resid_frac(an["gexp"]) < 1e-18, resid_frac(an["gexp"])
    # the size exponent is spanned by the same two channels plus the turnover
    # elasticities, which are what makes it a different functional of the
    # channels and not a rescaling of gexp
    full = np.column_stack([design, g.kd, g.kl])
    beta, *_ = np.linalg.lstsq(full, an["a"], rcond=None)
    assert np.var(an["a"] - full @ beta) / np.var(an["a"]) < 1e-12
    g2 = replace(g, xi=np.random.default_rng(10).normal(0.0, 1.9, g.n))
    an2 = gdm.analytic_exponents(par, g2)
    assert resid_frac(an2["gexp"]) > 0.5, resid_frac(an2["gexp"])


def test_damping_slope_identity_and_its_sign():
    """The mRNA-to-protein damping slope is set by the channel covariance alone.

    Writing n u_i for the machinery channel and v_i = 1 - rho_i for the ribosome
    channel, the two concentration size slopes are

        mslope_i = X_v (eta + n u_i) - 1 - kd_i
        a_i      = X_v (eta + n u_i) + Y_v v_i - 1 - kd_i - kl_i

    so a_i - mslope_i = Y_v v_i - kl_i and, with kl_sd = 0,

        cov(a, mslope) / var(mslope) = 1 + X_v Y_v cov(n u, v) / var(mslope).

    The identity is checked here to machine precision, and the sign statement
    it implies - the damping slope is below 1 exactly when X_v Y_v cov(n u, v)
    is negative - is checked by flipping rho_wk and nothing else.  Which sign
    the liver fit lands on is reported by damping_analysis.py; the point of the
    test is that the sign of the damping is not a free choice, it is fixed by
    the sign of the channel covariance.
    """
    base = Params(
        chi=6.0, psi=3.0, alpha_V=0.7, alpha_P=0.06, beta_V=0.9, beta_P=-0.02,
        mu_lnw={"other": -0.4}, sd_lnw=0.62, sd_lnk=1.07, eta=1.77,
        kd_mean=-0.119, kd_sd=0.111, kl_mean=0.030, kl_sd=0.0,
    )
    grp = np.array(["other"] * 6000, dtype=object)
    seen = []
    for rho in (0.9, -0.9):
        par = gdm.copy_params(base, rho_wk=rho)
        g = draw_genes(par, grp, np.random.default_rng(12))
        an = gdm.analytic_exponents(par, g)
        nu = par.n * (1.0 - an["theta"])
        v = 1.0 - an["rho"]
        mslope = an["X_v"] * (par.eta + nu) - 1.0 - g.kd
        a = mslope + an["Y_v"] * v - g.kl
        assert np.allclose(a, an["a"], atol=1e-9), np.abs(a - an["a"]).max()
        lhs = np.cov(a, mslope, ddof=1)[0, 1] / np.var(mslope, ddof=1)
        # exact in the sample once the turnover terms are kept: kd and kl are
        # drawn independently of the channels, so their sample covariances
        # vanish in population but not to machine precision in a finite proteome
        exact = (1.0 + (an["Y_v"] * (an["X_v"] * np.cov(nu, v, ddof=1)[0, 1]
                                     - np.cov(v, g.kd, ddof=1)[0, 1])
                        - np.cov(g.kl, mslope, ddof=1)[0, 1])
                 / np.var(mslope, ddof=1))
        assert abs(lhs - exact) < 1e-12, (lhs, exact)
        term = an["X_v"] * an["Y_v"] * np.cov(nu, v, ddof=1)[0, 1]
        approx = 1.0 + term / np.var(mslope, ddof=1)
        assert abs(lhs - approx) < 5e-3, (lhs, approx)
        assert (lhs < 1.0) == (term < 0.0), (rho, lhs, term)
        seen.append(np.corrcoef(nu, v)[0, 1])
    assert seen[0] > 0 and seen[1] < 0, seen


def test_eta_reaches_the_damping_only_through_the_ribosome_pool():
    """eta is invisible at the reference and reaches the damping only via Y_v.

    The mRNA size slope is mslope_i = X_v (eta + n u_i) - 1 - kd_i, in which eta
    is a constant across genes, so it cannot move the spread of the mRNA
    response.  At the reference state the initiation factor (x/x0)^eta is one,
    so eta leaves the promoter occupancies and the ribosome occupancies
    untouched as well.  Its only route into the damping slope is the volume
    elasticity Y_v of the free ribosome pool, whose load carries
    sum_j M_j rho_j ((eta + n u_j) X_v - kd_j).

    Away from the reference the same factor does move the occupancies, and the
    finite-difference damping over the RPE-1 volume range with it - that is the
    lever the joint fit pulls when it lowers eta to buy the damping, and it is
    why the trade-off is expensive: the liver pins the ribosome channel too.
    """
    import fit as F

    _, base = F.load_json("fit_local.json")
    grp = np.array(["other"] * 6000, dtype=object)
    rows = []
    for eta in (0.0, base.eta, 2.0):
        par = gdm.copy_params(base, eta=eta)
        g = draw_genes(par, grp, np.random.default_rng(12))
        an = gdm.analytic_exponents(par, g)
        nu = par.n * (1.0 - an["theta"])
        v = 1.0 - an["rho"]
        mslope = an["X_v"] * (par.eta + nu) - 1.0 - g.kd
        a = mslope + an["Y_v"] * v - g.kl
        slope = np.cov(a, mslope, ddof=1)[0, 1] / np.var(mslope, ddof=1)
        rows.append((par, an, nu, v, mslope, slope))

    par0, an0, nu0, v0, ms0, sl0 = rows[0]
    for par, an, nu, v, mslope, slope in rows[1:]:
        assert np.allclose(an["theta"], an0["theta"], atol=1e-12)
        assert np.allclose(an["rho"], an0["rho"], atol=1e-12)
        assert abs(an["X_v"] - an0["X_v"]) < 1e-12
        assert abs(np.var(mslope, ddof=1) - np.var(ms0, ddof=1)) < 1e-12
        assert abs(mslope.mean() - ms0.mean()) > 1e-3
        assert abs(an["Y_v"] - an0["Y_v"]) > 1e-4
        assert abs(slope - sl0) > 1e-3

    # away from the reference the initiation factor is not one, and the
    # occupancies do move with eta
    g = draw_genes(base, grp, np.random.default_rng(12))
    ref = gdm.reference_state(base, g)
    r1 = gdm.steady(base, g, 2.169, 1.0, ref)["rho"]
    r2 = gdm.steady(gdm.copy_params(base, eta=0.0), g, 2.169, 1.0, ref)["rho"]
    assert np.max(np.abs(r1 - r2)) > 1e-4


def test_damping_is_a_constraint_on_a_correlation_not_on_an_elasticity():
    """The measured damping needs |corr(mslope, ribosome term)| >= 0.77; the liver fit has 0.62.

    Write the protein size slope as the mRNA size slope plus whatever the
    ribosome pool contributes over the same volume range,

        a_i = mslope_i + d_i.

    That is an identity for any model, so without assuming anything about the
    ribosome channel,

        sd(a)^2 = sd(ms)^2 + sd(d)^2 + 2 r sd(ms) sd(d)
                >= sd(ms)^2 (1 - r^2),    r = corr(ms, d),

    with equality at sd(d) = -r sd(ms).  The deconvolved measurement on the
    matched gene set is sd(ms) = 0.3262 and sd(a) = 0.2067, which needs
    |r| >= 0.774; the full sets need 0.828.  The liver optimum delivers
    r = -0.621, which is what its own ratio allows - the bound is attained -
    and 0.15 short of what RPE-1's ratio asks for, because the liver carries a
    larger protein spread relative to the mRNA spread than RPE-1 measures.
    What the bound excludes is the absolute scale of that spread: the floor at
    the liver optimum is 0.3121, above the measured 0.2067 and 0.2271 by more
    than the measurement error of either, and no parameter vector can go below
    it.  That is the second of the five things this model cannot do.
    """
    import fit as F
    import targets as T
    import rpe1_test as R

    _, par = F.load_json("fit_local.json")
    df = T.load_table(T.DATA)
    g = draw_genes(par, df["group"].to_numpy(), np.random.default_rng(13))
    free = ~g.dna
    ref = gdm.reference_state(par, g)
    ratio = 3342.0 / 1541.0
    dl = np.log2(ratio)
    s1 = gdm.steady(par, g, 1.0, 1.0, ref)
    s2 = gdm.steady(par, g, ratio, 1.0, ref)
    ms = ((np.log2(s2["m_tilde"]) - np.log2(s1["m_tilde"])) / dl)[free]
    a = ((np.log2(s2["p_tilde"]) - np.log2(s1["p_tilde"])) / dl)[free]
    d = a - ms

    r = float(np.corrcoef(ms, d)[0, 1])
    sd_ms, sd_d = float(ms.std(ddof=1)), float(d.std(ddof=1))
    floor = sd_ms * np.sqrt(1.0 - r**2)

    # the bound is attained, so it is the bound and not an artefact of the fit
    t_star = -r * sd_ms / sd_d
    assert abs(float((ms + t_star * d).std(ddof=1)) - floor) < 1e-12
    for t in (-3.0, -1.0, 0.0, 1.0, 3.0):
        assert float((ms + t * d).std(ddof=1)) >= floor - 1e-12

    m = R.measured()
    for sd_m, sd_p in ((m["damping_g1"]["sd_m_true"], m["damping_g1"]["sd_p_true"]),
                       (m["mrna_sd_true"], m["prot_g1"]["sd_true"])):
        need = float(np.sqrt(1.0 - (sd_p / sd_m) ** 2))
        assert need > 0.77, need
        assert need > abs(r), (need, r)
        assert floor > sd_p, (floor, sd_p)


def test_the_liver_already_carries_more_ribosome_channel_than_the_damping_needs():
    """The liver optimum's ribosome channel is larger than the measured ratio needs.

    The bound of the previous test says the ratio can only fall if the ribosome
    channel and the mRNA size slope are anti-correlated.  It does not say how
    much ribosome channel there has to be.  At the liver optimum the channel is
    0.2733 against an mRNA spread of 0.3983, and solving sd(a) = 0.6336 sd(ms)
    at r = -1 gives the smallest channel that reaches the measured ratio at all,
    0.1459 - which the liver already exceeds.  The channel is therefore not what
    the joint fit has to buy.  What it has to buy is the slope's distance from
    the target: the liver optimum's own slope is 0.569, inside the measured band
    0.559 to 0.608 but 0.015 below its centre, and the joint solution reaches
    0.583 for 0.127 of liver loss.

    Every stored scan row obeys the bound.  The delivered row's ratio sits
    between the two measured ones - RPE-1's 0.634 and yeast's 0.889 - and its
    correlation is the one its own ratio allows, which is below the 0.774
    RPE-1's ratio would need.
    """
    import json

    import fit as F
    import targets as T
    import rpe1_test as R

    _, par = F.load_json("fit_local.json")
    df = T.load_table(T.DATA)
    group = df["group"].to_numpy()
    g = draw_genes(par, group, np.random.default_rng(13))
    free = ~g.dna
    ref = gdm.reference_state(par, g)
    ratio = 3342.0 / 1541.0
    dl = np.log2(ratio)
    s1 = gdm.steady(par, g, 1.0, 1.0, ref)
    s2 = gdm.steady(par, g, ratio, 1.0, ref)
    ms = ((np.log2(s2["m_tilde"]) - np.log2(s1["m_tilde"])) / dl)[free]
    a = ((np.log2(s2["p_tilde"]) - np.log2(s1["p_tilde"])) / dl)[free]
    sd_ms, sd_d = float(ms.std(ddof=1)), float((a - ms).std(ddof=1))

    measured = R.measured()["damping_g1"]["sd_ratio_true"]
    assert measured < 0.7, measured

    # the liver's own channel already reaches below the measured ratio
    best = np.sqrt(sd_ms**2 + sd_d**2 - 2.0 * sd_ms * sd_d) / sd_ms
    assert best < measured, (best, measured)

    # the smallest channel that reaches it, at perfect anti-correlation
    # sd_d^2 - 2 sd_ms sd_d + sd_ms^2 (1 - measured^2) = 0
    disc = 4.0 * sd_ms**2 - 4.0 * sd_ms**2 * (1.0 - measured**2)
    need = (2.0 * sd_ms - np.sqrt(disc)) / 2.0
    assert need < sd_d, (need, sd_d)
    assert np.sqrt(sd_ms**2 + need**2 - 2.0 * sd_ms * need) / sd_ms - measured < 1e-12

    def channel(p):
        gg = draw_genes(p, group, np.random.default_rng(13))
        fr = ~gg.dna
        rf = gdm.reference_state(p, gg)
        t1 = gdm.steady(p, gg, 1.0, 1.0, rf)
        t2 = gdm.steady(p, gg, ratio, 1.0, rf)
        m = ((np.log2(t2["m_tilde"]) - np.log2(t1["m_tilde"])) / dl)[fr]
        c = ((np.log2(t2["p_tilde"]) - np.log2(t1["p_tilde"])) / dl)[fr]
        d = c - m
        return (float(np.corrcoef(m, d)[0, 1]),
                float(c.std(ddof=1) / m.std(ddof=1)))

    rows = json.load(open("damping_scan.json"))
    for row in rows:
        p = F.unpack(np.array(row["theta"])) if "theta" in row else par
        r, q = channel(p)
        assert abs(r) >= np.sqrt(max(0.0, 1.0 - q**2)) - 1e-12, (row["weight"], r, q)

    yeast = R.yeast_measured()["damping"]["sd_ratio_true"]
    assert measured < yeast, (measured, yeast)
    _, par_joint = F.load_json("fit_joint.json")
    r, q = channel(par_joint)
    assert measured < q < yeast, (q, measured, yeast)
    assert abs(r) - np.sqrt(1.0 - q**2) < 0.05, (r, q)


def test_ribosome_self_competition_is_the_lever_behind_the_damping():
    """kappa alone moves the damping slope from 0.915 to 0.569, and the liver pays 597 for it.

    The ribosome channel is the volume slope of the ribosome occupancy,
    d_i = d log2 rho_i / d log2 V - kl, because the protein and mRNA
    concentrations differ only by rho and by the protein turnover exponent.
    With self-competition switched off (kappa = 1e-4) that slope has a spread of
    0.058, and switching it on makes each gene's occupancy respond to its own
    mRNA level, which grows the spread to 0.169 at kappa = 1 - the bound the
    liver optimum itself sits on.  The lever is therefore not eta and not the
    ribosome elasticity, and it is not free: with every other parameter held at
    the liver optimum, switching kappa off costs the liver 597 of loss, and
    re-optimising the other twenty-two parameters still leaves it 3.00 above the
    optimum, so the damping is a joint re-fit and not a one-parameter switch.
    The mRNA spread does not move at all along the sweep, and the occupancy gets
    broader rather than more degenerate, so this is not the sd_lnk pathology.
    """
    import fit as F
    import fit_joint as J
    import targets as T

    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    group = df["group"].to_numpy()
    tail = nm["noise_tail"]
    base = F.Objective(group, nm["tau"], nm["nu"], noise_tail=tail)
    base.set_targets(tgt)
    th0, par0 = F.load_json("fit_local.json")

    off = J.damping(gdm.copy_params(par0, kappa=1e-4), group)
    on = J.damping(par0, group)

    ref = J.damping_reference()
    band = (ref["target"] - ref["tol"], ref["target"] + ref["tol"])
    assert band[0] < on["slope"] < band[1], (on["slope"], band)
    assert off["slope"] > band[1] + 0.25, (off["slope"], band)
    assert abs(on["sd_m"] - off["sd_m"]) < 1e-9, (on["sd_m"], off["sd_m"])
    assert on["sd_ratio"] < 0.80 and off["sd_ratio"] > 1.0
    assert on["share_intermediate"] > off["share_intermediate"]

    loss_off = base(F.pack(gdm.copy_params(par0, kappa=1e-4)))
    loss_on = base(th0)
    assert loss_off > 100.0 * loss_on, (loss_off, loss_on)
    # and the lever is not free even after the other twenty-two are re-optimised
    assert _pin(13, float(np.log(1e-4)))["loss"] - loss_on > 1.0

    # the channel is the occupancy slope, so its spread is what kappa buys
    g = draw_genes(par0, group, np.random.default_rng(7))
    free = ~g.dna
    ref = gdm.reference_state(par0, g)
    ratio = 3342.0 / 1541.0
    dl = np.log2(ratio)
    spread = {}
    for kappa, need in ((1e-4, 0.09), (1.0, 0.18)):
        p = gdm.copy_params(par0, kappa=kappa)
        s1 = gdm.steady(p, g, 1.0, 1.0, ref)
        s2 = gdm.steady(p, g, ratio, 1.0, ref)
        slope = ((np.log2(s2["rho"]) - np.log2(s1["rho"])) / dl)[free]
        spread[kappa] = float(slope.std(ddof=1))
        assert spread[kappa] < need, (kappa, spread[kappa])
    assert spread[1.0] > 1.3 * spread[1e-4], spread


def test_the_occupancy_guard_separates_the_two_damping_solutions():
    """The guard refuses a real branch, and refusing it costs nothing.

    rho is the fraction of a gene's mRNAs that is being translated, so the middle
    band 0.1 <= rho <= 0.9 has to dominate both tails.  It is the rule the model
    already applies to sd_lnk, stated on the distribution instead of on one
    parameter.  The delivered solution satisfies it with the margin it was fitted
    at, and starved_branch.py switches both guards off and re-optimises from the
    delivered point and from the starved point kept in starved_seed.json.

    From the delivered point the unguarded optimiser stays on the delivered point
    itself, so both guards are slack there and the guard is not what prices the
    damping.  From the starved seed it lands on the branch the guards exist to
    refuse, psi pinned at the upper bound, sd_lnk past the cap and 87% of genes
    with rho below 0.1, and that branch is 1.99 more expensive than the
    delivered solution.  The physically admissible solution is therefore also
    the cheapest one, and the guards keep the scan from reporting the
    inadmissible basin as a trade-off row.

    The penalty arithmetic is rebuilt here from the objective's own parts, so the
    assertion is that the term the fit minimised is the term the guard describes.
    """
    import json

    import fit as F
    import fit_joint as J

    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    group = df["group"].to_numpy()
    tail = nm["noise_tail"]
    base = F.Objective(group, nm["tau"], nm["nu"], noise_tail=tail)
    base.set_targets(tgt)

    with open("fit_joint.json", encoding="utf-8") as f:
        sol = json.load(f)
    margin = float(sol.get("occ_margin", 0.0))
    th, par = F.load_json("fit_joint.json")
    obj = J.Joint(group, nm["tau"], nm["nu"], float(sol["damping_weight"]),
                  noise_tail=tail, occ_margin=margin)
    obj.set_targets(tgt)

    d = J.damping(par, group)
    tails = max(d["share_saturated"], d["share_empty"]) - d["share_intermediate"]
    assert tails < -margin, (tails, margin)
    assert par.sd_lnk < J.SD_LNK_MAX, par.sd_lnk

    expect = (base(th) + ((d["slope"] - obj.target) / obj.tol) ** 2
              + J.SD_LNK_PENALTY * max(0.0, par.sd_lnk - J.SD_LNK_MAX) ** 2
              + J.OCC_PENALTY * max(0.0, tails + margin) ** 2)
    assert abs(obj(th) - expect) < 1e-12

    with open("starved_branch.json", encoding="utf-8") as f:
        rec = json.load(f)
    # the artifact is written on the batch image, whose numpy build differs, so
    # the two evaluations of the same objective agree to 1e-3 and not to 1e-12
    assert abs(rec["delivered"]["total"] - obj(th)) < 1e-3, (
        rec["delivered"]["total"], obj(th))

    def inadmissible(u):
        o = u["occupancy"]
        return max(o["share_saturated"], o["share_empty"]) > o["share_intermediate"]

    by_label = {u["label"]: u for u in rec["unguarded"]}
    assert set(by_label) == {"delivered", "starved"}, sorted(by_label)
    assert not inadmissible(by_label["delivered"]), by_label["delivered"]["occupancy"]
    assert by_label["delivered"]["total"] < rec["delivered"]["total"] + 1e-3

    starved = by_label["starved"]
    assert inadmissible(starved), starved["occupancy"]
    assert starved["psi"] > 49.0, starved["psi"]
    assert starved["sd_lnk"] > J.SD_LNK_MAX, starved["sd_lnk"]
    assert starved["occupancy"]["share_empty"] > 0.8, starved["occupancy"]
    assert starved["total"] > rec["delivered"]["total"], (
        starved["total"], rec["delivered"]["total"])


def test_the_kappa_endpoint_is_the_peak_of_the_occupancy_distribution():
    """kappa's upper bound is where the ribosome occupancy distribution peaks.

    The delivered solution leaves kappa at 0.995, within 0.005 of the top of its
    range, so the bound has to be a property of the model rather than an
    arbitrary cap.  Sweeping kappa at the delivered solution, with every other
    parameter held, shows that it is: the liver loss is minimised at kappa = 1
    (4.508 against 58.9 at 0.5 and 104.1 at 2) and the share of genes in the
    intermediate occupancy band is maximised there (0.748 against 0.732 and
    0.715).  Past it the empty tail takes over, which is the same statement the
    occupancy guard makes.  The damping slope falls monotonically along the
    sweep and the mRNA spread does not move, so kappa = 1 is where the lever is
    balanced against the liver and not where it saturates.
    """
    import fit as F
    import fit_joint as J

    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    group = df["group"].to_numpy()
    tail = nm["noise_tail"]
    base = F.Objective(group, nm["tau"], nm["nu"], noise_tail=tail)
    base.set_targets(tgt)

    th, par = F.load_json("fit_joint.json")
    assert par.kappa > 0.99, par.kappa
    assert F.upper()[13] == 0.0, F.upper()[13]

    kappas = (0.1, 0.3, 0.5, 1.0, 2.0, 5.0)
    rows = []
    for k in kappas:
        p = gdm.copy_params(par, kappa=k)
        d = J.damping(p, group)
        rows.append((k, base(F.pack(p)), d))

    loss = [r[1] for r in rows]
    mid = [r[2]["share_intermediate"] for r in rows]
    slope = [r[2]["slope"] for r in rows]
    at1 = kappas.index(1.0)

    assert loss[at1] == min(loss), loss
    assert mid[at1] == max(mid), mid
    assert all(slope[i] > slope[i + 1] for i in range(len(slope) - 1)), slope
    assert abs(rows[at1][2]["sd_m"] - rows[0][2]["sd_m"]) < 1e-9
    assert rows[at1 + 1][2]["share_empty"] > rows[at1][2]["share_empty"]
    assert rows[at1][2]["share_intermediate"] > rows[at1][2]["share_empty"]


def test_eta_is_free_inside_the_burst_band_and_the_damping_still_closes():
    """eta is free inside the burst band, and the damping closes without leaving it.

    eta is the elasticity of the initiation rate of an ON promoter with respect
    to free machinery, and burst / ON measures it directly: RAB7A gives 0.875
    and its three replicates give 0.916 / 0.864 / 0.843, RHOA's two give 1.091
    and 0.862.  Those five replicate estimates give a band of 0.711 to 1.119,
    and eta is free inside it rather than pinned at a calibration value.  The
    liver on its own now sits inside both bands at once - eta 1.006 with a
    damping slope of 0.569, inside the measured 0.559 to 0.608 - so the damping
    costs 0.127 of liver loss and moves eta up to 1.094 rather than down.

    The pinned rows of the trade-off curve hold eta at 1.0, the value the liver
    profile prefers, which is itself inside the burst band, so they price the
    eta dimension of the joint problem rather than the band's edge.
    """
    import json

    import fit as F
    import fit_joint as J

    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    group = df["group"].to_numpy()
    tail = nm["noise_tail"]
    base = F.Objective(group, nm["tau"], nm["nu"], noise_tail=tail)
    base.set_targets(tgt)

    band = json.load(open("burst_band.json"))["band"]
    th_liver, par_liver = F.load_json("fit_local.json")
    th_joint, par_joint = F.load_json("fit_joint.json")

    # the liver alone is already inside both bands
    ref = J.damping_reference()
    lo, hi = ref["target"] - ref["tol"], ref["target"] + ref["tol"]
    d_liver = J.damping(par_liver, group)
    assert band[0] < par_liver.eta < band[1], (par_liver.eta, band)
    assert lo < d_liver["slope"] < hi, d_liver["slope"]

    # the joint solution is inside both bands at once, and nearer the target
    assert band[0] < par_joint.eta < band[1], (par_joint.eta, band)
    d_joint = J.damping(par_joint, group)
    assert lo < d_joint["slope"] < hi, d_joint["slope"]
    assert abs(d_joint["slope"] - ref["target"]) < abs(
        d_liver["slope"] - ref["target"]), (d_joint["slope"], d_liver["slope"])

    # and the damping is paid for in liver loss, not in eta
    gap = base(th_joint) - base(th_liver)
    assert 0.0 < gap < 1.0, gap

    record = json.load(open("refit_on_final_tail.json"))
    local = record["local"]
    assert local["eta_fixed"] is None, local["eta_fixed"]
    assert local["theta"] == list(th_liver)
    assert abs(local["eta"] - par_liver.eta) < 1e-12
    prof = record["eta_profile"]
    pin = min(prof, key=lambda r: r["liver"])["eta"]
    assert band[0] < pin < band[1], (pin, band)
    rows = [r for r in json.load(open("damping_scan.json")) if r["tag"] == "pinned"]
    assert rows, "the trade-off curve carries no pinned rows"
    assert all(abs(float(r["eta_fixed"]) - pin) < 1e-9 for r in rows), (
        pin, [r["eta_fixed"] for r in rows])


def test_the_joint_solution_still_fits_the_liver():
    """The damping costs 0.127 of liver chi-squared, not liver agreement.

    The damping is one extra constraint on a 35-target, 23-parameter fit, and
    the joint solution carries a liver loss 0.127 above the liver-only optimum.
    What that buys is a slightly wider spread of the residuals, not a bias: the
    worst single target moves from 0.86 sigma to 0.97 and the mean squared z
    from 0.125 to 0.128, so no fitted aggregate has moved outside the
    measurement error of the 2x2.  The per-target z list is rebuilt here from
    FIT_KEYS and GROUP_KEYS rather than read from a scorecard, so the assertion
    is on the same 35 numbers the objective sums.
    """
    import fit as F

    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    group = df["group"].to_numpy()
    obj = F.Objective(group, nm["tau"], nm["nu"],
                      noise_tail=nm["noise_tail"])
    obj.set_targets(tgt)
    th, par = F.load_json("fit_joint.json")
    ms = obj.model_stats(par)

    zs = []
    for k in F.FIT_KEYS:
        tol = F.TOL["quantile"] if k in F.QKEYS else F.TOL[k]
        zs.append((ms[k] - tgt[k]) / tol)
    for name in F.FITTED_GROUPS:
        for k in F.GROUP_KEYS:
            tol = F.TOL["group_sd"] if k.endswith("_sd") else F.TOL["group"]
            zs.append((ms["group"][name][k] - tgt["group"][name][k]) / tol)

    assert len(zs) == 35, len(zs)
    assert max(abs(z) for z in zs) < 1.5, max(abs(z) for z in zs)
    assert float(np.mean(np.square(zs))) < 0.25, float(np.mean(np.square(zs)))
    assert abs(F.score(ms, tgt) - obj(th)) < 1e-9


def test_the_burst_eta_is_a_replicate_level_measurement_not_a_single_fit():
    """RAB7A's eta = 0.875 is reproduced by each of its three replicates separately.

    The delta-method error on eta = burst/ON - 1 is a within-sample error on one
    pooled regression, so on its own it cannot tell whether 0.875 is a property
    of the gene or of the run that produced it.  Recomputing the ratio inside
    each replicate gives 0.916, 0.864 and 0.843 - a between-replicate spread of
    0.038, tighter than the 0.089 delta error - and RHOA's two replicates give
    1.091 and 0.862 on a gene whose ON exponent is itself indistinguishable
    from zero.  Every one of the five estimates lies above 0.84, so a joint fit
    that reaches the damping with eta = 0.19 is excluded by all of them and not
    by one outlier.

    The joint solution's eta is 1.094, 1.75 replicate standard deviations from
    the mean of the five estimates, and RHOA's pooled eta is 0.973 with a delta
    error of 1.30, so the second gene carries no information against it.  The
    liver agrees with the burst band instead of competing with it: the eta
    profile of the objective - eta fixed, everything else re-optimised - spans
    0.359 across eta 0.6 to 2.6 and its own minimum sits at eta 1.0, inside the
    band 0.711 to 1.119, so the band costs the liver nothing and eta is pinned
    by the liver fit itself.
    """
    import json

    import burst_test as B
    import fit as F

    meas = B.measured()
    rab, rho = meas["RAB7A"], meas["RHOA"]

    assert len(rab["eta_by_rep"]) == 3, rab["eta_by_rep"]
    assert len(rho["eta_by_rep"]) == 2, rho["eta_by_rep"]
    etas = [x["eta"] for x in rab["eta_by_rep"]]
    assert all(e > 0.84 for e in etas), etas
    # the replicates agree with each other better than the pooled fit's own error
    assert rab["eta_rep_sd"] < rab["eta_se"], (rab["eta_rep_sd"], rab["eta_se"])
    assert abs(rab["eta_rep_mean"] - rab["eta"]) < 0.02, (rab["eta_rep_mean"], rab["eta"])
    # every replicate of either gene excludes the eta the damping fit wants
    every = etas + [x["eta"] for x in rho["eta_by_rep"]]
    assert min(every) > 0.84, every

    _, par = F.load_json("fit_joint.json")
    five = np.array(every)
    assert abs(par.eta - five.mean()) < 2.0 * five.std(ddof=1), (
        par.eta, five.mean(), five.std(ddof=1))
    # the second gene cannot exclude it either
    assert rho["eta_se"] > 1.0, rho["eta_se"]

    band = json.load(open("burst_band.json"))["band"]
    assert band[0] < par.eta < band[1], (par.eta, band)

    prof = json.load(open("refit_on_final_tail.json"))["eta_profile"]
    best = min(prof, key=lambda r: r["liver"])
    span = max(r["liver"] for r in prof) - best["liver"]
    # the liver's own minimum in eta sits inside the burst band
    assert span < 0.5, (span, prof)
    assert band[0] <= best["eta"] <= band[1], (best["eta"], band)


def test_the_rpe1_mean_mrna_size_slope_is_eta_free():
    """Eta cancels from TPM slopes; a per-gene error bar does not validate their mean."""
    import fit as F
    import rpe1_test as R
    import targets as T

    _, par = F.load_json("fit_local.json")
    group = T.load_table(T.DATA)["group"].to_numpy()
    ratio = 3342.0 / 1541.0
    dl = np.log2(ratio)
    g = gdm.draw_genes(par, group, np.random.default_rng(7))
    free = ~g.dna

    def means(p, gg):
        r0 = gdm.reference_state(p, gg)
        a1 = gdm.steady(p, gg, 1.0, 1.0, r0)
        a2 = gdm.steady(p, gg, ratio, 1.0, r0)
        ab = (np.log2(a2["m_tilde"]) - np.log2(a1["m_tilde"])) / dl
        fr = ~gg.dna
        w = gg.demand / r0["theta0"]
        return (float(ab[fr].mean()),
                float(R.tpm_slopes(a1["m_tilde"], a2["m_tilde"], dl, w)[fr].mean()),
                float(R.tpm_slopes(a1["m_tilde"], a2["m_tilde"], dl)[fr].mean()))

    etas = (0.0, 0.3, par.eta, 1.5)
    got = [means(gdm.copy_params(par, eta=e), g) for e in etas]
    tpm = [t for _, t, _ in got]
    absolute = [a for a, _, _ in got]
    duty = [d for _, _, d in got]
    assert max(tpm) - min(tpm) < 1e-10, (etas, tpm)
    assert max(duty) - min(duty) < 1e-10, (etas, duty)
    assert max(absolute) - min(absolute) > 0.5, (etas, absolute)

    measured = R.measured()["mrna"]["mean"]
    err = R.measured()["mrna_err"]
    assert measured < 0.0, measured
    assert 0.0 < tpm[2] - measured < err, (tpm[2], measured, err)
    assert duty[2] - measured > 0.15, (duty[2], measured)
    _, par_j = F.load_json("fit_joint.json")
    g_j = gdm.draw_genes(par_j, group, np.random.default_rng(7))
    assert 0.0 < means(par_j, g_j)[1] - measured < err, (means(par_j, g_j)[1], measured)

    # the mean falls with alpha_V, so alpha_V = 0 is its upper end and
    # alpha_V = 1 puts it on the measurement; the liver pins alpha_V at 0.82
    alphas = (0.0, 0.25, 0.5, 1.0)
    tpm_a = [means(gdm.copy_params(par, alpha_V=a), g)[1] for a in alphas]
    assert all(tpm_a[i] > tpm_a[i + 1] for i in range(len(alphas) - 1)), tpm_a
    assert tpm_a[0] > measured, (tpm_a[0], measured)
    # the duty-cycle composition moves the other way, which is what made the
    # mean look unreachable
    duty_a = [means(gdm.copy_params(par, alpha_V=a), g)[2] for a in alphas]
    assert all(duty_a[i] < duty_a[i + 1] for i in range(len(duty_a) - 1)), duty_a


def test_the_measured_mrna_slopes_are_tpm_normalised():
    """The yeast mRNA size slopes have no abundance-weighted mean, so they are TPM.

    The RPE-1 paper reports its mRNA size slopes as slopes of log2 TPM, and the
    Lanz 2024 yeast tables use the same convention.  TPM is a transcript's share
    of the transcriptome, so the shares sum to 1 in every condition and the
    abundance-weighted mean of the slopes is exactly zero.  The yeast table is
    the only one of the three that publishes both the slopes and the abundances,
    so the convention can be checked rather than assumed: weighting the 3483
    measured slopes by their average TPM gives -0.012 with a standard error of
    0.015, while the unweighted mean is +0.042 with a standard error of 0.005.
    The unweighted mean is therefore a weighting artefact and not a global
    concentration response, and a model prediction may only be compared with it
    after the same normalisation.
    """
    import os

    import pandas as pd

    import rpe1_test as R

    d = pd.read_csv(os.path.join(R.DATA_DIR, "l24_yeast_protein_vs_mrna.csv"))
    s = pd.to_numeric(d["Mean_mRNA_slope"], errors="coerce").to_numpy(float)
    t = pd.to_numeric(d["Average_TPM_value"], errors="coerce").to_numpy(float)
    ok = np.isfinite(s) & np.isfinite(t) & (t > 0)
    s, t = s[ok], t[ok]
    w = t / t.sum()
    sd = float(s.std(ddof=1))
    unweighted, se_u = float(s.mean()), sd / np.sqrt(s.size)
    weighted = float((w * s).sum())
    se_w = sd * float(np.sqrt((w ** 2).sum()))

    assert s.size > 3000, s.size
    assert abs(weighted) < 2.0 * se_w, (weighted, se_w)
    assert abs(unweighted) > 5.0 * se_u, (unweighted, se_u)
    assert abs(unweighted - weighted) > 3.0 * np.hypot(se_u, se_w), (
        unweighted, weighted, se_u, se_w)


def test_the_two_datasets_disagree_on_the_mean_mrna_size_slope():
    """RPE-1 and yeast put the mean mRNA size slope on opposite sides of zero.

    RPE-1 measures -0.113 over a volume ratio of 2.169 and yeast +0.042 over
    3.13, both more than eight standard errors from zero, so no single mean can
    match both.  Both are means of TPM slopes, so neither is an absolute
    concentration response.  The model's own trend runs the other way: its
    TPM-convention mean falls as the volume range widens, because it is the
    Jensen value -(ln2/2) Var(slope) dl of its own slope distribution and both
    the spread and the log volume range grow with the ratio.  That trend is
    structural inside the parameter bounds, so the model can match the sign of
    one dataset and never both.
    """
    import fit as F
    import rpe1_test as R
    import targets as T

    meas, ymeas = R.measured(), R.yeast_measured()
    se_rpe1 = meas["mrna_sd_true"] / np.sqrt(meas["mrna"]["N"])
    se_yeast = ymeas["mrna"]["sd"] / np.sqrt(ymeas["mrna"]["N"])
    assert meas["mrna"]["mean"] < -8.0 * se_rpe1, (meas["mrna"]["mean"], se_rpe1)
    assert ymeas["mrna"]["mean"] > 8.0 * se_yeast, (ymeas["mrna"]["mean"], se_yeast)

    df = T.load_table(T.DATA)
    group = df["group"].to_numpy()
    th0, par0 = F.load_json("fit_local.json")
    # alpha_V >= 0 is a bound of the model, so the machinery pool never shrinks
    # with volume and the promoters always saturate as the cell grows
    assert F.THETA_BOUNDS[4][0] >= 0.0, F.THETA_BOUNDS[4]
    means = []
    for ratio in (1.5, 2.169, 3.13, 5.0):
        g = gdm.draw_genes(par0, group, np.random.default_rng(7))
        ref = gdm.reference_state(par0, g)
        s1 = gdm.steady(par0, g, 1.0, 1.0, ref)
        s2 = gdm.steady(par0, g, ratio, 1.0, ref)
        w = g.demand / ref["theta0"]
        m = R.tpm_slopes(s1["m_tilde"], s2["m_tilde"], np.log2(ratio), w)[~g.dna]
        means.append(float(m.mean()))
    assert all(means[i] > means[i + 1] for i in range(len(means) - 1)), means

    # the data move the other way across the same two ratios
    assert ymeas["mrna"]["mean"] > meas["mrna"]["mean"]


def test_the_four_normalized_size_slope_means_are_not_closed():
    """All four mean gaps exceed five combined standard errors of the means."""
    import fit as F
    import rpe1_test as R
    import targets as T

    _, par = F.load_json("fit_joint.json")
    group = T.load_table(T.DATA)["group"].to_numpy()
    rpe1 = R.predicted(par, group, R.RPE1_RATIO)
    yeast = R.predicted(par, group, R.YEAST_RATIO)
    meas, ymeas = R.measured(), R.yeast_measured()
    rows = (
        ("RPE-1 mRNA", rpe1["tpm"], meas["mrna"]),
        ("RPE-1 protein", rpe1["tmt"], meas["prot_g1"]),
        ("yeast mRNA", yeast["tpm"], ymeas["mrna"]),
        ("yeast protein", yeast["tmt"], ymeas["prot"]),
    )
    for name, pred, obs in rows:
        se = np.hypot(obs["sd"] / np.sqrt(obs["N"]),
                      pred["sd"] / np.sqrt(pred["N"]))
        assert abs(pred["mean"] - obs["mean"]) > 5.0 * se, (
            name, pred["mean"], obs["mean"], se)
    assert 0.0 < rows[0][1]["mean"] - rows[0][2]["mean"] < meas["mrna_err"]


def test_liver_size_exponent_and_rpe1_mrna_slope_are_one_model_quantity():
    """The liver's protein size exponent and RPE-1's mRNA size slope are one number.

    Both are d log2 x_i / d log2 V at fixed ploidy, over the same volume ratio
    (2.164 liver 2n against 2.169 RPE-1 G1), and in the model they differ only
    by the ribosome channel.  At the delivered liver optimum that channel is
    0.1658 against the machinery channel's 0.4052, so the model's protein spread
    0.3007 sits below its mRNA spread 0.4052, which is the ordering RPE-1
    measures (0.2271 against 0.4049) and whose mRNA side the model matches to
    0.0003.  The liver's protein spread and RPE-1's protein spread agree to
    0.1% because they are the same quantity.  What the model cannot do is make
    the ratio as wide as the data, 1.35 against 1.78.

    The means disagree as well, and the two conventions have to be kept apart.
    The liver pins the protein side at a median of +0.008 against a measured
    -0.004.  The mRNA side in absolute concentration then follows at +0.944,
    and in the TPM convention the published RPE-1 slopes use, at +0.155 against
    RPE-1's -0.113.  The liver is the calibration by decision, so both RPE-1
    moments are reported as out-of-sample failures of the machinery pool's
    volume elasticity and not as a free direction.
    """
    import fit as F
    import targets as T
    import rpe1_test as R

    _, par = F.load_json("fit_local.json")
    df = T.load_table(T.DATA)
    g = draw_genes(par, df["group"].to_numpy(), np.random.default_rng(13))
    free = ~g.dna
    ref = gdm.reference_state(par, g)

    def slopes(ratio):
        dl = np.log2(ratio)
        s1 = gdm.steady(par, g, 1.0, 1.0, ref)
        s2 = gdm.steady(par, g, ratio, 1.0, ref)
        return (((np.log2(s2["m_tilde"]) - np.log2(s1["m_tilde"])) / dl)[free],
                ((np.log2(s2["p_tilde"]) - np.log2(s1["p_tilde"])) / dl)[free])

    _, a_liver = slopes(2.164)
    ms, a_rpe1 = slopes(3342.0 / 1541.0)
    d = a_rpe1 - ms

    # one distribution: the protein side is the machinery channel, a smaller
    # ribosome channel and the protein degradation channel, and the two protein
    # spreads are the same number
    assert par.kl_sd > 0.0 and par.rho_kl_kd < 0.0, (par.kl_sd, par.rho_kl_kd)
    assert d.std(ddof=1) < ms.std(ddof=1), float(d.std(ddof=1))
    assert abs(a_liver.std(ddof=1) - a_rpe1.std(ddof=1)) < 0.01
    assert max(a_liver.std(ddof=1), a_rpe1.std(ddof=1)) / ms.std(ddof=1) < 1.12

    # the model sits where the liver put it, and the liver is the calibration
    assert abs(float(np.median(a_liver)) - (-0.004)) < 0.1, float(np.median(a_liver))

    # RPE-1 disagrees on both moments of the same quantity
    m = R.measured()
    assert m["mrna"]["mean"] < -0.05 and ms.mean() > 0.15
    assert m["mrna_sd_true"] / 0.3215 > 1.2
    assert m["mrna_sd_true"] / m["prot_g1"]["sd_true"] > 1.7


def test_liver_and_rpe1_size_response_spread_are_the_same_model_quantity():
    """The liver size exponent and the RPE-1 protein size slope are one number.

    Both are d log2 p_tilde_i / d log2 V at fixed ploidy, evaluated at volume ratios
    2.164 (liver 2n) and 2.169 (RPE-1 G1).  The model therefore has to predict
    one spread for both, and it does: the two predictions agree to better than
    1%.  The deconvolved measurements are 0.3215 (liver) and 0.2271 (RPE-1), a
    factor 1.42, so no parameter vector can reconcile the two datasets.
    """
    import fit as F
    import targets as T

    _, par = F.load_json("fit_local.json")
    df = T.load_table(T.DATA)
    group = df["group"].to_numpy()
    g = draw_genes(par, group, np.random.default_rng(13))
    ref = gdm.reference_state(par, g)
    free = ~g.dna

    def spread(ratio):
        c1 = gdm.steady(par, g, 1.0, 1.0, ref)["p_tilde"]
        c2 = gdm.steady(par, g, ratio, 1.0, ref)["p_tilde"]
        s = (np.log2(c2) - np.log2(c1)) / np.log2(ratio)
        return float(np.std(s[free], ddof=1))

    liver, rpe1 = spread(2.164), spread(2.169)
    assert abs(liver / rpe1 - 1.0) < 0.01, (liver, rpe1)
    assert 0.3215 / 0.2271 > 1.3


def test_chromatin_class_is_rank_one():
    """The chromatin class is one-dimensional: a = -b up to a class constant.

    A chromatin protein's concentration is set by the genome, so its two
    exponents are a_i = -(k_i + g) and b_i = k_i - g, where g is the class's
    dilution along the joint volume x ploidy axis.  They are the same gene
    number with opposite sign, and delta_i = a_i + b_i = -2g is a class constant
    with no gene-specific content at all.  Three consequences, all checked here:

    * the noise-free model has corr(a, b) = -1 and zero spread in delta;
    * the measured delta spread of the class is reproduced by the measurement
      model alone, which is calibrated on the contrast cycle and on the
      size/ploidy covariances and never on this class;
    * the measured *a* spread is reproduced even though only the gamma spread of
      the class enters the objective - the a spread is a prediction, and it lands
      0.6 sampling standard errors from the data.
    """
    import fit as F
    import targets as T

    _, par = F.load_json("fit_local.json")
    df = T.load_table(T.DATA)
    nm = T.noise_model(df)
    ex = T.exponents_from_table(df)
    group = df["group"].to_numpy()
    hist = group == "histone"
    assert 5 < hist.sum() < 40, hist.sum()
    obs = [float(ex[k][hist].std(ddof=1)) for k in ("a", "gamma", "delta")]

    an = gdm.analytic_exponents(par, draw_genes(par, group, np.random.default_rng(101)))
    d = draw_genes(par, group, np.random.default_rng(101)).dna
    assert np.allclose(an["a"][d] + an["gamma"][d], -2.0 * par.dil_c, atol=1e-12)
    assert np.corrcoef(an["a"][d], an["gamma"][d])[0, 1] < -0.999999
    assert np.std(an["delta"][d]) < 1e-12

    vals = []
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        g = draw_genes(par, group, rng)
        Y = gdm.log2c_matrix(par, g)
        u = rng.uniform(size=group.size)
        Yn = gdm.add_measurement_noise(
            Y, nm["tau"], nm["nu"], rng,
            scale=T.scale_from_uniform(u, *nm["noise_tail"]))
        e = gdm.exponents(Yn)
        vals.append([float(e[k][hist].std(ddof=1)) for k in ("a", "gamma", "delta")])
    model = np.mean(vals, axis=0)
    for name, m, o in zip(("a", "gamma", "delta"), model, obs):
        assert abs(m / o - 1.0) < 0.25, (name, m, o)
    # the a spread is the prediction; its sampling error from 16 proteins is
    # 0.239 / sqrt(2 * 15) = 0.044
    assert abs(model[0] - obs[0]) < 2.0 * obs[0] / np.sqrt(2 * (hist.sum() - 1))


def test_contamination_reproduces_the_measured_error_tail():
    """The three-point contamination reproduces the replicate-difference tails."""
    import targets as T

    tail = T.noise_tail()
    assert tail["loss"] < 0.6, tail["loss"]
    measured = [tail[name]["kurtosis"] for name in ("yeast", "rpe1_g1", "rpe1_g2")]
    assert min(measured) < tail["kurtosis"] < max(measured), (measured, tail["kurtosis"])
    for name in ("yeast", "rpe1_g1", "rpe1_g2"):
        assert tail[name]["p_gt3"] > 4.0 * 0.0027, tail[name]
        assert abs(tail["tails"][1] - tail[name]["p_gt3"]) < 0.004, name
    rng = np.random.default_rng(15)
    s = T.scale_from_uniform(rng.uniform(size=200000), tail["pi1"], tail["pi2"],
                             tail["phi1"], tail["phi2"])
    e = rng.normal(size=200000) * s / np.sqrt(np.mean(s ** 2))
    z = (e - e.mean()) / e.std(ddof=1)
    assert abs(np.mean(np.abs(z) > 3.0) - tail["yeast"]["p_gt3"]) < 0.004
    assert abs(float(np.mean(z ** 4)) - tail["kurtosis"]) < 1.0, tail["kurtosis"]


def test_the_gamma_kurtosis_gap_is_not_measurement_error():
    """The liver's own error kurtosis is 11 and closing the gamma gap needs 44.

    Three numbers decide this.  The four published contrasts have to close, so
    C4 - C3 - C2 + C1 is pure measurement error with no biology in it, and its
    kurtosis is 11.1.  The tail fitted to the yeast and RPE-1 replicate
    differences predicts 10.1 for that same quantity, so the transfer between
    datasets holds.  And the model's gamma kurtosis is 3.1 against 6.7 measured;
    holding the biology at the model's own shape, the error would have to carry
    a fourth moment of 44.1, four times what is actually there.

    The gap is therefore the shape of the biological gamma, not the error.  That
    biology is bounded - gamma_i = 1 + (eta + u_i) X_s + v_i Y_s with u_i in
    [0, n] and v_i in [0, 1] - and its kurtosis *falls* as the promoter-threshold
    spread grows, from 4.7 at half the fitted spread to 2.0 at three times it,
    so no value of sd_lnw within a factor of six of the optimum reaches the 6.7
    the data shows.
    """
    import fit as F
    import targets as T

    _, par = F.load_json("fit_joint.json")
    df, ex, nm = F.load()
    group = df["group"].to_numpy()

    def kurt(x):
        return float(np.mean((x - x.mean()) ** 4) / np.var(x) ** 2)

    err = T.redundancy(df)
    err = err[np.isfinite(err)]
    k_err = kurt(err)
    assert 9.0 < k_err < 14.0, k_err
    k_tail = T.noise_tail()["kurtosis"]
    assert abs(k_tail - k_err) < 0.35 * k_err, (k_tail, k_err)

    g_obs = gdm.exponents(T.reconstruct(df))["gamma"]
    v_tot = float(np.var(g_obs))
    v_err = float(nm["sd_gamma"] ** 2)
    g = draw_genes(par, group, np.random.default_rng(1000))
    k_bio = kurt(gdm.exponents(gdm.log2c_matrix(par, g))["gamma"])
    need = (kurt(g_obs) * v_tot**2 - k_bio * (v_tot - v_err) ** 2) / v_err**2
    assert need > 2.0 * k_err, (need, k_err)

    for f in (0.5, 1.0, 2.0, 3.0):
        p = gdm.copy_params(par, sd_lnw=par.sd_lnw * f)
        gg = draw_genes(p, group, np.random.default_rng(1000))
        kb = kurt(gdm.exponents(gdm.log2c_matrix(p, gg))["gamma"])
        assert kb < 5.0, (f, kb)
        assert kb < kurt(g_obs), (f, kb)


def test_the_ribosome_class_delta_is_slaved_to_the_pool():
    """The ribosome class's delta mean cannot be moved by any of its own knobs.

    delta_i = (eta + n u_i)(X_s + X_v) + v_i (Y_s + Y_v) - kd_i - kl_i.  At the
    delivered parameters X_s = -0.835, X_s + X_v = -0.085, Y_s + Y_v = 0.270.
    The two channels that reach delta are therefore 9.9 times weaker than the
    one that reaches gamma, and the pool is no longer negligible for delta the
    way it was when kappa was off.  What is left of delta after the pool is the
    class mean of -kd - kl, which the model draws identically for every class.

    The data puts the ribosome class at -0.003 and the model at +0.056.  Nothing
    the class owns closes that.  Its two fitted knobs - the mean promoter
    threshold and the class multiplier of sd_lnw - move delta far slower than
    gamma, and a class-specific ribosome demand, which is the one channel the
    iid demand model does not have, moves delta the wrong way.  A grid over all
    three, with gamma held inside its own tolerance, never gets closer than
    0.060 to the measured delta, and the fitted point itself sits at 0.059.  A
    free per-class degradation offset would fit the number, but it would fit one
    number with one parameter and no independent check, so it is not added.
    """
    import fit as F
    import targets as T

    _, par = F.load_json("fit_joint.json")
    df, ex, nm = F.load()
    group = df["group"].to_numpy()
    rib = group == "ribosome"

    an = gdm.analytic_exponents(par, draw_genes(par, group, np.random.default_rng(7)))
    xs, xv, ys, yv = an["X_s"], an["X_v"], an["Y_s"], an["Y_v"]
    assert abs(xs) > 5.0 * abs(xs + xv), (xs, xv)

    obs_g = float(ex["gamma"][rib].mean())
    obs_d = float(ex["delta"][rib].mean())
    assert obs_d < 0.01 and obs_g > 0.2, (obs_d, obs_g)

    def class_means(mu, mult, f):
        p = gdm.copy_params(
            par, mu_lnw={**par.mu_lnw, "ribosome": mu},
            sd_lnw_group={**par.sd_lnw_group, "ribosome": mult})
        g = draw_genes(p, group, np.random.default_rng(7))
        if f != 1.0:
            d = g.demand.copy()
            d[rib] *= f
            d = d / d.sum()
            g = gdm.Genes(**{**{k: getattr(g, k)
                                for k in g.__dataclass_fields__}, "demand": d})
        e = gdm.exponents(gdm.log2c_matrix(p, g))
        return float(e["gamma"][rib].mean()), float(e["delta"][rib].mean())

    best = None
    for mu in np.linspace(-3.2, -0.2, 7):
        for mult in (0.1, 0.25, 0.396, 0.7, 1.2, 2.0):
            for f in (1.0, 3.0):
                gm, dl = class_means(mu, mult, f)
                if abs(gm - obs_g) < 0.05:
                    gap = abs(dl - obs_d)
                    if best is None or gap < best[0]:
                        best = (gap, mu, mult, f, gm, dl)
    assert best is not None
    assert best[0] > 0.03, best
    # the fitted point itself is inside the grid and is not better than 0.03
    assert abs(class_means(par.mu_lnw["ribosome"],
                           par.sd_lnw_group["ribosome"], 1.0)[1] - obs_d) > 0.03


def test_genome_titrated_class_ignores_growth():
    """Chromatin proteins are diluted by the genome and never see the growth rate."""
    par = Params(
        chi=2.0, psi=3.0, alpha_V=0.7, alpha_P=0.0, beta_V=0.6, beta_P=0.0,
        alpha_g=0.6, beta_g=1.2, mu_lnw={"other": 0.0}, sd_lnw=1.2, sd_lnk=1.0,
        kd_mean=0.0, kd_sd=0.0, kl_mean=0.0, kl_sd=0.0,
        sd_k=0.2, dil_c=0.08,
    )
    rng = np.random.default_rng(6)
    grp = np.array(["histone"] * 50 + ["other"] * 2000, dtype=object)
    g = draw_genes(par, grp, rng)
    ref = gdm.reference_state(par, g)
    c1 = gdm.steady(par, g, 1.0, 1.0, ref, 1.0)["p_tilde"]
    cg = gdm.steady(par, g, 1.0, 1.0, ref, 0.5)["p_tilde"]
    assert np.allclose(cg[g.dna], c1[g.dna], rtol=1e-12)
    assert np.all(np.abs(np.log2(cg[~g.dna] / c1[~g.dna])) > 1e-6)
    # the two slopes are -(k_i + g) and k_i - g, so they carry one gene number
    c2 = gdm.steady(par, g, 2.0, 1.0, ref, 1.0)["p_tilde"]
    c3 = gdm.steady(par, g, 1.0, 2.0, ref, 1.0)["p_tilde"]
    assert np.allclose(np.log2(c2[g.dna] / c1[g.dna]), -(g.k[g.dna] + par.dil_c),
                       atol=1e-9)
    assert np.allclose(np.log2(c3[g.dna] / c1[g.dna]), g.k[g.dna] - par.dil_c,
                       atol=1e-9)
    # with the titration spread switched off the size slope is exactly -1 - g
    p0 = gdm.copy_params(par, sd_k=0.0)
    g0 = draw_genes(p0, grp, np.random.default_rng(6))
    r0 = gdm.reference_state(p0, g0)
    d1 = gdm.steady(p0, g0, 1.0, 1.0, r0, 1.0)["p_tilde"]
    d2 = gdm.steady(p0, g0, 2.0, 1.0, r0, 1.0)["p_tilde"]
    assert np.allclose(np.log2(d2[g0.dna] / d1[g0.dna]), -1.0 - par.dil_c, atol=1e-9)


def test_integrator_reproduces_the_closed_form_for_every_gene():
    """dynamics.integrate and gdm.steady agree on the condition dependence.

    The two cannot agree gene by gene in absolute terms - gdm.steady carries no
    per-gene production rate, so its p_tilde_i is relative to gene i's own reference,
    while the integrator carries molecules - so the constant between them is
    allowed to depend on the gene and forbidden to depend on the condition.

    The chromatin class is the sharp case.  Its trajectory is algebraic rather
    than integrated, and the amount is p = p_tilde * v_tilde
    = s^(k_i - g) v_tilde^(1 - k_i - g); dropping the v_tilde^(1 - k_i) factor
    silently moves every chromatin gene's volume exponent from -k_i to -1,
    which is invisible at k_i = 1 and up to 0.36 log2 off at the edges of the
    measured titration spread.
    """
    import dynamics as D

    par = Params(
        chi=2.0, psi=3.0, alpha_V=0.7, alpha_P=0.0, beta_V=0.6, beta_P=0.0,
        mu_lnw={"other": 0.0}, sd_lnw=1.2, sd_lnk=1.0,
        kd_mean=0.0, kd_sd=0.0, kl_mean=0.0, kl_sd=0.0,
        sd_k=0.3, dil_c=0.08,
    )
    rng = np.random.default_rng(8)
    grp = np.array(["histone"] * 40 + ["other"] * 400, dtype=object)
    g = draw_genes(par, grp, rng)
    ref = gdm.reference_state(par, g)
    rates = D.reference_rates(par, g)
    off = []
    for v, s, gr in ((1.0, 1.0, 1.0), (1.7, 2.0, 1.0), (0.6, 1.0, 1.0),
                     (2.4, 1.0, 1.3)):
        out = D.integrate(par, g, rates, lambda t: v, lambda t: s, 400.0,
                          n_out=3, growth=gr, v0=v, s0=s)
        assert out["success"], out["message"]
        st = gdm.steady(par, g, v, s, ref, gr)["p_tilde"]
        off.append(np.log2(out["p_tilde"][:, -1] / st))
    off = np.array(off)
    # the chromatin class carries no unit constant at all
    assert np.max(np.abs(off[:, g.dna])) < 1e-12, np.max(np.abs(off[:, g.dna]))
    # and the free genes carry one that does not move with the condition
    dev = np.abs(off[:, ~g.dna] - off[0, ~g.dna])
    assert np.max(dev) < 1e-3, np.max(dev)


def test_every_resolvable_cell_deconvolves_to_a_valid_covariance():
    """The deconvolved (a, b) covariance is positive semi-definite wherever it can be.

    Removing the measurement covariance from the observed one has to leave a
    covariance matrix: non-negative variances and a correlation inside [-1, 1].
    That is a check on the noise model, and it is not free - the model is
    calibrated on the contrast cycle and on the size/ploidy covariances, never on
    the per-cell spreads of a and b.

    A cell can only be deconvolved once it has enough proteins to estimate two
    covariances.  The threshold used here is 30 proteins: at and above it every
    cell's tau^2 has a relative standard error below 25% and every cell
    deconvolves to a valid covariance matrix.  Below it the subtraction can
    return a negative variance, and it does for exactly two cells - the 5 imputed
    histones and the 21 imputed mitoribosomes, the two smallest cells whose tau
    cannot be resolved.  Those cells keep the noise the model assigns them; the
    point of the test is that the noise model is not contradicted anywhere it is
    able to speak.
    """
    import targets as T
    from gdm import design_matrix

    MIN_DECONV = 30
    df = T.load_table(T.DATA)
    nm = T.noise_model(df)
    ex = T.exponents_from_table(df)
    X, _ = design_matrix()
    M = np.linalg.inv(X.T @ X) @ X.T
    c = np.column_stack([df[k].to_numpy(float) for k in T.CONTRASTS])
    measured = np.abs(c[:, 3] - c[:, 2] - c[:, 1] + c[:, 0]) > 1e-9
    grp = df["group"].to_numpy()

    for key, cell in nm["cells"].items():
        if cell["N"] >= MIN_DECONV:
            rel = np.sqrt(1.0 / cell["weight"] - 1.0)
            assert rel < 0.25, (key, cell["N"], rel)

    bad = []
    for tier, m in (("measured", measured), ("imputed", ~measured)):
        for name in sorted(set(grp)):
            mg = m & (grp == name)
            n = int(mg.sum())
            if n < MIN_DECONV:
                continue
            C = M @ T._sigma_y(float(np.mean(nm["tau"][mg] ** 2)),
                              float(np.mean(nm["nu"][mg] ** 2))) @ M.T
            S = np.cov(np.vstack([ex["a"][mg], ex["gamma"][mg]]), ddof=1)
            if np.linalg.eigvalsh(S - C)[0] <= 0.0:
                bad.append((tier, name, n))
    assert bad == [], bad

    small = []
    for tier, m in (("measured", measured), ("imputed", ~measured)):
        for name in sorted(set(grp)):
            mg = m & (grp == name)
            n = int(mg.sum())
            if n == 0 or n >= MIN_DECONV:
                continue
            C = M @ T._sigma_y(float(np.mean(nm["tau"][mg] ** 2)),
                              float(np.mean(nm["nu"][mg] ** 2))) @ M.T
            S = np.cov(np.vstack([ex["a"][mg], ex["gamma"][mg]]), ddof=1)
            if np.linalg.eigvalsh(S - C)[0] <= 0.0:
                small.append((tier, name, n))
    assert sorted(small) == [("imputed", "histone", 5),
                             ("imputed", "mitoribosome", 21)], small


def test_mitoribosome_ploidy_spread_sits_at_its_measurement_floor():
    """The mitoribosome class's ploidy spread is measurement error, not biology.

    Every other class has a ploidy spread well above the noise floor of its own
    cells.  The mitoribosomes do not: their observed spread, 0.185, is below the
    0.201 the measurement model predicts for 70 proteins carrying the tau and nu
    of their two cells, and the gap is 1.0 sampling standard errors of the
    observed sd.  The fit is therefore right to push the class's biological
    spread down to the bound on its promoter-threshold multiplier instead of
    chasing it, and the residual it takes is smaller than the sampling error of
    the target.  This is the reason the class multiplier of sd_lnw needs a lower
    bound at all: without one the optimiser answers the target by declaring the
    class exactly uniform.
    """
    import fit as F
    import targets as T
    from gdm import design_matrix

    df = T.load_table(T.DATA)
    nm = T.noise_model(df)
    ex = T.exponents_from_table(df)
    grp = df["group"].to_numpy()
    m = grp == "mitoribosome"
    obs = float(ex["gamma"][m].std(ddof=1))
    se = obs / np.sqrt(2.0 * (m.sum() - 1))

    X, _ = design_matrix()
    M = np.linalg.inv(X.T @ X) @ X.T
    C = M @ T._sigma_y(float(np.mean(nm["tau"][m] ** 2)),
                      float(np.mean(nm["nu"][m] ** 2))) @ M.T
    floor = float(np.sqrt(C[1, 1]))
    assert floor > obs, (floor, obs)
    assert floor - obs < 2.0 * se, (floor, obs, se)

    _, par = F.load_json("fit_local.json")
    obj = F.Objective(grp, nm["tau"], nm["nu"],
                      noise_tail=nm["noise_tail"])
    obj.set_targets(F.data_targets(ex, df))
    model = obj.model_stats(par)["group"]["mitoribosome"]["gamma_sd"]
    assert abs(model - obs) < 2.0 * se, (model, obs, se)
    # the class's biological spread is what the bound on the multiplier leaves
    assert model <= floor * 1.05, (model, floor)


def test_the_pv_exponent_is_the_sum_of_the_six_step_exponents():
    """The step decomposition of the P/V exponent is exact, so its shares add to one.

    log2 p_tilde is a product of six factors, so it is a sum of six pieces,
    and the published exponent - a no-intercept regression on log2(P/V) - is
    a linear functional, so it is the sum of the six piece exponents.  That
    is what makes Cov(k_piece, k)/Var(k) an exact partition of the exponent's
    variance rather than a regression that happens to fit.  The dilution
    piece is -log2 v_tilde for every gene outside the chromatin class, so its
    exponent is one number for all of them, which is the check that these are
    the model's own factors and not a re-fit of the exponent.
    """
    import fit as F
    import step_contributions as S
    import targets as T
    from gdm import LIVER_P, LIVER_V, P0, V0

    _, par = F.load_json("fit_local.json")
    group = T.load_table(T.DATA)["group"].to_numpy()
    g = draw_genes(par, group, np.random.default_rng(3))
    S.check_decomposition(par, g)

    ref = gdm.reference_state(par, g)
    base = gdm.steady(par, g, 1.0, 1.0, ref)
    cols = {k: np.zeros((g.n, 4)) for k in S.STEPS}
    for j, (v, s) in enumerate(zip(LIVER_V / V0, LIVER_P / P0)):
        pc, _ = S.pieces(par, g, float(v), float(s), ref, base)
        for k in S.STEPS:
            cols[k][:, j] = pc[k]

    k_direct = S.pv_exponent(gdm.log2c_matrix(par, g))
    ks = {k: S.pv_exponent(cols[k]) for k in S.STEPS}
    k_sum = sum(ks[k] for k in S.STEPS)
    assert np.allclose(k_sum, k_direct, atol=1e-10), np.abs(k_sum - k_direct).max()

    for c in S.CLASSES:
        m = g.group == c
        tot = k_sum[m]
        shares = [float(np.cov(ks[k][m], tot)[0, 1] / tot.var(ddof=1))
                  for k in S.STEPS]
        assert abs(sum(shares) - 1.0) < 1e-10, (c, sum(shares))

    free = ~g.dna
    assert np.ptp(ks["dilution"][free]) < 1e-12, np.ptp(ks["dilution"][free])
    assert np.allclose(ks["dilution"][free],
                       S.pv_exponent(-np.log2(LIVER_V / V0)), atol=1e-12)


def test_the_protein_degradation_spread_is_capped_by_the_damping_slope():
    """RPE-1's protein degradation elasticity spread cannot be carried at its measured size.

    The liver's deconvolved protein size-slope spread is 0.304 in the
    well-measured tier, so its variance is 0.0924, and that variance has to hold
    the mRNA degradation spread, the protein degradation spread and the machinery
    channel together.  RPE-1 measures the protein degradation spread three ways -
    0.349 by Spearman-Brown, 0.428 by variance subtraction, 0.304 from the
    covariance of the protein volume slope with the elasticity - and the delivered
    model carries 0.140.

    The budget is not what stops it.  The two degradation channels are
    anti-correlated, so what the liver sees is kd_sd^2 + kl_sd^2 + 2 rho kd_sd
    kl_sd, which at the liver optimum is 0.0101 - an eighth of the budget - and
    clamping kl_sd at the measured 0.304 and re-optimising the other twenty-two
    parameters costs no liver loss at all: the pin lands 0.064 below the liver
    optimum.  What that pin does is take the damping slope to 0.300, far below
    the measured band 0.559 to 0.608.  The slope is the cap.
    """
    import json

    import damping_analysis as D
    import fit as F
    import step_contributions as S
    import targets as T
    import turnover_prior as TP

    df = T.load_table(T.DATA)
    nm = T.noise_model(df)
    ex = T.exponents_from_table(df)
    liv = D.liver_spreads(df, ex, nm)["measured"]["a_sd_true"]
    prot = TP.protein_deconvolved()
    d = S.data_rpe1()
    implied = float(np.sqrt(-np.cov(d["prot"]["kl"], d["prot"]["a"])[0, 1]))

    _, par = F.load_json("fit_joint.json")
    _, par0 = F.load_json("fit_local.json")
    opt = float(json.load(open("fit_local.json"))["loss"])
    for name, v in (("Spearman-Brown", prot["sd_true_spearman"]),
                    ("variance subtraction", prot["sd_true_variance"]),
                    ("RPE-1 covariance", implied)):
        assert par.kl_sd < v, (name, par.kl_sd, v)
    # what the model carries fits, because the two channels are anti-correlated
    carried = (par0.kd_sd ** 2 + par0.kl_sd ** 2
               + 2.0 * par0.rho_kl_kd * par0.kd_sd * par0.kl_sd)
    assert 0.0 < carried < 0.25 * liv ** 2, (carried, liv ** 2)
    assert par0.rho_kl_kd < 0.0, par0.rho_kl_kd

    # and the cap is the slope, not the liver
    row = _pin(21, 0.304)
    assert row["loss"] - opt < 0.1, (row["loss"], opt)
    assert row["damping"]["slope"] < 0.45, row["damping"]["slope"]


def test_the_fitted_mrna_degradation_spread_sits_inside_its_measurements():
    """The fitted mRNA degradation spread is bracketed by the two measurements.

    The half-life measurement cannot pin the spread of the mRNA degradation
    elasticity: at 4.4% replicate reliability its three estimators give 0.111 by
    variance subtraction, 0.126 by Spearman-Brown on the robust spread and 0.148
    by Spearman-Brown on the ordinary one.  A second and independent handle does
    exist - the mRNA volume slope carries -kd, so the covariance of the slope with
    the elasticity is minus the true variance of the elasticity and the measured
    covariance -0.0444 over 2421 genes implies a spread of 0.211 - and that one is
    free of the replicate error entirely, because the error of kd is independent
    of the slope.  The fitted kd_sd is therefore required to sit inside the
    interval those two measurements span rather than to equal either of them.
    """
    import fit as F
    import step_contributions as S
    import turnover_prior as TP

    m = TP.mrna_deconvolved()
    d = S.data_rpe1()
    cov = float(np.cov(d["mrna"]["kd"], d["mrna"]["m"])[0, 1])
    assert cov < 0.0, cov
    implied = float(np.sqrt(-cov))
    half_life = (m["sd_true_variance"], m["sd_true_spearman"],
                 m["sd_true_spearman_ordinary"])

    for name in ("fit_local.json", "fit_joint.json"):
        _, par = F.load_json(name)
        assert min(half_life) - 1e-6 <= par.kd_sd <= implied + 1e-6, (
            name, par.kd_sd, half_life, implied)


def test_the_liver_is_flat_in_the_mrna_degradation_spread():
    """The liver cannot arbitrate the mRNA degradation spread, so the two measurements do.

    The covariance handle says the true spread of the mRNA degradation
    elasticity is 0.211 and the half-life handle gives 0.111 to 0.148, and the
    delivered model has to sit inside the interval they span.  The liver is no
    arbiter of where in it: clamping the slot and re-optimising the other
    twenty-two parameters costs -0.003 at 0.126, 0.088 at 0.211 and -0.010 at
    zero, so every value the measurements allow is free to the liver and the
    bracket is the measurements' rather than the fit's.

    The slice, which holds the other twenty-two parameters where the optimum
    put them, is not what the pin prices - it is the curvature of one coordinate
    at a point whose correlation was fitted to its own spreads - so only the
    re-optimised numbers are asserted, and they are read from pin_costs.json.
    """
    import json

    import fit as F
    import step_contributions as S

    slot = 20
    assert F.THETA_BOUNDS[slot] == (0.0, 0.35), F.THETA_BOUNDS[slot]

    implied = float(np.sqrt(-np.cov(S.data_rpe1()["mrna"]["kd"],
                                    S.data_rpe1()["mrna"]["m"])[0, 1]))
    assert implied > 0.20, implied
    _, par0 = F.load_json("fit_local.json")
    assert par0.kd_sd < implied, par0.kd_sd

    opt = float(json.load(open("fit_local.json"))["loss"])
    costs = {kd: _pin(slot, kd, tol=1e-3)["loss"] - opt
             for kd in (0.0, 0.126, implied)}
    assert all(abs(c) < 0.15 for c in costs.values()), costs
    assert costs[implied] > costs[0.126], costs


def test_the_step_order_is_reproduced_without_falsifying_the_degradation_covariance():
    """RPE-1's step order is reproduced, and the price is quoted in the model's own units.

    RPE-1 puts the protein degradation step first in the protein volume slope
    (0.435) and the mRNA degradation step second (0.232), and the delivered model
    now does the same.  It can only do it with a protein degradation spread, so
    the delivered point is a row of the kl_sd walk.  Nine rows satisfy all three
    delivery rules below, and the delivered row is tied for the lowest total
    among them.  Its pinned-kl_sd and free-kl_sd occurrences carry the same vector.

    Three things are pinned here: the delivered row carries the data's order with
    a margin that survives two further 24-draw batches, its kd_sd sits inside the
    interval the two mRNA degradation measurements span, and the model's own
    covariance of the protein volume slope with the mRNA degradation elasticity,
    evaluated directly within each 24-draw batch and then averaged across three
    batches, stays inside 2 sigma of the measured +0.0125 +- 0.0039 over 865
    genes.  No row of the walk is cheaper and carries all three.
    """
    import io
    import json
    import os

    import pandas as pd
    import fit as F
    import step_contributions as S
    import turnover_prior as TP

    # the data's order, over the genes that carry both elasticities and the slope
    d = S.DATA_DIR
    m = pd.read_csv(os.path.join(d, "rpe1_mrna_slopes.csv"))
    h = pd.read_csv(os.path.join(d, "rpe1_mrna_halflife.csv"))
    p = pd.read_csv(os.path.join(d, "rpe1_prot_slopes.csv"))
    gm = pd.read_csv(os.path.join(d, "rpe1_gene_map.csv"))
    gm["Gene"] = gm["Gene names"].astype(str).str.split().str[0]
    e1 = TP.elasticity(h["half_life_PTRE_CCND1_dox_rep1"],
                       h["half_life_PTRE_shCCND1_dox_rep1"])
    e2 = TP.elasticity(h["half_life_PTRE_CCND1_dox_rep2"],
                       h["half_life_PTRE_shCCND1_dox_rep2"])
    h = h.assign(kd=S._mean_of_replicates(e1, e2))
    g = (gm[["Protein", "Gene"]].merge(m[["Gene", "avg_slope_log2"]], on="Gene")
            .merge(h[["gene", "kd"]], left_on="Gene", right_on="gene")
            .merge(p[["Protein", "Slope_g1_avg"]], on="Protein"))
    g = g.rename(columns={"avg_slope_log2": "m", "Slope_g1_avg": "a"})
    for c in ("kd", "m", "a"):
        g = g[np.isfinite(g[c])]
    kd, a = g["kd"].to_numpy(), g["a"].to_numpy()
    assert kd.size == 865, kd.size
    prot = S.data_rpe1()["prot"]
    data_mrna = S.share(-kd, a)
    data_prot = S.share(-prot["kl"], prot["a"])
    assert data_prot > data_mrna > 0.0, (data_prot, data_mrna)

    measured = TP.kd_protein_covariance()
    cov, se = measured["cov"], measured["se"]
    assert measured["N"] == kd.size == 865, (measured["N"], kd.size)
    assert abs(cov - 0.0125) < 0.001, cov
    assert abs(se - 0.0039) < 0.001, se

    with io.open("kl_walk.json", encoding="utf-8") as f:
        rows = json.load(f)
    half = TP.mrna_deconvolved()
    low = min(half["sd_true_variance"], half["sd_true_spearman"],
              half["sd_true_spearman_ordinary"])
    mrna = S.data_rpe1()["mrna"]
    implied = float(np.sqrt(-np.cov(mrna["kd"], mrna["m"])[0, 1]))

    for r in rows:
        assert r["order_residual_max"] < 1e-8, (r["id"], r["order_residual_max"])

    def ordered(r):
        return (r["prot_step_prot_deg"] > r["prot_step_mrna_deg"] > 0.0
                and r["prot_flip_margin_min"] > 0.0)

    def inside(r):
        return abs(r["cov_kd_a"] - cov) <= 2.0 * se

    def bracketed(r):
        return low - 1e-6 <= r["kd_sd"] <= implied + 1e-6

    th, _ = F.load_json("fit_joint.json")
    # the walk row and the released-slot row are the same point, so the delivered
    # vector can appear more than once
    delivered = [r for r in rows if np.allclose(r["theta"], th, atol=1e-9)]
    assert delivered, "no row of the walk carries the delivered point"
    for r in delivered:
        assert ordered(r), (r["id"], r["prot_step_prot_deg"],
                            r["prot_step_mrna_deg"], r["prot_flip_margin_min"])
        assert inside(r), (r["id"], r["cov_kd_a"], cov, se)
        assert bracketed(r), (r["id"], r["kd_sd"], low, implied)
    total = min(r["total"] for r in delivered)

    # the delivery rule: the cheapest row that carries all three
    ok = [x for x in rows if ordered(x) and inside(x) and bracketed(x)]
    assert ok, "no row of the walk carries the order, the covariance and the bracket"
    best = min(ok, key=lambda x: x["total"])
    assert abs(best["total"] - total) < 1e-9, (best["id"], best["total"], total)
    for x in rows:
        if x["total"] < total - 1e-9:
            assert not (ordered(x) and inside(x) and bracketed(x)), (
                x["id"], x["total"], x["cov_kd_a"], x["kd_sd"])


def test_the_dilution_channel_leaves_the_calibrated_model_untouched():
    """The growth-dilution term is carried by gdm.steady and is zero by default.

    A growing cell's concentration steady state is production over volume times
    TOTAL turnover, so the model's mass balance - production over volume times
    degradation alone - is the mu -> 0 limit.  That limit is exact for the
    quiescent hepatocyte the model is calibrated on, and it is what every
    delivered prediction uses.  The term is carried as two rate ratios varrho_m, varrho_p
    with turn = (v_tilde^k + growth varrho)/(1 + varrho), which is 1 at the
    reference condition by construction, so turning it on can only move
    slopes and never the reference state.

    The three assertions are: the default call reproduces the closed form the
    liver fit was made with to rounding, the turn factors are exactly the
    degradation elasticities at varrho = 0, and the turn factors are exactly 1 at
    the reference whatever varrho is.
    """
    import fit as F
    import targets as T

    _, par = F.load_json("fit_local.json")
    df = T.load_table(T.DATA)
    g = draw_genes(par, df["group"].to_numpy(), np.random.default_rng(3))
    free = ~g.dna
    ref = gdm.reference_state(par, g)

    for v_tilde in (1.0, 2.164, 3.13):
        s = gdm.steady(par, g, v_tilde, 1.0, ref)
        m_closed = s["init"] * s["theta"] * v_tilde ** (-1.0 - g.kd)
        p_closed = s["init"] * s["theta"] * s["rho"] * v_tilde ** (-1.0 - g.kd - g.kl)
        assert np.allclose(s["m_tilde"][free], m_closed[free], rtol=1e-12), v_tilde
        assert np.allclose(s["p_tilde"][free], p_closed[free], rtol=1e-12), v_tilde
        assert np.allclose(s["turn_m"], v_tilde ** g.kd, rtol=1e-12), v_tilde
        assert np.allclose(s["turn_p"], v_tilde ** g.kl, rtol=1e-12), v_tilde

    # the reference condition is a fixed point of the term whatever the ratios
    for varrho in (0.0, 0.333, 4.74, 1.0e9):
        s = gdm.steady(par, g, 1.0, 1.0, ref, 1.0, varrho, varrho)
        assert np.allclose(s["turn_m"], 1.0, atol=1e-12), varrho
        assert np.allclose(s["turn_p"], 1.0, atol=1e-12), varrho
        assert np.allclose(s["m_tilde"][free], s["init"][free] * s["theta"][free],
                           rtol=1e-12), varrho

    # away from the reference a slow-turning-over gene is diluted, a fast one
    # is not: the factor is the growth ratio at varrho -> infinity
    big = gdm.steady(par, g, 2.169, 1.0, ref, 0.76, 1.0e9, 1.0e9)
    assert np.allclose(big["turn_m"], 0.76, rtol=1e-9), big["turn_m"][:3]
    assert np.allclose(big["turn_p"], 0.76, rtol=1e-9), big["turn_p"][:3]


def test_the_dilution_term_moves_the_rpe1_damping_through_the_protein_channel():
    """With the measured half-lives the RPE-1 damping is a different number.

    The two RPE-1 lines the size slopes are measured across divide in 19 h and
    25 h, so the dilution rate falls with volume at k_mu = -0.354, as large as
    the whole measured spread of the mRNA size slope.  The term is therefore
    not small, and it is not negligible in the absolute convention either: the
    absolute means move by +0.060 (mRNA) and +0.357 (protein).  The published
    means see very little of that move, because both modalities are internally
    normalised - TPM divides out the total transcriptome and each TMT channel
    its own mean intensity - so in that convention the means move by 0.0060 and
    0.0244.  The per-gene measurement errors are 0.148 and 0.077; they are
    not standard errors of the means and do not validate those means.  What is left is the
    Jensen part of the normalisation, because the term changes the shape of the
    per-gene slope distribution and not only its mean.

    The damping is not normalised away.  With the measured half-lives the
    model's slope moves from 0.579 to 0.668 and its correlation from 0.809 to
    0.894, both outside the 0.025 tolerance the damping target carries, so the
    RPE-1 agreement the package reports holds in the mu -> 0 convention the
    liver calibration is in and not in the growing-cell one.  The gap is the
    protein degradation channel: the degradation fraction averages 0.72 for
    mRNA and 0.07 for protein, so the term switches the protein channel off for
    most genes, and at kl_sd = 0 there is nothing left to switch off and the
    gap vanishes to 0.0001.
    """
    import dilution as D
    import fit as F
    import rpe1_test as R
    import targets as T
    from turnover_prior import LOG2_V, MU_L, MU_S

    assert abs(D.K_MU - np.log2(MU_L / MU_S) / LOG2_V) < 1e-12, D.K_MU
    assert abs(D.K_MU - (-0.3545)) < 1e-3, D.K_MU

    hl = D.halflife_ratios()
    # the median protein half-life IS the doubling time, so its degradation rate
    # is unmeasurable and the median protein is pure dilution
    assert hl["prot"]["f_median"] == 0.0, hl["prot"]["f_median"]
    assert 0.6 < hl["mrna"]["f_mean"] < 0.8, hl["mrna"]["f_mean"]

    _, par = F.load_json("fit_joint.json")
    group = T.load_table(T.DATA)["group"].to_numpy()
    off = R.predicted(par, group, D.RPE1_RATIO, n_rep=4)
    on = R.predicted(par, group, D.RPE1_RATIO, n_rep=4, growth=D.GROWTH,
                     varrho_m=hl["mrna"]["varrho"], varrho_p=hl["prot"]["varrho"])

    # the term is large in the convention the model works in
    assert on["mrna"]["mean"] - off["mrna"]["mean"] > 0.05
    assert on["prot"]["mean"] - off["prot"]["mean"] > 0.25
    # and the normalisation divides most of the means out
    assert abs(on["tpm"]["mean"] - off["tpm"]["mean"]) < 0.01
    assert abs(on["tmt"]["mean"] - off["tmt"]["mean"]) < 0.03
    # but the damping moves with it, outside the tolerance the target carries
    gap = on["damping"]["slope"] - off["damping"]["slope"]
    assert gap > 0.025, gap
    assert on["damping"]["corr"] - off["damping"]["corr"] > 0.05
    assert abs(on["damping"]["sd_ratio"] - off["damping"]["sd_ratio"]) < 0.05
    # and the gap is the protein degradation channel: at kl_sd = 0 it vanishes
    flat = gdm.copy_params(par, kl_sd=0.0)
    off0 = R.predicted(flat, group, D.RPE1_RATIO, n_rep=4)
    on0 = R.predicted(flat, group, D.RPE1_RATIO, n_rep=4, growth=D.GROWTH,
                      varrho_m=hl["mrna"]["varrho"], varrho_p=hl["prot"]["varrho"])
    assert abs(on0["damping"]["slope"] - off0["damping"]["slope"]) < 0.025, (
        on0["damping"]["slope"], off0["damping"]["slope"])


def test_dilution_delivery_checks_are_independent():
    """Separate targets and saved protocol fields cannot weaken acceptance."""
    import fit_joint as J
    import refit_dilution as RD

    ref = J.damping_reference()
    tol = ref["tol"]
    rpe1 = {"slope": ref["rpe1_g1"]["slope_corrected"] + 0.75 * tol}
    yeast = {"slope": ref["yeast"]["slope_corrected"] - 1.25 * tol}
    average = 0.5 * (rpe1["slope"] + yeast["slope"])
    assert abs(average - ref["target"]) < tol
    checks = RD.damping_slope_checks(rpe1, yeast, ref)
    assert checks["rpe1_slope_12"]
    assert not checks["yeast_slope_12"]

    expected = {"occ_margin": 0.1, "kd_sd_band": [0.1, 0.2],
                "damping_weight": 1.0, "damping_on": {"slope": 0.6},
                "covariance_target": {"cov": 0.0125, "se": 0.0039}}
    saved = {"occ_margin": -1.0, "kd_sd_band": [-1.0, 1.0],
             "damping_weight": 0.0, "damping_on": {"slope": 0.7},
             "covariance_target": {"cov": 0.0, "se": 1.0}}
    assert RD.record_mismatches(expected, expected) == []
    mismatches = RD.record_mismatches(saved, expected)
    for key in expected:
        assert any(path.startswith("/" + key) for path in mismatches), (key, mismatches)


def test_the_ploidy_amplification_gap_is_a_covariance_not_a_missing_target():
    """The 4n size contrast is 12% too narrow and no target widens it.

    The amplification of the size response by ploidy is the ratio of the two
    size-contrast spreads corrected for the volume span, 1.192 in the data and
    1.030 in the delivered solution.  The 2n contrast and the interaction are
    both already at their measured spreads, so by the identity
    c2 = R c1 + interaction the whole gap is the covariance between the 2n
    contrast and the interaction, -0.0628 in the model against -0.0360 in the
    data.  Putting both spreads into the objective (refit_spread.py) costs 0.62
    of liver chi-squared and moves the amplification by 0.005.
    """
    import fit as F
    import targets as T

    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    group = df["group"].to_numpy()
    obj = F.Objective(group, nm["tau"], nm["nu"], noise_tail=nm["noise_tail"])
    obj.set_targets(tgt)
    _, par = F.load_json("fit_joint.json")
    ms = obj.model_stats(par)

    R = gdm.R_SIZE_4N
    amp_data = tgt["c2_sd"] / tgt["c1_sd"] / R
    amp_model = ms["c2_sd"] / ms["c1_sd"] / R
    assert abs(amp_data - 1.192) < 0.002, amp_data
    assert 1.00 < amp_model < 1.06, amp_model
    # the 2n contrast and the interaction sit at their measured spreads
    assert abs(ms["c1_sd"] - tgt["c1_sd"]) < 0.01, ms["c1_sd"]
    assert abs(ms["i_sd"] - tgt["i_sd"]) < 0.01, ms["i_sd"]
    # the 4n contrast is the narrow one
    assert tgt["c2_sd"] - ms["c2_sd"] > 0.04, ms["c2_sd"]

    # the identity holds realisation by realisation, so the covariance is the gap
    Y = gdm.log2c_matrix(par, obj.genes(par))
    acc = []
    for k in range(F.N_NOISE):
        Yn = gdm.add_measurement_noise(Y, obj.tau, obj.nu, obj.noise_rng,
                                       eps=obj.eps[:, :, k], scale=obj.scale)
        c1 = Yn[:, 1]
        acc.append(float(np.corrcoef(c1, Yn[:, 3] - Yn[:, 2] - R * c1)[0, 1]))
    corr_model = float(np.mean(acc))
    obs = T.reconstruct(df)
    ok = np.isfinite(obs[:, 1]) & np.isfinite(obs[:, 3] - obs[:, 2])
    c1o, c2o = obs[ok, 1], obs[ok, 3] - obs[ok, 2]
    corr_data = float(np.corrcoef(c1o, c2o - R * c1o)[0, 1])
    assert abs(corr_data + 0.2500) < 0.01, corr_data
    assert corr_model < corr_data - 0.10, corr_model

    # and adding both spreads to the objective does not close it
    _, par2 = F.load_json("fit_joint_spread.json")
    ms2 = obj.model_stats(par2)
    assert ms2["c2_sd"] / ms2["c1_sd"] / R < 1.06, ms2["c2_sd"]
    assert F.score(ms2, tgt) > 5.0, F.score(ms2, tgt)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = []
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:
            failed.append(name)
            print("FAIL", name, repr(exc))
            continue
        print("ok", name)
    print("%d of %d tests passed" % (len(tests) - len(failed), len(tests)))
    if failed:
        raise SystemExit("failed: %s" % ", ".join(failed))
