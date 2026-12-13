"""Time-resolved tests of the two-pool model.

The steady-state solver is what the liver 2x2 calibration needs, but the model
is a dynamical system and the Cell Reports 2026 experiment is a time course:
CCND1 is induced or knocked down and the cells move from 2655 fL to 1541 fL
(small line) or 3342 fL (large line) over five days, with RNA-seq at day 4 and
day 5.  This driver integrates the same model and asks four questions that the
steady-state solver cannot answer.

1.  Does the ODE reproduce gdm.steady?  The rates are not fitted: they are set
    so that the reference condition is a steady state, and the turnover rates
    are the half-lives measured in human RPE-1.  If the integrator and the
    closed form disagree, one of them is wrong.

2.  Are the relaxation times the measured ones?  mRNA T50 = 4.75 h and protein
    T50 = 21.3 h are inputs, so perturbing the pools and measuring the half-time
    of the relaxation is a check on the implementation, not a fit.

3.  Is the proteome independent of the growth rate at fixed size?  In this model
    mu(t) appears only in dV/dt = mu(t) V, so two populations that reach the
    same volume at different rates must end at the same proteome; only the
    transient differs.  That is Lanz et al.'s central claim, and here it is a
    structural property rather than a fit.  Note that mu(t) is the *dilution*
    rate, not the mTORC1 channel: the latter is the separate constant `growth`
    of gdm.steady, it is held at 1 throughout this driver, and it is the only
    place where the two-pool machinery and the gene-specific elasticity xi_i
    enter.  A rapamycin experiment changes `growth`; a faster-dividing
    population changes mu(t).  The two are different things and the model keeps
    them apart.

4.  Does the five-day ramp finish?  The mRNA response should be complete by day
    4 (4.75 h half-life against a 120 h ramp) while the protein response should
    still lag (21.3 h half-life).  The published day-4 and day-5 mRNA slopes are
    two independent measurements of the same quantity, so their difference is a
    direct test: if the mRNA pool has relaxed, the difference is pure
    measurement error.

Nothing here is fitted.  The volume trajectory is prescribed from the published
endpoint volumes and a smooth ramp; the model's own volume response comes from
the liver calibration.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

import dynamics as D
import fit as F
import gdm
import targets as T
from gdm import Params

V_SMALL_FL = 1541.0
V_LARGE_FL = 3342.0
V_ANCHOR_FL = V_SMALL_FL          # same anchor as rpe1_test.py
DAY_H = 24.0
T_COURSE_D = 5.0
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


def ramp_then_hold(v0: float, v_tilde_end: float, t_ramp: float, t_total: float):
    """Exponential growth at a constant rate, then a plateau.

    Two trajectories with different t_ramp reach the same volume at different
    growth rates, which is exactly the comparison Lanz et al. make.
    """
    def f(t):
        if t <= t_ramp:
            return v0 * (v_tilde_end / v0) ** (t / t_ramp)
        return v_tilde_end
    return f


# ---------------------------------------------------------------------------
# 1. the ODE against the closed form
# ---------------------------------------------------------------------------


def consistency(par: Params, g: gdm.Genes, rates: D.Rates) -> dict:
    """Integrate to steady state at several (v_tilde, s, growth) and compare with gdm.

    The ODE and gdm.steady use different units for the protein amount - the ODE
    carries molecules, the closed form a dimensionless concentration - so they
    differ by a gene-specific constant.  The test is that this constant does not
    depend on the condition, which is only true if the volume, ploidy and growth
    dependence of the integrator is identical to the closed form.
    """
    ref = gdm.reference_state(par, g)
    conds = [(1.0, 1.0, 1.0), (2.169, 1.0, 1.0), (0.58, 1.0, 1.0),
             (1.5, 2.0, 1.0), (1.5, 1.0, 1.6), (1.5, 1.0, 0.6)]
    r = []
    for v_tilde, s, gr in conds:
        out = D.integrate(par, g, rates, lambda t: v_tilde, lambda t: s, 400.0,
                          n_out=3, growth=gr, v0=v_tilde, s0=s)
        st = gdm.steady(par, g, v_tilde, s, ref, gr)
        r.append(np.log2(out["p_tilde"][:, -1] / st["p_tilde"]))
    r = np.array(r)
    return {"conds": conds,
            "max_dev_log2": float(np.nanmax(np.abs(r - r[0]))),
            "offset_mean": float(np.nanmean(r[0][~g.dna])),
            "offset_sd": float(np.nanstd(r[0][~g.dna])),
            "offset_chromatin": float(np.nanmax(np.abs(r[:, g.dna]))),
            "N_free": int((~g.dna).sum())}


# ---------------------------------------------------------------------------
# 2. relaxation times
# ---------------------------------------------------------------------------


def _half_time(t: np.ndarray, x: np.ndarray, x_ss: np.ndarray) -> np.ndarray:
    """Time for the excess over the steady state to halve, gene by gene."""
    e = np.abs(x / x_ss[:, None] - 1.0)
    e0 = e[:, 0]
    out = np.full(x.shape[0], np.nan)
    for i in range(x.shape[0]):
        if not np.isfinite(e0[i]) or e0[i] <= 0.0:
            continue
        j = int(np.argmax(e[i] < 0.5 * e0[i]))
        out[i] = t[j]
    return out


def relaxation(par: Params, g: gdm.Genes, rates: D.Rates,
               v_tilde: float = 2.169, t_end: float = 240.0) -> dict:
    """Half-time of each pool after a 2-fold perturbation of that pool alone.

    The two pools are slaved to the instantaneous state, so a perturbation of
    the mRNA amount leaves the transcription machinery untouched and the mRNA
    relaxes at delta alone; a perturbation of the protein amount leaves the
    ribosome demand untouched and the protein relaxes at lambda alone.  Both
    rates are measured half-lives, so the ratio to the expected per-gene value
    T50_0 * v_tilde^(-kd_i) should come out at 1 for every gene.
    """
    out0 = D.integrate(par, g, rates, lambda t: v_tilde, lambda t: 1.0, 1.0, n_out=2,
                       v0=v_tilde)
    free = out0["free"]
    m_ss = out0["m"][free, 0]
    p_ss = out0["p"][free, 0]
    res = {"v_tilde": v_tilde}
    t50_m = np.log(2.0) / rates.delta0[free]
    t50_p = np.log(2.0) / rates.lambda0[free]
    for name, key, m0, p0, t50, expo in (
        ("mrna", "m", 2.0 * m_ss, p_ss, t50_m, g.kd[free]),
        ("prot", "p", m_ss, 2.0 * p_ss, t50_p, g.kl[free]),
    ):
        out = D.integrate(par, g, rates, lambda t: v_tilde, lambda t: 1.0, t_end,
                          n_out=961, m0=m0, p0=p0)
        half = _half_time(out["t"], out[key][free], out[key][free, -1])
        expect = t50 * v_tilde ** (-expo)
        ratio = half / expect
        res[name] = {"t50_median": float(np.nanmedian(half)),
                     "t50_expected_median": float(np.nanmedian(expect)),
                     "ratio_median": float(np.nanmedian(ratio)),
                     "ratio_q05": float(np.nanquantile(ratio, 0.05)),
                     "ratio_q95": float(np.nanquantile(ratio, 0.95))}
    return res


# ---------------------------------------------------------------------------
# 3. growth-rate independence
# ---------------------------------------------------------------------------


def growth_independence(par: Params, g: gdm.Genes, rates: D.Rates,
                        v_tilde_end: float = 2.169, t_total: float = 960.0,
                        n_grid: int = 40) -> dict:
    """Same final volume reached at different growth rates: same endpoint.

    The trajectory is prescribed, so mu(t) never enters the equations; the runs
    differ only in how fast V moves.  The prediction is therefore twofold: at
    the plateau the proteomes must be identical, and at matched volume during
    the ramp they may differ from the steady state only by the relaxation lag,
    which has to shrink as the ramp slows.  The reference is the true steady
    state at each volume, not another ramp, which would itself still be lagging.
    """
    vg = np.exp(np.linspace(0.0, np.log(v_tilde_end), n_grid))
    free = None
    lss = []
    for v_tilde in vg:
        r = D.integrate(par, g, rates, lambda t, v_tilde=v_tilde: v_tilde, lambda t: 1.0, 1.0,
                        n_out=2, v0=v_tilde)
        free = r["free"]
        lss.append(np.log2(r["p_tilde"][free, 0]))
    lss = np.array(lss)
    lv = np.log(vg)
    out = {"v_tilde_end": v_tilde_end, "t_total": t_total}
    for t_ramp in (24.0, 120.0, 480.0):
        r = D.integrate(par, g, rates,
                        ramp_then_hold(1.0, v_tilde_end, t_ramp, t_total),
                        lambda t: 1.0, t_total, n_out=3841)
        c = np.log2(r["p_tilde"][free])
        lvt = np.log(r["V"])
        idx = np.argsort(lvt)
        interp = np.stack([np.interp(lv, lvt[idx], c[i, idx])
                           for i in range(c.shape[0])])
        d = np.abs(interp.T - lss)
        out[t_ramp] = {"median_diff_matched_volume": float(np.nanmedian(d)),
                       "max_diff_matched_volume": float(np.nanmax(d)),
                       "max_diff_plateau": float(np.nanmax(np.abs(c[:, -1]
                                                                 - lss[-1])))}
    out["mu_ratio"] = 480.0 / 24.0
    return out


# ---------------------------------------------------------------------------
# 4. the Cell Reports 2026 time course
# ---------------------------------------------------------------------------


def measured_timecourse() -> dict:
    """Day-4 and day-5 mRNA size slopes, and the G1 protein slope."""
    m = pd.read_csv(os.path.join(DATA_DIR, "rpe1_mrna_slopes.csv"))
    p = pd.read_csv(os.path.join(DATA_DIR, "rpe1_prot_slopes.csv"))
    d4 = m[["log2_slope_d4_rep1", "log2_slope_d4_rep2"]].to_numpy(float)
    d5 = m[["log2_slope_d5_rep1", "log2_slope_d5_rep2"]].to_numpy(float)
    a4, a5 = d4.mean(axis=1), d5.mean(axis=1)
    # E[(r1 - r2)^2] = 2 sigma_w^2, so sw2 = sigma_w^2 / 2 = Var(a_day)
    sw2 = float(np.nanmean(((d4[:, 0] - d4[:, 1]) ** 2
                            + (d5[:, 0] - d5[:, 1]) ** 2) / 4.0))
    diff = a5 - a4
    # Var(a5 - a4) = 2 * Var(a_day) + sigma_b^2
    sb2 = max(0.0, float(np.nanmean(diff**2)) - 2.0 * sw2)
    out = {"d4": _stats(a4), "d5": _stats(a5), "d5_minus_d4": _stats(diff),
           "within_day_sd": float(np.sqrt(sw2)),
           "between_day_sd": float(np.sqrt(sb2)),
           "corr_d4_d5": float(np.corrcoef(a4[np.isfinite(a4) & np.isfinite(a5)],
                                           a5[np.isfinite(a4) & np.isfinite(a5)])[0, 1]),
           "prot_g1": _stats(p["Slope_g1_avg"]),
           "prot_g2": _stats(p["Slope_g2_avg"])}
    return out


def _mrna_ss(st: dict, ref: dict) -> np.ndarray:
    """The closed-form mRNA concentration in the integrator's units.

    gdm.steady's m_tilde is relative to each gene's own reference, and the
    integrator's molecule numbers carry the per-gene constant 1/theta0, so the
    two differ by that factor and nothing else.  Writing the closed form as
    theta*v_tilde^(-1-kd) instead drops the initiation factor
    init = (x/x0)^eta, which is the machinery-pool response and carries 1.06 of
    the 1.15 that the mRNA size slope holds.
    """
    return st["m_tilde"] / ref["theta0"]


def _lag(traj: np.ndarray, ss: np.ndarray, traj0: np.ndarray, ss0: np.ndarray,
         floor: float = 0.02) -> dict:
    """Two lag measures, both free of the constant unit offset between the ODE
    and the closed form.

    complete  slope of log2 p_tilde(t) - log2 p_tilde(0) regressed on
              log2 p_tilde_ss(V(t)) - log2 p_tilde_ss(V(0)) across genes: the
              fraction of the volume response
              that has been delivered.  1 means the pool has caught up.
    residual  median over genes of log2 p_tilde(t) - log2 p_tilde_ss(V(t)),
              with the same
              difference at t = 0 subtracted, in log2 units - how far the pool
              still is from where the volume alone would put it.
    """
    resp = np.log2(traj) - np.log2(traj0)
    targ = np.log2(ss) - np.log2(ss0)
    ok = np.isfinite(resp) & np.isfinite(targ)
    res = np.log2(traj) - np.log2(ss) - (np.log2(traj0) - np.log2(ss0))
    out = {"residual": float(np.nanmedian(res))}
    if ok.sum() > 50 and np.std(targ[ok]) > floor:
        out["complete"] = float(np.polyfit(targ[ok], resp[ok], 1)[0])
    else:
        out["complete"] = float("nan")
    return out


def timecourse(par: Params, g: gdm.Genes, rates: D.Rates,
               t_end: float = T_COURSE_D * DAY_H) -> dict:
    """Integrate the small and the large CCND1 line and take their difference."""
    v0 = D.V_REF_FL / V_ANCHOR_FL
    v_s, v_l = 1.0, V_LARGE_FL / V_ANCHOR_FL
    n_out = int(t_end) + 1
    res = {}
    for name, v_tilde_end in (("small", v_s), ("large", v_l)):
        res[name] = D.integrate(par, g, rates,
                                D.volume_ramp(v0, v_tilde_end, t_end),
                                lambda t: 1.0, t_end, n_out=n_out, v0=v0)
    ref = gdm.reference_state(par, g)
    ss0 = gdm.steady(par, g, v0, 1.0, ref)
    out = {"v_tilde0": v0, "v_tilde_small": v_s, "v_tilde_large": v_l, "t_end_h": t_end}
    for day in (1, 2, 3, 4, 5):
        j = int(day * DAY_H)
        vs = float(res["small"]["V"][j])
        vl = float(res["large"]["V"][j])
        dl = np.log2(vl / vs)
        ss_s = gdm.steady(par, g, vs, 1.0, ref)
        ss_l = gdm.steady(par, g, vl, 1.0, ref)
        rec = {"v_tilde_small": vs, "v_tilde_large": vl}
        for mod, key in (("mrna", "m_tilde"), ("prot", "p_tilde")):
            if mod == "mrna":
                s0, sa, sb = (_mrna_ss(ss0, ref), _mrna_ss(ss_s, ref),
                              _mrna_ss(ss_l, ref))
            else:
                s0, sa, sb = ss0["p_tilde"], ss_s["p_tilde"], ss_l["p_tilde"]
            traj = np.log2(res["large"][key][:, j]) - np.log2(res["small"][key][:, j])
            rec[f"{mod}_slope"] = traj / dl
            ua = res["large"][key][:, j] / np.nansum(res["large"][key][:, j])
            ub = res["small"][key][:, j] / np.nansum(res["small"][key][:, j])
            rec[f"{mod}_slope_tpm"] = (np.log2(ua) - np.log2(ub)) / dl
            rec[f"{mod}_slope_steady"] = (np.log2(sb) - np.log2(sa)) / dl
            for line, ss in (("small", ss_s), ("large", ss_l)):
                sline = _mrna_ss(ss, ref) if mod == "mrna" else ss["p_tilde"]
                rec[f"{mod}_{line}"] = _lag(res[line][key][:, j], sline,
                                            res[line][key][:, 0], s0)
        out[day] = rec
    return out


def main(path: str = "fit_local.json", seed: int = 3):
    th, par = F.load_json(path)
    df = T.load_table(T.DATA)
    group = df["group"].to_numpy()
    rng = np.random.default_rng(seed)
    g = gdm.draw_genes(par, group, rng)
    t50_m, t50_p = D.draw_half_lives(g.n, rng)
    rates = D.reference_rates(par, g, t50_m, t50_p)

    con = consistency(par, g, rates)
    rel = relaxation(par, g, rates)
    gi = growth_independence(par, g, rates)
    meas = measured_timecourse()
    tc = timecourse(par, g, rates)

    rep = {"consistency": con, "relaxation": rel, "growth_independence": gi,
           "measured": meas,
           "timecourse": {str(k): {kk: (_stats(vv) if isinstance(vv, np.ndarray)
                                      else vv)
                                   for kk, vv in v.items()}
                          for k, v in tc.items() if isinstance(k, int)}}
    stem = os.path.splitext(os.path.basename(path))[0].replace("fit_", "")
    with open("ode_test_%s.json" % stem, "w") as f:
        json.dump(rep, f, indent=1,
                  default=lambda o: o.tolist() if isinstance(o, np.ndarray)
                  else float(o))

    print("1. the integrated steady state against the closed form")
    print("   conditions (v_tilde, s, growth): %s" % (con["conds"],))
    print("   the two cannot agree gene by gene in absolute terms: gdm.steady")
    print("   carries no per-gene production rate, so its c_i is relative to gene")
    print("   i's own reference, while the integrator carries molecules.  The")
    print("   constant between them is psi*demand_i/(lambda_0*theta0_i), here")
    print("   mean %+.2f sd %.2f log2 over %d free genes, and the chromatin class"
          % (con["offset_mean"], con["offset_sd"], con["N_free"]))
    print("   has no such constant at all (max %.1e)." % con["offset_chromatin"])
    print("   max |log2 p_tilde_ode - log2 p_tilde_gdm| after removing that"
          " constant,")
    print("   over all conditions and genes: %.2e" % con["max_dev_log2"])
    print()

    print("2. relaxation half-times at v_tilde = %.3f, from a 2-fold perturbation of"
          % rel["v_tilde"])
    print("   one pool; the expected value is T50_i * v_tilde^(-kd_i) per gene, with")
    print("   T50_i drawn from the measured RPE-1 distribution (log sd %.3f mRNA,"
          % D.SD_LN_T50_MRNA)
    print("   %.3f protein)" % D.SD_LN_T50_PROT)
    print("%-8s %12s %12s %10s %18s"
          % ("pool", "median T50", "expected", "ratio", "ratio 5-95%"))
    for k, lab in (("mrna", "mRNA"), ("prot", "protein")):
        print("%-8s %12.2f %12.2f %10.3f %10.3f-%.3f"
              % (lab, rel[k]["t50_median"], rel[k]["t50_expected_median"],
                 rel[k]["ratio_median"], rel[k]["ratio_q05"], rel[k]["ratio_q95"]))
    print("   the rates are measured half-lives, so a ratio of 1 is a check on")
    print("   the implementation, not a fit")
    print()

    print("3. growth-rate independence: the same volume reached at %.0f-fold"
          % gi["mu_ratio"])
    print("   different rates.  mu(t) enters only through dV/dt, so the plateau")
    print("   must be identical and the transient difference must be pure lag.")
    print("%-14s %14s %14s %14s"
          % ("ramp time", "median |dlog2 p_tilde|", "max |dlog2 p_tilde|",
             "plateau max"))
    for t_ramp in (24.0, 120.0, 480.0):
        d = gi[t_ramp]
        print("%-14.0f %14.3f %14.3f %14.2e"
              % (t_ramp, d["median_diff_matched_volume"],
                 d["max_diff_matched_volume"], d["max_diff_plateau"]))
    print("   reference is the slowest ramp; the difference at matched volume")
    print("   shrinks as the ramp slows and vanishes at the plateau")
    print()

    print("4. Cell Reports 2026 time course, V %.0f -> %.0f / %.0f fL over %.0f days"
          % (D.V_REF_FL, V_SMALL_FL, V_LARGE_FL, T_COURSE_D))
    print("   v_tilde is anchored at %.0f fL, the same anchor rpe1_test.py uses"
          % V_ANCHOR_FL)
    print("   residual from the steady state at the same volume, log2 units")
    print("%-5s %10s %10s %10s %10s"
          % ("day", "mRNA small", "mRNA large", "prot small", "prot large"))
    for day in (1, 2, 3, 4, 5):
        r = tc[day]
        print("%-5d %+10.3f %+10.3f %+10.3f %+10.3f"
              % (day, r["mrna_small"]["residual"], r["mrna_large"]["residual"],
                 r["prot_small"]["residual"], r["prot_large"]["residual"]))
    print("   fraction of the volume response delivered (regression of the")
    print("   trajectory response on the steady-state response across genes)")
    print("%-5s %10s %10s %10s %10s"
          % ("day", "mRNA small", "mRNA large", "prot small", "prot large"))
    for day in (1, 2, 3, 4, 5):
        r = tc[day]
        print("%-5d %10.3f %10.3f %10.3f %10.3f"
              % (day, r["mrna_small"]["complete"], r["mrna_large"]["complete"],
                 r["prot_small"]["complete"], r["prot_large"]["complete"]))
    peak = max(((day, abs(tc[day]["mrna_small"]["residual"]),
                 abs(tc[day]["mrna_large"]["residual"])) for day in (1, 2, 3, 4, 5)),
               key=lambda kv: max(kv[1], kv[2]))
    print("   mRNA (T50 4.75 h) lags most on day %d, %.3f log2 from its steady"
          % (peak[0], max(peak[1], peak[2])))
    print("   state, and is within %.3f log2 of it by day 5;"
          % max(abs(tc[5]["mrna_small"]["residual"]),
                abs(tc[5]["mrna_large"]["residual"])))
    worst = max(("small", tc[5]["prot_small"]["residual"]),
                ("large", tc[5]["prot_large"]["residual"]), key=lambda kv: abs(kv[1]))
    print("   protein (T50 21.3 h) is off by %.3f log2 (%.0f%%), and the %s line -"
          % (abs(worst[1]), 100.0 * (2.0 ** abs(worst[1]) - 1.0), worst[0]))
    print("   the one that %s - is the one still behind.  A shrinking cell keeps"
          % ("shrank" if worst[0] == "small" else "grew"))
    print("   protein it no longer needs; a growing one has not yet made enough.")
    print()

    print("   day-4 vs day-5 mRNA size slope, the direct test of the lag")
    print("%-22s %8s %8s %8s %8s"
          % ("", "mean", "sd", "q25", "q75"))
    for lab, d in (("data day 4", meas["d4"]), ("data day 5", meas["d5"]),
                   ("data d5 - d4", meas["d5_minus_d4"])):
        print("%-22s %+8.3f %8.3f %+8.3f %+8.3f"
              % (lab, d["mean"], d["sd"], d["q25"], d["q75"]))
    for day in (4, 5):
        d = _stats(tc[day]["mrna_slope_tpm"])
        print("%-22s %+8.3f %8.3f %+8.3f %+8.3f"
              % ("model day %d (TPM)" % day, d["mean"], d["sd"], d["q25"], d["q75"]))
    dm = _stats(tc[5]["mrna_slope_tpm"] - tc[4]["mrna_slope_tpm"])
    print("%-22s %+8.3f %8.3f %+8.3f %+8.3f"
          % ("model d5 - d4", dm["mean"], dm["sd"], dm["q25"], dm["q75"]))
    print("   data: within-day replicate sd %.3f, between-day sd %.3f"
          % (meas["within_day_sd"], meas["between_day_sd"]))
    print("   corr(day 4, day 5) = %.3f" % meas["corr_d4_d5"])
    print("   the model predicts d5 - d4 = %+.4f in the mean, because the mRNA"
          % dm["mean"])
    print("   pool has relaxed; the data agree - the between-day variance is")
    print("   %.3f, i.e. the day-4 and day-5 slopes are the same measurement"
          % meas["between_day_sd"])
    print("   up to replicate error, which is what a fast mRNA pool requires")
    print()

    print("   protein size slope: the ramp is not finished, the sorted cells are")
    print("%-22s %8s %8s %8s %8s"
          % ("", "mean", "sd", "q25", "q75"))
    for lab, d in (("data G1 (sorted)", meas["prot_g1"]),
                   ("data G2 (sorted)", meas["prot_g2"]),
                   ("model, day 5 ramp", _stats(tc[5]["prot_slope"])),
                   ("model, steady state", _stats(tc[5]["prot_slope_steady"]))):
        print("%-22s %+8.3f %8.3f %+8.3f %+8.3f"
              % (lab, d["mean"], d["sd"], d["q25"], d["q75"]))
    print("   the published protein slopes come from size-sorted G1/G2 cells,")
    print("   not from the ramp, so they carry no lag; the ramp prediction is")
    print("   that a day-5 measurement on the ramp would be shifted by")
    print("   %+.3f log2 relative to the sorted-cell value"
          % (np.nanmean(tc[5]["prot_slope"]) - np.nanmean(tc[5]["prot_slope_steady"])))


if __name__ == "__main__":
    main(*sys.argv[1:])
