"""Fit liver summaries and one damping term.

The joint objective compares the model RPE-1 slope with the mean of two
measured slopes (RPE-1 and yeast). The reported fit also uses burst-based
bounds on eta. A bare weight scan here does not impose those bounds.
See refit_final.burst_band and MODEL.md for the selection protocol.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy.optimize import minimize

import fit as F
import gdm

RPE1_RATIO = 3342.0 / 1541.0


def damping_reference() -> dict:
    """The measured damping on the matched gene sets, deconvolved on both axes.

    RPE-1 G1 corrected for mRNA measurement error is 0.596 and yeast is 0.571;
    the yeast value is not corrected because the yeast mRNA slope has no
    published replicate.  The target is their mean and the tolerance is the gap
    between them, which is the scale on which the two datasets disagree.
    """
    import rpe1_test as R

    g1 = R.measured()["damping_g1"]
    y = R.yeast_measured()["damping"]
    return {"rpe1_g1": g1, "yeast": y,
            "target": 0.5 * (g1["slope_corrected"] + y["slope_corrected"]),
            "tol": abs(g1["slope_corrected"] - y["slope_corrected"])}

# sd_lnk is the log spread of the ribosome affinity thresholds, the same kind of
# object as sd_lnw, the log spread of the promoter thresholds.  Left unbounded
# the optimiser reaches the damping cheaply by sending sd_lnk to 14, which makes
# the ribosome occupancy bimodal - at the w=1 solution 41% of genes sit above
# rho = 0.9 and 46% below 0.1, with 13% in between - so that v = 1 - rho acquires
# a large spread.  That is not a ribosome occupancy distribution; it is an
# unconstrained direction.  A log spread of 2 already puts rho across roughly
# 0.12-0.88, which is broad, so the cap is set there and the cost of the damping
# is measured through the legitimate channel instead.
SD_LNK_MAX = 2.0
SD_LNK_PENALTY = 1e4

# The same pathology reaches the occupancy through psi instead of sd_lnk: with
# psi at its upper bound the pool is 96% bound and 90% of genes sit below
# rho = 0.1, which is not a ribosome occupancy distribution either.  The rule is
# therefore stated on the distribution itself - the middle band 0.1 <= rho <= 0.9
# has to dominate both tails.  The liver optimum has 0.749 in the middle against
# 0.250 in the empty tail, and the solution the scan reaches with psi = 3.4 has
# 0.716; the one with psi = 49.6 has 0.096 against 0.904 and is refused.
OCC_PENALTY = 1e4

# The optimiser runs inside the physical bounds defined once in fit.py; the
# damping term must not be allowed to buy its slope by leaving the cell.
THETA_BOUNDS = F.THETA_BOUNDS


def params(theta, eta_fixed: float | None = None, kl_fixed: float | None = None):
    """The parameter vector with eta and kl_sd pinned, theta[14] and theta[21].

    A fixed value is useful for sensitivity scans. In the reference fit
    eta varies within an interval estimated from five burst replicates.

    kl_sd is pinned when the price of the measured protein degradation spread
    is being traced, which is what the step-ordering profile does: the RPE-1
    data want sd(kl) around 0.30 and the liver budget only admits it through
    rho_kl_kd, so the profile walks kl_sd while rho_kl_kd stays free.
    """
    if eta_fixed is None and kl_fixed is None:
        return F.unpack(theta)
    th = np.array(theta, dtype=float)
    if eta_fixed is not None:
        th[14] = eta_fixed
    if kl_fixed is not None:
        th[21] = kl_fixed
    return F.unpack(th)


def damping(par, group: np.ndarray, ratio: float = RPE1_RATIO,
            seed: int = 7, growth: float = 1.0,
            varrho_m=None, varrho_p=None) -> dict:
    """Protein size slope regressed on mRNA size slope, with optional dilution."""
    rng = np.random.default_rng(seed)
    g = gdm.draw_genes(par, group, rng)
    ref = gdm.reference_state(par, g)
    vm = vp = 0.0
    if varrho_m is not None:
        vm = varrho_m[rng.integers(0, len(varrho_m), g.n)]
    if varrho_p is not None:
        vp = varrho_p[rng.integers(0, len(varrho_p), g.n)]
    s1 = gdm.steady(par, g, 1.0, 1.0, ref, 1.0, vm, vp)
    s2 = gdm.steady(par, g, ratio, 1.0, ref, growth, vm, vp)
    d = np.log2(ratio)
    # the mRNA concentration is init * s * theta / (v_tilde * turn_m), and init carries
    # the initiation elasticity eta; leaving it out would drop X_v*eta from the
    # mRNA slope while keeping it in the protein slope.  turn_m is 1 in the
    # delivered mu -> 0 convention and v_tilde^kd with the dilution term on.
    mu = (np.log2(s2["m_tilde"]) - np.log2(s1["m_tilde"])) / d
    pc = (np.log2(s2["p_tilde"]) - np.log2(s1["p_tilde"])) / d
    ok = np.isfinite(mu) & np.isfinite(pc)
    rho = s1["rho"][~g.dna]
    return {
        "slope": float(np.polyfit(mu[ok], pc[ok], 1)[0]),
        "corr": float(np.corrcoef(mu[ok], pc[ok])[0, 1]),
        "sd_ratio": float(pc[ok].std(ddof=1) / mu[ok].std(ddof=1)),
        "sd_m": float(mu[ok].std(ddof=1)),
        "sd_p": float(pc[ok].std(ddof=1)),
        "share_saturated": float(np.mean(rho > 0.9)),
        "share_empty": float(np.mean(rho < 0.1)),
        "share_intermediate": float(np.mean((rho >= 0.1) & (rho <= 0.9))),
    }


class Joint(F.Objective):
    """The liver objective plus a penalty on the mRNA -> protein damping."""

    def __init__(self, group, tau, nu, weight: float = 1.0,
                 sd_lnk_max: float = SD_LNK_MAX, noise_tail=None,
                 eta_fixed: float | None = None, occ_margin: float = 0.0,
                 kl_fixed: float | None = None):
        super().__init__(group, tau, nu, noise_tail=noise_tail,
                         eta_fixed=eta_fixed, kl_fixed=kl_fixed)
        self.weight = weight
        self.sd_lnk_max = sd_lnk_max
        self.eta_fixed = eta_fixed
        self.kl_fixed = kl_fixed
        self.occ_margin = occ_margin
        ref = damping_reference()
        self.target, self.tol = ref["target"], ref["tol"]

    def __call__(self, theta):
        base = super().__call__(theta)
        if base >= 1e9:
            return base
        par = params(theta, self.eta_fixed, self.kl_fixed)
        over = max(0.0, par.sd_lnk - self.sd_lnk_max)
        d = damping(par, self.group)
        tails = (max(d["share_saturated"], d["share_empty"])
                 - d["share_intermediate"] + self.occ_margin)
        s = (base
             + self.weight * ((d["slope"] - self.target) / self.tol) ** 2
             + SD_LNK_PENALTY * over ** 2
             + OCC_PENALTY * max(0.0, tails) ** 2)
        return s if np.isfinite(s) else 1e9


def occupancy(par, group: np.ndarray, seed: int = 7) -> dict:
    """Ribosome occupancy at the reference, as a check that the fit stays physical."""
    g = gdm.draw_genes(par, group, np.random.default_rng(seed))
    st = gdm.steady(par, g, 1.0, 1.0, gdm.reference_state(par, g))
    rho = st["rho"]
    return {"sd_lnk": float(par.sd_lnk),
            "rho_q": [float(x) for x in np.quantile(rho, [0.05, 0.25, 0.5, 0.75, 0.95])],
            "share_saturated": float(np.mean(rho > 0.9)),
            "share_empty": float(np.mean(rho < 0.1)),
            "share_intermediate": float(np.mean((rho >= 0.1) & (rho <= 0.9)))}


def start_points(th0, n: int, seed: int = 11) -> list:
    """The liver optimum plus n-1 perturbations inside the physical bounds.

    A start is the optimum moved by up to 15% of each parameter's own bound
    range, so the starts differ in every direction the bounds allow and never
    leave them.
    """
    lo, hi = F.lower(), F.upper()
    x0 = np.clip(np.asarray(th0, float), lo, hi)
    span = hi - lo
    rng = np.random.default_rng(seed)
    pts = [x0]
    for _ in range(n - 1):
        pts.append(np.clip(x0 + rng.uniform(-0.15, 0.15, x0.size) * span, lo, hi))
    return pts


def polish(obj, x0, maxfev: int, bounded: bool, passes: int = 4, bounds=None):
    """Powell from x0, restarted from its own output while the total improves.

    Powell's direction set degenerates on this objective: at w = 1 three starts
    returned totals of 18.3, 42.7 and 70.1, and at w = 8 they returned 105, 222
    and 423.  Restarting from where it stopped rebuilds the direction set, so
    each start is run again up to `passes` times and the best pass is kept.
    A single pass that fails to improve is not a reason to stop: the next
    rebuild routinely finds several units, so the run only ends after two
    consecutive passes that do not improve.
    """
    best, history = None, []
    x = np.asarray(x0, float)
    bounds = THETA_BOUNDS if bounds is None else bounds
    stall = 0
    for _ in range(passes):
        r = minimize(obj, x, method="Powell",
                     bounds=bounds if bounded else None,
                     options={"maxfev": maxfev, "ftol": 1e-6, "xtol": 1e-5})
        history.append(float(r.fun))
        if best is None or r.fun < best.fun:
            best = r
        stall = stall + 1 if len(history) > 1 and history[-1] > history[-2] - 1e-3 else 0
        if stall >= 2:
            break
        x = r.x
    return best, history


def main(path: str = "fit_local.json", weights=(1.0, 4.0, 16.0), maxfev: int = 4000,
         bounded: bool = True, starts: int = 1, seed_path: str = "",
         eta_fixed: float | None = None, passes: int = 4,
         kl_fixed: float | None = None):
    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    th_liver, par_liver = F.load_json(path)
    th0, par0 = th_liver, par_liver
    group = df["group"].to_numpy()
    tail = nm["noise_tail"]
    # the reported liver loss has to be the one the joint objective actually
    # minimised, so it is built with the same pins; a base objective without
    # them would score the optimiser's free theta[14] and theta[21], which the
    # damping term never sees
    base_obj = F.Objective(group, nm["tau"], nm["nu"], noise_tail=tail,
                           eta_fixed=eta_fixed, kl_fixed=kl_fixed)
    base_obj.set_targets(tgt)
    if seed_path:
        # restart the whole curve from the best point a previous scan found, so
        # that a weight whose own run stalled is not reported as the trade-off
        blob = json.load(open(seed_path))
        th0 = (np.array(blob[-1]["theta"], float) if isinstance(blob, list)
               else np.array(blob["theta"], float))
        th0 = F.migrate_theta(th0)
        par0 = F.unpack(th0)
        print("seeded from %s" % seed_path, flush=True)
    if eta_fixed is not None:
        print("eta pinned at %.4f" % eta_fixed, flush=True)
    if kl_fixed is not None:
        print("kl_sd pinned at %.4f" % kl_fixed, flush=True)
    d0 = damping(par_liver, group)
    ref = damping_reference()
    g1 = ref["rpe1_g1"]
    print("start: liver loss %.3f, damping slope %.3f (corr %.3f, sd ratio %.3f),"
          % (base_obj(th_liver), d0["slope"], d0["corr"], d0["sd_ratio"]))
    print("       target %.3f +- %.3f (RPE-1 G1 %.3f, yeast %.3f)"
          % (ref["target"], ref["tol"], g1["slope_corrected"],
             ref["yeast"]["slope_corrected"]), flush=True)
    print("       measured on the matched set, both errors removed: corr %.3f "
          "sd_m %.3f sd_p %.3f"
          % (g1["corr_true"], g1["sd_m_true"], g1["sd_p_true"]), flush=True)
    print("       bounds %s" % ("on" if bounded else "OFF"), flush=True)

    rows = [{"weight": 0.0, "liver": float(base_obj(th_liver)),
             "total": float(base_obj(th_liver)),
             "damping": d0, "occupancy": occupancy(par_liver, group)}]
    print("w %5.1f  liver %7.3f  damping %.3f (corr %.3f)  sd_m %.3f sd_p %.3f  "
          "sd_lnk %.3f  rho intermediate %.3f"
          % (0.0, rows[0]["liver"], d0["slope"], d0["corr"], d0["sd_m"], d0["sd_p"],
             par_liver.sd_lnk, rows[0]["occupancy"]["share_intermediate"]), flush=True)
    for w in weights:
        obj = Joint(group, nm["tau"], nm["nu"], w, noise_tail=tail,
                    eta_fixed=eta_fixed, kl_fixed=kl_fixed)
        obj.set_targets(tgt)
        best, runs = None, []
        for s, x0 in enumerate(start_points(th0, starts)):
            t0 = time.time()
            r, hist = polish(obj, x0, maxfev, bounded, passes)
            liver = base_obj(r.x)
            d = damping(params(r.x, eta_fixed, kl_fixed), group)
            runs.append({"start": s, "total": float(r.fun), "liver": float(liver),
                         "slope": d["slope"], "passes": hist})
            print("w %5.1f  start %d  total %7.3f  liver %7.3f  damping %.3f  "
                  "passes %s  (%.0f s)"
                  % (w, s, r.fun, liver, d["slope"],
                     " ".join("%.2f" % h for h in hist), time.time() - t0),
                  flush=True)
            if best is None or r.fun < best[0].fun:
                best = (r, s)
        r, s = best
        par = params(r.x, eta_fixed, kl_fixed)
        liver = base_obj(r.x)
        d = damping(par, group)
        occ = occupancy(par, group)
        # store the vector the model is actually evaluated at, so a row's theta
        # can be reloaded and scored without knowing the pin
        th_out = np.array(r.x, float)
        if eta_fixed is not None:
            th_out[14] = eta_fixed
        if kl_fixed is not None:
            th_out[21] = kl_fixed
        rows.append({"weight": w, "liver": float(liver), "total": float(r.fun),
                     "damping": d, "occupancy": occ, "best_start": s, "runs": runs,
                     "eta_fixed": eta_fixed, "kl_fixed": kl_fixed,
                     "theta": [float(x) for x in th_out]})
        print("w %5.1f  liver %7.3f  damping %.3f (corr %.3f)  sd_m %.3f sd_p %.3f  "
              "sd_lnk %.3f  rho intermediate %.3f  eta %.3f  kl_sd %.3f  "
              "rho_kl_kd %+.3f  kd_sd %.3f  mu_mito %+.3f  "
              "chi %.3f psi %.3f sd_lnw %.3f aV %.3f aP %.3f bV %.3f bP %.3f  "
              "(best of %d)"
              % (w, liver, d["slope"], d["corr"], d["sd_m"], d["sd_p"], par.sd_lnk,
                 occ["share_intermediate"], par.eta, par.kl_sd, par.rho_kl_kd,
                 par.kd_sd, par.mu_lnw["mitochondrion"],
                 par.chi, par.psi, par.sd_lnw,
                 par.alpha_V, par.alpha_P, par.beta_V, par.beta_P, len(runs)),
              flush=True)
        with open("damping_scan.json", "w") as f:
            json.dump(rows, f, indent=1, default=float)
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if len(a) > 0 else "fit_local.json",
         tuple(float(x) for x in a[1].split(",")) if len(a) > 1 else (1.0, 4.0, 16.0),
         int(a[2]) if len(a) > 2 else 4000,
         (a[3] != "unbounded") if len(a) > 3 else True,
         int(a[4]) if len(a) > 4 else 1,
         a[5] if len(a) > 5 else "",
         float(a[6]) if len(a) > 6 else None,
         int(a[7]) if len(a) > 7 else 4,
         float(a[8]) if len(a) > 8 else None)
