"""Does the liver 2x2 leave room for the measured mRNA -> protein damping?

The liver calibration is proteomics only, so it never sees the relation between
a gene's mRNA size response and its protein size response.  That relation is
measured in two independent datasets - human RPE-1 (Cell Reports 2026) and
yeast (Lanz 2024) - and both say the protein response is a damped version of the
mRNA response.  On the matched gene sets, with the measurement error removed
from both variables:

    RPE-1 G1  slope 0.596  corr 0.941  sd_m 0.326  sd_p 0.207  ratio 0.634
    RPE-1 G2  slope 0.548  corr 0.952  sd_m 0.326  sd_p 0.188  ratio 0.576
    yeast     slope 0.571  corr 0.643  sd_m 0.284  sd_p 0.252  ratio 0.889

and the three numbers of each row obey slope = corr * ratio exactly.

The liver-only fit gives slope 1.054, corr 0.975, sd_m 0.281, sd_p 0.304: the
protein response is *larger* than the mRNA response, the opposite of both
datasets.  This driver adds the damping slope as one extra term with a variable
weight and traces what the liver loses, so the choice between "fit the liver"
and "reproduce the damping" is made on numbers rather than on taste.

The lever, and what it costs
----------------------------

The protein and mRNA concentrations differ only by the ribosome occupancy and
by the protein turnover exponent, p_tilde = m_tilde * rho * v_tilde^(-kl), so the ribosome channel
of the damping is exactly the volume slope of the occupancy,

    d_i = a_i - mslope_i = d log2 rho_i / d log2 V - kl.

With the liver optimum's parameters that slope has a spread of 0.070 against an
mRNA spread of 0.281, and the ratio sd_p / sd_m cannot fall: writing a = ms + d
is an identity for any model, so

    sd(a)^2 = sd(ms)^2 + sd(d)^2 + 2 r sd(ms) sd(d)  >=  sd(ms)^2 (1 - r^2),

with r = corr(ms, d), and the measured sd_p / sd_m = 0.634 needs |r| >= 0.774
while the liver optimum has r = +0.22.  See
test_damping_is_a_constraint_on_a_correlation_not_on_an_elasticity.

What buys the missing channel is ribosome self-competition, kappa.  At the liver
optimum kappa = 0.0012, which is off; at kappa = 1 each gene's occupancy
responds to its own mRNA level and the channel spread grows from 0.070 to 0.101.
Held at the liver optimum's other parameters, kappa = 1 takes the slope from
1.054 to 0.718 and leaves sd_m untouched, so it is the right lever - but it
costs the liver 785 of loss on its own, so the damping is a joint re-fit and not
a one-parameter switch.  See
test_ribosome_self_competition_is_the_lever_behind_the_damping.

Two things are settled before the scan starts.  eta is a real lever but a narrow
one: the mRNA size slope is X_v (eta + n u_i) - 1 - kd_i, in which eta is a
constant across genes, and at the reference state the initiation factor
(x/x0)^eta is one, so the promoter and ribosome occupancies are eta-blind there
and so is the spread of the mRNA response.  Its only route into the damping slope
is the volume elasticity Y_v of the free ribosome pool, whose load carries
sum_j M_j rho_j ((eta + n u_j) X_v - kd_j); lowering eta from 0.960 to 0 at the
liver optimum's parameters moves the slope from 1.054 to 0.941, a quarter of the
way to the target.  See
test_eta_reaches_the_damping_only_through_the_ribosome_pool.  And the gap is not
a free direction: the protein size-response spread is one model quantity and the
liver data demand 0.3215 where RPE-1 has 0.2271 on the full set and 0.207 on the
matched set, a factor 1.4 to 1.6 that no parameter vector can reconcile, see
test_liver_and_rpe1_size_response_spread_are_the_same_model_quantity.

eta is nevertheless pinned, because it is measured.  burst / ON is exactly eta -
the elasticity of an ON promoter's initiation rate with respect to free
machinery - and it is free of the unknown nuclear-to-cell volume exponent.
RAB7A gives 0.875, and the same ratio inside each of its three replicates gives
0.916, 0.864 and 0.843, a between-replicate spread of 0.038 that is tighter than
the 0.089 delta-method error of the pooled fit; RHOA's two replicates give 1.091
and 0.862.  The liver calibration gives 0.960, inside that spread.  Left free,
the damping term pulls eta to 0.07-0.15, which every one of the five estimates
excludes at more than 8 sigma, so the seventh argument pins it at the liver value
and the damping has to be bought with the other levers.  See
test_the_burst_eta_is_a_replicate_level_measurement_not_a_single_fit and
test_the_damping_term_pulls_eta_away_from_the_burst_measurement.

Two guards keep the scan inside the model.  sd_lnk is capped at 2, because left
unbounded the optimiser reaches the damping by sending it to 14, which makes the
ribosome occupancy bimodal - at the w = 1 solution of an early scan 41% of genes
sat above rho = 0.9 and 46% below 0.1 - and that is not a ribosome occupancy
distribution.  The occupancy guard states the same rule on the distribution
itself: rho is the fraction of a gene's mRNAs that is being translated, so the
middle band 0.1 <= rho <= 0.9 has to dominate both tails.  It is what stops the
starved branch, where psi sits at its upper bound 50 and 90% of genes have under
10% of their mRNAs translated; that branch reaches the damping at a liver loss
of 7.8-11.2, cheaper than the admissible solution, and it is not a ribosome
occupancy distribution.  See
test_the_occupancy_guard_separates_the_two_damping_solutions.

The two guards are not the only bounds the solution sits on.  kappa = 1 is the
upper bound of the ribosome self-competition, and it is also where the liver loss
is minimal and where the occupancy's middle band is widest along the kappa sweep,
so the endpoint is a property of the occupancy distribution rather than an
arbitrary cap.  See
test_the_kappa_endpoint_is_the_peak_of_the_occupancy_distribution.

main() takes a number of starts per weight as its fifth argument and keeps the
best one, printing every start's total so a stalled run is visible rather than
silent.  Each start is Powell restarted from its own output, and a pass that
fails to improve does not end the run: the next rebuild of the direction set
routinely finds several units, so a start only stops after two consecutive
passes without improvement or after the eighth pass.  A single pass stalls
badly - at w = 1 the three starts of one run returned totals of 18.3, 42.7 and
70.1.  A sixth argument seeds the whole curve from a previous scan's best point,
so a weight whose own run stalled is not reported as the trade-off, and the
eighth sets the pass budget:

    python fit_joint.py fit_local.json 0.5,1,2,4,8,16 4000 bounded 4
    python fit_joint.py fit_local.json 0.5,1,2,4,8,16 4000 bounded 4 seed.json 0.960 8

The extra term is evaluated on the same gene draw and the same volume range as
rpe1_test.py, so it is exactly the quantity that test reports.  When eta is
pinned, the reported liver loss is the one the joint objective actually
minimised and the stored theta carries the pinned value, so a row can be reloaded
and scored without knowing the pin.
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

    The damping term pulls eta down to 0.19, and the burst kinetics exclude
    that at 7.7 sigma: RAB7A gives eta = 0.875 +- 0.089 and the liver
    calibration gives 0.814.  eta is also a narrow lever on the damping - it
    reaches the slope only through the volume elasticity of the free ribosome
    pool - so pinning it at the value the liver and the burst data agree on
    costs the damping little and keeps the burst test an out-of-sample check
    rather than a casualty.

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
