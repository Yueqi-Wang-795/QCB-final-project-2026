"""Refit the joint solution with the measured growth dilution switched on.

The delivered RPE-1 prediction is made in the mu -> 0 limit, which is exact for
the quiescent hepatocyte but not for the growing RPE-1 lines the damping is
measured on.  At the delivered point, switching the measured dilution term on
moves the damping slope from 0.582 to 0.672, outside the target band.

The liver objective is unchanged because the dilution term does not touch the
liver calibration. The damping terms are evaluated at the two datasets' own
volume ranges. RPE-1
uses the measured half-life dilution; yeast stays at fixed growth because the
published table does not supply the corresponding half-life pairs. Each dataset
has its own target, so a good RPE-1 slope cannot hide a bad yeast slope through
their average. The same gene draw and seed as fit_joint.damping are used. The
measured kd_sd interval and the burst eta band are bounds. The step ordering and
the measured kd-to-protein-slope covariance are one-sided penalties, so closing
the damping slopes cannot silently sacrifice either delivery rule.

Writes fit_joint_dilution.json and dilution_delivery_check.json, and leaves
fit_joint.json untouched. The report checks both damping slopes separately and
rebuilds every acceptance bound from the measurement files and fit_joint.json,
never from the candidate.
The optimiser uses one deterministic gene draw; the report separately scores
the 12-draw acceptance statistics and verifies all saved derived fields. An
existing candidate can be checked without fitting; false checks exit nonzero:

    python refit_dilution.py --check fit_joint_dilution.json
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

import dilution as D
import fit as F
import fit_joint as J
import kl_walk as K
import rpe1_test as R
import turnover_prior as TP

OUT = "fit_joint_dilution.json"


def delivery_protocol() -> dict:
    """The protocol comes from the measurements and the formal delivery, not the candidate."""
    with open("fit_joint.json") as f:
        formal = json.load(f)
    kd_lo, kd_hi = TP.kd_sd_bracket()
    covariance = TP.kd_protein_covariance()
    with open("burst_band.json") as f:
        eta_band = json.load(f)["band"]
    return {"weight": float(formal.get("damping_weight", 1.0)),
            "occ_margin": float(formal.get("occ_margin", 0.0)),
            "kd_sd_band": [float(kd_lo), float(kd_hi)],
            "eta_band": [float(x) for x in eta_band],
            "covariance_target": covariance}


def record_mismatches(saved, expected, path: str = "", rtol: float = 1e-6,
                      atol: float = 1e-8) -> list[str]:
    if isinstance(expected, dict):
        if not isinstance(saved, dict):
            return [path + " type"]
        out = []
        for key, value in expected.items():
            where = path + "/" + key
            if key not in saved:
                out.append(where + " missing")
            else:
                out.extend(record_mismatches(saved[key], value, where, rtol, atol))
        return out
    if isinstance(expected, (list, tuple)):
        if not isinstance(saved, (list, tuple)):
            return [path + " type"]
        if len(saved) != len(expected):
            return [path + " length"]
        out = []
        for i, (a, b) in enumerate(zip(saved, expected)):
            out.extend(record_mismatches(a, b, "%s/%d" % (path, i), rtol, atol))
        return out
    if isinstance(expected, (float, int, np.floating, np.integer)) and not isinstance(expected, bool):
        try:
            a, b = float(saved), float(expected)
            if math.isnan(a) and math.isnan(b):
                return []
            if math.isclose(a, b, rel_tol=rtol, abs_tol=atol):
                return []
        except (TypeError, ValueError):
            pass
        return [path + " value"]
    return [] if saved == expected else [path + " value"]


def objective_mismatches(sol: dict, recomputed: dict) -> list[str]:
    out = []
    for key, value in recomputed.items():
        try:
            matches = math.isclose(float(sol[key]), float(value),
                                   rel_tol=1e-3, abs_tol=1e-3)
        except (KeyError, TypeError, ValueError):
            matches = False
        if not matches:
            out.append("/" + key)
    return out


def delivery_penalty(row: dict, covariance: dict) -> float:
    cov = max(0.0, abs(row["cov_kd_a"] - covariance["cov"])
              / covariance["se"] - 1.5)
    mrna = max(0.0, 0.01 - row["prot_step_mrna_deg"]) / 0.01
    prot = max(0.0, 0.01 - row["prot_step_prot_deg"]) / 0.01
    order = max(0.0, 0.005 - row["prot_flip_margin_min"]) / 0.005
    return float(100.0 * (cov * cov + mrna * mrna + prot * prot + order * order))


def damping_diluted(par, group, vm, vp, seed: int = 7) -> dict:
    """fit_joint.damping with the measured dilution, same draw and seed."""
    return J.damping(par, group, D.RPE1_RATIO, seed=seed, growth=D.GROWTH,
                     varrho_m=vm, varrho_p=vp)


class JointDiluted(J.Joint):
    """The joint objective whose damping term carries the measured dilution."""

    def __init__(self, *args, varrho=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.vm, self.vp = varrho
        ref = J.damping_reference()
        self.rpe1_target = ref["rpe1_g1"]["slope_corrected"]
        self.yeast_target = ref["yeast"]["slope_corrected"]
        self.covariance = TP.kd_protein_covariance()

    def __call__(self, theta):
        base = F.Objective.__call__(self, theta)
        if base >= 1e9:
            return base
        par = J.params(theta, self.eta_fixed, self.kl_fixed)
        over = max(0.0, par.sd_lnk - self.sd_lnk_max)
        d = damping_diluted(par, self.group, self.vm, self.vp)
        y = J.damping(par, self.group, R.YEAST_RATIO)
        tails = (max(d["share_saturated"], d["share_empty"])
                 - d["share_intermediate"] + self.occ_margin)
        s = (base
             + self.weight * ((d["slope"] - self.rpe1_target) / self.tol) ** 2
             + self.weight * ((y["slope"] - self.yeast_target) / self.tol) ** 2
             + J.SD_LNK_PENALTY * over ** 2
             + J.OCC_PENALTY * max(0.0, tails) ** 2
             + delivery_penalty(K.shares(par, self.group), self.covariance))
        return s if np.isfinite(s) else 1e9


def _line(label, off, on):
    print("  %-8s off slope %.4f corr %.4f ratio %.4f | on slope %.4f corr %.4f "
          "ratio %.4f" % (label, off["slope"], off["corr"], off["sd_ratio"],
                          on["slope"], on["corr"], on["sd_ratio"]), flush=True)


def damping_slope_checks(on12: dict, yeast12: dict, ref: dict | None = None) -> dict:
    ref = J.damping_reference() if ref is None else ref
    return {
        "rpe1_slope_12": (
            abs(on12["slope"] - ref["rpe1_g1"]["slope_corrected"]) <= ref["tol"]
        ),
        "yeast_slope_12": (
            abs(yeast12["slope"] - ref["yeast"]["slope_corrected"]) <= ref["tol"]
        ),
    }


def delivery_report(path: str = OUT) -> dict:
    """Recompute the candidate, its saved diagnostics and every delivery rule."""
    with open(path) as f:
        sol = json.load(f)
    theta, par = F.load_json(path)
    protocol = delivery_protocol()
    weight = protocol["weight"]
    occ = protocol["occ_margin"]
    kd_band = protocol["kd_sd_band"]
    eta_band = protocol["eta_band"]
    df, ex, nm = F.load()
    group = df["group"].to_numpy()
    tgt = F.data_targets(ex, df)
    base = F.Objective(group, nm["tau"], nm["nu"], noise_tail=nm["noise_tail"])
    base.set_targets(tgt)
    liver = float(base(theta))
    row = K.shares(par, group)
    ref = J.damping_reference()
    hl = D.halflife_ratios()
    vm, vp = hl["mrna"]["varrho"], hl["prot"]["varrho"]
    obj = JointDiluted(group, nm["tau"], nm["nu"], weight,
                       noise_tail=nm["noise_tail"], occ_margin=occ, varrho=(vm, vp))
    obj.set_targets(tgt)
    total = float(obj(theta))
    off = J.damping(par, group)
    on = damping_diluted(par, group, vm, vp)
    yeast = J.damping(par, group, R.YEAST_RATIO)
    off12 = R.predicted(par, group, D.RPE1_RATIO)["damping"]
    on12 = R.predicted(par, group, D.RPE1_RATIO, growth=D.GROWTH,
                       varrho_m=vm, varrho_p=vp)["damping"]
    yeast12 = R.predicted(par, group, R.YEAST_RATIO)["damping"]
    expected = {
        "layout": F.LAYOUT, "weight": weight, "damping_weight": weight,
        "eta_fixed": None, "occ_margin": occ,
        "kd_sd_band": kd_band, "eta_band": eta_band,
        "covariance_target": protocol["covariance_target"],
        "delivery_penalty": delivery_penalty(row, protocol["covariance_target"]),
        "damping_targets": {"rpe1": obj.rpe1_target,
                            "yeast": obj.yeast_target, "tol": obj.tol},
        "steps": row, "damping_off": off, "damping_on": on,
        "damping_yeast": yeast,
    }
    mismatches = record_mismatches(sol, expected)
    mismatches += objective_mismatches(
        sol, {"loss": liver, "liver": liver, "total": total})
    checks = {
        "kd_sd_band": kd_band[0] - 1e-8 <= par.kd_sd <= kd_band[1] + 1e-8,
        "eta_band": eta_band[0] - 1e-8 <= par.eta <= eta_band[1] + 1e-8,
        "occupancy": (on["share_intermediate"]
                      - max(on["share_saturated"], on["share_empty"])
                      >= occ - 1e-8),
        **damping_slope_checks(on12, yeast12, ref),
        "order": (row["prot_step_prot_deg"] > row["prot_step_mrna_deg"] > 0.0
                  and row["prot_flip_margin_min"] > 0.0),
        "covariance": abs(row["cov_kd_a"] - protocol["covariance_target"]["cov"])
                      <= 2.0 * protocol["covariance_target"]["se"],
    }
    single_damping = weight * (
        ((on["slope"] - obj.rpe1_target) / obj.tol) ** 2
        + ((yeast["slope"] - obj.yeast_target) / obj.tol) ** 2)
    damping_12 = weight * (
        ((on12["slope"] - obj.rpe1_target) / obj.tol) ** 2
        + ((yeast12["slope"] - obj.yeast_target) / obj.tol) ** 2)
    report = {"theta": sol["theta"], "eta": par.eta, "kd_sd": par.kd_sd,
              "kl_sd": par.kl_sd, "rho_kl_kd": par.rho_kl_kd,
              "liver": liver, "total": total,
              "optimizer_total_single_draw": total,
              "acceptance_total_12_draw": total - single_damping + damping_12,
              "damping_loss_12": damping_12,
              "saved_liver": float(sol["liver"]), "saved_total": float(sol["total"]),
              "record_consistent": not mismatches, "record_mismatches": mismatches,
              "protocol": protocol,
              "damping_off_12": off12, "damping_on_12": on12,
              "damping_yeast_12": yeast12,
              "steps": row, "checks": checks,
              "passes": all(checks.values()) and not mismatches}
    with open("dilution_delivery_check.json", "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    return report


def main(path: str = "fit_joint.json", maxfev: int = 3000, passes: int = 4) -> None:
    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    th0, par0 = F.load_json(path)
    protocol = delivery_protocol()
    weight = protocol["weight"]
    occ = protocol["occ_margin"]
    kd_lo, kd_hi = protocol["kd_sd_band"]
    eta_band = protocol["eta_band"]
    group = df["group"].to_numpy()
    tail = nm["noise_tail"]
    hl = D.halflife_ratios()
    vm, vp = hl["mrna"]["varrho"], hl["prot"]["varrho"]

    base = F.Objective(group, nm["tau"], nm["nu"], noise_tail=tail)
    base.set_targets(tgt)
    bounds = list(F.THETA_BOUNDS)
    bounds[14] = tuple(float(x) for x in eta_band)
    bounds[20] = (float(kd_lo), float(kd_hi))
    th0 = np.clip(th0, np.array([b[0] for b in bounds]),
                  np.array([b[1] for b in bounds]))
    par0 = F.unpack(th0)
    print("bounds: eta %.4f %.4f  kd_sd %.4f %.4f"
          % (*eta_band, kd_lo, kd_hi))
    obj = JointDiluted(group, nm["tau"], nm["nu"], weight, noise_tail=tail,
                       occ_margin=occ, varrho=(vm, vp))
    obj.set_targets(tgt)
    print("target slopes RPE-1 %.4f yeast %.4f, tolerance %.4f"
          % (obj.rpe1_target, obj.yeast_target, obj.tol))
    print("start: liver %.4f  joint-with-dilution %.4f" % (base(th0), obj(th0)))
    _line("start", J.damping(par0, group), damping_diluted(par0, group, vm, vp))
    _line("start12",
          R.predicted(par0, group, D.RPE1_RATIO)["damping"],
          R.predicted(par0, group, D.RPE1_RATIO, growth=D.GROWTH,
                      varrho_m=vm, varrho_p=vp)["damping"])
    print("  start yeast slope %.4f (12 draws %.4f)"
          % (J.damping(par0, group, R.YEAST_RATIO)["slope"],
             R.predicted(par0, group, R.YEAST_RATIO)["damping"]["slope"]))

    t0 = time.time()
    r, hist = J.polish(obj, th0, maxfev, True, passes, bounds)
    print("polished total %.4f  passes %s  (%.0f s)"
          % (r.fun, " ".join("%.2f" % h for h in hist), time.time() - t0), flush=True)

    th = np.array(r.x, float)
    par = F.unpack(th)
    print("end:   liver %.4f  joint-with-dilution %.4f" % (base(th), obj(th)))
    _line("end", J.damping(par, group), damping_diluted(par, group, vm, vp))
    _line("end12",
          R.predicted(par, group, D.RPE1_RATIO)["damping"],
          R.predicted(par, group, D.RPE1_RATIO, growth=D.GROWTH,
                      varrho_m=vm, varrho_p=vp)["damping"])
    print("  end   yeast slope %.4f (12 draws %.4f)"
          % (J.damping(par, group, R.YEAST_RATIO)["slope"],
             R.predicted(par, group, R.YEAST_RATIO)["damping"]["slope"]))
    print("end:   kappa %.4f psi %.4f sd_lnk %.4f eta %.4f kl_sd %.4f kd_sd %.4f"
          % (par.kappa, par.psi, par.sd_lnk, par.eta, par.kl_sd, par.kd_sd))
    steps = K.shares(par, group)
    penalty = delivery_penalty(steps, protocol["covariance_target"])
    print("end:   delivery penalty %.6f  cov_kd_a %.6f  mrna share %.6f"
          "  protein share %.6f  minimum order margin %.6f"
          % (penalty, steps["cov_kd_a"], steps["prot_step_mrna_deg"],
             steps["prot_step_prot_deg"], steps["prot_flip_margin_min"]))
    with open(OUT, "w") as f:
        json.dump({"theta": [float(x) for x in th], "layout": F.LAYOUT,
                   "loss": float(base(th)), "liver": float(base(th)),
                   "total": float(r.fun), "weight": weight,
                   "damping_weight": weight, "eta_fixed": None,
                   "occ_margin": occ,
                   "kd_sd_band": [float(kd_lo), float(kd_hi)],
                   "eta_band": [float(x) for x in eta_band],
                   "covariance_target": protocol["covariance_target"],
                   "delivery_penalty": penalty,
                   "damping_targets": {"rpe1": obj.rpe1_target,
                                       "yeast": obj.yeast_target,
                                       "tol": obj.tol},
                   "steps": steps,
                   "damping_off": J.damping(par, group),
                   "damping_on": damping_diluted(par, group, vm, vp),
                   "damping_yeast": J.damping(par, group, R.YEAST_RATIO)},
                  f, indent=1)
    delivery_report(OUT)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--check":
        report = delivery_report(a[1] if len(a) > 1 else OUT)
        sys.exit(0 if report["passes"] else 1)
    else:
        main(a[0] if a else "fit_joint.json",
             int(a[1]) if len(a) > 1 else 3000,
             int(a[2]) if len(a) > 2 else 4)
