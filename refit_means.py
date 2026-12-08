"""Refit the joint solution with the three contrast heights added as targets.

The 35 fitted statistics are all exponents, and an exponent is a slope over a
span, so they are blind to where the 2n and the 4n size response sit.  Nothing
in the protocol constrains the heights, and the model puts the mean 4n size
response 0.083 log2 below the data.  That offset is exactly the bias of the
cross-axis transfer predictor, so it is worth buying.

This writes fit_joint_means.json and leaves fit_joint.json untouched, so the
comparison is a like-for-like one on the same objective plus three terms.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import fit as F
import fit_joint as J
import gdm
import targets as T

OUT = "fit_joint_means.json"


class JointMeans(J.Joint):
    """The joint objective plus the three contrast heights."""

    def __call__(self, theta):
        par = J.params(theta, self.eta_fixed)
        if not np.isfinite(par.chi) or par.sd_lnw < 1e-3 or par.sd_lnk < 1e-3:
            return 1e9
        try:
            ms = self.model_stats(par)
        except (FloatingPointError, ValueError):
            return 1e9
        s = F.score(ms, self.tgt)
        s += sum(((ms[k] - self.tgt[k]) / F.TOL[k]) ** 2 for k in F.MEAN_KEYS)
        over = max(0.0, par.sd_lnk - self.sd_lnk_max)
        d = J.damping(par, self.group)
        tails = max(d["share_saturated"], d["share_empty"]) - d["share_intermediate"]
        s += (self.weight * ((d["slope"] - self.target) / self.tol) ** 2
              + J.SD_LNK_PENALTY * over ** 2
              + J.OCC_PENALTY * max(0.0, tails) ** 2)
        return s if np.isfinite(s) else 1e9


def main(path: str = "fit_joint.json", weight: float = 4.0,
         maxfev: int = 4000, passes: int = 4) -> None:
    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    th0, par0 = F.load_json(path)
    group = df["group"].to_numpy()
    tail = nm["noise_tail"]
    eta = par0.eta

    base = F.Objective(group, nm["tau"], nm["nu"], noise_tail=tail, eta_fixed=eta)
    base.set_targets(tgt)
    print("start: liver loss %.4f" % base(th0), flush=True)
    print("start: contrast means data %s" % {k: round(tgt[k], 4) for k in F.MEAN_KEYS})
    ms0 = base.model_stats(par0)
    print("start: contrast means model %s" % {k: round(ms0[k], 4) for k in F.MEAN_KEYS})
    print("start: mean penalties %.4f" % sum(
        ((ms0[k] - tgt[k]) / F.TOL[k]) ** 2 for k in F.MEAN_KEYS), flush=True)

    obj = JointMeans(group, nm["tau"], nm["nu"], weight, noise_tail=tail,
                     eta_fixed=eta)
    obj.set_targets(tgt)
    t0 = time.time()
    r, hist = J.polish(obj, th0, maxfev, True, passes)
    print("polished total %.4f  passes %s  (%.0f s)"
          % (r.fun, " ".join("%.2f" % h for h in hist), time.time() - t0), flush=True)

    th = np.array(r.x, float)
    th[14] = eta
    par = F.unpack(th)
    ms = base.model_stats(par)
    print("end:   liver loss %.4f" % base(th))
    print("end:   contrast means model %s" % {k: round(ms[k], 4) for k in F.MEAN_KEYS})
    print("end:   mean penalties %.4f" % sum(
        ((ms[k] - tgt[k]) / F.TOL[k]) ** 2 for k in F.MEAN_KEYS))
    d = J.damping(par, group)
    print("end:   damping slope %.4f corr %.4f sd_m %.4f sd_p %.4f"
          % (d["slope"], d["corr"], d["sd_m"], d["sd_p"]))
    with open(OUT, "w") as f:
        json.dump({"theta": [float(x) for x in th], "layout": F.LAYOUT,
                   "weight": weight, "eta_fixed": eta, "total": float(r.fun),
                   "liver": float(base(th))},
                  f, indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "fit_joint.json",
         float(a[1]) if len(a) > 1 else 4.0,
         int(a[2]) if len(a) > 2 else 4000,
         int(a[3]) if len(a) > 3 else 4)
