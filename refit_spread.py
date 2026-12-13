"""Refit the joint solution with the two size-contrast spreads added as targets.

The 35 fitted statistics are exponents and exponent moments, and none of them
sees the spread of the 2n or of the 4n size contrast.  That spread is the whole
content of the ploidy amplification test: the 4n contrast spans R_SIZE_4N =
0.8362 as much log2 volume, so the amplification is

    (sd c2 / sd c1) / R_SIZE_4N

which is 1.192 in the data and 1.030 in the delivered solution.  The model's
interaction spread is already right - i_sd is 0.3363 against 0.3373 - so the
whole gap sits in the covariance between the 2n contrast and the interaction,
which is -0.0628 in the model against -0.0360 in the data.  The question this
script answers is whether the parameter space contains a solution that closes
that covariance at an acceptable price, or whether the covariance is structural.

This writes fit_joint_spread.json and leaves fit_joint.json untouched, so the
comparison is a like-for-like one on the same objective plus two terms.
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

OUT = "fit_joint_spread.json"


def amplification(c1_sd: float, c2_sd: float) -> float:
    return float(c2_sd / c1_sd / gdm.R_SIZE_4N)


def corr_c1_inter(obj, par) -> float:
    """Correlation between the 2n size contrast and the interaction.

    Computed on the same eight noise realisations the objective averages over,
    because the identity c2 = R c1 + interaction only holds realisation by
    realisation and not on the averaged spreads.
    """
    Y = gdm.log2c_matrix(par, obj.genes(par))
    acc = []
    for k in range(F.N_NOISE):
        Yn = gdm.add_measurement_noise(Y, obj.tau, obj.nu, obj.noise_rng,
                                       eps=obj.eps[:, :, k], scale=obj.scale)
        c1 = Yn[:, 1]
        c2 = Yn[:, 3] - Yn[:, 2]
        acc.append(float(np.corrcoef(c1, c2 - gdm.R_SIZE_4N * c1)[0, 1]))
    return float(np.mean(acc))


class JointSpread(J.Joint):
    """The joint objective plus the two size-contrast spreads."""

    def __call__(self, theta):
        par = J.params(theta, self.eta_fixed)
        if not np.isfinite(par.chi) or par.sd_lnw < 1e-3 or par.sd_lnk < 1e-3:
            return 1e9
        try:
            ms = self.model_stats(par)
        except (FloatingPointError, ValueError):
            return 1e9
        s = F.score(ms, self.tgt)
        s += sum(((ms[k] - self.tgt[k]) / F.TOL[k]) ** 2 for k in F.SPREAD_KEYS)
        over = max(0.0, par.sd_lnk - self.sd_lnk_max)
        d = J.damping(par, self.group)
        tails = max(d["share_saturated"], d["share_empty"]) - d["share_intermediate"]
        s += (self.weight * ((d["slope"] - self.target) / self.tol) ** 2
              + J.SD_LNK_PENALTY * over ** 2
              + J.OCC_PENALTY * max(0.0, tails) ** 2)
        return s if np.isfinite(s) else 1e9


def _line(label, ms, tgt):
    print("  %-6s c1_sd %.4f (data %.4f)  c2_sd %.4f (data %.4f)  "
          "amplification %.3f (data %.3f)"
          % (label, ms["c1_sd"], tgt["c1_sd"], ms["c2_sd"], tgt["c2_sd"],
             amplification(ms["c1_sd"], ms["c2_sd"]),
             amplification(tgt["c1_sd"], tgt["c2_sd"])))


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
    ms0 = base.model_stats(par0)
    obs = T.reconstruct(df)
    ok = np.isfinite(obs[:, 1]) & np.isfinite(obs[:, 3] - obs[:, 2])
    c1o, c2o = obs[ok, 1], obs[ok, 3] - obs[ok, 2]
    corr_data = float(np.corrcoef(c1o, c2o - gdm.R_SIZE_4N * c1o)[0, 1])
    print("start: liver loss %.4f" % base(th0))
    _line("start", ms0, tgt)
    print("start: spread penalties %.4f" % sum(
        ((ms0[k] - tgt[k]) / F.TOL[k]) ** 2 for k in F.SPREAD_KEYS))
    for k in F.CKEYS + F.MEAN_KEYS:
        print("start: %-12s model %+.4f data %+.4f" % (k, ms0[k], tgt[k]))
    print("start: corr(2n contrast, interaction) model %.4f data %.4f"
          % (corr_c1_inter(base, par0), corr_data))
    d0 = J.damping(par0, group)
    print("start: damping slope %.4f corr %.4f sd_m %.4f sd_p %.4f"
          % (d0["slope"], d0["corr"], d0["sd_m"], d0["sd_p"]), flush=True)

    obj = JointSpread(group, nm["tau"], nm["nu"], weight, noise_tail=tail,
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
    _line("end", ms, tgt)
    print("end:   spread penalties %.4f" % sum(
        ((ms[k] - tgt[k]) / F.TOL[k]) ** 2 for k in F.SPREAD_KEYS))
    for k in F.CKEYS + F.MEAN_KEYS:
        print("end:   %-12s model %+.4f data %+.4f" % (k, ms[k], tgt[k]))
    d = J.damping(par, group)
    print("end:   damping slope %.4f corr %.4f sd_m %.4f sd_p %.4f"
          % (d["slope"], d["corr"], d["sd_m"], d["sd_p"]))
    c1, c2 = ms["c1_sd"], ms["c2_sd"]
    print("end:   corr(2n contrast, interaction) model %.4f data %.4f"
          % (corr_c1_inter(base, par), corr_data))
    with open(OUT, "w") as f:
        json.dump({"theta": [float(x) for x in th], "layout": F.LAYOUT,
                   "weight": weight, "eta_fixed": eta, "total": float(r.fun),
                   "liver": float(base(th))}, f, indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "fit_joint.json",
         float(a[1]) if len(a) > 1 else 4.0,
         int(a[2]) if len(a) > 2 else 4000,
         int(a[3]) if len(a) > 3 else 4)
