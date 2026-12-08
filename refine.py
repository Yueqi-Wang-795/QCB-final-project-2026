"""Local refinement of the liver fit, with a bounded evaluation budget.

The optimum sits in a corner that is derived rather than guessed.  If the
machinery channel carries the spread of a and the ribosome channel the ploidy
response, then

    sd(a) = X_v sd(n u),   sd(gamma) = |X_s| sd(n u),
    X_v/|X_s| = alpha_V / x,   Phi = |X_s| D_m = 1,

which pins Phi = 1, i.e. a reference free machinery pool of x = 0.5.  The
optimum found here has x = 0.497, alpha_V = 0.545, mean(u) = 1.20 and
sd(u) = 0.43 - promoter occupancies spread across the whole dynamic range
(5/50/95% of theta: 0.083 / 0.383 / 0.785) rather than piled at either end,
with promoter and ribosome thresholds anti-correlated (rho_wk = -0.25).

The class multipliers of sd_lnw start at 1 and are left to the optimiser; the
group gamma spreads it has to reach run over a factor 2.3 across the classes,
so a genome-wide spread cannot be the answer.  The mitoribosome multiplier
lands on its floor of 0.1, and that is the data rather than a degeneracy: the
class's observed gamma spread, 0.185, is below its own measurement noise, so
the maximum-likelihood promoter threshold spread is zero.  Dropping the floor
tenfold to 0.01 moves the loss only from 7.849 to 7.732.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

import fit as F
import gdm
from gdm import Params


def seeds() -> list[np.ndarray]:
    out = []
    mu = {"other": -0.3, "mitochondrion": 0.4, "ribosome": -1.0,
          "mitoribosome": -0.4}
    for chi, av, sdw, rho in itertools.product(
        [2.5, 4.0, 6.0], [0.55, 0.75], [0.6, 1.2], [-0.7, -0.3],
    ):
        par = Params(
            chi=chi, alpha_V=av, alpha_P=0.0, psi=3.0, beta_V=0.9, beta_P=0.0,
            sd_lnw=sdw, sd_lnk=1.0, rho_wk=rho, mu_lnw=mu,
        )
        out.append(F.pack(par))
    if os.path.exists("fit_local.json"):
        with open("fit_local.json") as f:
            blob = json.load(f)
        th = F.migrate_theta(blob["theta"], blob.get("layout"))
        out.append(th)
        rng = np.random.default_rng(11)
        for _ in range(8):
            out.append(th + rng.normal(0.0, 0.15, size=th.size))
        for eta, dw in itertools.product((0.9, 1.8), (0.6, 1.0, 1.5)):
            out.append(F.pack(gdm.copy_params(F.unpack(th), eta=eta,
                                              sd_lnw=F.unpack(th).sd_lnw * dw)))
    return [np.clip(x, F.lower(), F.upper()) for x in out]


def main(n_starts=4, maxfev=6000, eta=None, out="fit_local.json"):
    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    obj = F.Objective(df["group"].to_numpy(), nm["tau"], nm["nu"], eta_fixed=eta,
                      noise_tail=nm["noise_tail"])
    obj.set_targets(tgt)
    t0 = time.time()
    pool = sorted(((obj(th), th) for th in seeds()), key=lambda x: x[0])
    print("seed losses", [round(p[0], 1) for p in pool[:8]], flush=True)
    best = None
    for i in range(n_starts):
        r = minimize(obj, pool[i][1], method="Powell", bounds=F.THETA_BOUNDS,
                     options={"maxfev": maxfev, "ftol": 1e-6, "xtol": 1e-5})
        print("start %d: %.1f -> %.2f  (%.0f s)" % (i, pool[i][0], r.fun, time.time() - t0), flush=True)
        if best is None or r.fun < best.fun:
            best = r
    par = F.unpack(best.x)
    if eta is not None:
        par = gdm.copy_params(par, eta=eta)
    print("best loss %.2f" % best.fun, flush=True)
    print(par, flush=True)
    ms = obj.model_stats(par)
    for k in F.FIT_KEYS:
        print("  %-20s data %+.4f model %+.4f" % (k, tgt[k], ms[k]), flush=True)
    for k in F.CKEYS:
        print("  %-20s data %+.4f model %+.4f  (predicted)" % (k, tgt[k], ms[k]), flush=True)
    for name in F.GROUPS:
        print("  %-14s gamma %+.3f/%+.3f sd %.3f/%.3f | delta %+.3f/%+.3f"
              % (name, tgt["group"][name]["gamma_mean"], ms["group"][name]["gamma_mean"],
                 tgt["group"][name]["gamma_sd"], ms["group"][name]["gamma_sd"],
                 tgt["group"][name]["delta_mean"], ms["group"][name]["delta_mean"]), flush=True)
    with open(out, "w") as f:
        json.dump({"loss": float(best.fun), "layout": F.LAYOUT,
                   "theta": [float(x) for x in best.x],
                   "params": {"chi": par.chi, "psi": par.psi, "sd_lnw": par.sd_lnw,
                              "sd_lnk": par.sd_lnk, "kl_sd": par.kl_sd,
                              "alpha_V": par.alpha_V, "alpha_P": par.alpha_P,
                              "beta_V": par.beta_V, "beta_P": par.beta_P,
                              "kl_mean": par.kl_mean, "mu_lnw": par.mu_lnw,
                              "sd_lnw_group": par.sd_lnw_group,
                              "rho_wk": par.rho_wk, "kappa": par.kappa,
                              "eta": par.eta, "sd_xi": par.sd_xi,
                              "sd_k": par.sd_k, "dil_c": par.dil_c,
                              "sd_lndemand": par.sd_lndemand,
                              "kd_mean": par.kd_mean, "kd_sd": par.kd_sd, "n": par.n}},
                  f, indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if len(a) > 0 else 4,
         int(a[1]) if len(a) > 1 else 6000,
         float(a[2]) if len(a) > 2 else None,
         a[3] if len(a) > 3 else "fit_local.json")
