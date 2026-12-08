# -*- coding: utf-8 -*-
"""What the mitoribosome lower bound on the sd_lnw class multiplier is worth.

The class multiplier of the promoter-threshold spread has a lower bound of 0.1,
and the delivered liver fit sits on it.  That is a claim about the data rather
than about the optimiser, so it needs a number: relax the bound by a factor of
ten, re-optimise from the delivered solution, and report what the bound costs.

    python mitorib_bound.py        # about fifteen minutes, single core
    python mitorib_bound.py fit_joint.json

Both runs start from the delivered theta and use the same budget, so the
difference is the bound and not the starting point.
"""
from __future__ import annotations

import sys

import numpy as np
from scipy.optimize import minimize

import fit as F

LOWER = (0.1, 0.01)
PASSES = 4
MAXFEV = 3000


def polish(obj, x0, bounds):
    x = np.array(x0, float)
    best_x, best_f = x, obj(x)
    for _ in range(PASSES):
        r = minimize(obj, x, method="Powell", bounds=bounds,
                     options={"maxfev": MAXFEV, "ftol": 1e-6, "xtol": 1e-5})
        if r.fun < best_f:
            best_f, best_x = float(r.fun), r.x
        x = r.x
    return best_x, best_f


def main(path: str = "fit_local.json") -> None:
    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    grp = df["group"].to_numpy()
    obj = F.Objective(grp, nm["tau"], nm["nu"], noise_tail=nm["noise_tail"])
    obj.set_targets(tgt)

    th0, par0 = F.load_json(path)
    print("delivered  loss %.4f  mitoribosome multiplier %.4f  ribosome %.4f"
          "  mitochondrion %.4f"
          % (obj(th0), par0.sd_lnw_group["mitoribosome"],
             par0.sd_lnw_group["ribosome"], par0.sd_lnw_group["mitochondrion"]),
          flush=True)

    out = {}
    for low in LOWER:
        bounds = list(F.THETA_BOUNDS)
        bounds[17] = (np.log(low), np.log(10.0))
        x, f = polish(obj, th0, bounds)
        p = F.unpack(x)
        out[low] = f
        print("bound %.3f  loss %.4f  multipliers mito %.4f  ribo %.4f  mitoch %.4f"
              % (low, f, p.sd_lnw_group["mitoribosome"],
                 p.sd_lnw_group["ribosome"], p.sd_lnw_group["mitochondrion"]),
              flush=True)
    print("the bound costs %.4f of liver loss" % (out[0.1] - out[0.01]))


if __name__ == "__main__":
    main(*sys.argv[1:])
