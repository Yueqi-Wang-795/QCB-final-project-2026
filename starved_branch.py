# -*- coding: utf-8 -*-
"""What the two guards cost at the delivered solution.

The joint objective carries two guards.  sd_lnk is capped at 2, and the ribosome
occupancy distribution has to keep its middle band 0.1 <= rho <= 0.9 above both
tails.  Both were introduced because an unguarded scan reached the measured
damping through a branch that is not a ribosome occupancy distribution, so the
price of refusing that branch has to be measured at the solution that is
actually delivered and not at the one the branch was first found near.

    python starved_branch.py        # about twenty minutes, single core
    python starved_branch.py fit_joint.json

Both guards are switched off here - the cap is lifted and the occupancy term is
made unreachable - and the objective is re-optimised from two starts: the
delivered point, and the starved point recorded in starved_seed.json, the last
row of an earlier unguarded scan.
The parameter bounds stay, so sd_lnk still cannot leave [0.05, 3] and psi still
cannot leave [0.2, 50]; the starved branch is the one that pushes psi to 50.

Writes starved_branch.json, which the unit test reads.
"""
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

import fit as F
import fit_joint as J

ETA_SLOT = 14
PASSES = 4
MAXFEV = 3000
STARVED = "starved_seed.json"
OUT = "starved_branch.json"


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


def main(path: str = "fit_joint.json") -> None:
    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    grp = df["group"].to_numpy()
    tail = nm["noise_tail"]
    with io.open(path, encoding="utf-8") as f:
        sol = json.load(f)
    th0 = np.array(sol["theta"], float)
    weight = float(sol["damping_weight"])

    with io.open("burst_band.json", encoding="utf-8") as f:
        band = json.load(f)["band"]
    bounds = list(F.THETA_BOUNDS)
    bounds[ETA_SLOT] = (float(band[0]), float(band[1]))

    base = F.Objective(grp, nm["tau"], nm["nu"], noise_tail=tail)
    base.set_targets(tgt)
    guarded = J.Joint(grp, nm["tau"], nm["nu"], weight, noise_tail=tail,
                      occ_margin=float(sol.get("occ_margin", 0.0)))
    guarded.set_targets(tgt)
    obj = J.Joint(grp, nm["tau"], nm["nu"], weight, sd_lnk_max=1e9,
                  noise_tail=tail, occ_margin=-10.0)
    obj.set_targets(tgt)

    def report(label, th, total):
        par = F.unpack(th)
        return {"label": label, "theta": [float(v) for v in th],
                "total": float(total), "liver": float(base(th)),
                "eta": float(par.eta), "kappa": float(par.kappa),
                "psi": float(par.psi), "sd_lnk": float(par.sd_lnk),
                "kd_sd": float(par.kd_sd),
                "damping": J.damping(par, grp),
                "occupancy": J.occupancy(par, grp)}

    out = {"delivered": report("delivered", th0, float(guarded(th0))),
           "band": [float(v) for v in band], "unguarded": []}

    seeds = [("delivered", th0)]
    if os.path.exists(STARVED):
        with io.open(STARVED, encoding="utf-8") as f:
            row = json.load(f)
        # that scan predates layout 7, so its vector is one slot short
        seeds.append(("starved", np.array(F.migrate_theta(row["theta"],
                                                          row.get("layout")),
                                        float)))

    for label, x0 in seeds:
        x = np.clip(np.array(x0, float), [b[0] for b in bounds],
                    [b[1] for b in bounds])
        best, f = polish(obj, x, bounds)
        rec = report(label, best, f)
        out["unguarded"].append(rec)
        o = rec["occupancy"]
        print("unguarded from %-9s total %.4f liver %.4f eta %.4f psi %.4f"
              " sd_lnk %.4f slope %.4f mid %.3f empty %.3f sat %.3f"
              % (label, rec["total"], rec["liver"], rec["eta"], rec["psi"],
                 rec["sd_lnk"], rec["damping"]["slope"], o["share_intermediate"],
                 o["share_empty"], o["share_saturated"]), flush=True)

    d = out["delivered"]
    print("delivered             total %.4f liver %.4f eta %.4f psi %.4f"
          " sd_lnk %.4f slope %.4f"
          % (d["total"], d["liver"], d["eta"], d["psi"], d["sd_lnk"],
             d["damping"]["slope"]), flush=True)
    with io.open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    print("wrote %s" % OUT, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
