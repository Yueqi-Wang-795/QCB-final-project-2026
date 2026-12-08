"""Install refit_on_final_tail.json over the delivered parameter files.

refit_final.py re-optimises the liver-only baseline, the joint solution and the
trade-off curve on the final noise model and writes refit_on_final_tail.json.
This turns that record into the three files the rest of the package reads, and
keeps a copy of what it replaced outside the package.

    python refit_final.py
    python install_refit.py

The delivered row of the trade-off curve is replaced by the joint solution
itself, which refit_final.py polishes with a larger budget than a curve row
gets.  Every installed vector is then re-read from disk and re-evaluated, so a
file that does not reproduce the loss the fit recorded stops the install.
"""
from __future__ import annotations

import io
import json
import os
import shutil

import numpy as np

import fit as F

BACKUP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                      "_v5_backup")

ETA_SLOT = 14
TOL = 1e-3


def pinned(theta, eta_fixed) -> list[float]:
    """Write the eta pin back into the vector.

    refit_final polishes with eta fixed inside the objective, so the eta slot of
    the vector has no gradient and Powell parks it wherever it likes.  A reader
    of the theta takes eta from that slot, so an unpinned vector would silently
    describe a different model from the one that was fitted.
    """
    th = [float(v) for v in theta]
    if eta_fixed is not None:
        th[ETA_SLOT] = float(eta_fixed)
    return th


def verify(out: dict) -> None:
    """Re-read the installed files and check they reproduce the recorded losses.

    The numbers a reader gets from fit_joint.json have to be the numbers the fit
    produced, so this reloads the files from disk and re-evaluates the objective
    on them rather than trusting the record.

    The tolerance is 1e-3 and not machine precision because the fit ran on a
    different numpy build than the one re-evaluating it here; the eight noise
    realisations the liver objective averages over come out 1e-5 apart between
    the two, while the noise-free parts reproduce exactly.  A file that was
    written wrongly misses by orders of magnitude more than that.
    """
    import fit_joint as J

    df, ex, nm = F.load()
    grp = df["group"].to_numpy()
    tgt = F.data_targets(ex, df)
    tail = nm["noise_tail"]

    def base(eta):
        o = F.Objective(grp, nm["tau"], nm["nu"], noise_tail=tail, eta_fixed=eta)
        o.set_targets(tgt)
        return o

    th, _ = F.load_json("fit_local.json")
    got = base(None)(th)
    assert abs(got - out["local"]["liver"]) < TOL, (got, out["local"]["liver"])

    j = out["joint"]
    th, _ = F.load_json("fit_joint.json")
    assert abs(base(j["eta_fixed"])(th) - j["liver"]) < TOL, j["liver"]
    jo = J.Joint(grp, nm["tau"], nm["nu"], float(j["damping_weight"]),
                 noise_tail=tail, eta_fixed=j["eta_fixed"],
                 occ_margin=float(j.get("occ_margin", 0.0)))
    jo.set_targets(tgt)
    assert abs(jo(th) - j["loss"]) < TOL, j["loss"]

    rows = json.load(io.open("damping_scan.json", encoding="utf-8"))
    for r in rows:
        th = F.migrate_theta(r["theta"], r.get("layout"))
        got = base(r.get("eta_fixed"))(th)
        assert abs(got - r["liver"]) < TOL, (r["tag"], got, r["liver"])
    print("verified: the installed files reproduce all %d recorded liver losses"
          % (len(rows) + 2))


def main() -> None:
    os.makedirs(BACKUP, exist_ok=True)
    for p in ("fit_local.json", "fit_joint.json", "damping_scan.json"):
        shutil.copy(p, os.path.join(BACKUP, p))
        print("backed up", p)

    out = json.load(io.open("refit_on_final_tail.json", encoding="utf-8"))

    loc = json.load(io.open("fit_local.json", encoding="utf-8"))
    th = np.array(out["local"]["theta"], float)
    par = F.unpack(th)
    loc["theta"] = [float(v) for v in th]
    loc["layout"] = F.LAYOUT
    loc["loss"] = float(out["local"]["liver"])
    for k in list(loc["params"]):
        if hasattr(par, k):
            loc["params"][k] = getattr(par, k)
    with io.open("fit_local.json", "w", encoding="utf-8") as f:
        json.dump(loc, f, indent=1)
    print("fit_local.json   loss %.4f  eta %.4f" % (loc["loss"], par.eta))

    j = out["joint"]
    jth = pinned(j["theta"], j["eta_fixed"])
    with io.open("fit_joint.json", "w", encoding="utf-8") as f:
        json.dump({"loss": float(j["liver"]), "layout": F.LAYOUT,
                   "theta": jth,
                   "damping_weight": float(j["damping_weight"]),
                   "occ_margin": float(j.get("occ_margin", 0.0)),
                   "damping": j["damping"], "occupancy": j["occupancy"],
                   "eta_fixed": j["eta_fixed"]}, f, indent=1)
    print("fit_joint.json   liver %.4f  total %.4f  eta_fixed %s  slope %.4f"
          % (j["liver"], j["loss"], j["eta_fixed"], j["damping"]["slope"]))

    rows = out["scan"]
    for i, r in enumerate(rows):
        r["theta"] = pinned(r["theta"], r.get("eta_fixed"))
        if r["tag"] == "delivered":
            rows[i] = dict(r)
            rows[i].update(theta=jth,
                           eta_fixed=j["eta_fixed"], liver=float(j["liver"]),
                           total=float(j["loss"]), damping=j["damping"],
                           occupancy=j["occupancy"])
    with io.open("damping_scan.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    print("damping_scan.json %d rows" % len(rows))
    for r in rows:
        print("  %-10s w %5.1f  liver %7.4f  total %7.4f  slope %.4f  eta_fixed %s"
              % (r["tag"], r["weight"], r["liver"], r["total"],
                 r["damping"]["slope"], r.get("eta_fixed")))

    verify(out)


if __name__ == "__main__":
    main()
