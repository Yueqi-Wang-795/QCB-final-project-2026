# -*- coding: utf-8 -*-
"""Promote one point of the kl_sd walk to the delivered joint solution.

    python install_turn.py turnd_02
    python install_turn.py turnd_02 path/to/liver_only.json

The walk is the joint objective with kl_sd clamped at a grid value, so a walk
record is already a joint solution.  This writes it into fit_joint.json in the
shape the rest of the package reads, keeps a copy of what it replaced, and
re-reads the file to check that it reproduces the liver and total losses the
record carries.  A second argument does the same for the liver-only baseline,
whose record comes from the same layout as the joint solution.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys

import numpy as np

import fit as F

BACKUP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                      "_v5_backup")
TOL = 1e-3


def solved(rec: dict) -> bool:
    """Whether the record's fit finished.

    A record whose analysis tail failed still carries the point the fit
    reached, so the error it holds is not a reason to refuse it.
    """
    return "theta" in rec and ("liver" in rec or "loss" in rec)


def find(name: str) -> dict:
    """Find a walk row by id, or load an explicitly named json record."""
    if name.endswith(".json"):
        with io.open(name, encoding="utf-8") as f:
            rec = json.load(f)
        if not solved(rec):
            raise SystemExit("%s carries no solution" % name)
        return rec
    with io.open("kl_walk.json", encoding="utf-8") as f:
        matches = [r for r in json.load(f) if r["id"] == name]
    if len(matches) != 1:
        raise SystemExit("walk id %s occurs %d times" % (name, len(matches)))
    return matches[0]


def install(name: str, path: str, keep: list[str]) -> None:
    rec = find(name)
    with io.open(path, encoding="utf-8") as f:
        old = json.load(f)
    os.makedirs(BACKUP, exist_ok=True)
    shutil.copy(path, os.path.join(BACKUP, os.path.basename(path)))
    # a walk row carries its liver loss under "liver" and a liver-only record
    # under "loss"
    blob = {"loss": float(rec["liver"] if "liver" in rec else rec["loss"]),
            "layout": F.LAYOUT,
            "theta": [float(v) for v in rec["theta"]],
            "damping": rec["damping"], "occupancy": rec.get("occupancy", {}),
            "eta_fixed": rec.get("eta_fixed")}
    if "total" in rec:
        blob["total"] = float(rec["total"])
    par = F.unpack(np.array(rec["theta"], float))
    for k in keep:
        if k == "params":
            # the readable block has to describe the vector it sits next to
            blob["params"] = {p: getattr(par, p) for p in old["params"]
                              if hasattr(par, p)}
        else:
            blob[k] = old[k]
    with io.open(path, "w", encoding="utf-8") as f:
        json.dump(blob, f, indent=1, default=float)
    print("%-14s -> %s  liver %.4f" % (name, path, blob["loss"]))


def verify(joint: dict, liver: dict | None) -> None:
    import fit_joint as J

    df, ex, nm = F.load()
    grp = df["group"].to_numpy()
    tgt = F.data_targets(ex, df)

    def base(eta):
        o = F.Objective(grp, nm["tau"], nm["nu"], noise_tail=nm["noise_tail"],
                        eta_fixed=eta)
        o.set_targets(tgt)
        return o

    if liver is not None:
        th, _ = F.load_json("fit_local.json")
        got = base(None)(th)
        want = liver["liver"] if "liver" in liver else liver["loss"]
        assert abs(got - want) < TOL, (got, want)
        print("verified fit_local.json  liver %.4f" % got)

    th, _ = F.load_json("fit_joint.json")
    with io.open("fit_joint.json", encoding="utf-8") as f:
        blob = json.load(f)
    got = base(blob.get("eta_fixed"))(th)
    assert abs(got - joint["liver"]) < TOL, (got, joint["liver"])
    jo = J.Joint(grp, nm["tau"], nm["nu"], float(blob["damping_weight"]),
                 noise_tail=nm["noise_tail"], eta_fixed=blob.get("eta_fixed"),
                 occ_margin=float(blob.get("occ_margin", 0.0)))
    jo.set_targets(tgt)
    got = jo(th)
    assert abs(got - joint["total"]) < TOL, (got, joint["total"])
    print("verified fit_joint.json  liver %.4f  total %.4f"
          % (base(blob.get("eta_fixed"))(th), got))


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    joint = find(sys.argv[1])
    liver = find(sys.argv[2]) if len(sys.argv) > 2 else None
    if liver is not None:
        install(sys.argv[2], "fit_local.json", ["params"])
    install(sys.argv[1], "fit_joint.json", ["damping_weight", "occ_margin"])
    verify(joint, liver)


if __name__ == "__main__":
    main()
