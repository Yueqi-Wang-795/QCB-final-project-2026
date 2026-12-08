"""Run one polish on a single core, writing its result after every Powell pass.

    python bohr_worker.py <spec.json> <outdir>

A spec names the objective, the start, the bounds on eta and how long the polish
may run.  The result is rewritten after every pass, so a job that is killed
still leaves the best point it reached and the driver can submit a continuation
from it.  A job whose result already says done is skipped, which is what makes a
resubmitted wave cheap.
"""
from __future__ import annotations

import io
import json
import os
import runpy
import contextlib
import sys
import time
import zipfile

import numpy as np
from scipy.optimize import minimize

import fit as F
import fit_joint as J

ETA_SLOT = 14
_CTX: dict = {}


def context() -> dict:
    if not _CTX:
        df, ex, nm = F.load()
        _CTX.update(grp=df["group"].to_numpy(), tau=nm["tau"], nu=nm["nu"],
                    tail=nm["noise_tail"], tgt=F.data_targets(ex, df))
    return _CTX


def write(path: str, rec: dict) -> None:
    tmp = path + ".tmp"
    with io.open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, default=float)
    os.replace(tmp, path)


def run(obj, x0, bounds, maxfev, passes, budget, rec, path):
    """Powell restarted from its own output, keeping the best point seen."""
    x = np.array(x0, float)
    best_x, best_f = x, float(obj(x))
    rec["from"] = best_f
    rec["loss"] = best_f
    rec["theta"] = [float(v) for v in best_x]
    rec["passes"] = [best_f]
    rec["done"] = False
    write(path, rec)
    t0 = time.time()
    stall = 0
    done = False
    for _ in range(passes):
        if time.time() - t0 > budget:
            break
        r = minimize(obj, x, method="Powell", bounds=bounds,
                     options={"maxfev": maxfev, "ftol": 1e-6, "xtol": 1e-5})
        rec["passes"].append(float(r.fun))
        if r.fun < best_f:
            best_f, best_x = float(r.fun), np.array(r.x, float)
        stall = stall + 1 if rec["passes"][-1] > rec["passes"][-2] - 1e-3 else 0
        x = r.x
        rec["loss"] = best_f
        rec["theta"] = [float(v) for v in best_x]
        rec["seconds"] = float(time.time() - t0)
        write(path, rec)
        if stall >= 2:
            done = True
            break
    else:
        done = True
    rec["done"] = done
    rec["seconds"] = float(time.time() - t0)
    write(path, rec)
    return rec


def liver(spec, rec, path):
    """The liver objective, with eta pinned, banded or free."""
    c = context()
    pin, band = spec.get("pin"), spec.get("band")
    o = F.Objective(c["grp"], c["tau"], c["nu"], noise_tail=c["tail"],
                    eta_fixed=pin)
    o.set_targets(c["tgt"])
    bounds = list(F.THETA_BOUNDS)
    x0 = np.array(spec["x0"], float)
    if band is not None:
        bounds[ETA_SLOT] = (float(band[0]), float(band[1]))
        x0[ETA_SLOT] = min(max(x0[ETA_SLOT], float(band[0])), float(band[1]))
    rec = run(o, x0, bounds, spec["maxfev"], spec["passes"], spec["budget"],
              rec, path)
    x = np.array(rec["theta"], float)
    if pin is not None:
        x[ETA_SLOT] = pin
        rec["theta"] = [float(v) for v in x]
    p = F.unpack(x)
    par = J.params(x, pin)
    rec.update(start=spec["label"], eta=float(p.eta), kappa=float(p.kappa),
               psi=float(p.psi), rho_wk=float(p.rho_wk), sd_lnw=float(p.sd_lnw),
               sd_lnk=float(p.sd_lnk), kd_sd=float(p.kd_sd),
               damping=J.damping(par, c["grp"]),
               occupancy=J.occupancy(par, c["grp"]))
    write(path, rec)
    return rec


def damping_ref(spec: dict) -> None:
    """Take the damping reference from the spec.

    The Bohrium image carries no RPE-1 burst table, so the reference cannot be
    recomputed there; it travels with the job instead.
    """
    ref = spec.get("damping_ref")
    if ref:
        J.damping_reference = lambda: dict(ref)


def joint(spec, rec, path):
    """The weighted joint objective, with eta pinned or free inside the band."""
    c = context()
    damping_ref(spec)
    eta = spec.get("eta")
    band = spec.get("band")
    jo = J.Joint(c["grp"], c["tau"], c["nu"], spec["weight"],
                 noise_tail=c["tail"], eta_fixed=eta,
                 occ_margin=spec.get("occ_margin", 0.0))
    jo.set_targets(c["tgt"])
    b = F.Objective(c["grp"], c["tau"], c["nu"], noise_tail=c["tail"],
                    eta_fixed=eta)
    b.set_targets(c["tgt"])
    bounds = list(F.THETA_BOUNDS)
    x0 = np.array(spec["x0"], float)
    if band is not None:
        bounds[ETA_SLOT] = (float(band[0]), float(band[1]))
        x0[ETA_SLOT] = min(max(x0[ETA_SLOT], float(band[0])), float(band[1]))
    rec = run(jo, x0, bounds, spec["maxfev"], spec["passes"], spec["budget"],
              rec, path)
    x = np.array(rec["theta"], float)
    if eta is not None:
        x[ETA_SLOT] = eta
    par = J.params(x, eta)
    rec.update(start=spec["label"], theta=[float(v) for v in x],
               total=float(rec["loss"]), liver=float(b(x)), eta=float(par.eta),
               eta_fixed=eta, occ_margin=spec.get("occ_margin", 0.0),
               damping=J.damping(par, c["grp"]),
               occupancy=J.occupancy(par, c["grp"]))
    write(path, rec)
    return rec


def row(spec, rec, path):
    """One row of the trade-off curve, re-polished on the final objective."""
    c = context()
    damping_ref(spec)
    rec = dict(spec["row"], id=spec["id"], kind=spec["kind"])
    eta = spec.get("eta")
    band = spec.get("band")
    o2 = J.Joint(c["grp"], c["tau"], c["nu"], spec["weight"],
                 noise_tail=c["tail"], eta_fixed=eta,
                 occ_margin=spec.get("occ_margin", 0.0))
    o2.set_targets(c["tgt"])
    b2 = F.Objective(c["grp"], c["tau"], c["nu"], noise_tail=c["tail"],
                     eta_fixed=eta)
    b2.set_targets(c["tgt"])
    bounds = list(F.THETA_BOUNDS)
    x0 = np.array(spec["x0"], float)
    if band is not None:
        bounds[ETA_SLOT] = (float(band[0]), float(band[1]))
        x0[ETA_SLOT] = min(max(x0[ETA_SLOT], float(band[0])), float(band[1]))
    rec = run(o2, x0, bounds, spec["maxfev"], spec["passes"], spec["budget"],
              rec, path)
    x = np.array(rec["theta"], float)
    if eta is not None:
        x[ETA_SLOT] = eta
    par = J.params(x, eta)
    rec.update(theta=[float(v) for v in x], eta_fixed=eta, eta=float(par.eta),
               occ_margin=spec.get("occ_margin", 0.0),
               liver_old=float(spec["row"].get("liver", float("nan"))),
               liver_at_old_theta=float(b2(x0)), liver=float(b2(x)),
               total=float(rec["loss"]), damping=J.damping(par, c["grp"]),
               occupancy=J.occupancy(par, c["grp"]))
    write(path, rec)
    return rec


def pin(spec, rec, path):
    """The liver objective with one slot held fixed and everything else free.

    This is how a claim about a single parameter is turned into a number: the
    slot is clamped and the other twenty are re-optimised, so the loss that
    comes back is what that value costs and not what moving one coordinate costs.
    """
    c = context()
    o = F.Objective(c["grp"], c["tau"], c["nu"], noise_tail=c["tail"],
                    eta_fixed=spec.get("eta"))
    o.set_targets(c["tgt"])
    slot, value = int(spec["slot"]), float(spec["value"])
    bounds = list(F.THETA_BOUNDS)
    bounds[slot] = (value, value)
    x0 = np.array(spec["x0"], float)
    x0[slot] = value
    band = spec.get("band")
    if band is not None:
        bounds[ETA_SLOT] = (float(band[0]), float(band[1]))
        x0[ETA_SLOT] = min(max(x0[ETA_SLOT], float(band[0])), float(band[1]))
    rec = run(o, x0, bounds, spec["maxfev"], spec["passes"], spec["budget"],
              rec, path)
    x = np.array(rec["theta"], float)
    x[slot] = value
    p = F.unpack(x)
    par = J.params(x, spec.get("eta"))
    rec.update(theta=[float(v) for v in x], slot=slot, value=value,
               eta=float(p.eta), kappa=float(p.kappa), kd_sd=float(p.kd_sd),
               sd_lnw=float(p.sd_lnw), sd_lnk=float(p.sd_lnk),
               damping=J.damping(par, c["grp"]),
               occupancy=J.occupancy(par, c["grp"]))
    write(path, rec)
    return rec


SNAPSHOT_SKIP = ("bohr", "__pycache__", ".git", "out")


def snapshot() -> dict:
    """Every file outside the scratch directories, with its size and mtime.

    The mtime matters because most of these scripts overwrite a file that
    already exists in the image rather than create a new one.
    """
    seen = {}
    for root, dirs, names in os.walk("."):
        dirs[:] = [d for d in dirs if d not in SNAPSHOT_SKIP]
        for n in names:
            p = os.path.join(root, n)
            st = os.stat(p)
            seen[os.path.relpath(p, ".")] = (st.st_mtime, st.st_size)
    return seen


def script(spec, rec, path):
    """Run one of the package's own analysis scripts and keep what it wrote.

    The artifacts are regenerated on Bohrium because they are made of the same
    objective evaluations the fit is made of.
    """
    outdir = os.path.dirname(path)
    log = os.path.join(outdir, spec["id"] + ".log")
    before = snapshot()
    argv = sys.argv
    sys.argv = [spec["script"]] + [str(a) for a in spec.get("args", [])]
    t0 = time.time()
    code = 0
    try:
        with io.open(log, "w", encoding="utf-8") as f:
            with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
                runpy.run_path(spec["script"], run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    finally:
        sys.argv = argv
    wrote = sorted(p for p, s in snapshot().items() if before.get(p) != s)
    with zipfile.ZipFile(os.path.join(outdir, spec["id"] + "_files.zip"), "w",
                         zipfile.ZIP_DEFLATED) as z:
        for p in wrote:
            z.write(p, p)
    rec.update(done=True, script=spec["script"], args=spec.get("args", []),
               exit_code=code, wrote=wrote, seconds=float(time.time() - t0))
    write(path, rec)
    return rec


KINDS = {"liver": liver, "joint": joint, "row": row, "pin": pin,
         "script": script}


def main() -> None:
    spec_path, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    with io.open(spec_path, encoding="utf-8") as f:
        spec = json.load(f)
    path = os.path.join(outdir, spec["id"] + ".json")
    if os.path.exists(path):
        with io.open(path, encoding="utf-8") as f:
            if json.load(f).get("done"):
                print("skip %s, already done" % spec["id"], flush=True)
                return
    rec = {"id": spec["id"], "kind": spec["kind"]}
    try:
        rec = KINDS[spec["kind"]](spec, rec, path)
    except Exception as exc:                      # noqa: BLE001
        rec["error"] = repr(exc)
        rec["done"] = False
        write(path, rec)
        raise
    print("%s %-16s loss %.4f eta %.4f done %s (%.0f s)"
          % (spec["kind"], spec.get("label", spec["id"]),
             rec.get("loss", float("nan")), rec.get("eta", float("nan")),
             rec["done"], rec.get("seconds", 0.0)),
          flush=True)


if __name__ == "__main__":
    main()
