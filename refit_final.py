"""Re-optimise the delivered solutions and the trade-off curve on the final objective.

Two things changed the objective since the stored optima of fit_local.json,
fit_joint.json and damping_scan.json were written: the three-point error tail,
and the successive layout additions of kd_sd, kl_sd and rho_kl_kd.  This driver re-polishes everything and
writes refit_on_final_tail.json, which install_refit.py turns into the delivered
files.

The liver objective has more than one basin.  A polish started from the
previously delivered fit_local.json settled at 6.9675, a point a damping scan
row reached scores 5.3611 on the same objective, and a random restart from
inside the bounds reaches 4.8786 at eta = 1.42.  Every stage therefore starts
from the cheapest point the package already holds rather than from the file that
carries its name, the basins are searched with starts drawn from the whole of
the bound box and not only from the neighbourhood of the incumbent, and the
curve is rebuilt from the new optimum instead of from the thetas the old curve
was polished from.

Eta is bounded by the five replicate-level burst estimates, not chosen by the
liver.  The liver-only and eta-free joint fits optimise eta inside that band;
curve rows that were fitted with eta pinned keep their own pin.  The liver-only
baseline is the cheapest point whose kd_sd also lies inside the interval given
by the independent RPE-1 turnover measurements, rather than a slightly cheaper
point that contradicts them.  The joint objective also inherits the delivered
occupancy margin, so re-running the driver does not silently remove that guard.

    python refit_final.py              # about four hours, single core
    REFIT_SCALE=0.01 python refit_final.py   # a one-minute smoke test
    REFIT_RESUME=1 python refit_final.py     # skip the stages already recorded
    REFIT_LIVER_STARTS=26 python refit_final.py
    REFIT_PARALLEL=13 python refit_final.py
    REFIT_SEEDS=extra.json REFIT_LIVER_STARTS=26 python refit_final.py
    REFIT_RESUME=1 REFIT_JOINT_RETRY=1 python refit_final.py
    REFIT_RESUME=1 REFIT_DELIVER=res9_free_8.0 REFIT_DELIVER_WEIGHT=1.0 python refit_final.py

REFIT_SCALE multiplies every maxfev, so the smoke test exercises the whole
pipeline without paying for the polish.  REFIT_RESUME reads
refit_on_final_tail.json and redoes only the stages it does not already hold,
so an interrupted run continues from the first scan row it never reached
instead of paying for the basin search and the joint polish again.
REFIT_LIVER_STARTS sets how many extra starts the basin search draws, half of
them near the incumbent and half of them anywhere in the bound box, and records
every start's loss, which makes the delivered point a searched local optimum
of the liver objective rather than an unexamined assertion.
REFIT_PROFILE_SEEDS sets how many of the basins found are re-polished at each
eta of the profile and at the pin; REFIT_SEEDS names a json list of extra
starting thetas, which is how a basin an earlier search reached is handed to a
later run rather than rediscovered by luck.  REFIT_PARALLEL spreads the starts,
the profile rows and the curve rows over cores; the stages are independent of
each other and each worker reloads the liver table and rebuilds its own
objective.  REFIT_JOINT_RETRY re-polishes the w = 1 objective from the cheapest
eta-pinned curve row, because the joint stage runs before the curve and can
settle in a worse basin than a row that started somewhere else.  REFIT_DELIVER
promotes a named curve row by its dir tag in damping_scan.json;
REFIT_DELIVER_WEIGHT re-scores it under the delivery weight instead of
retaining the weight its curve polish used.  REFIT_OCC_MARGIN overrides the
occupancy margin, which otherwise comes from fit_joint.json.
"""
from __future__ import annotations

import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.optimize import minimize

import fit as F
import fit_joint as J
import turnover_prior as TP

OUT = "refit_on_final_tail.json"
SCALE = float(os.environ.get("REFIT_SCALE", "1.0"))
RESUME = os.environ.get("REFIT_RESUME", "0") == "1"
LIVER_STARTS = int(os.environ.get("REFIT_LIVER_STARTS", "1"))
PARALLEL = int(os.environ.get("REFIT_PARALLEL", "1"))
PROFILE_SEEDS = int(os.environ.get("REFIT_PROFILE_SEEDS", "6"))

if "REFIT_OCC_MARGIN" in os.environ:
    OCC_MARGIN = float(os.environ["REFIT_OCC_MARGIN"])
else:
    with io.open("fit_joint.json", encoding="utf-8") as f:
        OCC_MARGIN = float(json.load(f).get("occ_margin", 0.0))

ETA_SLOT = 14
ETA_GRID = (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0, 2.6)

_CTX: dict = {}


def context() -> dict:
    """The liver table, its targets and its noise model, loaded once per process."""
    if not _CTX:
        df, ex, nm = F.load()
        _CTX.update(grp=df["group"].to_numpy(), tau=nm["tau"], nu=nm["nu"],
                    tail=nm["noise_tail"], tgt=F.data_targets(ex, df))
    return _CTX


def base(eta):
    """The liver objective with eta pinned, banded or free."""
    c = context()
    o = F.Objective(c["grp"], c["tau"], c["nu"], noise_tail=c["tail"],
                    eta_fixed=eta)
    o.set_targets(c["tgt"])
    return o


def blob(th, loss, eta, weight):
    """One record of the delivered files, carrying the pin in its theta.

    eta is pinned inside the objective, so its slot carries no gradient and the
    optimiser parks it anywhere; every record has to carry the pin in its theta
    or a reader of the theta gets a different eta.
    """
    th = np.array(th, float)
    if eta is not None:
        th[ETA_SLOT] = eta
    par = J.params(th, eta)
    return {"loss": float(loss), "layout": F.LAYOUT,
            "theta": [float(v) for v in th],
            "damping_weight": float(weight),
            "occ_margin": OCC_MARGIN,
            "damping": J.damping(par, context()["grp"]),
            "occupancy": J.occupancy(par, context()["grp"]),
            "eta_fixed": eta, "eta": float(par.eta)}


def dump(out: dict) -> None:
    with io.open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)


def known():
    """Every theta the package already holds, with a label.

    The liver objective has more than one basin - a polish started from the
    previously delivered fit_local.json settled at 6.9675 while a point the
    damping scan reached scores 5.3611 on the same objective - so the basin
    search has to start from the cheapest point the package knows rather than
    from the file that happens to be called the liver fit.  REFIT_SEEDS names
    a json list of extra thetas, which is how a basin an earlier search
    reached is handed to a later run instead of being rediscovered by luck.
    """
    rows = []
    for p in ("fit_local.json", "fit_joint.json"):
        if os.path.exists(p):
            th, _ = F.load_json(p)
            rows.append((p, np.array(th, float)))
    if os.path.exists("damping_scan.json"):
        for r in json.load(io.open("damping_scan.json", encoding="utf-8")):
            rows.append((r.get("dir") or r["tag"],
                         F.migrate_theta(r["theta"], r.get("layout"))))
    extra = os.environ.get("REFIT_SEEDS", "")
    if extra and os.path.exists(extra):
        for i, th in enumerate(json.load(io.open(extra, encoding="utf-8"))):
            rows.append(("seed %d" % i, np.array(th, float)))
    return rows


def starts(cand, n):
    """The incumbent, half its perturbations, half draws from the bound box.

    A basin the incumbent cannot reach by a 15% move is only found by a start
    that is nowhere near it, which is how the eta = 1.42 basin was reached at
    all; the two kinds of start are both needed and the record keeps which
    was which.
    """
    lo, hi = F.lower(), F.upper()
    span = hi - lo
    x0 = np.clip(np.asarray(cand, float), lo, hi)
    pts = [("known", x0)]
    rng = np.random.default_rng(1000)
    for i in range(n - 1):
        if i % 2 == 0:
            x = x0 + rng.uniform(-0.15, 0.15, x0.size) * span
            pts.append(("near %d" % i, np.clip(x, lo, hi)))
        else:
            x = lo + rng.uniform(0.05, 0.95, x0.size) * span
            pts.append(("wide %d" % i, x))
    return pts


def distinct(runs, keep: int):
    """The cheapest starts, one per basin they ended in.

    Two starts that land on the same loss landed in the same basin, so keeping
    both would spend the profile's budget re-polishing one point.
    """
    seen, out_rows = set(), []
    for r in sorted(runs, key=lambda r: r["loss"]):
        key = round(r["loss"], 4)
        if key in seen:
            continue
        seen.add(key)
        out_rows.append((r["start"], np.array(r["theta"], float)))
        if len(out_rows) >= keep:
            break
    return out_rows


def burst_band() -> dict:
    """The eta band the five replicate-level burst estimates allow."""
    import burst_test as B

    meas = B.measured()
    five = np.array([x["eta"] for x in meas["RAB7A"]["eta_by_rep"]]
                    + [x["eta"] for x in meas["RHOA"]["eta_by_rep"]])
    mean = float(five.mean())
    sd = float(five.std(ddof=1))
    return {"mean": mean, "band": [mean - 2 * sd, mean + 2 * sd],
            "replicates": [float(v) for v in five]}


def polish(obj, x0, maxfev: int, passes: int, bounds=None):
    """Powell restarted from its own output, keeping the best point seen."""
    x = np.asarray(x0, float)
    bounds = F.THETA_BOUNDS if bounds is None else bounds
    best_x, best_f = x, obj(x)
    hist = [float(best_f)]
    stall = 0
    for _ in range(passes):
        r = minimize(obj, x, method="Powell", bounds=bounds,
                     options={"maxfev": maxfev, "ftol": 1e-6, "xtol": 1e-5})
        hist.append(float(r.fun))
        if r.fun < best_f:
            best_f, best_x = float(r.fun), r.x
        stall = stall + 1 if len(hist) > 1 and hist[-1] > hist[-2] - 1e-3 else 0
        if stall >= 2:
            break
        x = r.x
    return best_x, best_f, hist


def _liver(job):
    """Polish the liver objective from one start, in its own process.

    `pin` fixes eta and leaves the slot without a gradient; `band` instead keeps
    eta a free parameter but narrows its bounds, which is how the optimum inside
    the burst band is found without assuming where in the band it sits.
    """
    label, x0, maxfev, passes, pin, band = job
    df, ex, nm = F.load()
    grp = df["group"].to_numpy()
    tgt = F.data_targets(ex, df)
    o = F.Objective(grp, nm["tau"], nm["nu"], noise_tail=nm["noise_tail"],
                    eta_fixed=pin)
    o.set_targets(tgt)
    bounds = list(F.THETA_BOUNDS)
    x0 = np.array(x0, float)
    if band is not None:
        bounds[ETA_SLOT] = (float(band[0]), float(band[1]))
        x0[ETA_SLOT] = min(max(x0[ETA_SLOT], float(band[0])), float(band[1]))
    t0 = time.time()
    x = x0
    best_x, best_f = x, o(x)
    hist = [float(best_f)]
    stall = 0
    for _ in range(passes):
        r = minimize(o, x, method="Powell", bounds=bounds,
                     options={"maxfev": maxfev, "ftol": 1e-6, "xtol": 1e-5})
        hist.append(float(r.fun))
        if r.fun < best_f:
            best_f, best_x = float(r.fun), r.x
        stall = stall + 1 if len(hist) > 1 and hist[-1] > hist[-2] - 1e-3 else 0
        if stall >= 2:
            break
        x = r.x
    x = np.array(best_x, float)
    if pin is not None:
        x[ETA_SLOT] = pin
    p = F.unpack(x)
    rec = {"start": label, "from": float(o(x0)), "loss": float(best_f),
           "theta": [float(v) for v in x], "eta": float(p.eta),
           "kappa": float(p.kappa), "kd_sd": float(p.kd_sd),
           "sd_lnw": float(p.sd_lnw), "sd_lnk": float(p.sd_lnk),
           "passes": [float(h) for h in hist],
           "seconds": float(time.time() - t0)}
    print("liver %-16s %10.4f -> %9.4f  eta %.4f  %s  (%.0f s)"
          % (label, rec["from"], best_f, p.eta,
             [round(h, 3) for h in hist], rec["seconds"]), flush=True)
    return rec


def _sweep(seeds, maxfev, passes, pin=None, band=None, on_result=None):
    """Every start on one setting, in parallel, reduced to the best of them.

    `on_result` is called with the runs finished so far, which is what lets a
    stage that outlives the process write itself out as it goes and be resumed
    from where it stopped instead of from the beginning.
    """
    jobs = [(label, x, maxfev, passes, pin, band) for label, x in seeds]
    runs = []
    with ProcessPoolExecutor(max_workers=max(1, PARALLEL)) as pool:
        for fu in as_completed([pool.submit(_liver, j) for j in jobs]):
            runs.append(fu.result())
            if on_result is not None:
                on_result(runs)
    best = min(runs, key=lambda r: r["loss"])
    out = dict(best)
    out["eta"] = float(pin if pin is not None else best["eta"])
    out["runs"] = runs
    return out


def _joint(job):
    """Polish the w = 1 joint objective from one start, in its own process.

    The joint objective has more than one basin too, so both candidate starts are
    polished rather than only the one that looks cheaper before the polish.
    """
    label, x0, eta, band, scale = job
    df, ex, nm = F.load()
    grp = df["group"].to_numpy()
    tgt = F.data_targets(ex, df)
    jo = J.Joint(grp, nm["tau"], nm["nu"], 1.0, noise_tail=nm["noise_tail"],
                 eta_fixed=eta, occ_margin=OCC_MARGIN)
    jo.set_targets(tgt)
    bounds = list(F.THETA_BOUNDS)
    x0 = np.array(x0, float)
    if eta is None and band is not None:
        bounds[ETA_SLOT] = (float(band[0]), float(band[1]))
        x0[ETA_SLOT] = np.clip(x0[ETA_SLOT], *bounds[ETA_SLOT])
    t0 = time.time()
    x, f, hist = polish(jo, x0, int(4000 * scale), 6, bounds)
    x = np.array(x, float)
    if eta is not None:
        x[ETA_SLOT] = eta
    return label, np.array(x0, float), x, float(f), hist, time.time() - t0


def _polish_row(job):
    """Polish one row of the trade-off curve, in its own process.

    The rows are independent of each other, so REFIT_PARALLEL spreads them over
    cores; each worker reloads the liver table and rebuilds its own objective.
    """
    idx, row, seed, band, scale = job
    df, ex, nm = F.load()
    grp = df["group"].to_numpy()
    tgt = F.data_targets(ex, df)
    tail = nm["noise_tail"]
    eta = row.get("eta_fixed")
    o2 = J.Joint(grp, nm["tau"], nm["nu"], row["weight"], noise_tail=tail,
                 eta_fixed=eta, occ_margin=OCC_MARGIN)
    o2.set_targets(tgt)
    b2 = F.Objective(grp, nm["tau"], nm["nu"], noise_tail=tail, eta_fixed=eta)
    b2.set_targets(tgt)
    x0 = np.array(seed, float)
    bounds = list(F.THETA_BOUNDS)
    if eta is None and band is not None:
        bounds[ETA_SLOT] = (float(band[0]), float(band[1]))
        x0[ETA_SLOT] = np.clip(x0[ETA_SLOT], *bounds[ETA_SLOT])
    x, f, hist = polish(o2, x0, int(2000 * scale), 3, bounds)
    x = np.array(x, float)
    if eta is not None:
        x[ETA_SLOT] = eta
    par = J.params(x, eta)
    rec = dict(row)
    rec["theta"] = [float(v) for v in x]
    rec["eta_fixed"] = eta
    rec["eta"] = float(par.eta)
    rec["occ_margin"] = OCC_MARGIN
    rec["liver_old"] = row["liver"]
    rec["liver_at_old_theta"] = float(b2(x0))
    rec["liver"] = float(b2(x))
    rec["total"] = float(f)
    rec["damping"] = J.damping(par, grp)
    rec["occupancy"] = J.occupancy(par, grp)
    rec["passes"] = [float(h) for h in hist]
    return idx, rec


def main() -> None:
    c = context()
    grp, tgt, tail = c["grp"], c["tgt"], c["tail"]

    out: dict = {}
    if RESUME and os.path.exists(OUT):
        with io.open(OUT, encoding="utf-8") as f:
            out = json.load(f)
        print("resuming, stages already recorded %s" % sorted(out), flush=True)
    t00 = time.time()

    o = base(None)
    pool_known = known()
    cand = min(pool_known, key=lambda c: o(c[1]))
    seeds0 = pool_known + starts(cand[1], LIVER_STARTS)
    have = {r["start"]: r for r in out.get("basins", [])}
    todo = [(l, x) for l, x in seeds0 if l not in have]
    if todo:
        def keep(part):
            out["basins"] = list(have.values()) + part
            dump(out)
        _sweep(todo, int(3000 * SCALE), 8, on_result=keep)
    basins = out["basins"]
    seeds = distinct(basins, PROFILE_SEEDS)

    rows = list(out.get("profile_rows", []))
    done = {(r["start"].split(" @ ", 1)[0], round(r["eta"], 6)) for r in rows}
    jobs = [] if "eta_profile" in out else [
        (label, x, int(2000 * SCALE), 2, e, None)
        for e in ETA_GRID for label, x in seeds
        if (label, round(e, 6)) not in done]
    if jobs:
        with ProcessPoolExecutor(max_workers=max(1, PARALLEL)) as pool:
            for fu in as_completed([pool.submit(_liver, j) for j in jobs]):
                rows.append(fu.result())
                out["profile_rows"] = rows
                dump(out)
    if "eta_profile" not in out:
        prof = []
        for e in ETA_GRID:
            runs = [r for r in rows if abs(r["eta"] - e) < 1e-12]
            best = min(runs, key=lambda r: r["loss"])
            rec = dict(best)
            rec["eta"] = float(e)
            rec["liver"] = float(best["loss"])
            rec["runs"] = runs
            prof.append(rec)
        out["eta_profile"] = prof
        dump(out)
    for rec in out["eta_profile"]:
        print("eta profile  eta %.3f  liver %.4f  kd_sd %.4f  sd_lnw %.4f"
              "  sd_lnk %.4f  (best of %d basins)"
              % (rec["eta"], rec["liver"], rec["kd_sd"], rec["sd_lnw"],
                 rec["sd_lnk"], len(rec["runs"])), flush=True)

    # Eta is bounded by the burst measurement rather than pinned by the liver.
    # The five replicate-level estimates are the only direct measurement of eta
    # the package has, and the profile above is what shows the liver's own free
    # optimum cannot be used: it sits at eta = 1.42, five replicate standard
    # deviations away.  The delivered liver point is therefore the optimum of the
    # liver objective with eta free inside that band, not a point chosen inside it.
    if "eta_band" not in out:
        out["eta_band"] = burst_band()
        dump(out)
    band = out["eta_band"]["band"]
    print("burst eta %.4f from %d replicates, band %.4f %.4f"
          % (out["eta_band"]["mean"], len(out["eta_band"]["replicates"]),
             band[0], band[1]), flush=True)

    if "local" not in out:
        have_l = {r["start"]: r for r in out.get("local_rows", [])}
        todo_l = [(l, x) for l, x in seeds if l not in have_l]
        if todo_l:
            def keep_l(part):
                out["local_rows"] = list(have_l.values()) + part
                dump(out)
            _sweep(todo_l, int(3000 * SCALE), 4, band=band, on_result=keep_l)
        kd_lo, kd_hi = TP.kd_sd_bracket()
        allowed = [r for r in out["local_rows"]
                   if kd_lo - 1e-6 <= r["kd_sd"] <= kd_hi + 1e-6]
        rec = min(allowed, key=lambda r: r["loss"])
        free = min(basins, key=lambda r: r["loss"])
        out["local"] = blob(np.array(rec["theta"], float), rec["loss"],
                            None, 0.0)
        out["local"]["liver"] = float(rec["loss"])
        out["local"]["runs"] = out["local_rows"]
        out["local"]["eta_free"] = float(free["eta"])
        out["local"]["liver_free"] = float(free["loss"])
        dump(out)
        print("liver-only inside the band  eta %.4f  %.4f  (free optimum %.4f at"
              " eta %.4f)" % (rec["eta"], rec["loss"], free["loss"],
                              free["eta"]), flush=True)
    else:
        kd_lo, kd_hi = TP.kd_sd_bracket()
        allowed = [r for r in out["local_rows"]
                   if kd_lo - 1e-6 <= r["kd_sd"] <= kd_hi + 1e-6]
        if not allowed:
            raise RuntimeError("no saved liver fit satisfies the kd_sd bracket")
        expected = min(allowed, key=lambda r: r["loss"])
        saved = out["local"]
        if saved.get("eta_fixed") is not None:
            raise RuntimeError("the banded liver fit is marked as eta-fixed")
        if saved.get("theta") != expected["theta"]:
            raise RuntimeError("the saved liver fit is not the cheapest feasible row")
        eta = float(saved.get("eta", float("nan")))
        if not band[0] <= eta <= band[1]:
            raise RuntimeError("the saved liver fit is outside the burst eta band")
    if "joint" not in out:
        with io.open("fit_joint.json", encoding="utf-8") as f:
            eta_joint = json.load(f).get("eta_fixed")
        jobj = J.Joint(grp, c["tau"], c["nu"], 1.0, noise_tail=tail,
                       eta_fixed=eta_joint, occ_margin=OCC_MARGIN)
        jobj.set_targets(tgt)
        b = base(eta_joint)
        th_j, _ = F.load_json("fit_joint.json")
        th_l = np.array(out["local"]["theta"], float)
        cands = [("fit_joint.json", th_j), ("local", th_l)]
        with ProcessPoolExecutor(max_workers=min(2, max(1, PARALLEL))) as pool:
            res = list(pool.map(_joint,
                                [(l, x, eta_joint, band, SCALE) for l, x in cands]))
        for label, x0, x, f, hist, sec in res:
            print("joint from %-14s total %.4f -> %.4f  liver %.4f -> %.4f"
                  "  %s  (%.0f s)"
                  % (label, jobj(x0), f, b(x0), b(x),
                     [round(h, 3) for h in hist], sec), flush=True)
        label, x0, x, f, hist, sec = min(res, key=lambda r: r[3])
        out["joint"] = blob(x, f, eta_joint, 1.0)
        out["joint"]["liver"] = float(b(x))
        out["joint"]["start"] = label
        dump(out)
        print("joint kept from %-14s total %.4f  liver %.4f  slope %.4f corr %.4f"
              " ratio %.4f" % (label, f, out["joint"]["liver"],
                               out["joint"]["damping"]["slope"],
                               out["joint"]["damping"]["corr"],
                               out["joint"]["damping"]["sd_ratio"]), flush=True)

    rows = json.load(io.open("damping_scan.json", encoding="utf-8"))
    new = list(out.get("scan", []))
    seed = np.array(out["local"]["theta"], float)
    jobs = [(i, r, seed, band, SCALE) for i, r in enumerate(rows)
            if i >= len(new)]
    done: dict[int, dict] = {i: r for i, r in enumerate(new)}
    if jobs:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=max(1, PARALLEL)) as pool:
            for idx, rec in pool.map(_polish_row, jobs):
                done[idx] = rec
                k = 0
                while k in done:
                    k += 1
                out["scan"] = [done[i] for i in range(k)]
                dump(out)
                print("%-10s w %5.1f  liver %7.4f -> %7.4f  total %7.4f  slope"
                      " %.4f corr %.4f ratio %.4f  eta %.4f  (%.0f s)"
                      % (rec["tag"], rec["weight"], rec["liver_at_old_theta"],
                         rec["liver"], rec["total"], rec["damping"]["slope"],
                         rec["damping"]["corr"], rec["damping"]["sd_ratio"],
                         rec["eta"], time.time() - t0), flush=True)
    new = list(out.get("scan", []))

    # The joint polish runs before the curve and starts from the previous
    # delivered point, so it can sit in a worse basin than a curve row that
    # started somewhere else.  Re-polishing the w = 1 objective from the
    # cheapest eta-pinned row keeps whichever is lower.
    if os.environ.get("REFIT_JOINT_RETRY", "0") == "1":
        pinned = [r for r in new if r.get("eta_fixed") is not None]
        best = min(pinned, key=lambda r: r["liver"])
        eta = best["eta_fixed"]
        jo = J.Joint(grp, c["tau"], c["nu"], 1.0, noise_tail=tail,
                     eta_fixed=eta, occ_margin=OCC_MARGIN)
        jo.set_targets(tgt)
        b = base(eta)
        x0 = np.array(best["theta"], float)
        x0[ETA_SLOT] = eta
        t0 = time.time()
        x, f, hist = polish(jo, x0, int(4000 * SCALE), 6)
        x = np.array(x, float)
        x[ETA_SLOT] = eta
        d = J.damping(J.params(x, eta), grp)
        print("joint retry from %s  total %.4f -> %.4f  liver %.4f  slope %.4f"
              "  %s  (%.0f s)"
              % (best["dir"], jo(x0), f, b(x), d["slope"],
                 [round(h, 3) for h in hist], time.time() - t0), flush=True)
        if f < out["joint"]["loss"]:
            was = out["joint"]["loss"]
            out["joint"] = blob(x, f, eta, 1.0)
            out["joint"]["liver"] = float(b(x))
            out["joint"]["retry_from"] = best["dir"]
            dump(out)
            print("            kept, replacing total %.4f" % was, flush=True)

    # A curve row can be promoted to the delivered point when the w = 1 polish
    # does not land inside the damping band.  REFIT_DELIVER_WEIGHT re-scores the
    # selected theta under the delivery weight; the curve row's own weight is
    # otherwise retained.
    want = os.environ.get("REFIT_DELIVER", "")
    if want:
        pick = [r for r in new if r.get("dir") == want]
        assert len(pick) == 1, [(r.get("dir"), r["tag"], r["weight"]) for r in new]
        r = pick[0]
        eta = r.get("eta_fixed")
        weight = float(os.environ.get("REFIT_DELIVER_WEIGHT", r["weight"]))
        th = np.array(r["theta"], float)
        jo = J.Joint(grp, c["tau"], c["nu"], weight, noise_tail=tail,
                     eta_fixed=eta, occ_margin=OCC_MARGIN)
        jo.set_targets(tgt)
        total = float(jo(th))
        b = base(eta)
        out["joint"] = blob(th, total, eta, weight)
        out["joint"]["liver"] = float(b(th))
        out["joint"]["promoted_from"] = want
        dump(out)
        print("delivered point promoted from %s  w %.1f  liver %.4f  total %.4f"
              "  slope %.4f"
              % (want, weight, out["joint"]["liver"], total,
                 out["joint"]["damping"]["slope"]), flush=True)

    print("total elapsed %.0f s" % (time.time() - t00), flush=True)


if __name__ == "__main__":
    main()
