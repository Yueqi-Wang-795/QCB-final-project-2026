"""Plan, submit and collect the refit on Bohrium, one polish per single-core job.

    python bohr_drive.py plan basin
    python bohr_drive.py zip basin
    python bohr_drive.py submit basin
    python bohr_drive.py collect basin
    python bohr_drive.py assemble

c1_m2_cpu is free and has one core, so the pipeline is cut into one polish per
job and a wave is submitted all at once.  Nothing here runs an optimisation: the
only local computation is a handful of objective evaluations to pick the starts
and the eta band the burst replicates give, which is passed to the jobs as a
constant.  The waves are

    basin   the liver objective with eta free, from every theta the package
            holds plus starts drawn from the whole bound box
    prof    the same starts with eta pinned at each grid value, which is what
            shows the free optimum sits outside the burst band
    local   the liver objective with eta free inside the burst band
    joint   the w = 1 joint objective at the delivered eta, from two starts
    scan    every row of the trade-off curve, re-polished at the delivered eta

assemble turns the collected records into refit_on_final_tail.json, the file
install_refit.py reads.
"""
from __future__ import annotations

import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np

import fit as F
import fit_joint as J
import refit_final as R

_DAMP: dict = {}


def damp_ref() -> dict:
    """The measured damping reference, computed once here and shipped with a job.

    The Bohrium image carries no RPE-1 burst table, so the worker cannot
    recompute it; the spec carries it instead.
    """
    if not _DAMP:
        _DAMP.update(J.damping_reference())
    return dict(_DAMP)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "bohr")
JOBS = os.path.join(ROOT, "jobs")
OUT = os.path.join(ROOT, "out")
STATE = os.path.join(ROOT, "state.json")
IMAGE = ("registry.dp.tech/dptech/"
         "cwq3-harbor015-runtime:20261104-py312-np251-sp1180-v2")
MACHINE = "c1_m2_cpu"
BUDGET = 21600
TERMINAL = ("succeeded", "failed", "stopped", "cancelled", "killed")
BASIN_STARTS = int(os.environ.get("BOHR_BASIN_STARTS", "11"))
PROFILE_SEEDS = int(os.environ.get("BOHR_PROFILE_SEEDS", "4"))
# a wave can be planned twice without the second round colliding with the first
TAG = os.environ.get("BOHR_TAG", "")
ETA_SLOT = R.ETA_SLOT

# everything a job needs, minus the job specs, which are written per wave
CORE = ["fit.py", "fit_joint.py", "targets.py", "gdm.py", "dynamics.py",
        "bohr_worker.py",
        "liver/hepatocyte_exponents.csv",
        "data/l24_yeast_linear_model.csv", "data/rpe1_prot_slopes.csv",
        "burst_band.json"]

# the analysis scripts and the tables they read; the 6.7 MB burst table is
# only carried when a wave actually needs it, because it is what makes an
# upload fail
SOLUTIONS = ["fit_local.json", "fit_joint.json", "damping_scan.json",
             "fit_joint_means.json"]

# records the unit tests read, which the fits and the analysis scripts write
RECORDS = ["pin_costs.json", "refit_on_final_tail.json", "starved_branch.json"]


def payload() -> list[str]:
    if not os.environ.get("BOHR_ANALYSIS"):
        return list(CORE)
    scripts = sorted(n for n in os.listdir(".") if n.endswith(".py")
                     and not n.startswith("_tmp") and n != "bohr_drive.py")
    data = sorted(os.path.join("data", n) for n in os.listdir("data")
                  if n.endswith(".csv"))
    if not os.environ.get("BOHR_BURST"):
        data = [p for p in data if "burst" not in p]
    sol = [n for n in SOLUTIONS + RECORDS if os.path.exists(n)]
    # the unit tests read the raw scan outputs the occupancy guard kept out of
    # the delivered trade-off curve
    raw = sorted(os.path.join(d, n) for d in os.listdir(".")
                 if d.startswith("res") and os.path.isdir(d)
                 for n in os.listdir(d))
    return (scripts + data + ["liver/hepatocyte_exponents.csv"] + sol + raw
            + ["burst_band.json"])


def write_band() -> None:
    """The eta band the burst replicates allow, written once for the jobs to read.

    burst_band() needs the burst table, which is not in the image, so a script
    that has to respect the band reads this file instead of recomputing it.
    """
    with io.open("burst_band.json", "w", encoding="utf-8") as f:
        json.dump(R.burst_band(), f, indent=1, default=float)


def load_state() -> dict:
    if os.path.exists(STATE):
        with io.open(STATE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(state: dict) -> None:
    os.makedirs(ROOT, exist_ok=True)
    with io.open(STATE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1)


def specs(wave: str) -> list[dict]:
    with io.open(os.path.join(JOBS, wave + ".json"), encoding="utf-8") as f:
        return json.load(f)


def collected(wave: str) -> list[dict]:
    d = os.path.join(OUT, wave)
    rows = []
    if os.path.isdir(d):
        for name in sorted(os.listdir(d)):
            with io.open(os.path.join(d, name), encoding="utf-8") as f:
                rec = json.load(f)
            if "error" in rec:
                print("dropping %s/%s: %s" % (wave, name, rec["error"]),
                      flush=True)
                continue
            rows.append(rec)
    return rows


def write_specs(wave: str, jobs: list[dict]) -> None:
    os.makedirs(JOBS, exist_ok=True)
    for j in jobs:
        j["id"] = j["id"].replace(wave + "_", wave + TAG + "_", 1)
    with io.open(os.path.join(JOBS, wave + ".json"), "w", encoding="utf-8") as f:
        json.dump(jobs, f, indent=1, default=float)
    print("%s%s: %d jobs" % (wave, TAG, len(jobs)))


def distinct(runs: list[dict], keep: int) -> list[tuple]:
    return R.distinct(runs, keep)


def plan_basin() -> None:
    o = R.base(None)
    pool = R.known()
    cand = min(pool, key=lambda c: o(c[1]))
    seeds = pool + R.starts(cand[1], BASIN_STARTS)
    jobs = [{"id": "basin_%02d" % i, "kind": "liver", "label": l,
             "x0": [float(v) for v in x], "pin": None, "band": None,
             "maxfev": 3000, "passes": 5, "budget": BUDGET}
            for i, (l, x) in enumerate(seeds)]
    write_specs("basin", jobs)


def plan_prof() -> None:
    seeds = distinct(collected("basin"), PROFILE_SEEDS)
    maxfev = int(os.environ.get("BOHR_PROF_MAXFEV", "2000"))
    passes = int(os.environ.get("BOHR_PROF_PASSES", "2"))
    jobs = [{"id": "prof_%02d" % (i * len(R.ETA_GRID) + j), "kind": "liver",
             "label": "%s @ %.1f" % (l, e), "x0": [float(v) for v in x],
             "pin": float(e), "band": None, "maxfev": maxfev, "passes": passes,
             "budget": BUDGET}
            for i, (l, x) in enumerate(seeds)
            for j, e in enumerate(R.ETA_GRID)]
    write_specs("prof", jobs)


def plan_local() -> None:
    """The liver objective with eta free inside the burst band.

    The seeds are the basins by default; BOHR_SEEDS=prof starts instead from the
    cheapest points the eta profile reached, which is how a basin that only shows
    up at a pinned eta gets a banded polish of its own.
    """
    band = R.burst_band()["band"]
    seeds = distinct(collected(os.environ.get("BOHR_SEEDS", "basin")),
                     PROFILE_SEEDS)
    jobs = [{"id": "local_%02d" % i, "kind": "liver", "label": l,
             "x0": [float(v) for v in x], "pin": None, "band": band,
             "maxfev": 3000, "passes": 4, "budget": BUDGET}
            for i, (l, x) in enumerate(seeds)]
    write_specs("local", jobs)


def plan_joint() -> None:
    """The w = 1 objective at each candidate eta, from every start that could win.

    The liver objective inside the burst band puts eta at the band's upper edge,
    where the damping slope is 0.69 and outside the measured band, while the
    in-band point that already sits inside the damping band costs 0.25 more
    liver loss.  So the joint stage cannot start from the cheapest liver point
    alone: it starts from the cheapest ones and keeps whichever total is lowest.
    """
    loc = sorted(collected("local"), key=lambda r: r["loss"])
    band = R.burst_band()["band"]
    th_j, _ = F.load_json("fit_joint.json")
    seeds = [("fit_joint.json", th_j)]
    seen = set()
    for r in loc:
        if r["eta"] in seen:
            continue
        seen.add(r["eta"])
        seeds.append(("local %.4f" % r["eta"], r["theta"]))
        if len(seeds) >= 4:
            break
    jobs = [{"id": "joint_%02d" % i, "kind": "joint", "label": l,
             "x0": [float(v) for v in x], "eta": None, "band": band,
             "damping_ref": damp_ref(), "weight": 1.0, "maxfev": 4000,
             "passes": 6, "budget": BUDGET}
            for i, (l, x) in enumerate(seeds)]
    write_specs("joint", jobs)


def plan_joint2() -> None:
    """A second joint round, seeded from the first round's own solutions.

    The first round leaves the occupancy guard nearly binding - the middle band
    beats the empty tail by 0.002 - so this round carries a margin and reports
    what the margin costs.
    """
    band = R.burst_band()["band"]
    margin = float(os.environ.get("BOHR_OCC_MARGIN", "0.10"))
    seeds = []
    seen = set()
    for r in sorted(collected("joint"), key=lambda r: r["total"]):
        key = round(r["eta"], 4)
        if key in seen:
            continue
        seen.add(key)
        seeds.append(("joint %.4f" % r["eta"], r["theta"]))
        if len(seeds) >= 4:
            break
    jobs = [{"id": "joint_%02d" % i, "kind": "joint", "label": l,
             "x0": [float(v) for v in x], "eta": None, "band": band,
             "damping_ref": damp_ref(), "occ_margin": margin, "weight": 1.0,
             "maxfev": 4000, "passes": 6, "budget": BUDGET}
            for i, (l, x) in enumerate(seeds)]
    write_specs("joint", jobs)


def profile_min() -> float:
    """The eta the liver profile prefers, which lies outside the burst band."""
    best: dict = {}
    for r in collected("prof"):
        if r["eta"] not in best or r["loss"] < best[r["eta"]]["loss"]:
            best[r["eta"]] = r
    return float(min(best.values(), key=lambda r: r["loss"])["eta"])


SCAN_WEIGHTS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def plan_scan() -> None:
    """The trade-off curve at the delivered guard margin, seeded from the delivered point.

    Every row starts from the joint solution rather than from an earlier scan's
    own optimum, so a row that stalls is a stall and not a bad start.  Half the
    rows leave eta free inside the burst band and half pin it at the eta the
    liver profile prefers, which is what prices the band on the joint problem.
    """
    j = min(joint_rows(), key=lambda r: r["total"])
    band = R.burst_band()["band"]
    seed = np.array(j["theta"], float)
    pin = profile_min()
    margin = float(os.environ.get("BOHR_OCC_MARGIN", "0.10"))
    rows = [("free", None, w) for w in SCAN_WEIGHTS]
    rows += [("pinned", pin, w) for w in SCAN_WEIGHTS]
    rows.append(("delivered", None, 1.0))
    jobs = [{"id": "scan_%02d" % i, "kind": "row", "label": tag,
             "row": {"tag": tag, "dir": "res9_%s_%s" % (tag, w),
                     "weight": float(w), "eta_fixed": eta},
             "x0": [float(v) for v in seed], "eta": eta,
             "band": None if eta is not None else band,
             "damping_ref": damp_ref(), "occ_margin": margin,
             "weight": float(w), "maxfev": 4000, "passes": 6, "budget": BUDGET}
            for i, (tag, eta, w) in enumerate(rows)]
    write_specs("scan", jobs)


# the single-parameter claims the unit tests make, each re-optimised with that
# slot clamped so the number is the cost of the value and not of one coordinate
PINS = [("kd_0211", 20, 0.211, "mRNA degradation spread at the covariance value"),
        ("kd_0126", 20, 0.126, "mRNA degradation spread at the half-life value"),
        ("kd_0000", 20, 0.0, "mRNA degradation spread switched off"),
        ("kappa_1e4", 13, float(np.log(1e-4)), "ribosome self-competition off"),
        ("kappa_1e2", 13, float(np.log(1e-2)), "ribosome self-competition weak"),
        ("sdlnk_2", 3, float(np.log(2.0)), "ribosome affinity spread at its cap")]


def plan_pin() -> None:
    loc = min(collected("local"), key=lambda r: r["loss"])
    band = R.burst_band()["band"]
    jobs = [{"id": "pin_%02d" % i, "kind": "pin", "label": name, "slot": slot,
             "value": value, "note": note, "x0": loc["theta"], "eta": None,
             "band": band, "maxfev": 3000, "passes": 5, "budget": BUDGET}
            for i, (name, slot, value, note) in enumerate(PINS)]
    write_specs("pin", jobs)


# the artifacts that are rebuilt on the delivered point; the delivered point is
# the joint solution, so every script that takes a path gets fit_joint.json
ARTIFACTS = [("score", "scorecard.py", ["fit_joint.json"]),
             ("rpe1", "rpe1_test.py", ["fit_joint.json"]),
             ("rapamycin", "rapamycin_test.py", ["fit_joint.json", "4"]),
             ("ode", "ode_test.py", ["fit_joint.json"]),
             ("damping", "damping_analysis.py", ["fit_joint.json"]),
             ("dilution", "dilution.py", ["fit_joint.json"]),
             ("steps", "step_contributions.py", ["fit_joint.json"]),
             ("groups", "group_vs_genome.py", []),
             ("cross", "cross_axis_scan.py", ["fit_joint.json"]),
             ("means", "refit_means.py", ["fit_joint.json", "4.0", "3000", "4"]),
             ("mitorib", "mitorib_bound.py", ["fit_joint.json"]),
             ("starved", "starved_branch.py", ["fit_joint.json"])]
BURST_ARTIFACTS = [("burst", "burst_test.py", ["fit_joint.json"]),
                   ("burstl", "burst_test.py", ["fit_local.json"]),
                   ("tests", "test_limits.py", [])]
# the same table on the liver-only baseline, which is what the damping cost and
# the parenthetical liver columns of the write-up are read against
LIVER_ARTIFACTS = [("score", "scorecard.py", ["fit_local.json"]),
                   ("rpe1", "rpe1_test.py", ["fit_local.json"]),
                   ("rapamycin", "rapamycin_test.py", ["fit_local.json", "4"]),
                   ("damping", "damping_analysis.py", ["fit_local.json"])]
# rpe1_test.py prints the miss of the modelled mean against the measured one in
# both conventions; that text changed after art_01 and artc_01 ran
RPE1_ARTIFACTS = [("rpe1j", "rpe1_test.py", ["fit_joint.json"]),
                  ("rpe1l", "rpe1_test.py", ["fit_local.json"])]


def plan_art() -> None:
    """Every artifact that does not need the burst table."""
    jobs = [{"id": "art_%02d" % i, "kind": "script", "label": name,
             "script": script, "args": args, "budget": BUDGET}
            for i, (name, script, args) in enumerate(ARTIFACTS)]
    write_specs("art", jobs)


def plan_artb() -> None:
    """The artifacts that read the burst table, and the unit tests."""
    jobs = [{"id": "artb_%02d" % i, "kind": "script", "label": name,
             "script": script, "args": args, "budget": BUDGET}
            for i, (name, script, args) in enumerate(BURST_ARTIFACTS)]
    write_specs("artb", jobs)


def plan_artc() -> None:
    """The liver-only baseline, so every liver column of the write-up is current."""
    jobs = [{"id": "artc_%02d" % i, "kind": "script", "label": name,
             "script": script, "args": args, "budget": BUDGET}
            for i, (name, script, args) in enumerate(LIVER_ARTIFACTS)]
    write_specs("artc", jobs)


def plan_artd() -> None:
    """rpe1_test on both solutions, so its printed conclusion is the current one."""
    jobs = [{"id": "artd_%02d" % i, "kind": "script", "label": name,
             "script": script, "args": args, "budget": BUDGET}
            for i, (name, script, args) in enumerate(RPE1_ARTIFACTS)]
    write_specs("artd", jobs)


PLANNERS = {"basin": plan_basin, "prof": plan_prof, "local": plan_local,
            "joint": plan_joint, "joint2": plan_joint2, "scan": plan_scan,
            "pin": plan_pin, "art": plan_art, "artb": plan_artb,
            "artc": plan_artc, "artd": plan_artd}


def make_zip(wave: str) -> str:
    """One archive per wave, holding the payload and that wave's job specs."""
    path = os.path.join(ROOT, "in_%s.zip" % wave)
    write_band()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in payload():
            z.write(p, p)
        for s in specs(wave):
            z.writestr("jobs/%s.json" % s["id"], json.dumps(s, default=float))
    print("%s  %.1f MB" % (path, os.path.getsize(path) / 1e6))
    return path


class Run:
    def __init__(self, rc: int, out: str, err: str):
        self.rc, self.out, self.err = rc, out, err


def bohr(*args: str, check: bool = True) -> Run:
    """Run the bohr CLI through bash, which is what resolves its shell wrapper."""
    env = dict(os.environ)
    env["PATH"] = "/d/tools/node-v24.22.1-win-x64:" + env.get("PATH", "")
    line = " ".join(shlex.quote(a) for a in ("bohr", *args))
    p = subprocess.run(["bash", "-c", line], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, timeout=600)
    run = Run(p.returncode, p.stdout, p.stderr)
    if check and run.rc != 0:
        raise SystemExit("bohr %s failed (%d)\n%s\n%s"
                         % (" ".join(args), run.rc, run.out, run.err))
    return run


def kill(jid: str) -> None:
    bohr("batchjob", "kill", jid, "--yes", "--no-interactive", check=False)


def submit_one(wave: str, s: dict, path: str) -> str:
    """One job, retried; a precreated job whose upload failed is killed first.

    The upload is the flaky part - a 2 MB archive fails often enough that a
    single attempt is not enough - and a precreated job that never got its input
    would otherwise sit in the queue for ever.
    """
    cmd = ("sh -c 'set -e; unzip -o -q in_%s.zip; "
           "PY=$(command -v python3 || command -v python); "
           "exec $PY bohr_worker.py jobs/%s.json out'" % (wave, s["id"]))
    retain = ["out/%s.json" % s["id"]]
    if s.get("kind") == "script":
        retain += ["out/%s_files.zip" % s["id"], "out/%s.log" % s["id"]]
    args = ("batchjob", "submit", "--yes", "--no-interactive",
            "--payment-source", "photon", "-m", MACHINE, "-i", IMAGE,
            "--input", path.replace(os.sep, "/"), "-n",
            "qcb_%s_%s" % (wave, s["id"]),
            *[x for p in retain for x in ("--out-file", p)],
            "--max-run-time", "24h", "--max-wait-time", "6h",
            "-c", cmd, "-o", "json")
    last = None
    for attempt in range(6):
        run = bohr(*args, check=False)
        last = run
        found = re.findall(r'"jobId":\s*"([0-9a-f]{32})"', run.out)
        if run.rc == 0 and found:
            return found[-1]
        for orphan in re.findall(r"batch job ([0-9a-f]{32}) was precreated",
                                 run.out + run.err):
            kill(orphan)
        time.sleep(15 * (attempt + 1))
    raise SystemExit("could not submit %s\n%s\n%s" % (s["id"], last.out,
                                                      last.err))


def submit(wave: str) -> None:
    state = load_state()
    done = state.setdefault(wave, {})
    path = make_zip(wave)
    only = [s for s in os.environ.get("BOHR_ONLY", "").split(",") if s]
    for s in specs(wave):
        if s["id"] in done or (only and s["id"] not in only):
            continue
        jid = submit_one(wave, s, path)
        # two submits can run at once, so the file is re-read before it is
        # written or the slower one drops the faster one's job ids
        state = load_state()
        state.setdefault(wave, {})[s["id"]] = jid
        save_state(state)
        print("submitted %-12s %s" % (s["id"], jid), flush=True)


def collect(wave: str) -> int:
    """Download every finished job of a wave, without waiting for any of them."""
    state = load_state()
    dest = os.path.join(OUT, wave)
    os.makedirs(dest, exist_ok=True)
    left = 0
    for sid, jid in sorted(state.get(wave, {}).items()):
        tgt = os.path.join(dest, sid + ".json")
        if os.path.exists(tgt):
            continue
        run = bohr("batchjob", "describe", jid, "-o", "json")
        name = re.search(r'"status_name":\s*"([a-z_]+)"', run.out)
        if not name or name.group(1) not in TERMINAL:
            left += 1
            continue
        print("downloading %s (%s)" % (sid, name.group(1)), flush=True)
        tmp = os.path.join(ROOT, "dl", wave, sid)
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        bohr("batchjob", "download", jid, "--dest", tmp, "--yes",
             "--no-interactive")
        found = None
        for root, _, names in os.walk(tmp):
            if sid + ".json" in names:
                found = os.path.join(root, sid + ".json")
        if found is None:
            print("no result for %s (%s)" % (sid, name.group(1)), flush=True)
            left += 1
            continue
        shutil.copy(found, tgt)
        art = os.path.join(ROOT, "art", wave, sid)
        for root, _, names in os.walk(tmp):
            if sid + "_files.zip" in names:
                if os.path.exists(art):
                    shutil.rmtree(art)
                with zipfile.ZipFile(os.path.join(root, sid + "_files.zip")) as z:
                    z.extractall(art)
                for n in names:
                    if n == sid + ".log":
                        shutil.copy(os.path.join(root, n),
                                    os.path.join(dest, sid + ".log"))
        with io.open(tgt, encoding="utf-8") as f:
            rec = json.load(f)
        print("%-12s loss %.4f eta %.4f done %s" %
              (sid, rec.get("loss", float("nan")), rec.get("eta", float("nan")),
               rec.get("done")), flush=True)
    print("%s: %d still running" % (wave, left), flush=True)
    return left


def collect_all() -> int:
    """Collect every wave the state knows about and report what is left."""
    left = 0
    for wave in sorted(load_state()):
        left += collect(wave)
    return left


def joint_rows() -> list[dict]:
    """The joint solutions to choose from, at the guard margin being delivered.

    The first joint round leaves the occupancy guard nearly binding, so a second
    round is run with a margin; BOHR_JOINT_MARGIN says which round the delivered
    point comes from.
    """
    rows = collected("joint")
    want = os.environ.get("BOHR_JOINT_MARGIN")
    if want is None:
        return rows
    return [r for r in rows
            if abs(float(r.get("occ_margin", 0.0)) - float(want)) < 1e-12]


def assemble(path: str = "refit_on_final_tail.json") -> None:
    out: dict = {}
    basins = collected("basin")
    out["basins"] = basins
    rows = collected("prof")
    out["profile_rows"] = rows
    prof = []
    for e in R.ETA_GRID:
        runs = [r for r in rows if abs(r["eta"] - e) < 1e-12]
        if not runs:
            continue
        best = min(runs, key=lambda r: r["loss"])
        rec = dict(best)
        rec["eta"] = float(e)
        rec["liver"] = float(best["loss"])
        rec["runs"] = runs
        prof.append(rec)
    out["eta_profile"] = prof
    out["eta_band"] = R.burst_band()

    loc = collected("local")
    out["local_rows"] = loc
    rec = min(loc, key=lambda r: r["loss"])
    free = min(basins, key=lambda r: r["loss"])
    out["local"] = {"loss": float(rec["loss"]), "layout": F.LAYOUT,
                    "theta": rec["theta"], "damping_weight": 0.0,
                    "damping": rec["damping"], "occupancy": rec["occupancy"],
                    "eta_fixed": None, "eta": float(rec["eta"]),
                    "liver": float(rec["loss"]), "runs": loc,
                    "eta_free": float(free["eta"]),
                    "liver_free": float(free["loss"])}

    j = min(joint_rows(), key=lambda r: r["total"])
    out["joint"] = {"loss": float(j["total"]), "layout": F.LAYOUT,
                    "theta": j["theta"], "damping_weight": 1.0,
                    "occ_margin": float(j.get("occ_margin", 0.0)),
                    "damping": j["damping"], "occupancy": j["occupancy"],
                    "eta_fixed": j.get("eta_fixed"), "eta": float(j["eta"]),
                    "liver": float(j["liver"]), "start": j["start"],
                    "runs": joint_rows()}

    out["scan"] = sorted(collected("scan"), key=lambda r: r["id"])
    with io.open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    pins = collected("pin")
    if pins:
        with io.open("pin_costs.json", "w", encoding="utf-8") as f:
            json.dump(pins, f, indent=1, default=float)
        print("pin_costs.json: %d rows" % len(pins))
    print("liver-only inside the band  eta %.4f  %.4f  (free optimum %.4f at"
          " eta %.4f)" % (out["local"]["eta"], out["local"]["liver"],
                          out["local"]["liver_free"], out["local"]["eta_free"]))
    print("joint  liver %.4f  total %.4f  slope %.4f"
          % (out["joint"]["liver"], out["joint"]["loss"],
             out["joint"]["damping"]["slope"]))


def main() -> None:
    cmd, wave = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""
    if cmd == "plan":
        PLANNERS[wave]()
    elif cmd == "zip":
        make_zip(wave)
    elif cmd == "submit":
        submit(wave)
    elif cmd == "collect":
        if wave:
            collect(wave)
        else:
            left = collect_all()
            print("still running %d" % left, flush=True)
    elif cmd == "assemble":
        assemble(sys.argv[2] if len(sys.argv) > 2
                 else "refit_on_final_tail.json")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
