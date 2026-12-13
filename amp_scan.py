"""Is the ploidy amplification of the size response a property of the mechanism?

The amplification is the ratio of the two size-contrast spreads corrected for the
volume span, 1.192 in the data and 1.030 in the delivered solution.
refit_spread.py put both spreads into the objective and moved it only to 1.035
at a cost of 0.62 in liver loss, so what is left to settle is whether the number
belongs to the working point or to the mechanism.

This walks every current-model parameter vector the project has on record - the delivered
joint solution, the liver-only baseline, the three-means refit, the spread refit,
the damping trade-off, the pinned-parameter re-optimisations, the unguarded
branches and the kl_sd walk - and reports the two spreads, the amplification, the
interaction spread and the correlation between the 2n contrast and the
interaction.  Then it moves each of the 23 slots of the delivered solution by
+-0.2 in its own units, one at a time, and reports the same numbers.  Nothing
here is a fit, every line is a forward evaluation of a stored vector.
"""
from __future__ import annotations

import json

import numpy as np

import fit as F
import gdm
import targets as T

SLOTS = ["ln chi", "ln psi", "ln sd_lnw", "ln sd_lnk", "alpha_V", "alpha_P",
         "beta_V", "beta_P", "mu other", "mu mito", "mu ribo", "mu mitoribo",
         "atanh rho_wk", "ln kappa", "eta", "ln g mito", "ln g ribo",
         "ln g mitoribo", "sd_k", "dil_c", "kd_sd", "kl_sd", "atanh rho_kl_kd"]


def records() -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = []
    for path in ("fit_joint.json", "fit_local.json", "fit_joint_means.json",
                 "fit_joint_spread.json"):
        try:
            with open(path) as f:
                blob = json.load(f)
        except FileNotFoundError:
            continue
        th = F.migrate_theta(blob["theta"], blob.get("layout"))
        if blob.get("eta_fixed") is not None:
            th[14] = float(blob["eta_fixed"])
        out.append((path[:-5], th))
    for path, key in (("damping_scan.json", "tag"), ("pin_costs.json", "id"),
                      ("kl_walk.json", "id")):
        try:
            with open(path) as f:
                rows = json.load(f)
        except FileNotFoundError:
            continue
        for r in rows:
            th = F.migrate_theta(r["theta"], r.get("layout"))
            if r.get("eta_fixed") is not None:
                th[14] = float(r["eta_fixed"])
            if r.get("kl_fixed") is not None:
                th[21] = float(r["kl_fixed"])
            out.append(("%s %s" % (path[:-5], r.get(key, "?")), th))
    try:
        with open("starved_branch.json") as f:
            blob = json.load(f)
    except FileNotFoundError:
        blob = {}
    for r in blob.get("unguarded", []):
        th = F.migrate_theta(r["theta"], r.get("layout"))
        out.append(("starved %s" % r.get("label", "?"), th))
    return out


def evaluate(obj: F.Objective, th: np.ndarray) -> tuple[dict, float] | None:
    par = F.unpack(th)
    if not np.isfinite(par.chi) or par.sd_lnw < 1e-3 or par.sd_lnk < 1e-3:
        return None
    try:
        ms = obj.model_stats(par)
    except (FloatingPointError, ValueError):
        return None
    Y = gdm.log2c_matrix(par, obj.genes(par))
    acc = []
    for k in range(F.N_NOISE):
        Yn = gdm.add_measurement_noise(Y, obj.tau, obj.nu, obj.noise_rng,
                                       eps=obj.eps[:, :, k], scale=obj.scale)
        c1 = Yn[:, 1]
        acc.append(float(np.corrcoef(c1, Yn[:, 3] - Yn[:, 2]
                                     - gdm.R_SIZE_4N * c1)[0, 1]))
    return ms, float(np.mean(acc))


def main() -> None:
    df, ex, nm = F.load()
    tgt = F.data_targets(ex, df)
    group = df["group"].to_numpy()
    obj = F.Objective(group, nm["tau"], nm["nu"], noise_tail=nm["noise_tail"])
    obj.set_targets(tgt)

    obs = T.reconstruct(df)
    ok = np.isfinite(obs[:, 1]) & np.isfinite(obs[:, 3] - obs[:, 2])
    c1o, c2o = obs[ok, 1], obs[ok, 3] - obs[ok, 2]
    corr_data = float(np.corrcoef(c1o, c2o - gdm.R_SIZE_4N * c1o)[0, 1])
    amp_data = float(c2o.std(ddof=1) / c1o.std(ddof=1) / gdm.R_SIZE_4N)
    print("data   c1_sd %.4f  c2_sd %.4f  amp %.3f  i_sd %.4f  corr(c1,i) %+.4f"
          % (c1o.std(ddof=1), c2o.std(ddof=1), amp_data, tgt["i_sd"], corr_data),
          flush=True)

    head = ("%-22s %7s %7s %7s %7s %7s %8s %7s"
            % ("vector", "liver", "c1_sd", "c2_sd", "amp", "i_sd", "corr(c1,i)",
               "c1_c2"))
    print(head)
    amps, corrs = [], []
    for tag, th in records():
        got = evaluate(obj, th)
        if got is None:
            print("%-22s  not evaluable" % tag)
            continue
        ms, corr = got
        amp = float(ms["c2_sd"] / ms["c1_sd"] / gdm.R_SIZE_4N)
        amps.append(amp)
        corrs.append(corr)
        print("%-22s %7.4f %7.4f %7.4f %7.3f %7.4f %+8.4f %7.4f"
              % (tag[:22], F.score(ms, tgt), ms["c1_sd"], ms["c2_sd"], amp,
                 ms["i_sd"], corr, ms["corr_c1_c2"]))
    amps = np.array(amps)
    corrs = np.array(corrs)
    print()
    print("over %d stored vectors  amp min %.3f  median %.3f  max %.3f"
          % (amps.size, amps.min(), np.median(amps), amps.max()))
    print("                       corr(c1,i) min %+.4f  median %+.4f  max %+.4f"
          % (corrs.min(), np.median(corrs), corrs.max()))
    print("data amp %.3f  corr %+.4f" % (amp_data, corr_data))

    th0, _ = F.load_json("fit_joint.json")
    base = evaluate(obj, th0)
    ms0, corr0 = base
    amp0 = float(ms0["c2_sd"] / ms0["c1_sd"] / gdm.R_SIZE_4N)
    print()
    print("delivered  amp %.3f  corr(c1,i) %+.4f" % (amp0, corr0))
    print("%-16s %7s %7s %8s %8s %7s %7s"
          % ("slot", "loss -", "loss +", "amp -", "amp +", "corr -", "corr +"))
    lo, hi = F.lower(), F.upper()
    moved = []
    for i, name in enumerate(SLOTS):
        row = []
        for sgn in (-0.2, 0.2):
            th = th0.copy()
            th[i] = float(np.clip(th[i] + sgn, lo[i], hi[i]))
            got = evaluate(obj, th)
            if got is None:
                row.append((float("nan"), float("nan"), float("nan")))
                continue
            ms, corr = got
            row.append((float(ms["c2_sd"] / ms["c1_sd"] / gdm.R_SIZE_4N), corr,
                        F.score(ms, tgt)))
        moved.append((abs(row[1][0] - row[0][0]), name, row))
        print("%-16s %7.2f %7.2f %8.3f %8.3f %+8.4f %+8.4f"
              % (name, row[0][2], row[1][2], row[0][0], row[1][0],
                 row[0][1], row[1][1]))
    moved.sort(reverse=True)
    print()
    for span, name, row in moved[:3]:
        print("largest move of the amplification  %-16s %.3f  (%.3f to %.3f, "
              "liver loss %.2f to %.2f)"
              % (name, span, min(row[0][0], row[1][0]), max(row[0][0], row[1][0]),
                 row[0][2], row[1][2]))


if __name__ == "__main__":
    main()
