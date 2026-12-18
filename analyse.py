"""Recompute the presentation data from the CSVs and saved joint parameters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import burst_test
import fit
import gdm
import rapamycin_test as rapa
import rpe1_test as rpe
import scorecard
import targets

ROOT = Path(__file__).resolve().parent


def subset(row, *keys):
    return {key: row[key] for key in keys}


def calibration(model, data):
    errors = dict(fit.residuals(model, data))
    largest = max(errors, key=lambda k: abs(errors[k]))
    return {"count": len(errors), "within": sum(abs(e) <= 1 for e in errors.values()),
            "largest": largest, "max_abs": abs(errors[largest]), "errors": errors}


def liver_report(par, frame, exponents, noise):
    group = frame["group"].to_numpy()
    target = fit.data_targets(exponents, frame)
    objective = fit.Objective(group, noise["tau"], noise["nu"], noise_tail=noise["noise_tail"])
    initial = objective.model_stats(par)
    card = scorecard.report(par, inputs=(frame, exponents, noise))
    observed, simulated = card["data"], card["model"]
    amp, axis = simulated["amplification"], simulated["cross_axis_transfer"]
    diagnostics = ("xp_sd_c3", "xp_sd_c1", "xp_sd_same_size", "xp_mirror_corr",
                   "gamma_kurt", "i_sd", "c2_mean")
    c1 = targets.reconstruct(frame)[:, 1]
    classes = {}
    for name in gdm.GROUPS:
        d, m = observed["group"][name], simulated["group"][name]
        classes[name] = {
            "n": d["N"], "a": d["a_mean"], "gamma": d["gamma_mean"],
            "delta": d["delta_mean"], "model_a": m["a_mean"],
            "fold_2n": float(np.exp2(c1[group == name].mean())),
        }
    return {
        "n": len(frame), "volume_fl": gdm.LIVER_V.tolist(), "classes": classes,
        "loss": fit.score(initial, target), "fit": calibration(initial, target),
        "recheck": calibration(simulated, observed),
        "observed": subset(observed, *diagnostics), "simulation": subset(simulated, *diagnostics),
        "noise_sd": noise["interaction_noise_sd"],
        "noise_variance_ratio": (noise["interaction_noise_sd"] / observed["i_sd"]) ** 2,
        "amplification": [float(np.exp(amp[k])) for k in ("amp_obs", "amp_model")],
        "cross_axis": subset(axis, "rmse_model", "rmse_genome", "r_model", "r_genome",
                             "bias_model", "bias_genome"),
    }


def burst_report(par):
    rows = burst_test.measured()
    eta = [rep["eta"] for row in rows.values() for rep in row["eta_by_rep"]]
    return {"model_eta": par.eta, "bounds": (np.mean(eta) + np.array([-2, 2])
                                            * np.std(eta, ddof=1)).tolist(),
            "holdout": burst_test.holdout(rows),
            "genes": {g: {**subset(row, "on", "off", "on_times_off", "eta_by_rep"),
                          "conditional": burst_test.predicted(par, row["on_times_off"])}
                      for g, row in rows.items()}}


def drug_report(par, group):
    measured = rapa.measured()
    # Pass only the calibration subset into the optimizer.
    key = "fig6c_rapa48"
    sim = rapa.fit_channel(par, rapa.draw_set(par, group, 4), {key: measured[key]}, key)["sim"]
    fields = ("mean", "sd", "corr", "slope")
    return {"model": subset(sim, *fields),
            **{k: subset(measured[k], "N", *fields)
               for k in (key, "remaining_rapa48", "rapa48")}}


def damping_report(par, group):
    result = {}
    for name, obs, span in [
        ("RPE-1", rpe.measured()["damping_g1"], rpe.RPE1_RATIO),
        ("Yeast", rpe.yeast_measured()["damping"], rpe.YEAST_RATIO),
    ]:
        pred = rpe.predicted(par, group, span, occupancy_check=True)
        result[name] = {
            "observed": subset(obs, "N", "slope_corrected", "corr_true", "sd_ratio_true"),
            "model": subset(pred["damping"], "slope", "corr", "sd_ratio"),
            "fixed_occupancy": pred["fixed_occupancy"]["slope"],
        }
    return result


def build():
    _, par = fit.load_json(ROOT / "fit_joint.json")
    frame, exponents, noise = fit.load()
    group = frame["group"].to_numpy()
    return {"liver": liver_report(par, frame, exponents, noise), "burst": burst_report(par),
            "damping": damping_report(par, group), "rapamycin": drug_report(par, group)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "results" / "summary.json")
    dest = cli.parse_args().output
    report = json.dumps(build(), indent=2, allow_nan=False, default=float)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(report + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {dest}")
