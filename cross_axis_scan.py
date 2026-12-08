"""Scan the misspecification variance of the per-gene 2n calibration.

The cross-axis test is the one place the model loses to the genome-dilution
baseline, and the docstring of cross_axis says why: the posterior-mode
calibration shrinks by the measurement error alone, so it over-shrinks, while
the likelihood root absorbs all of it, so it over-fits.  The residual also
carries model misspecification - the drawn kd_i, kl_i and ribosome occupancy
are not the gene's own - and that is a gene-independent variance on top of the
measurement error.

This scans that extra variance and reports the 4n rmse, so the shrinkage is
chosen by the 2n axis alone rather than by looking at the 4n answer.
"""
from __future__ import annotations

import sys
import time

import numpy as np

import gdm
import fit as F
import scorecard as S
import targets as T

GRID = [0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32]


def main(path: str = "fit_joint.json") -> None:
    _, par = F.load_json(path)
    df = T.load_table(T.DATA)
    nm = T.noise_model(df)
    group = df["group"].to_numpy()
    ex = T.exponents_from_table(df)

    print("%9s %10s %10s %10s %10s %10s %10s %10s"
          % ("sig2_extra", "rmse", "rmse_gen", "r", "r_gen", "sd_model",
             "sd_obs", "rmse_2n"))
    for extra in GRID:
        t0 = time.time()
        out = S.cross_axis(par, group, ex, nm["tau"], nm["nu"], seed=99,
                           mode="map", sig2_extra=extra)
        print("%9.4f %10.4f %10.4f %10.4f %10.4f %10.4f %10.4f %10.4f  %5.1fs"
              % (extra, out["rmse_model"], out["rmse_genome"], out["r_model"],
                 out["r_genome"], out["sd_model"], out["sd_obs"],
                 out["rmse_2n_fit"], time.time() - t0))
        sys.stdout.flush()


if __name__ == "__main__":
    main(*sys.argv[1:])
