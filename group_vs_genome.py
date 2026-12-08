"""Group-level comparison of the two-pool model against the P/V (genome-dilution) baseline.

For every protein class, report what the P/V baseline says (c ~ (P/V)^k, one free
k per gene, which forces a = -b and delta = 0) next to what the data and the
delivered model actually show.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import gdm
import fit as F
import targets as T
from gdm import GROUPS


def per_gene(Y):
    X, _ = gdm.design_matrix()
    lv, lp = X[:, 0], X[:, 1]
    beta, *_ = np.linalg.lstsq(X, Y.T, rcond=None)
    a, b = beta[0], beta[1]
    Yc = Y - Y.mean(axis=1, keepdims=True)
    ss_tot = np.nansum(Yc ** 2, axis=1)

    def r2(design):
        bt, *_ = np.linalg.lstsq(design, Y.T, rcond=None)
        res = Y - (design @ bt).T
        return 1.0 - np.nansum(res ** 2, axis=1) / np.where(ss_tot > 0, ss_tot, np.nan)

    gcol = (lp - lv).reshape(-1, 1)
    scol = lv.reshape(-1, 1)
    kg, *_ = np.linalg.lstsq(gcol, Y.T, rcond=None)
    return {
        "a": a, "b": b, "delta": a + b,
        "r2_full": r2(X), "r2_genome": r2(gcol), "r2_size": r2(scol),
        "k": kg[0],
    }


def table(Y, group, label, quiet=False):
    p = per_gene(Y)
    rows = []
    for name in list(GROUPS) + ["ALL"]:
        m = np.ones(group.size, bool) if name == "ALL" else (group == name)
        if not m.any():
            continue
        a, b, d = p["a"][m], p["b"][m], p["delta"][m]
        ok = np.isfinite(a) & np.isfinite(b)
        sl = np.polyfit(-a[ok], b[ok], 1)
        rows.append({
            "class": name, "N": int(m.sum()),
            "k_mean": float(np.nanmean(p["k"][m])),
            "k_sd": float(np.nanstd(p["k"][m], ddof=1)),
            "r2_genome": float(np.nanmedian(p["r2_genome"][m])),
            "r2_size": float(np.nanmedian(p["r2_size"][m])),
            "r2_full": float(np.nanmedian(p["r2_full"][m])),
            "genome_wins": float(np.nanmean(p["r2_genome"][m] > p["r2_size"][m])),
            "slope": float(sl[0]),
            "corr": float(np.corrcoef(-a[ok], b[ok])[0, 1]),
            "a_mean": float(np.nanmean(a)),
            "b_mean": float(np.nanmean(b)),
            "delta_mean": float(np.nanmean(d)),
            "delta_sd": float(np.nanstd(d, ddof=1)),
        })
    out = pd.DataFrame(rows)
    if not quiet:
        print("=" * 100)
        print(label)
        print(out.to_string(index=False, float_format=lambda x: "%8.4f" % x))
    return out


N_NOISE = 24


def main():
    df = T.load_table(T.DATA)
    nm = T.noise_model(df)
    group = df["group"].to_numpy()
    Y = T.reconstruct(df)

    print("noise sd of delta (per gene, from the measurement model) %.4f" % nm["sd_delta"])
    print("noise sd of gamma (per gene)                          %.4f" % nm["sd_gamma"])
    print("noise sd of a     (per gene)                          %.4f" % nm["sd_a"])

    table(Y, group, "DATA")

    _, par = F.load_json("fit_joint.json")
    rng = np.random.default_rng(1000)
    g = gdm.draw_genes(par, group, rng)
    Ym = gdm.log2c_matrix(par, g)
    table(Ym, group, "MODEL, noise free (delivered fit_joint.json)")

    # A single noise draw makes the small classes unreadable: the 16 histones
    # land anywhere between 0.09 and 0.25 in delta sd from one draw to the next.
    # Average the noisy table over draws instead.
    acc = []
    for k in range(N_NOISE):
        rng = np.random.default_rng(2000 + k)
        g = gdm.draw_genes(par, group, np.random.default_rng(1000))
        Ym = gdm.log2c_matrix(par, g)
        u = rng.uniform(size=group.size)
        scale = T.scale_from_uniform(u, *nm["noise_tail"])
        Yn = gdm.add_measurement_noise(Ym, nm["tau"], nm["nu"], rng, scale=scale)
        acc.append(table(Yn, group, "", quiet=True))
    out = pd.concat(acc).groupby("class", sort=False).mean().reset_index()
    out["N"] = out["N"].astype(int)
    print("=" * 100)
    print("MODEL, with the measurement noise model on top (mean of %d draws)"
          % N_NOISE)
    print(out.to_string(index=False, float_format=lambda x: "%8.4f" % x))


if __name__ == "__main__":
    main()
