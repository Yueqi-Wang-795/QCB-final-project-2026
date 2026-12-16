"""Regression checks for the public analysis. Run with python -m unittest test_analysis."""
import json
import zipfile
from xml.etree import ElementTree as ET
import unittest

import numpy as np

import analyse
import fit
import gdm
import rapamycin_test as drug
import rpe1_test as rpe
import targets


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((analyse.ROOT / "results/summary.json").read_text(encoding="utf-8"))
        cls.par = fit.load_json(analyse.ROOT / "fit_joint.json")[1]
        cls.frame = targets.load_table(targets.DATA)
        cls.group = cls.frame["group"].to_numpy()

    def test_calibration(self):
        liver = self.report["liver"]
        for key in ("fit", "recheck"):
            row = liver[key]
            self.assertEqual(len(row["errors"]), 35)
            self.assertEqual(row["within"], sum(abs(v) <= 1 for v in row["errors"].values()))
        self.assertAlmostEqual(liver["loss"], sum(x*x for x in liver["fit"]["errors"].values()))
        self.assertEqual(liver["fit"]["within"], 35)
        self.assertEqual(liver["recheck"]["within"], 34)

    def test_interaction_is_not_delta(self):
        y = targets.reconstruct(self.frame)
        interaction = y[:, 3] - y[:, 2] - gdm.R_SIZE_4N * y[:, 1]
        liver = self.report["liver"]
        self.assertAlmostEqual(interaction.std(ddof=1), liver["observed"]["i_sd"])
        self.assertAlmostEqual(np.mean(interaction**2)**0.5, liver["cross_axis"]["rmse_genome"])
        self.assertAlmostEqual((liver["noise_sd"] / interaction.std(ddof=1))**2,
                               liver["noise_variance_ratio"])
        for group, row in liver["classes"].items():
            self.assertAlmostEqual(row["delta"], row["a"] + row["gamma"])
            self.assertAlmostEqual(row["fold_2n"], 2**y[self.group == group, 1].mean())

    def test_burst_replicates(self):
        old = self.report["burst"]
        self.assertEqual(old["model_eta"], self.par.eta)
        new = analyse.burst_report(self.par)
        for gene, n in [("RAB7A", 3), ("RHOA", 2)]:
            reps = new["genes"][gene]["eta_by_rep"]
            self.assertEqual(len(reps), n)
            for a, b in zip(reps, old["genes"][gene]["eta_by_rep"], strict=True):
                self.assertAlmostEqual(a["on"] + a["off"], b["on_times_off"])
        np.testing.assert_allclose(new["bounds"], old["bounds"])

    def test_drug_split(self):
        rows = drug.measured()
        panel, other, all_rows = [rows[k] for k in ("fig6c_rapa48", "remaining_rapa48", "rapa48")]
        self.assertEqual((panel["N"], other["N"]), (2225, 1813))
        self.assertEqual(panel["N"] + other["N"], all_rows["N"])
        self.assertAlmostEqual(panel["mean"]*panel["N"] + other["mean"]*other["N"],
                               all_rows["mean"]*all_rows["N"])
        self.assertAlmostEqual(other["corr"], self.report["rapamycin"]["remaining_rapa48"]["corr"])

    def test_cached_reference(self):
        genes = drug.draw_set(self.par, self.group, 1)
        base = drug._untreated(self.par, genes, drug.V_RATIO)
        p = gdm.copy_params(self.par, sd_xi=1.4, alpha_g=0.3, beta_g=0.8)
        direct = drug.simulate(p, genes, -0.1)
        cached = drug.simulate(p, genes, -0.1, _baseline=base)
        for key in ("rapa", "a"):
            np.testing.assert_array_equal(direct[key], cached[key])

    def test_fixed_occupancy_retains_turnover(self):
        # If protein degradation has zero volume response too, p and m have identical slopes.
        p = gdm.copy_params(self.par, kl_mean=0., kl_sd=0.)
        result = rpe.predicted(p, self.group, rpe.RPE1_RATIO, n_rep=1, occupancy_check=True)
        self.assertAlmostEqual(result["fixed_occupancy"]["slope"], 1.)
        self.assertNotAlmostEqual(result["damping"]["slope"], 1.)


    def test_presentation_numbers(self):
        """Prevent version drift between the figures and the public report."""
        deck = analyse.ROOT / "presentation/Cell_size_and_protein_concentration.pptx"
        liver = self.report["liver"]
        with zipfile.ZipFile(deck) as z:
            def numbers(index):
                chart = ET.fromstring(z.read(f"ppt/slides/charts/chart{index}.xml"))
                return [[float(v.text) for v in series.findall(".//{*}val//{*}pt/{*}v")]
                        for series in chart.findall(".//{*}ser")]

            classes = ("histone", "ribosome", "mitoribosome", "other", "mitochondrion")
            np.testing.assert_allclose(numbers(1)[0], [liver["classes"][g]["fold_2n"] for g in classes])
            contrasts = ("xp_sd_c3", "xp_sd_c1", "xp_sd_same_size")
            np.testing.assert_allclose(numbers(2)[0], [liver["observed"][k] for k in contrasts])
            rows = [self.report["damping"][k] for k in ("RPE-1", "Yeast")]
            np.testing.assert_allclose(numbers(4), [
                [r["observed"]["slope_corrected"] for r in rows],
                [r["model"]["slope"] for r in rows],
                [r["fixed_occupancy"] for r in rows],
            ])
            for i, val in [(9, liver["cross_axis"]["rmse_model"]), (13, liver["noise_sd"]),
                           (14, self.report["rapamycin"]["remaining_rapa48"]["corr"]),
                           (15, self.report["burst"]["model_eta"])]:
                slide = ET.fromstring(z.read(f"ppt/slides/slide{i}.xml"))
                self.assertIn(format(val, ".4f" if i in (9, 13) else ".3f"), "".join(slide.itertext()))
