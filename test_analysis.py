"""Regression checks for the public analysis. Run with python -m unittest test_analysis."""
import json
import zipfile
from xml.etree import ElementTree as ET
import unittest

import numpy as np

import analyse
import burst_test
import dynamics
import step_contributions as steps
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
            # Identify panels by series and labels so slide reordering is safe.
            plots = {}
            slides = []
            for name in z.namelist():
                if "/charts/chart" in name and name.endswith(".xml"):
                    chart = ET.fromstring(z.read(name))
                    series = chart.findall(".//{*}ser")
                    keys = tuple(r.findtext(".//{*}tx//{*}v") for r in series)
                    plots.setdefault(keys, []).append([
                        [float(v.text) for v in r.findall(".//{*}val//{*}pt/{*}v")]
                        for r in series
                    ])
                elif name.startswith("ppt/slides/slide") and name.endswith(".xml"):
                    slides.append(" ".join(ET.fromstring(z.read(name)).itertext()))

            def numbers(*keys):
                self.assertEqual(len(plots.get(keys, [])), 1, keys)
                return plots[keys][0]

            self.assertEqual(len(slides), 14)
            self.assertFalse(any("?" in t or "？" in t for t in slides))
            contrasts = ("xp_sd_c3", "xp_sd_c1", "xp_sd_same_size")
            np.testing.assert_allclose(numbers("Observed SD", "Model SD"), [
                [liver[source][k] for k in contrasts] for source in ("observed", "simulation")
            ])
            rows = [self.report["damping"][k] for k in ("RPE-1", "Yeast")]
            np.testing.assert_allclose(numbers("Observed", "Full model", "Fixed occupancy"), [
                [r["observed"]["slope_corrected"] for r in rows],
                [r["model"]["slope"] for r in rows],
                [r["fixed_occupancy"] for r in rows],
            ])
            for label, val, precision in [
                ("RMSE", liver["cross_axis"]["rmse_model"], 4),
                ("RAB7A", self.report["burst"]["genes"]["RAB7A"]["on_times_off"], 3),
                ("RHOA", self.report["burst"]["genes"]["RHOA"]["on_times_off"], 3),
                ("replicates", self.report["burst"]["holdout"]["rmse"], 3),
                ("replicates", self.report["burst"]["holdout"]["zero_rmse"], 3),
            ]:
                self.assertTrue(any(label in slide and f"{val:.{precision}f}" in slide.replace("−", "-")
                                    for slide in slides), label)
            rank = self.ranking()
            final = next(slide for slide in slides if "49 genes" in slide)
            for row in (rank["model_liver_nonhistone_shares"],
                        rank["rpe1"]["matched_protein_variance"]["model"],
                        rank["rpe1"]["matched_protein_variance"]["data"],
                        rank["rpe1"]["sensitivity_all_half_lives"]["data"]):
                for key in ("transcription", "translation", "mrna_deg", "prot_deg"):
                    self.assertIn(f"{row[key]:.3f}", final.replace("−", "-"))

    @staticmethod
    def ranking():
        path = analyse.ROOT / "step_contributions_joint.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_rates_retain_occupancy_but_change_durations(self):
        x = np.array([.05, .2, .4])
        v = np.array([.75, 1., 2.])
        for row in self.report["burst"]["genes"].values():
            zeta = row["on_times_off"]
            on, off = dynamics.switching_rates(x, .2, v, zeta, tau=3)
            np.testing.assert_allclose(on/(on+off), x**2/(x**2+.2**2))
            np.testing.assert_allclose(1/(on*off), 9*v**zeta)
            self.assertNotEqual(zeta, 0)
            self.assertAlmostEqual(row["conditional"]["on_times_off"], zeta)
        with self.assertRaises(ValueError):
            burst_test.infer_eta(.2, .2, 1.)
        cv = burst_test.holdout(burst_test.measured())
        self.assertEqual(len(cv["cases"]), 5)
        for case in cv["cases"]:
            others = [x["measured"] for x in cv["cases"]
                      if x["gene"] == case["gene"] and x["rep"] != case["rep"]]
            self.assertAlmostEqual(case["predicted"], np.mean(others))
        self.assertLess(cv["rmse"], cv["zero_rmse"])

    def test_matched_step_comparison(self):
        saved = self.ranking()
        np.testing.assert_allclose(steps.pv_exponent(targets.reconstruct(self.frame)),
                                   self.frame.k_genome, atol=1e-12)
        rpe_model = steps.model_liver(self.par, self.group, rpe1_only=True)["rpe1"]
        for name, n in (("matched_protein_variance", 49), ("sensitivity_all_half_lives", 285)):
            raw = steps.data_rpe1(short_lived=n == 49)
            rec = steps.matched_partition(rpe_model, raw)
            self.assertEqual(rec["N"], n)
            for source in ("data", "model"):
                self.assertAlmostEqual(sum(rec[source].values()), 1.)
                for key, value in rec[source].items():
                    self.assertAlmostEqual(value, saved["rpe1"][name][source][key])
            self.assertEqual(rec["rank_match_frequency"], saved["rpe1"][name]["rank_match_frequency"])
            self.assertEqual(rec["model_order_abs"] == rec["data_order_abs"], n == 49)
            if n == 49:
                self.assertLess(rec["data"]["mrna_deg"] * rec["model"]["mrna_deg"], 0.)
