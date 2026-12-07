"""Unit and integration tests for Phase 2 (feature pipeline, baselines, tabular models, notebooks)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.features import (
    CORE_19_FEATURES,
    EXTENDED_23_NO_SMOG,
    EXTENDED_24_FEATURES,
    EXTENDED_24_PLUS_LENGTH,
    LENGTH_ONLY_FEATURES,
    compute_cefr_vocab_ratios,
    compute_length_features,
    compute_mattr,
    diagnose_feature_matrix,
    load_disjoint_cefr_vocab,
)
from src.tabular_models import (
    load_splits_and_table,
    run_dummy_baselines,
    run_length_only_ridge_pure,
)


class TestFeaturesModule(unittest.TestCase):
    def test_canonical_feature_lists(self):
        self.assertEqual(len(CORE_19_FEATURES), 19)
        self.assertEqual(len(EXTENDED_24_FEATURES), 24)
        self.assertEqual(len(EXTENDED_23_NO_SMOG), 23)
        self.assertNotIn("smog", EXTENDED_23_NO_SMOG)
        # Length-agnostic guarantee on 19 & 24 sets
        for col in LENGTH_ONLY_FEATURES:
            self.assertNotIn(col, CORE_19_FEATURES)
            self.assertNotIn(col, EXTENDED_24_FEATURES)
        self.assertGreater(len(EXTENDED_24_PLUS_LENGTH), 24)

    def test_mattr_and_length_features(self):
        self.assertAlmostEqual(compute_mattr(["a", "b", "c", "d"], window=50), 1.0)
        self.assertAlmostEqual(compute_mattr(["a", "a", "a", "a"], window=2), 0.5)
        lf = compute_length_features("один два три")
        self.assertEqual(lf["raw_word_count"], 3.0)
        self.assertGreater(lf["log_word_count"], 1.0)

    def test_disjoint_cefr_vocab_loading_and_ratios(self):
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td)
            (vdir / "new_vocab_a1.txt").write_text("дом\nмама\n", encoding="utf-8")
            (vdir / "new_vocab_a2.txt").write_text("дом\nгород\n", encoding="utf-8")
            (vdir / "new_vocab_b1.txt").write_text("город\nнаука\n", encoding="utf-8")
            (vdir / "new_vocab_b2.txt").write_text("тезис\n", encoding="utf-8")
            (vdir / "new_vocab_c1.txt").write_text("парадигма\n", encoding="utf-8")

            vsets = load_disjoint_cefr_vocab(vdir)
            # Disjointness check: 'дом' stays in A1, not A2; 'город' stays in A2, not B1
            self.assertIn("дом", vsets["a1"])
            self.assertNotIn("дом", vsets["a2"])
            self.assertIn("город", vsets["a2"])
            self.assertNotIn("город", vsets["b1"])

            ratios = compute_cefr_vocab_ratios(["дом", "город", "тезис", "неизвестно"], vsets)
            self.assertAlmostEqual(ratios["ratio_a1"], 0.25)
            self.assertAlmostEqual(ratios["ratio_a2"], 0.25)
            self.assertAlmostEqual(ratios["ratio_b1"], 0.0)
            self.assertAlmostEqual(ratios["ratio_b2"], 0.25)
            self.assertAlmostEqual(ratios["ratio_c1"], 0.0)

    def test_diagnose_feature_matrix_flags_constant_smog(self):
        rows = [
            {"f1": 1.0, "smog": 3.12, "raw_word_count": 50.0},
            {"f1": 2.0, "smog": 3.12, "raw_word_count": 100.0},
            {"f1": 3.0, "smog": 3.12, "raw_word_count": 150.0},
        ]
        rep = diagnose_feature_matrix(rows, ["f1", "smog"])
        self.assertEqual(rep["near_constant_features"], ["smog"])
        self.assertAlmostEqual(rep["features"]["f1"]["pearson_r_with_word_count"], 1.0, places=4)


class TestPhase2BaselinesAndNotebooks(unittest.TestCase):
    def test_dummy_and_length_baselines_on_clean_dataset(self):
        splits = Path("data/processed/splits_5fold_group.csv")
        data = Path("data/processed/training_data_clean.csv")
        if not splits.exists() or not data.exists():
            self.skipTest("Private data/processed files not present in this environment.")

        rows = load_splits_and_table(splits, data, exclude_stubs=False)
        self.assertEqual(len(rows), 1092)
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            dres = run_dummy_baselines(rows, results_dir=tdir)
            self.assertEqual(dres["dummy_mode"]["cv_fold_mean_std"]["qwk"]["mean"], 0.0)
            self.assertGreater(dres["dummy_mode"]["pooled_oof_coarse_3band"]["accuracy"], 0.60)

            lres = run_length_only_ridge_pure(rows, results_dir=tdir)
            self.assertGreater(lres["cv_fold_mean_std"]["qwk"]["mean"], 0.50)
            self.assertTrue((tdir / "oof" / "length_only_ridge.csv").exists())
            self.assertTrue((tdir / "oof_dev" / "length_only_ridge_dev.csv").exists())
            self.assertTrue((tdir / "metrics" / "length_only_ridge.json").exists())

    def test_all_phase2_notebooks_valid_json(self):
        nb_paths = [
            "notebooks/02_feature_extraction/computing_features.ipynb",
            "notebooks/02_feature_extraction/computing_additional_vocab_lists_features.ipynb",
            "notebooks/03_baselines/dummy_baselines.ipynb",
            "notebooks/03_baselines/length_and_tfidf_baselines.ipynb",
            "notebooks/03_baselines/linear_regression_baseline.ipynb",
            "notebooks/03_baselines/cross-entropy_baseline.ipynb",
            "notebooks/04_feature-based_models/linear_regressions_24_features.ipynb",
            "notebooks/04_feature-based_models/coral_24_features.ipynb",
            "notebooks/04_feature-based_models/corn_24_features.ipynb",
            "notebooks/04_feature-based_models/gbdt_tabular_baseline.ipynb",
            "notebooks/04_feature-based_models/run_all_phase2_colab.ipynb",
        ]
        for p in nb_paths:
            nb = json.loads(Path(p).read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 2)


if __name__ == "__main__":
    unittest.main()
