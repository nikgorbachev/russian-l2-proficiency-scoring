"""Unit and integration tests for Phase 1 (leak-free data prep, group splits, eval harness)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.data_prep import (
    clean_transcription_markup,
    parse_essay_metadata,
    read_essay_text,
    standardize_to_ordinal,
    stratified_group_kfold_indices,
)
from src.eval_utils import (
    aggregate_exam_level,
    assert_cm_matches_metrics,
    compute_metrics,
    coral_logits_to_predictions,
    corn_logits_to_predictions,
    evaluate_oof_rows,
    map_to_coarse_actfl,
    paired_bootstrap_test,
    save_model_oof_and_metrics,
)


class TestDataPrep(unittest.TestCase):
    def test_standardize_to_ordinal_fixes_all_edge_cases(self):
        # Previously dropped raw strings in 2017 & 2019 spreadsheets
        self.assertEqual(standardize_to_ordinal("1+"), 2)
        self.assertEqual(standardize_to_ordinal("1-"), 2)
        self.assertEqual(standardize_to_ordinal("1.5 +"), 3)
        self.assertEqual(standardize_to_ordinal("1,5"), 3)
        self.assertEqual(standardize_to_ordinal("1.9 +"), 4)
        self.assertEqual(standardize_to_ordinal("1.9."), 4)
        self.assertEqual(standardize_to_ordinal("2+"), 5)
        self.assertEqual(standardize_to_ordinal("2-"), 5)
        self.assertEqual(standardize_to_ordinal("2.0."), 5)
        self.assertEqual(standardize_to_ordinal("2.9"), 7)
        # ACTFL labels
        self.assertEqual(standardize_to_ordinal("NM"), 0)
        self.assertEqual(standardize_to_ordinal("NH+"), 1)
        self.assertEqual(standardize_to_ordinal("IL-"), 2)
        self.assertEqual(standardize_to_ordinal("IM"), 3)
        self.assertEqual(standardize_to_ordinal("IH+"), 4)
        self.assertEqual(standardize_to_ordinal("AL"), 5)
        self.assertEqual(standardize_to_ordinal("AM-"), 6)
        self.assertEqual(standardize_to_ordinal("AH"), 7)
        # Excluded / non-score tokens
        for bad in ("NL", "0.0", "S", "3.0", "3", "no test", "NO.TEST", "уехал", "уехала", "", None):
            self.assertIsNone(standardize_to_ordinal(bad), f"Expected None for {bad!r}")

    def test_parse_essay_metadata_excludes_duplicate_folders(self):
        self.assertIsNone(parse_essay_metadata("TO STANDARDIZE/2017/Pre_Test_2017_ST/Pre_Test_Prompt1/Jane_Doe_Entry1.txt"))
        self.assertIsNone(parse_essay_metadata("Heritage students/Jane_Doe_Exit2.txt"))
        meta = parse_essay_metadata("Original_Writing 2019/Pre_test/Pre_test_Prompt2_Social_issue/Jane_Doe_Entry2.txt")
        self.assertIsNotNone(meta)
        self.assertEqual(meta["Year"], 2019)
        self.assertEqual(meta["Test_type"], "Entrance")
        self.assertEqual(meta["Prompt"], "Pre_Prompt2")
        self.assertEqual(meta["Student_Key"], "DOE_JANE")

    def test_stratified_group_kfold_zero_leakage(self):
        # Synthetic 50 groups, 3 items each
        labels = [i % 8 for i in range(150)]
        groups = [f"S_{i // 3:03d}" for i in range(150)]
        folds = stratified_group_kfold_indices(labels, groups, n_splits=5, seed=42)
        for f in range(5):
            in_f = {groups[i] for i in range(150) if folds[i] == f}
            out_f = {groups[i] for i in range(150) if folds[i] != f}
            self.assertTrue(in_f.isdisjoint(out_f))
            self.assertGreater(len(in_f), 0)

    def test_clean_transcription_markup_and_utf16(self):
        raw = (
            "<consistently uses W instead of Ш>\r\n"
            "<draft>Черновик</draft>\r\n"
            'Привет! Как ты <latincharacter="знаеwь">знаешь</latincharacter>, '
            'я <deleted="пошёл"></deleted> поехал [unclear] '
            '<corrected deleted="дома">домой</corrected> '
            '<corrected deleted="unclear">unclear</corrected> '
            '<inserted>вчера</inserted> <symbol=arrow>symbol</symbol> '
            'и corrected deleted="тих">тихо жил.'
        )
        cleaned, n_tags = clean_transcription_markup(raw)
        self.assertGreater(n_tags, 5)
        self.assertNotIn("<", cleaned)
        self.assertNotIn(">", cleaned)
        self.assertNotIn("unclear", cleaned.lower())
        self.assertNotIn("Черновик", cleaned)
        self.assertNotIn("пошёл", cleaned)
        self.assertIn("знаешь,", cleaned)
        self.assertIn("домой", cleaned)
        self.assertIn("вчера", cleaned)
        self.assertIn("тихо жил.", cleaned)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "utf16_sample.txt"
            p.write_bytes("Привет мир!".encode("utf-16"))
            txt, enc = read_essay_text(p)
            self.assertEqual(enc, "utf-16")
            self.assertEqual(txt, "Привет мир!")
            self.assertNotIn("\x00", txt)

    def test_generated_splits_and_audit_summary_if_present(self):
        split_path = Path("data/processed/splits_5fold_group.csv")
        clean_path = Path("data/processed/training_data_clean.csv")
        summary_path = Path("results/dataset_audit_summary.json")
        if not split_path.exists():
            self.skipTest("Private data/processed/splits_5fold_group.csv not generated in this environment.")

        with clean_path.open("r", encoding="utf-8") as f:
            clean_rows = list(csv.DictReader(f))
        self.assertEqual(len(clean_rows), 1092)
        self.assertEqual(sum(1 for r in clean_rows if "\x00" in r["text"]), 0)
        self.assertEqual(sum(1 for r in clean_rows if "<" in r["text"] or ">" in r["text"]), 0)
        self.assertEqual(sum(1 for r in clean_rows if "[unclear]" in r["text"].lower()), 0)

        with split_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1092)

        # Verify zero Student_ID leakage in every outer fold and inner split
        for fold in range(5):
            col = f"role_fold_{fold}"
            tr = {r["Student_ID"] for r in rows if r[col] == "inner_train"}
            dev = {r["Student_ID"] for r in rows if r[col] == "inner_dev"}
            te = {r["Student_ID"] for r in rows if r[col] == "test"}
            self.assertTrue(tr.isdisjoint(dev))
            self.assertTrue(tr.isdisjoint(te))
            self.assertTrue(dev.isdisjoint(te))
            self.assertGreaterEqual(len(te), 40)
            self.assertGreaterEqual(len(dev), 25)

        # Privacy check on public JSON summary
        summary_text = summary_path.read_text(encoding="utf-8")
        self.assertNotIn("STUDENT_", summary_text)
        summary = json.loads(summary_text)
        self.assertTrue(summary["split_protocol"]["zero_student_leakage_verified"])
        self.assertEqual(summary["preprocessing_diagnostics"]["unmapped_non_empty_score_strings"], {})


class TestEvalUtils(unittest.TestCase):
    def test_broken_figure_7_7_caught_by_assertion(self):
        # Exact broken confusion matrix from thesis Figure 7.7
        broken_cm = [
            [5, 0, 0, 1, 0, 0, 0, 1],
            [13, 0, 0, 0, 0, 0, 0, 0],
            [10, 2, 1, 0, 0, 0, 0, 0],
            [13, 12, 9, 11, 14, 5, 1, 5],
            [0, 0, 3, 4, 8, 8, 4, 24],
            [0, 0, 0, 1, 0, 3, 1, 37],
            [0, 0, 0, 0, 1, 0, 0, 27],
            [0, 0, 0, 0, 0, 0, 0, 4],
        ]
        # Must raise AssertionError when compared against Deep CORAL's reported CV metrics
        with self.assertRaises(AssertionError):
            assert_cm_matches_metrics(
                broken_cm,
                {"qwk": 0.8677, "mae": 0.4956, "rmse": 0.7663, "accuracy": 0.5466},
            )

    def test_true_coarse_actfl_mapping(self):
        self.assertEqual(map_to_coarse_actfl([0, 1, 2, 3, 4, 5, 6, 7]), [0, 0, 1, 1, 1, 2, 2, 2])

    def test_coral_and_corn_decoding(self):
        # Logits strongly positive for first 3 tasks, negative for last 4 -> class 3
        logits = [[5.0, 5.0, 5.0, -5.0, -5.0, -5.0, -5.0]]
        c_cont, c_int = coral_logits_to_predictions(logits, mode="expected_rank")
        self.assertEqual(c_int, [3])
        self.assertAlmostEqual(c_cont[0], 3.0, places=1)
        _, c_thr = coral_logits_to_predictions(logits, mode="threshold_0.5")
        self.assertEqual(c_thr, [3])

        k_cont, k_int = corn_logits_to_predictions(logits, mode="expected_rank")
        self.assertEqual(k_int, [3])
        self.assertAlmostEqual(k_cont[0], 3.0, places=1)

    def test_oof_evaluation_exam_aggregation_and_bootstrap(self):
        oof_a = []
        oof_b = []
        for i in range(40):
            yt = (i // 2) % 8
            sid = f"STUDENT_{i // 2:04d}"
            eid = f"{sid}_2019_Entrance"
            # Model A: near-perfect; Model B: off by 1 on half
            pa = yt
            pb = min(7, yt + 1) if i % 2 == 0 else yt
            oof_a.append({
                "essay_idx": i, "fold": (i // 2) % 5, "Student_ID": sid, "exam_id": eid,
                "y_true": yt, "y_pred_cont": float(pa), "y_pred_int": pa,
            })
            oof_b.append({
                "essay_idx": i, "fold": (i // 2) % 5, "Student_ID": sid, "exam_id": eid,
                "y_true": yt, "y_pred_cont": float(pb), "y_pred_int": pb,
            })

        with tempfile.TemporaryDirectory() as td:
            res_a = save_model_oof_and_metrics("dummy_perfect", oof_a, results_dir=Path(td))
            self.assertEqual(res_a["pooled_oof_fine_8class"]["qwk"], 1.0)
            self.assertEqual(res_a["pooled_oof_coarse_3band"]["accuracy"], 1.0)
            self.assertEqual(res_a["exam_level_oof"]["fine_8class"]["qwk"], 1.0)
            self.assertTrue((Path(td) / "oof" / "dummy_perfect.csv").exists())
            self.assertTrue((Path(td) / "metrics" / "dummy_perfect.json").exists())

        yt_all = [r["y_true"] for r in oof_a]
        pa_all = [r["y_pred_int"] for r in oof_a]
        pb_all = [r["y_pred_int"] for r in oof_b]
        cids = [r["Student_ID"] for r in oof_a]

        boot_essay = paired_bootstrap_test(yt_all, pa_all, pb_all, metric="qwk", n_boot=500, seed=42)
        boot_cluster = paired_bootstrap_test(yt_all, pa_all, pb_all, metric="qwk", n_boot=500, seed=42, cluster_ids=cids)
        self.assertGreater(boot_essay["delta_a_minus_b"], 0.0)
        self.assertLess(boot_essay["p_value_two_sided"], 0.05)
        self.assertTrue(boot_cluster["clustered"])
        self.assertGreater(boot_cluster["delta_a_minus_b"], 0.0)


if __name__ == "__main__":
    unittest.main()
