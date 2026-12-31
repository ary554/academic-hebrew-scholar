#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for Stage 2 Engine Competition (`manuscripts-genizah` v5.1):
- Pure-stdlib alignment, bit-parallel Levenshtein, confidence mapping,
  text-anchored layout F1 / Kendall tau, and multi-engine consensus/ROVER helpers.
- Schema, provenance anti-contamination, and bootstrap CI invariants of
  `.agents/skills/manuscripts-genizah/references/stage2_results.json`.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / ".agents" / "skills" / "manuscripts-genizah" / "scripts"
REFS_DIR = REPO_ROOT / ".agents" / "skills" / "manuscripts-genizah" / "references"
BENCHMARKS_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_pipeline as ep  # noqa: E402
import run_stage2_competition as s2  # noqa: E402


class TestStage2Helpers(unittest.TestCase):
    def test_exact_levenshtein_matches_dp(self) -> None:
        pairs = [
            ("", ""),
            ("בראשית", ""),
            ("", "בראשית"),
            ("בראשית ברא אלהים", "בראשית ברא אלהים"),
            ("בראשית ברא אלהים את השמים", "בראשית כרא אלהים את השמימ"),
            ("ויאמר יי אל משה לאמר", "ויאמר י אל משה לאמור"),
            ("שלום עליכם " * 15, "שלומ עליכמ " * 15 + "עוד"),
        ]
        for a, b in pairs:
            dp_dist, _ = ep.align_sequences(list(a), list(b))
            fast_dist = s2.exact_levenshtein_distance(a, b)
            self.assertEqual(fast_dist, dp_dist, f"Mismatch on ({a!r}, {b!r})")

    def test_monotone_alignment_handles_missed_and_extra_lines(self) -> None:
        gt = [
            "בראשית ברא אלהים",
            "והארץ היתה תהו ובהו",
            "ויאמר אלהים יהי אור",
        ]
        pred = [
            {"text": "בראשית ברא אלהים"},
            {"text": "פסקא קכג"},
            {"text": "ויאמר אלהים יהי אור"},
        ]
        al = s2.align_pred_lines_monotone(gt, pred)
        self.assertEqual(al["gt_to_pred"], [0, None, 2])
        self.assertEqual(al["matched_count"], 2)
        self.assertEqual(al["missed_gt_count"], 1)
        self.assertEqual(al["extra_pred_count"], 1)

    def test_text_anchored_layout_metrics_detects_reading_order_swap(self) -> None:
        gt = [
            "בראשית ברא אלהים את השמים",
            "והארץ היתה תהו ובהו וחשך",
            "ויאמר אלהים יהי אור ויהי אור",
        ]
        pred_in_order = [{"text": t} for t in gt]
        m_ok = s2.compute_text_anchored_layout_metrics(gt, pred_in_order)
        self.assertAlmostEqual(m_ok["line_f1"], 1.0, places=4)
        self.assertAlmostEqual(m_ok["reading_order_kendall_tau"], 1.0, places=4)

        pred_swapped = [{"text": gt[2]}, {"text": gt[1]}, {"text": gt[0]}]
        m_bad = s2.compute_text_anchored_layout_metrics(gt, pred_swapped)
        self.assertAlmostEqual(m_bad["line_f1"], 1.0, places=4)
        self.assertAlmostEqual(m_bad["reading_order_kendall_tau"], -1.0, places=4)

    def test_map_raw_confidences_handles_niqqud_and_ligatures(self) -> None:
        # Vocalized Hebrew + Alef-Lamed ligature (U+FB4F)
        raw = "בְּרֵאשִׁית \uFB4Fהִים"
        confs = [0.99] * len(raw)
        lig_idx = raw.index("\uFB4F")
        confs[lig_idx] = 0.42
        letters, lconfs = s2.map_raw_confidences_to_letters(raw, confs, dialect="biblia")
        self.assertEqual(letters, "בראשית אלהים")
        self.assertEqual(len(letters), len(lconfs))
        # Both expanded chars of ﭏ ('א', 'ל') should inherit 0.42 and be flagged at 0.90
        flagged = s2.build_flagged_indices_from_conf(raw, confs, dialect="biblia", conf_threshold=0.90)
        self.assertIn(7, flagged)
        self.assertIn(8, flagged)

    def test_consensus_two_engine_and_rover(self) -> None:
        # Two engines disagree on one letter ('ר' vs 'ד') -> must flag that index
        cands2 = [
            ("דבר", [0.98, 0.99, 0.97], "midrash"),
            ("רבר", [0.95, 0.99, 0.96], "biblia"),
        ]
        res2 = s2.build_consensus_line(cands2, conf_threshold=0.90, require_unanimity=True)
        self.assertEqual(res2["text"], "דבר")
        self.assertIn(0, res2["flagged_indices"])
        self.assertNotIn(1, res2["flagged_indices"])

        # Three engines (ROVER): 2 vote 'דבר', 1 votes 'רבר' -> picks majority 'דבר' and flags disagreement
        cands3 = [
            ("רבר", [0.95, 0.99, 0.96], "biblia"),
            ("דבר", [0.98, 0.99, 0.97], "midrash"),
            ("דבר", [0.96, 0.99, 0.97], "biblia"),
        ]
        res3 = s2.build_consensus_line(cands3, conf_threshold=0.90, require_unanimity=True)
        self.assertEqual(res3["text"], "דבר")
        self.assertIn(0, res3["flagged_indices"])


class TestStage2ResultsArtifact(unittest.TestCase):
    def setUp(self) -> None:
        self.results_path = BENCHMARKS_RESULTS_DIR / "stage2_results.json"
        self.assertTrue(self.results_path.exists(), f"Missing {self.results_path}")
        self.data = json.loads(self.results_path.read_text(encoding="utf-8"))

    def test_results_moved_outside_agent_references(self) -> None:
        # Item 15: stage2/3/4 & ashkenazi result JSONs must NOT live inside .agents/.../references/
        for fname in ("stage2_results.json", "stage3_results.json", "stage4_results.json", "ashkenazi_v51_results.json"):
            self.assertFalse((REFS_DIR / fname).exists(), f"{fname} must be in benchmarks/results/, not references/")
            self.assertTrue((BENCHMARKS_RESULTS_DIR / fname).exists(), f"Missing benchmarks/results/{fname}")

    def test_schema_and_coverage(self) -> None:
        self.assertEqual(self.data["schema_version"], "5.1")
        self.assertEqual(self.data["clean_folios"], 18)
        self.assertEqual(self.data["total_verified_gt_lines"], 760)
        self.assertEqual(self.data["bootstrap_resamples"], 1000)
        self.assertEqual(self.data["seed"], 42)
        self.assertEqual(set(self.data["segmentation_competition"].keys()), set(s2.SEG_ENGINES))
        self.assertEqual(set(self.data["recognition_competition"].keys()), set(s2.RECOGNITION_MODELS.keys()))
        self.assertIn("rediscover_genizah_ppocrv6_ft", self.data["cpu_infeasible_models"])
        # Item 12: GPU competition models registered (PP-OCRv6, Surya, Qwen3-VL witness-only, HeOCR)
        gpu_models = self.data.get("gpu_competition_models") or {}
        for gm in ("rediscover_genizah_ppocrv6_ft", "surya_ocr", "qwen3_vl_8b_hebrew_v21b", "heocr"):
            self.assertIn(gm, gpu_models)
        self.assertEqual(gpu_models["qwen3_vl_8b_hebrew_v21b"]["role"], "witness_flag_only")
        # Item 11: Pairwise CI significance present for all traditions + overall, emitting 'אין הכרעה' on overlaps
        pw = self.data.get("pairwise_significance_by_tradition") or {}
        for key in list(self.data["traditions"]) + ["overall"]:
            self.assertIn(key, pw)
            self.assertEqual(len(pw[key]), 21)
        has_no_decision = any(c["verdict"] == "אין הכרעה" for c in pw["ashkenazi"])
        self.assertTrue(has_no_decision, "Overlapping Ashkenazi CIs must explicitly report 'אין הכרעה'")

    def test_segmentation_winner_and_invariants(self) -> None:
        winner = self.data["segmentation_winner"]
        self.assertIn(winner, s2.SEG_ENGINES)
        for eng, sdata in self.data["segmentation_competition"].items():
            self.assertEqual(sdata["overall"]["folios"], 18)
            self.assertEqual(sdata["overall"]["gt_lines_total"], 760)
            ds = sdata["downstream_BiblIA_01"]
            self.assertGreater(ds["layout_overall"]["text_line_f1"], 0.5)
            self.assertGreater(ds["raw_page_cer_overall"], 0.0)
            self.assertLess(ds["raw_page_cer_overall"], 1.0)

    def test_recognition_clean_and_valid_bootstrap_cis(self) -> None:
        for mid, rdata in self.data["recognition_competition"].items():
            rep = rdata["report"]
            self.assertEqual(rep["clean_folios_included"], 18, f"{mid} clean folio mismatch")
            self.assertEqual(rep["excluded_folios_count"], 0, f"{mid} unexpectedly excluded clean folios")
            ov = rep["overall_clean"]
            for metric in ("letters_cer", "letters_wer", "silent_error_rate", "flag_recall", "review_burden_pct"):
                ci = ov[metric]
                self.assertLessEqual(ci["ci_low"], ci["point"] + 1e-9, f"{mid}.{metric} ci_low > point")
                self.assertLessEqual(ci["point"], ci["ci_high"] + 1e-9, f"{mid}.{metric} point > ci_high")
            self.assertEqual(set(rdata["calibration_sweep"].keys()), {"tau_0.80", "tau_0.90", "tau_0.95"})

    def test_ensembles_present_and_consistent(self) -> None:
        ens = self.data["ensembles"]
        self.assertIn("tradition_routed_best_single", ens)
        self.assertIn("ensemble_top2_consensus_tau85", ens)
        self.assertIn("ensemble_top2_consensus_tau92", ens)
        self.assertIn("ensemble_top3_rover_tau85", ens)
        self.assertIn("ensemble_top3_rover_tau92", ens)
        best_single_cer = ens["tradition_routed_best_single"]["report"]["overall_clean"]["letters_cer"]["point"]
        top2_cer = ens["ensemble_top2_consensus_tau92"]["report"]["overall_clean"]["letters_cer"]["point"]
        self.assertLessEqual(top2_cer, best_single_cer + 0.01)


if __name__ == "__main__":
    unittest.main()
