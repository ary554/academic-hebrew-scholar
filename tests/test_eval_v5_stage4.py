#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for Stage 4 (`manuscripts-genizah` v5.1):
- Post-Vision anti-hallucination, drift guard, novel-edit guard, and model-tier
  zero-hallucination hold in `vision_adjudicate.adjudicate_line_safely`.
- Full-resolution bbox mapping (`scale_bbox_to_full_res`) and `export_ketos_pack`.
- Empirical invariants, zero-contamination, and zero-error verification of `stage4_results.json`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / ".agents" / "skills" / "manuscripts-genizah" / "scripts"
REFS_DIR = REPO_ROOT / ".agents" / "skills" / "manuscripts-genizah" / "references"
BENCHMARKS_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import vision_adjudicate as va  # noqa: E402


class TestStage4SafetyGuards(unittest.TestCase):
    def test_clean_accept_bypasses_vision_untouched(self) -> None:
        res = va.adjudicate_line_safely(
            "בראשית ברא אלהים",
            [],
            {"adjudicated_text": "שונה לגמרי", "confidence": "high", "uncertain_words": []},
            escalation_tier="clean_accept",
        )
        self.assertEqual(res["text"], "בראשית ברא אלהים")
        self.assertFalse(res["vision_applied"])
        self.assertEqual(res["flagged_indices"], [])

    def test_drift_guard_rejects_runaway_rewrite_on_word_quad(self) -> None:
        res = va.adjudicate_line_safely(
            "בראשית ברא אלהים את השמים",
            [7],
            {
                "adjudicated_text": "וידבר יהוה אל משה לאמר דבר",
                "confidence": "high",
                "uncertain_words": [],
            },
            escalation_tier="word_quad_vision",
        )
        self.assertTrue(res["drift_rejected"])
        self.assertFalse(res["vision_applied"])
        self.assertEqual(res["text"], "בראשית ברא אלהים את השמים")
        self.assertEqual(len(res["flagged_indices"]), len(res["text"]))

    def test_default_witness_only_never_mutates_text_and_never_clears_flags(self) -> None:
        # Sections 6b & 6c: default mode MUST be witness_flag_only=True.
        # Even when Vision has high confidence and matches secondary/sentinel, it MUST NOT
        # alter `text` and MUST NOT clear pre-existing HTR flags!
        res = va.adjudicate_line_safely(
            "בעל זכוב אלהי",
            [5],
            {"adjudicated_text": "בעל זבוב אלהי", "confidence": "high", "uncertain_words": []},
            primary_text="בעל זכוב אלהי",
            secondary_text="בעל זבוב אלהי",
            sentinel_text="בעל זבוב אלהי",
            vision_model="gemini-helium",
        )
        self.assertTrue(res["vision_witness_only"])
        self.assertFalse(res["vision_applied"])
        self.assertEqual(res["text"], "בעל זכוב אלהי")
        self.assertEqual(res["vision_proposal"], "בעל זבוב אלהי")
        self.assertTrue(res["vision_proposed_edit"])
        self.assertIn(5, res["flagged_indices"])
        self.assertIn("pre_vision_flag", res["reasons_by_idx"]["5"])
        self.assertIn("vision_witness_disagree", res["reasons_by_idx"]["5"])

        # When Vision disagrees on an UNFLAGGED character, it ADDS a flag without mutating text!
        res_add = va.adjudicate_line_safely(
            "בעל זכוב אלהי",
            [],
            {"adjudicated_text": "בעל זגוב אלהי", "confidence": "high", "uncertain_words": []},
            vision_model="gemini-helium",
        )
        self.assertEqual(res_add["text"], "בעל זכוב אלהי")
        self.assertEqual(res_add["vision_proposal"], "בעל זגוב אלהי")
        self.assertIn(5, res_add["flagged_indices"])
        self.assertIn("vision_witness_disagree", res_add["reasons_by_idx"]["5"])

        # When Vision agrees with HTR, pre-existing flags are STILL preserved (never cleared!)
        res_agree = va.adjudicate_line_safely(
            "בעל זכוב אלהי",
            [5],
            {"adjudicated_text": "בעל זכוב אלהי", "confidence": "high", "uncertain_words": []},
            vision_model="gemini-helium",
        )
        self.assertEqual(res_agree["text"], "בעל זכוב אלהי")
        self.assertEqual(res_agree["flagged_indices"], [5])
        self.assertEqual(res_agree["status"], "vision_witness_confirmed")

    def test_opt_in_legacy_auto_rewrite_guards(self) -> None:
        # Opt-in witness_flag_only=False (experimental only, never default)
        res_corr = va.adjudicate_line_safely(
            "בעל זכוב אלהי",
            [5],
            {"adjudicated_text": "בעל זבוב אלהי", "confidence": "high", "uncertain_words": []},
            primary_text="בעל זכוב אלהי",
            secondary_text="בעל זבוב אלהי",
            sentinel_text="בעל זבוב אלהי",
            vision_model="gemini-helium",
            witness_flag_only=False,
        )
        self.assertTrue(res_corr["vision_applied"])
        self.assertEqual(res_corr["text"], "בעל זבוב אלהי")
        self.assertEqual(res_corr["flagged_indices"], [])

        res_novel = va.adjudicate_line_safely(
            "בעל זכוב אלהי",
            [5],
            {"adjudicated_text": "בעל זגוב אלהי", "confidence": "high", "uncertain_words": []},
            primary_text="בעל זכוב אלהי",
            secondary_text="בעל זבוב אלהי",
            sentinel_text="בעל זבוב אלהי",
            vision_model="gemini-helium",
            witness_flag_only=False,
        )
        self.assertEqual(res_novel["text"], "בעל זגוב אלהי")
        self.assertIn(5, res_novel["flagged_indices"])
        self.assertIn("vision_novel_edit", res_novel["reasons_by_idx"]["5"])

    def test_lite_model_tier_guard_holds_hard_top2_disagreement(self) -> None:
        res_lite = va.adjudicate_line_safely(
            "דבר משה",
            [0],
            {"adjudicated_text": "רבר משה", "confidence": "high", "uncertain_words": []},
            primary_text="דבר משה",
            secondary_text="רבר משה",
            sentinel_text="",
            vision_model="gemini-3.5-flash-lite",
            strict_lite_guard=True,
            witness_flag_only=False,
        )
        self.assertTrue(res_lite["vision_applied"])
        self.assertIn(0, res_lite["flagged_indices"])
        self.assertIn("lite_disagree_hold", res_lite["reasons_by_idx"]["0"])

    def test_uncertain_words_are_always_flagged(self) -> None:
        res = va.adjudicate_line_safely(
            "אני תדר אש מן השמים",
            [4, 5, 6],
            {"adjudicated_text": "אני תדר אש מן השמים", "confidence": "high", "uncertain_words": ["תדר"]},
            primary_text="אני תדר אש מן השמים",
            secondary_text="אני תדר אש מן השמים",
            vision_model="gemini-helium",
        )
        self.assertEqual(res["flagged_indices"], [4, 5, 6])
        self.assertIn("vision_uncertain_word", res["reasons_by_idx"]["4"])

    def test_scale_bbox_and_export_ketos_pack(self) -> None:
        box = va.scale_bbox_to_full_res([0, 0, 1200, 100], [1200, 1800], (2400, 3600))
        self.assertEqual(box[0], 0)
        self.assertEqual(box[1], 0)
        self.assertLessEqual(box[2], 2400)
        self.assertLessEqual(box[3], 3600)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "folio.json"
            src.write_text(
                json.dumps(
                    {
                        "folio_id": "test-folio-1r",
                        "tradition": "ashkenazi",
                        "domain_shift_detected": True,
                        "lines": [
                            {"line_no": i, "bbox": [10, i * 30, 500, i * 30 + 24], "text": f"שורה {i}", "flagged_indices": [], "drift_rejected": False, "status": "vision_adjudicated"}
                            for i in range(1, 11)
                        ] + [
                            {"line_no": 11, "bbox": [10, 330, 500, 354], "text": "שורה פגומה", "flagged_indices": [0, 1], "drift_rejected": False, "status": "vision_adjudicated"}
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            m = va.export_ketos_pack(src, td_p / "out")
            self.assertEqual(m["selected_lines"], 10)
            self.assertEqual(m["train_lines_count"] + m["val_lines_count"], 10)
            self.assertIn("ketos train -f path --base-dir R -i MiDRASH_Gen_01.mlmodel", m["recommended_gpu_command"])
            self.assertIn("--resize union", m["recommended_gpu_command"])


class TestStage4ResultsArtifact(unittest.TestCase):
    def setUp(self) -> None:
        self.path = BENCHMARKS_RESULTS_DIR / "stage4_results.json"
        self.assertTrue(self.path.exists(), f"Missing {self.path}")
        self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def test_stage4_empirical_invariants_and_sephardi_gates(self) -> None:
        self.assertEqual(self.data["schema_version"], "5.1")
        self.assertEqual(self.data["clean_folios"], 18)
        self.assertEqual(self.data["total_verified_gt_lines"], 760)
        self.assertEqual(self.data["bootstrap_resamples"], 1000)

        rep = self.data["report"]
        self.assertEqual(rep["clean_folios_included"], 18)
        self.assertEqual(rep["excluded_folios_count"], 0)

        # Zero Vision batch errors across all 18 folios
        self.assertEqual(len(self.data["folio_summaries"]), 18)
        for fs in self.data["folio_summaries"]:
            self.assertEqual(fs["batch_errors"], 0, fs["folio_id"])
            self.assertTrue(fs["vision_model"])

        # Overall Stage 4 live Vision MUST beat Stage 2/3 CER and WER while cutting burden
        prog = self.data["progression"]
        self.assertLess(prog["stage4_live_vision"]["letters_cer"], prog["stage2_top2_baseline"]["letters_cer"] - 0.01)
        self.assertLess(prog["stage4_live_vision"]["letters_wer"], prog["stage2_top2_baseline"]["letters_wer"] - 0.05)
        self.assertLess(prog["stage4_live_vision"]["review_burden_pct"], prog["stage3_high_recall"]["review_burden_pct"] * 0.5)

        # Full `gemini-helium` cohort on Sephardi clears BOTH v5.1 zero-hallucination & burden gates!
        seph = rep["by_tradition_clean"]["sephardi"]
        self.assertLess(seph["letters_cer"]["point"], 0.0025)
        self.assertLessEqual(seph["silent_error_rate"]["point"], 0.003)
        self.assertLessEqual(seph["review_burden_pct"]["point"], 0.07)

        # Blind review pack verified (10% full-line residual audit included)
        rp = self.data["blind_review_pack"]
        self.assertGreater(rp["total_items"], 0)
        self.assertGreaterEqual(rp["audit_items"], 70)


if __name__ == "__main__":
    unittest.main()
