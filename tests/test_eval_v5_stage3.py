#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for Stage 3 (`manuscripts-genizah` v5.1):
- Empirically calibrated v5.1 auto-routing in `run_htr.py` (primary, secondary, sentinel, seg).
- Strict `[0, w0-1] x [0, h0-1]` polygon bounds fix in `enhance_manuscript.map_box_to_original_coords`.
- Asymmetric multi-engine consensus & selective Vision escalation router (`selective_adjudicate.py`).
- Empirical invariants & zero-contamination verification of `stage3_results.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / ".agents" / "skills" / "manuscripts-genizah" / "scripts"
REFS_DIR = REPO_ROOT / ".agents" / "skills" / "manuscripts-genizah" / "references"
BENCHMARKS_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import PIL  # noqa: F401
    import enhance_manuscript as em  # noqa: E402
except ImportError:
    em = None  # type: ignore[assignment]
import run_htr  # noqa: E402
import selective_adjudicate as sa  # noqa: E402


class TestStage3RoutingAndPolygonFix(unittest.TestCase):
    def test_v5_routing_plan_all_traditions_and_margins(self) -> None:
        for trad in ("ashkenazi", "sephardi", "italian", "oriental", "yemenite"):
            plan = run_htr.resolve_v5_routing_plan(trad, "hebrew", has_margins=False)
            self.assertEqual(plan["primary_model"], "geniza")
            self.assertEqual(plan["secondary_model"], "rediscover-codex")
            self.assertEqual(plan["sentinel_model"], "general")
            self.assertEqual(plan["recommended_seg_model"], "biblia-main")
            self.assertEqual(plan["seg_fallback"], "enhance_manuscript_v47")
            if trad == "ashkenazi":
                self.assertTrue(plan["ashkenazi_alef_guard"])
                self.assertGreaterEqual(plan["recommended_conf_threshold"], 0.95)
            else:
                self.assertFalse(plan["ashkenazi_alef_guard"])

        margin_plan = run_htr.resolve_v5_routing_plan("ashkenazi", "hebrew", has_margins=True)
        self.assertEqual(margin_plan["recommended_seg_model"], "sofer-mahir")

    def test_route_model_cli_includes_v5_plan(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "run_htr.py"),
                "route-model",
                "--tradition",
                "sephardi",
                "--has-margins",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["recommended_model"], "geniza")
        self.assertEqual(payload["v5_routing_plan"]["secondary_model"], "rediscover-codex")
        self.assertEqual(payload["v5_routing_plan"]["recommended_seg_model"], "sofer-mahir")

    @unittest.skipIf(em is None, "Pillow (PIL) is required for enhance_manuscript polygon bounds test")
    def test_enhance_polygon_clamped_strictly_below_image_dimensions(self) -> None:
        # Reproduce the Stage 2A edge case where rotated corners projected onto x=w0 or y=h0
        w0, h0 = 1600, 2400
        chain = [{"op": "rotate", "angle_deg": 2.5, "in_size": [w0, h0], "out_size": [w0, h0]}]
        mapped = em.map_box_to_original_coords((0, 0, w0, h0), chain, (w0, h0))
        for px, py in mapped["polygon"]:
            self.assertGreaterEqual(px, 0.0)
            self.assertLessEqual(px, float(w0 - 1))
            self.assertGreaterEqual(py, 0.0)
            self.assertLessEqual(py, float(h0 - 1))
        bx0, by0, bx1, by1 = mapped["bbox"]
        self.assertGreaterEqual(bx0, 0)
        self.assertGreaterEqual(by0, 0)
        self.assertLessEqual(bx1, w0 - 1)
        self.assertLessEqual(by1, h0 - 1)
        self.assertGreater(bx1, bx0)
        self.assertGreater(by1, by0)


class TestStage3SelectiveAdjudication(unittest.TestCase):
    def test_sentinel_never_alters_top2_text_but_flags_disagreement(self) -> None:
        primary = ("בראשית ברא אלהים", [0.99] * 16, "midrash")
        secondary = ("בראשית ברא אלהים", [0.99] * 16, "biblia")
        # Sentinel disagrees on 'ב' -> 'כ' in 'ברא' with high confidence
        sentinel = ("בראשית כרא אלהים", [0.97] * 16, "biblia")

        res = sa.asymmetric_consensus_gate(
            primary,
            secondary,
            sentinel=sentinel,
            tradition="sephardi",
            profile="stage3_balanced",
        )
        # Text MUST remain Top-2 consensus ("ברא", NOT "כרא")
        self.assertEqual(res["text"], "בראשית ברא אלהים")
        # Position 7 ('ב') MUST be flagged via sentinel_sub
        self.assertIn(7, res["flagged_indices"])
        self.assertIn("sentinel_sub", res["reasons_by_idx"]["7"])
        self.assertEqual(res["escalation_tier"], "word_quad_vision")
        self.assertEqual(len(res["word_targets"]), 1)
        self.assertEqual(res["word_targets"][0]["text"], "ברא")
        self.assertEqual(res["word_targets"][0]["paleographic_pair"], "ב/כ")

    def test_fused_word_guard_flags_missing_space(self) -> None:
        # Two words fused without space (12 Hebrew letters -> triggers fused_word_guard)
        fused = "בראשיתבראאלהים"
        primary = (fused, [0.995] * len(fused), "midrash")
        secondary = (fused, [0.995] * len(fused), "biblia")
        res = sa.asymmetric_consensus_gate(
            primary,
            secondary,
            sentinel=None,
            tradition="sephardi",
            profile="stage3_balanced",
        )
        self.assertTrue(len(res["flagged_indices"]) > 0)
        all_reasons = {r for rlist in res["reasons_by_idx"].values() for r in rlist}
        self.assertIn("fused_word_guard", all_reasons)

    def test_line_burst_and_page_domain_shift_detection(self) -> None:
        # Clean page -> clean_accept
        clean_lines = [{"text": "בראשית ברא", "confidences": [0.995] * 10} for _ in range(5)]
        clean_plan = sa.build_page_escalation_plan(
            clean_lines, clean_lines, sentinel_lines=clean_lines, tradition="sephardi", profile="stage3_balanced"
        )
        self.assertEqual(clean_plan["page_action"], "clean_accept")
        self.assertFalse(clean_plan["domain_shift_detected"])

        # Heavy disagreement page -> triggers line_burst_escalation & page domain-shift detector
        prim_bad = [{"text": "אבגדהוזחטי", "confidences": [0.70] * 10} for _ in range(5)]
        sec_bad = [{"text": "כלמנסעפצקר", "confidences": [0.70] * 10} for _ in range(5)]
        shift_plan = sa.build_page_escalation_plan(
            prim_bad, sec_bad, tradition="ashkenazi", profile="stage3_high_recall"
        )
        self.assertTrue(shift_plan["domain_shift_detected"])
        self.assertEqual(shift_plan["page_action"], "escalate_full_page_vision_or_ketos_ft")
        self.assertEqual(shift_plan["tier_counts"].get("full_line_vision"), 5)


class TestStage3ResultsArtifact(unittest.TestCase):
    def setUp(self) -> None:
        self.path = BENCHMARKS_RESULTS_DIR / "stage3_results.json"
        self.assertTrue(self.path.exists(), f"Missing {self.path}")
        self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def test_stage3_empirical_invariants_and_gates(self) -> None:
        self.assertEqual(self.data["schema_version"], "5.1")
        self.assertEqual(self.data["clean_folios"], 18)
        self.assertEqual(self.data["total_verified_gt_lines"], 760)
        self.assertEqual(self.data["bootstrap_resamples"], 1000)

        profs = self.data["profiles"]
        self.assertEqual(set(profs.keys()), set(sa.ESCALATION_PROFILES.keys()))

        base_cer = profs["stage2_top2_baseline"]["report"]["overall_clean"]["letters_cer"]["point"]
        base_silent = profs["stage2_top2_baseline"]["report"]["overall_clean"]["silent_error_rate"]["point"]
        base_recall = profs["stage2_top2_baseline"]["report"]["overall_clean"]["flag_recall"]["point"]

        for pname, pdata in profs.items():
            rep = pdata["report"]
            self.assertEqual(rep["clean_folios_included"], 18)
            self.assertEqual(rep["excluded_folios_count"], 0)
            # Asymmetric sentinel invariant: CER MUST stay bit-identical to Top-2 baseline
            self.assertAlmostEqual(rep["overall_clean"]["letters_cer"]["point"], base_cer, places=5, msg=pname)

        # Stage 3 zero-hallucination gate must beat Stage 2 baseline on both silent error and recall
        zh = profs["stage3_zero_hallucination"]["report"]
        self.assertLess(zh["overall_clean"]["silent_error_rate"]["point"], base_silent)
        self.assertGreater(zh["overall_clean"]["flag_recall"]["point"], base_recall + 0.10)

        # Sephardi already clears both v5.1 zero-hallucination gates before Vision
        seph = zh["by_tradition_clean"]["sephardi"]
        self.assertLessEqual(seph["silent_error_rate"]["point"], 0.003)
        self.assertGreaterEqual(seph["flag_recall"]["point"], 0.95)


if __name__ == "__main__":
    unittest.main()
