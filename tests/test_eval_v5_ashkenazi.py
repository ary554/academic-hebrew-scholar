#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit & regression tests for `manuscripts-genizah` v5.1 Ashkenazi 4-Layer Remediation Suite:
  - Layer 1: RTL column reading-order normalization (eliminates segmenter out-of-order drops)
             & uncovered-ink column-gap line rescue (0 false positives on tight headings).
  - Layer 2: In-page Scribe Anchor greedy set-cover over Ashkenazi confusion glyphs &
             model-tier ink-first gating (full VLM vs lite guard).
  - Layer 3: Real `.png` + `.gt.txt` ketos dataset builder with Kraken 7.3 flags
             (`-f path --base-dir R --resize union`), paleographic augmentation, and
             frozen `clean_holdout` contamination guard.
  - Layer 4: `ashkenazi-semicursive` registry & local checkpoint auto-routing in `run_htr.py`,
             plus schema verification of `ashkenazi_semicursive_training_plan.json`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / ".agents" / "skills" / "manuscripts-genizah" / "scripts"
REFS_DIR = REPO_ROOT / ".agents" / "skills" / "manuscripts-genizah" / "references"
BENCHMARKS_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ashkenazi_pipeline as ap  # noqa: E402
import run_htr  # noqa: E402
import selective_adjudicate as sa  # noqa: E402


class TestAshkenaziLayer1(unittest.TestCase):
    def test_rtl_column_reordering_fixes_out_of_order_append(self) -> None:
        # 3-column Ashkenazi Rashi layout: right col (x=700..900), mid col (x=400..600), left col (x=100..300)
        # Simulate BiblIA_main_seg appending 2 middle-column lines at the very end!
        lines = [
            {"id": "r1", "bbox": [700, 100, 900, 130], "text": "ימין א"},
            {"id": "r2", "bbox": [700, 140, 900, 170], "text": "ימין ב"},
            {"id": "m1", "bbox": [400, 100, 600, 130], "text": "אמצע א"},
            {"id": "m4", "bbox": [400, 220, 600, 250], "text": "אמצע ד"},
            {"id": "l1", "bbox": [100, 100, 300, 130], "text": "שמאל א"},
            {"id": "l2", "bbox": [100, 140, 300, 170], "text": "שמאל ב"},
            # Out-of-order appended lines belonging inside middle column!
            {"id": "m2", "bbox": [400, 140, 600, 170], "text": "אמצע ב"},
            {"id": "m3", "bbox": [400, 180, 600, 210], "text": "אמצע ג"},
        ]
        perm = sa.rtl_column_reading_order_indices(lines)
        ordered_ids = [lines[i]["id"] for i in perm]
        self.assertEqual(ordered_ids, ["r1", "r2", "m1", "m2", "m3", "m4", "l1", "l2"])

    def test_rescue_uncovered_gap_inserts_missing_line_and_rejects_touching_heading(self) -> None:
        # Column with regular pitch=40, one genuine missing line gap (y=220..300, empty_gap=50),
        # and one tall display heading touching the next line (y2=139, y1=140 -> empty_gap=1px, MUST NOT rescue!)
        lines = [
            {"id": "h1", "bbox": [100, 60, 500, 139], "text": "כותרת"},
            {"id": "l1", "bbox": [100, 140, 500, 170], "text": "שורה ראשונה"},
            {"id": "l2", "bbox": [100, 180, 500, 210], "text": "שורה שניה"},
            {"id": "l3", "bbox": [100, 220, 500, 250], "text": "שורה שלישית"},
            # Missing slot around y=260..290!
            {"id": "l5", "bbox": [100, 300, 500, 330], "text": "שורה חמישית"},
            {"id": "l6", "bbox": [100, 340, 500, 370], "text": "שורה שישית"},
        ]
        res = ap.rescue_uncovered_column_gaps(lines, full_im=None)
        self.assertEqual(res["columns_detected"], 1)
        self.assertEqual(res["rescued_count"], 1)
        rescued_ids = [ln["id"] for ln in res["lines"] if ln.get("source") == "uncovered_ink_rescue"]
        self.assertEqual(rescued_ids, ["rescued_001"])
        # Rescued box sits cleanly between l3 (y2=250) and l5 (y1=300)
        r_ln = next(ln for ln in res["lines"] if ln["id"] == "rescued_001")
        self.assertGreater(r_ln["bbox"][1], 245)
        self.assertLess(r_ln["bbox"][3], 305)


class TestAshkenaziLayer2(unittest.TestCase):
    def test_scribe_anchor_greedy_set_cover_prioritizes_ashkenazi_glyphs(self) -> None:
        primary = [
            {"text": "שששששששששש", "bbox": [0, 0, 100, 20], "mean_conf": 0.99},
            {"text": "אמר צדק ועמד בכח תן", "bbox": [0, 30, 100, 50], "mean_conf": 0.95},
            {"text": "דיבור המתחיל ויאמר", "bbox": [0, 60, 100, 80], "mean_conf": 0.94},
        ]
        secondary = [
            {"text": "שששששששששש"},
            {"text": "אמר צדק ועמד בכח תן"},
            {"text": "דיבור המתחיל ויאמר"},
        ]
        anchors = ap.select_anchor_lines_for_scribe(primary, secondary, max_anchors=2)
        self.assertEqual(len(anchors), 2)
        # First selected anchor MUST be the line covering the most Ashkenazi confusion glyphs!
        self.assertEqual(anchors[0]["pred_idx"], 1)

    def test_ink_first_prompt_hides_noisy_htr_only_in_ink_first_mode(self) -> None:
        items = [
            {
                "strip_idx": 1,
                "source": "biblia_main_seg",
                "escalation_tier": "full_line_vision",
                "top2_text": "ויאמר משה",
                "primary_text": "ויאמר משה",
                "secondary_text": "ויאמר מטה",
                "sentinel_text": "ויאמר משה",
                "word_targets": [],
            }
        ]
        anchors = [{"anchor_idx": 1, "text": "בראשית ברא אלהים"}]
        _, p_ink = ap.build_ashkenazi_ink_first_prompt(items, anchors, ink_first_mode=True)
        _, p_htr = ap.build_ashkenazi_ink_first_prompt(items, anchors, ink_first_mode=False)
        self.assertIn("INK_FIRST_SEMI_CURSIVE", p_ink)
        self.assertNotIn("Top2_HTR:", p_ink)
        self.assertIn("Top2_HTR: ויאמר משה", p_htr)


class TestAshkenaziLayer3And4(unittest.TestCase):
    def test_contamination_guard_blocks_clean_eval_and_holdout_by_manuscript_id(self) -> None:
        clean_manifest = REFS_DIR / "clean_eval_manifest.json"
        # Canonical normalization: BSB_Cod.hebr.5(1) == BSB_Cod_hebr_5_1
        self.assertEqual(
            ap.normalize_manuscript_id("BSB_Cod.hebr.5(1)"),
            ap.normalize_manuscript_id("BSB_Cod_hebr_5_1"),
        )

        # Must block exact clean_eval folio
        with self.assertRaises(ValueError):
            ap.check_training_contamination("bsb-cod-hebr-5-1-72r", forbid_eval_manifest=clean_manifest)

        # Must block ANOTHER folio of the SAME clean_eval manuscript (manuscript-level isolation!)
        with self.assertRaises(ValueError):
            ap.check_training_contamination("bsb-cod-hebr-5-1-73r", forbid_eval_manifest=clean_manifest)

        # Must block alternate punctuation spelling via manuscript_id
        with self.assertRaises(ValueError):
            ap.check_training_contamination(
                "custom-train-folio-1r",
                manuscript_id="BSB_Cod_hebr_5_1",
                forbid_eval_manifest=clean_manifest,
            )

        # Must block another folio of BSB_Cod.hebr.2 (clean_eval)
        with self.assertRaises(ValueError):
            ap.check_training_contamination("bsb-cod-hebr-2-99v", forbid_eval_manifest=clean_manifest)

        # Must block clean_holdout manuscript (exact and sibling folio)
        with self.assertRaises(ValueError):
            ap.check_training_contamination("bl-add-15282-181r", forbid_eval_manifest=clean_manifest)
        with self.assertRaises(ValueError):
            ap.check_training_contamination("bl-add-15282-10r", forbid_eval_manifest=clean_manifest)

        # Must ALLOW a genuinely unrelated non-manifest Ashkenazi manuscript
        ap.check_training_contamination(
            "bsb-cod-hebr-400-12r",
            manuscript_id="BSB_Cod.hebr.400",
            forbid_eval_manifest=clean_manifest,
        )

    def test_prepare_ketos_dataset_crops_augments_and_blocks_clean_holdout(self) -> None:
        clean_manifest = REFS_DIR / "clean_eval_manifest.json"
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img_path = tmp / "page.jpg"

            # 1. Contamination guard MUST block clean_eval folio, sibling folio of same manuscript, AND clean_holdout
            # (Runs BEFORE PIL import so even environments without Pillow enforce it!)
            for blocked_fid, blocked_ms in (
                ("bsb-cod-hebr-5-1-72r", "BSB_Cod.hebr.5(1)"),
                ("bsb-cod-hebr-5-1-73r", "BSB_Cod_hebr_5_1"),
                ("bl-add-15282-181r", "BL_Add_MS_15282"),
            ):
                blocked_json = tmp / f"blocked_{blocked_fid}.json"
                blocked_json.write_text(
                    json.dumps({
                        "folio_id": blocked_fid,
                        "manuscript_id": blocked_ms,
                        "tradition": "ashkenazi",
                        "lines": [{"line_no": 1, "text": "בראשית", "bbox": [50, 50, 500, 90], "flagged_indices": []}],
                    }),
                    encoding="utf-8",
                )
                with self.assertRaises(ValueError):
                    ap.prepare_ashkenazi_ketos_dataset(
                        blocked_json,
                        img_path,
                        tmp / f"out_blocked_{blocked_fid}",
                        work_size=(600, 400),
                        forbid_eval_manifest=clean_manifest,
                    )

            try:
                from PIL import Image
            except ImportError:
                self.skipTest("Pillow not installed (contamination blocking verified above)")

            Image.new("RGB", (600, 400), color=(240, 234, 220)).save(img_path)

            # 2. Clean non-manifest manuscript builds real .png + .gt.txt + Kraken 7.3 command
            ok_json = tmp / "train_folio.json"
            ok_json.write_text(
                json.dumps({
                    "folio_id": "bsb-cod-hebr-400-12r-train",
                    "manuscript_id": "BSB_Cod.hebr.400",
                    "tradition": "ashkenazi",
                    "lines": [
                        {"line_no": i + 1, "text": f"שורה מאומתת {i + 1}", "bbox": [50, 30 + i * 50, 550, 70 + i * 50], "flagged_indices": []}
                        for i in range(6)
                    ],
                }),
                encoding="utf-8",
            )
            out_dir = tmp / "ketos_out"
            mf = ap.prepare_ashkenazi_ketos_dataset(
                ok_json,
                img_path,
                out_dir,
                work_size=(600, 400),
                augment_copies=2,
                forbid_eval_manifest=clean_manifest,
            )
            self.assertEqual(mf["raw_lines_exported"], 6)
            self.assertEqual(mf["val_samples"], 1)
            self.assertEqual(mf["train_samples_with_aug"], 15)  # 5 train * (1 orig + 2 aug)
            self.assertIn("-f path", mf["recommended_ketos_cmd"])
            self.assertIn("--base-dir R", mf["recommended_ketos_cmd"])
            self.assertIn("--resize union", mf["recommended_ketos_cmd"])
            self.assertTrue((out_dir / "train_lines.txt").exists())
            self.assertTrue((out_dir / "val_lines.txt").exists())

    def test_layer4_registry_and_local_checkpoint_autorouting(self) -> None:
        self.assertIn("ashkenazi-semicursive", run_htr.VERIFIED_MODELS)
        plan_path = REFS_DIR / "ashkenazi_semicursive_training_plan.json"
        manifest_path = REFS_DIR / "clean_eval_manifest.json"
        self.assertTrue(plan_path.exists())
        plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(plan_data["target_model_key"], "ashkenazi-semicursive")
        iso = plan_data["strict_eval_isolation"]

        # Verify zero contradiction between training plan and clean_eval_manifest.json splits!
        ashk_eval = {
            e["manuscript_id"] for e in manifest_data["entries"]
            if e["tradition"] == "ashkenazi" and e["split"] == "clean_eval"
        }
        ashk_holdout = {
            e["manuscript_id"] for e in manifest_data["entries"]
            if e["tradition"] == "ashkenazi" and e["split"] == "clean_holdout"
        }
        self.assertEqual(set(iso["forbidden_clean_eval_manuscripts"]), ashk_eval)
        self.assertEqual(set(iso["forbidden_clean_holdout_manuscripts"]), ashk_holdout)
        self.assertEqual(plan_data["recommended_hyperparameters"]["resize"], "union")

        # Without local checkpoint -> routes to geniza (MiDRASH_Gen_01) with 4-layer flags
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            r_no_ckpt = run_htr.resolve_v5_routing_plan(tradition="ashkenazi-cursive", language="hebrew", models_dir=td_path)
            self.assertEqual(r_no_ckpt["primary_model"], "geniza")
            self.assertFalse(r_no_ckpt["ashkenazi_semicursive_checkpoint_ready"])
            self.assertTrue(r_no_ckpt["rtl_column_reorder_and_gap_rescue"])
            self.assertTrue(r_no_ckpt["ink_first_vision_on_domain_shift"])
            self.assertTrue(r_no_ckpt["auto_scribe_anchor"])

            # With local Ashkenazi_SemiCursive_v51.mlmodel installed -> auto-routes to ashkenazi-semicursive!
            (td_path / "Ashkenazi_SemiCursive_v51.mlmodel").write_bytes(b"stub")
            r_with_ckpt = run_htr.resolve_v5_routing_plan(tradition="ashkenazi-cursive", language="hebrew", models_dir=td_path)
            self.assertEqual(r_with_ckpt["primary_model"], "ashkenazi-semicursive")
            self.assertTrue(r_with_ckpt["ashkenazi_semicursive_checkpoint_ready"])

    def test_stage4_results_has_zero_missed_gt_lines(self) -> None:
        s4_path = BENCHMARKS_RESULTS_DIR / "stage4_results.json"
        self.assertTrue(s4_path.exists())
        s4 = json.loads(s4_path.read_text(encoding="utf-8"))
        self.assertEqual(s4["status_counts"].get("missed_gt_line", 0), 0)
        self.assertEqual(sum(s4["status_counts"].values()), 760)
        self.assertLess(s4["report"]["overall_clean"]["letters_cer"]["point"], 0.041)
        # Item 13: external release URL hook registered in run_htr.py (since .mlmodel is gitignored)
        self.assertIn("release_url", run_htr.VERIFIED_MODELS["ashkenazi-semicursive"])
        self.assertTrue(run_htr.VERIFIED_MODELS["ashkenazi-semicursive"]["release_url"].startswith("https://"))


if __name__ == "__main__":
    unittest.main()
