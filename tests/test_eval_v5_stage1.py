#!/usr/bin/env python3
"""
Unit & Integration Tests for manuscripts-genizah v5.1 Stage 1:
- TRANSCRIPTION_CONVENTIONS.md compliance
- model_provenance.json anti-contamination verification (145 BiblIA MS IDs, Vat.ebr.30 vs 31)
- clean_eval_manifest.json split isolation & zero-image checks
- evaluate_pipeline.py (3-channel CER/WER, silent error rate, flag recall, review burden,
  layout Line F1 / reading order / region type / timing, 95% bootstrap CI,
  10% residual audit, blind review pack builder, 2-run byte-identical reproducibility)
- review_disagreements.html offline & blinding checks
"""

from __future__ import annotations

import json
import sys
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = ROOT / ".agents" / "skills" / "manuscripts-genizah"
SCRIPTS_DIR = SKILL_DIR / "scripts"
REFS_DIR = SKILL_DIR / "references"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_pipeline as ep  # noqa: E402


class TestStage1DiplomaticEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.provenance = json.loads((REFS_DIR / "model_provenance.json").read_text(encoding="utf-8"))
        cls.manifest = json.loads((REFS_DIR / "clean_eval_manifest.json").read_text(encoding="utf-8"))

    # --- 1. Normalization & Dialect Conversion ---

    def test_01_nfkd_to_nfc_and_final_letters_preserved(self) -> None:
        # MiDRASH NFKD input + bidi marks + final letters must preserve final forms in NFC
        nfkd = unicodedata.normalize("NFKD", "\u200fשלום רבך םןףץ\u200e")
        norm = ep.normalize_diplomatic_dialect(nfkd, dialect="midrash")
        self.assertEqual(norm, unicodedata.normalize("NFC", "שלום רבך םןףץ"))
        ch = ep.extract_channels(norm)
        self.assertEqual(ch["letters"], "שלום רבך םןףץ")

    def test_02_biblia_and_midrash_dialect_mapping(self) -> None:
        biblia_line = "אמ' ^רש\"י^ [[טעות]] ///"
        midrash_line = "אמ' (רש\"י) [[טעות]] []"
        b_norm = ep.normalize_diplomatic_dialect(biblia_line, dialect="biblia")
        m_norm = ep.normalize_diplomatic_dialect(midrash_line, dialect="midrash")
        self.assertEqual(b_norm, "אמ׳ <רש״י> {טעות} ~")
        self.assertEqual(m_norm, "אמ׳ <רש״י> {טעות} ~")

    def test_03_three_channel_extraction_and_vocalization(self) -> None:
        line = "וַיֹּאמֶר ה׳ [השלם] <אליו> {לא} [...] ג̇ד̇ [?] ~"
        ch_unvoc = ep.extract_channels(line, vocalized=False)
        # Editorial restoration [השלם] & lacuna [...] & ~ excluded from letters; <אליו> and {לא} kept
        self.assertEqual(ch_unvoc["letters"], "ויאמר ה אליו לא גד")
        self.assertIn("ה:׳", ch_unvoc["abbreviations"])
        self.assertIn("ג:\u0307", ch_unvoc["abbreviations"])
        self.assertIn("ד:\u0307", ch_unvoc["abbreviations"])
        self.assertEqual(
            ch_unvoc["diplomatic_marks"],
            ["ADD_OPEN", "ADD_CLOSE", "DEL_OPEN", "DEL_CLOSE", "LACUNA", "UNCERTAIN", "LINEFILLER"],
        )
        # Last letter before [?] is 'ד' (index len-1) -> auto-flagged
        self.assertEqual(ch_unvoc["uncertain_letter_indices"], [len(ch_unvoc["letters"]) - 1])

        # With vocalized=True, niqqud is retained in letters channel
        ch_voc = ep.extract_channels("וַיֹּאמֶר", vocalized=True)
        self.assertGreater(len(ch_voc["letters"]), len("ויאמר"))

    def test_04_ligature_folding_toggle(self) -> None:
        line = "ﭏהים ײ"
        ch_fold = ep.extract_channels(line, fold_ligatures=True)
        ch_strict = ep.extract_channels(line, fold_ligatures=False)
        self.assertEqual(ch_fold["letters"], "אלהים יי")
        self.assertEqual(ch_strict["letters"], "ﭏהים ײ")

    # --- 2. Verification States: Silent Error Rate, Flag Recall, Burden, Approval ---

    def test_05_silent_vs_flagged_substitution(self) -> None:
        gt = "בראשית ברא אלהים"
        # 1 error at index 11 ('ב' instead of 'א')
        pred_unflagged = {"text": "בראשית ברא בלהים"}
        s_unflagged = ep.score_line(gt, pred_unflagged)
        self.assertEqual(s_unflagged["verification"]["silent_errors"], 1)
        self.assertEqual(s_unflagged["verification"]["flag_recall"], 0.0)
        self.assertGreater(s_unflagged["verification"]["silent_error_rate"], 0.0)

        pred_flagged = {"text": "בראשית ברא בלהים", "flagged_indices": [11]}
        s_flagged = ep.score_line(gt, pred_flagged)
        self.assertEqual(s_flagged["verification"]["silent_errors"], 0)
        self.assertEqual(s_flagged["verification"]["flagged_errors"], 1)
        self.assertEqual(s_flagged["verification"]["flag_recall"], 1.0)
        self.assertEqual(s_flagged["verification"]["silent_error_rate"], 0.0)
        self.assertAlmostEqual(s_flagged["verification"]["review_burden_pct"], 1.0 / len(gt), places=6)

    def test_06_deletion_cannot_bypass_silent_error_rate(self) -> None:
        gt = "שלום רב"
        # Omitted 'ו' without flagging neighboring chars -> MUST be a silent error!
        s_silent_del = ep.score_line(gt, {"text": "שלם רב"})
        self.assertEqual(s_silent_del["verification"]["total_errors"], 1)
        self.assertEqual(s_silent_del["verification"]["silent_errors"], 1)
        self.assertEqual(s_silent_del["verification"]["flag_recall"], 0.0)

        # If neighboring char index 1 ('ל') is flagged, the deletion is surfaced to the scholar
        s_caught_del = ep.score_line(gt, {"text": "שלם רב", "flagged_indices": [1]})
        self.assertEqual(s_caught_del["verification"]["silent_errors"], 0)
        self.assertEqual(s_caught_del["verification"]["flag_recall"], 1.0)

    def test_07_explicit_chars_state_and_uncertain_autoflag(self) -> None:
        gt = "דבר"
        pred = {
            "chars": [
                {"ch": "ד", "state": "verified", "conf": 0.99},
                {"ch": "כ", "state": "flagged", "conf": 0.41},
                {"ch": "ר", "state": "verified", "conf": 0.98},
            ]
        }
        s = ep.score_line(gt, pred)
        self.assertEqual(s["verification"]["silent_errors"], 0)
        self.assertEqual(s["verification"]["flag_recall"], 1.0)
        self.assertEqual(s["verification"]["unresolved_flags"], 1)

        # Uncertain [?] auto-flags preceding letter even without flagged_indices
        s_unc = ep.score_line("דבר", {"text": "דכ[?]ר"})
        self.assertEqual(s_unc["verification"]["silent_errors"], 0)
        self.assertEqual(s_unc["verification"]["flag_recall"], 1.0)

    # --- 3. Layout Metrics: Line F1 (IoU 0.5), Reading Order, Region Type, Timing ---

    def test_08_line_f1_reading_order_region_type_and_timing(self) -> None:
        gt_geoms = [
            [[0, 0], [100, 0], [100, 20], [0, 20]],     # polygon format
            [0, 30, 100, 50],                           # bbox format
            [0, 60, 100, 80],
        ]
        # Swap order of line 1 and line 2 in predictions to test reading-order inversion
        pred_geoms = [
            [2, 1, 99, 20],     # matches gt 0
            [0, 61, 100, 81],   # matches gt 2
            [0, 31, 98, 51],    # matches gt 1
        ]
        lf1 = ep.compute_line_f1(gt_geoms, pred_geoms, iou_threshold=0.5)
        self.assertEqual(lf1["tp"], 3)
        self.assertAlmostEqual(lf1["f1"], 1.0, places=6)

        ro = ep.compute_reading_order_metrics(lf1["matched_pairs"])
        # Pairs: (0,1)->pred(0,2) concordant; (0,2)->pred(0,1) concordant; (1,2)->pred(2,1) inversion!
        self.assertEqual(ro["total_pairs"], 3)
        self.assertEqual(ro["inversions"], 1)
        self.assertAlmostEqual(ro["concordance_accuracy"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(ro["kendall_tau"], 1.0 / 3.0, places=6)

        rt = ep.compute_region_type_metrics(
            ["Main", "Main", "Margin"],
            ["Main", "Margin", "Main"],  # matches pred idx 0->gt0(Main), pred idx 1->gt2(Margin), pred idx 2->gt1(Main)
            lf1["matched_pairs"],
        )
        self.assertAlmostEqual(rt["accuracy"], 1.0, places=6)
        self.assertAlmostEqual(rt["macro_f1"], 1.0, places=6)

        tim = ep.compute_timing_stats([10.0, 20.0, 30.0, 40.0])
        self.assertAlmostEqual(tim["mean_seconds_per_page"], 25.0, places=6)
        self.assertAlmostEqual(tim["median_seconds_per_page"], 25.0, places=6)
        self.assertAlmostEqual(tim["p95_seconds_per_page"], 40.0, places=6)

    # --- 4. Real Provenance & Anti-Contamination Verification ---

    def test_09_real_provenance_145_biblia_and_vat_ebr_30_vs_31(self) -> None:
        biblia = self.provenance["datasets"]["biblia_zenodo_5167263"]
        by_trad = biblia["manuscripts_by_tradition"]
        self.assertEqual(len(by_trad["ashkenazi"]), 56)
        self.assertEqual(len(by_trad["italian"]), 26)
        self.assertEqual(len(by_trad["sephardi"]), 63)
        total_unique = len(set(by_trad["ashkenazi"] + by_trad["italian"] + by_trad["sephardi"]))
        self.assertEqual(total_unique, 145)
        self.assertFalse(biblia["vat_ebr_30_present"])

        # Vat.ebr.30 MUST be clean for BiblIA_01, Italian_01, MiDRASH_Gen_01
        vat30 = {
            "id": "vat-ebr-30-50v",
            "manuscript_id": "BAV_Vat.ebr.30",
            "shelfmark": "Vat.ebr.30 f. 50v",
            "collection": "BAV Vatican",
            "dataset_tags": ["external_v47"],
        }
        for model in ("BiblIA_01", "Italian_01", "MiDRASH_Gen_01", "kraken_blla_default"):
            res = ep.check_folio_contamination(vat30, model, self.provenance)
            self.assertEqual(res["status"], "clean", msg=f"Vat.ebr.30 failed for {model}: {res}")
            self.assertFalse(res["exclude_from_clean_avg"])

        # Vat.ebr.31 MUST be seen=True for BiblIA_01 and Italian_01, but CLEAN for ppocrv6 and blla
        vat31 = {
            "id": "vat-ebr-31-10r",
            "manuscript_id": "BAV_Vat.ebr.31",
            "shelfmark": "Vat.ebr.31 f. 10r",
            "collection": "BAV Vatican",
            "dataset_tags": [],
        }
        for model in ("BiblIA_01", "Italian_01", "SoferMahir_seg", "rediscover_codex_biblia_ft"):
            res = ep.check_folio_contamination(vat31, model, self.provenance)
            self.assertEqual(res["status"], "seen", msg=f"Vat.ebr.31 not seen for {model}")
            self.assertTrue(res["seen"])
            self.assertTrue(res["exclude_from_clean_avg"])

        for model in ("rediscover_genizah_ppocrv6_ft", "kraken_blla_default", "enhance_manuscript_v47"):
            res = ep.check_folio_contamination(vat31, model, self.provenance)
            self.assertEqual(res["status"], "clean", msg=f"Vat.ebr.31 should be clean for {model}")

    def test_10_genizah_overlap_vs_non_genizah_oriental_clean(self) -> None:
        cudl = {
            "id": "ts-13j13-3",
            "manuscript_id": "CUDL_T-S_13J13.3",
            "collection": "CUDL",
            "dataset_tags": ["cairo_genizah"],
        }
        bl_karaite = {
            "id": "bl-or-2525-72v",
            "manuscript_id": "BL_Or_2525",
            "collection": "British Library (OPenn)",
            "dataset_tags": ["dev_v47"],
        }
        r_cudl_mid = ep.check_folio_contamination(cudl, "MiDRASH_Gen_01", self.provenance)
        self.assertEqual(r_cudl_mid["status"], "potential_overlap")
        self.assertTrue(r_cudl_mid["exclude_from_clean_avg"])

        r_cudl_bib = ep.check_folio_contamination(cudl, "BiblIA_01", self.provenance)
        self.assertEqual(r_cudl_bib["status"], "clean")

        r_bl_mid = ep.check_folio_contamination(bl_karaite, "MiDRASH_Gen_01", self.provenance)
        self.assertEqual(r_bl_mid["status"], "clean")

    # --- 5. Real Manifest Audit & Split Leakage Guard ---

    def test_11_real_manifest_passes_all_isolation_and_zero_image_checks(self) -> None:
        audit = ep.validate_manifest(self.manifest, self.provenance, references_dir=REFS_DIR)
        self.assertTrue(audit["valid"], msg=f"Manifest audit failed: {audit}")
        self.assertEqual(audit["manuscript_split_leaks"], {})
        self.assertEqual(audit["biblia_contamination_leaks"], [])
        self.assertEqual(audit["stray_image_binaries"], [])
        self.assertEqual(audit["total_entries"], 28)
        expected_gt = {
            "ashkenazi": 216,
            "sephardi": 195,
            "italian": 198,
            "oriental_genizah_yemenite": 228,
        }
        for trad, exp_lines in expected_gt.items():
            self.assertTrue(audit["traditions"][trad]["pool_meets_min_target"], msg=f"{trad} pool below 150")
            self.assertTrue(audit["traditions"][trad]["gt_meets_min_target"], msg=f"{trad} verified GT below 150")
            self.assertEqual(audit["traditions"][trad]["clean_eval_verified_gt_lines"], exp_lines)

        # Synthetic split leakage MUST be caught!
        leaky = json.loads(json.dumps(self.manifest))
        leaky["entries"].append({
            "id": "bl-or-2525-99r-leak",
            "manuscript_id": "BL_Or_2525",
            "tradition": "oriental_genizah_yemenite",
            "split": "clean_holdout",
            "expected_lines": 18,
            "verified_gt_lines": 0,
        })
        leaky_audit = ep.validate_manifest(leaky, self.provenance)
        self.assertFalse(leaky_audit["valid"])
        self.assertIn("BL_Or_2525", leaky_audit["manuscript_split_leaks"])

    def test_16_all_four_traditions_gt_files_verified_and_canonical(self) -> None:
        gt_entries = [
            e for e in self.manifest["entries"]
            if e.get("gt_status") in ("draft_agent_gt", "verified_diplomatic_gt")
        ]
        self.assertEqual(len(gt_entries), 27)
        totals = {
            "ashkenazi": 0,
            "sephardi": 0,
            "italian": 0,
            "oriental_genizah_yemenite": 0,
        }
        review_packs_dir = ROOT / "benchmarks" / "review_packs"
        for entry in gt_entries:
            gt_rel = entry.get("gt_path")
            self.assertIsNotNone(gt_rel)
            gt_file = REFS_DIR / gt_rel
            self.assertTrue(gt_file.is_file(), msg=f"Missing GT file {gt_file}")
            gt_doc = json.loads(gt_file.read_text(encoding="utf-8"))
            self.assertEqual(gt_doc["folio_id"], entry["id"])
            self.assertEqual(gt_doc["manuscript_id"], entry["manuscript_id"])
            self.assertEqual(gt_doc["source_master_sha256"], entry["sha256"])
            self.assertEqual(len(gt_doc["lines"]), entry["verified_gt_lines"])
            # Governance fields MUST exist on every GT file (Item 3)
            self.assertIn(gt_doc.get("gt_status"), ("draft_agent_gt", "verified_diplomatic_gt"))
            for gov_field in ("verified_by", "verified_date", "review_minutes"):
                self.assertIn(gov_field, gt_doc, msg=f"Missing {gov_field} in {gt_file}")
            # Per-folio offline review_disagreements.html MUST exist
            folio_html = review_packs_dir / entry["id"] / "review_disagreements.html"
            self.assertTrue(folio_html.is_file(), msg=f"Missing per-folio review HTML {folio_html}")
            for line in gt_doc["lines"]:
                txt = line["gt_text"]
                self.assertEqual(txt, unicodedata.normalize("NFC", txt))
                ch = ep.extract_channels(txt, vocalized=False)
                self.assertGreater(len(ch["letters"]), 0)
            if entry["id"] == "bsb-cod-hebr-5-1-72r":
                # Verify audit corrections on BSB Cod.hebr.5(1) 72r L1 and L5 (v5.1.1 anticipatory word-start)
                self.assertTrue(gt_doc["lines"][0]["gt_text"].startswith("ומרדדין"))
                self.assertIn("⟦ארגמ⟧", gt_doc["lines"][4]["gt_text"])
            totals[entry["tradition"]] += len(gt_doc["lines"])
        self.assertEqual(totals["ashkenazi"], 306)
        self.assertEqual(totals["sephardi"], 241)
        self.assertEqual(totals["italian"], 214)
        self.assertEqual(totals["oriental_genizah_yemenite"], 291)
        self.assertEqual(sum(totals.values()), 1052)

        # Markdown reports evaluated against draft_agent_gt MUST carry 'מול טיוטה' label
        smoke = ep.run_smoke_matrix(self.manifest, self.provenance, seed=42, n_resamples=100)
        self.assertEqual(smoke["report"]["gt_verification_status"], "draft_agent_gt")
        self.assertIn("מול טיוטה", smoke["markdown"])

    # --- 6. 10% Residual Error Audit ---

    def test_12_residual_audit_sampler_and_gate(self) -> None:
        approved = [
            {"folio_id": "f1", "line_id": f"l{i:02d}", "tradition": "ashkenazi"}
            for i in range(50)
        ] + [
            {"folio_id": "f2", "line_id": f"l{i:02d}", "tradition": "sephardi"}
            for i in range(30)
        ]
        s1 = ep.sample_residual_audit(approved, rate=0.10, seed=42)
        s2 = ep.sample_residual_audit(approved, rate=0.10, seed=42)
        self.assertEqual(s1, s2)
        # ceil(50*0.1)=5 + ceil(30*0.1)=3 = 8 lines
        self.assertEqual(len(s1), 8)

        # 0 errors over 500 chars -> passes <= 0.2% gate
        clean_res = ep.compute_residual_error_rate(
            [{"approved_text": "א" * 500, "audit_gt_text": "א" * 500}],
            seed=42,
            n_resamples=200,
        )
        self.assertTrue(clean_res["passes_gate"])
        self.assertEqual(clean_res["residual_error_rate"], 0.0)

        # 2 errors over 500 chars = 0.4% -> fails <= 0.2% gate
        bad_res = ep.compute_residual_error_rate(
            [{"approved_text": "בב" + "א" * 498, "audit_gt_text": "א" * 500}],
            seed=42,
            n_resamples=200,
        )
        self.assertFalse(bad_res["passes_gate"])
        self.assertAlmostEqual(bad_res["residual_error_rate"], 0.004, places=6)

    # --- 7. Blind Disagreement Review Pack ---

    def test_13_blind_review_pack_hides_sources_and_adds_10pct_audit(self) -> None:
        cand_lines = []
        for i in range(20):
            if i in (2, 7):
                # Disagreement lines
                cands = {"BiblIA_01": "שלום רב", "MiDRASH_Gen_01": "שלום דב"}
            else:
                # Unanimous agreement lines
                cands = {"BiblIA_01": f"שורה {i}", "MiDRASH_Gen_01": f"שורה {i}"}
            cand_lines.append({
                "folio_id": "vat-ebr-30-50v",
                "line_id": f"line_{i:02d}",
                "tradition": "oriental_genizah_yemenite",
                "candidates": cands,
            })

        pack1, key1 = ep.build_blind_review_pack(cand_lines, audit_rate=0.10, seed=42)
        pack2, _ = ep.build_blind_review_pack(cand_lines, audit_rate=0.10, seed=42)
        self.assertEqual(pack1, pack2)
        self.assertTrue(pack1["blinded"])
        self.assertFalse(pack1["source_labels_exposed"])
        # Zero source/model names anywhere in serialized public pack
        pack_str = json.dumps(pack1, ensure_ascii=False)
        self.assertNotIn("BiblIA_01", pack_str)
        self.assertNotIn("MiDRASH_Gen_01", pack_str)
        # 10% of 20 = 2 full-line audit items included
        self.assertEqual(pack1["full_line_audit_items"], 2)
        # Both disagreement lines MUST be present
        present_lines = {it["line_id"] for it in pack1["items"]}
        self.assertIn("line_02", present_lines)
        self.assertIn("line_07", present_lines)
        # Blinding key preserves source attribution privately
        self.assertEqual(len(key1["items"]), len(pack1["items"]))

    # --- 8. Full Pipeline & 2-Run Byte-Identical Reproducibility Gate ---

    def test_14_smoke_matrix_byte_identical_and_excludes_seen_folio(self) -> None:
        res = ep.run_smoke_matrix(self.manifest, self.provenance, seed=42, n_resamples=300)
        self.assertTrue(res["byte_identical_json"])
        self.assertTrue(res["byte_identical_markdown"])
        rep = res["report"]
        # 4 clean folios included; 1 contaminated Vat.ebr.31 excluded!
        self.assertEqual(rep["clean_folios_included"], 4)
        self.assertEqual(rep["excluded_folios_count"], 1)
        self.assertEqual(rep["excluded_folios"][0]["folio_id"], "vat-ebr-31-synthetic-leak-test")
        self.assertTrue(rep["excluded_folios"][0]["contamination"]["seen"])
        # All 4 traditions present and clean silent error rate = 0.0% (all synthetic errors were flagged)
        self.assertEqual(rep["overall_clean"]["silent_error_rate"]["point"], 0.0)
        self.assertEqual(rep["overall_clean"]["flag_recall"]["point"], 1.0)
        for trad in ("ashkenazi", "sephardi", "italian", "oriental_genizah_yemenite"):
            self.assertGreater(rep["by_tradition_clean"][trad]["lines_evaluated"], 0)
            ci = rep["by_tradition_clean"][trad]["letters_cer"]
            self.assertLessEqual(ci["ci_low"], ci["point"])
            self.assertLessEqual(ci["point"], ci["ci_high"])

    # --- 9. review_disagreements.html Offline & Blinding Check ---

    def test_15_review_disagreements_html_exists_offline_and_rtl(self) -> None:
        html_path = SCRIPTS_DIR / "review_disagreements.html"
        self.assertTrue(html_path.is_file())
        html = html_path.read_text(encoding="utf-8")
        self.assertIn('dir="rtl"', html)
        self.assertIn("full_line_audit", html)
        self.assertIn("review_minutes_per_page", html)
        self.assertNotIn("https://cdn", html)
        self.assertNotIn("http://", html)

    def test_17_block_b_genre_holdout_masorah_vat30_midrash_and_polygons(self) -> None:
        # Item 5: Manifest genre tags (608 biblical / 229 non-biblical on clean_eval) + by_genre_clean report
        val = ep.validate_manifest(self.manifest, self.provenance, references_dir=REFS_DIR)
        self.assertEqual(val["by_genre"]["biblical"]["clean_eval_gt_lines"], 608)
        self.assertEqual(val["by_genre"]["non_biblical"]["clean_eval_gt_lines"], 229)
        res = ep.run_smoke_matrix(self.manifest, self.provenance, seed=42, n_resamples=200)
        self.assertIn("biblical", res["report"]["by_genre_clean"])
        self.assertIn("non_biblical", res["report"]["by_genre_clean"])
        self.assertIn("Results by Genre (Biblical vs. Non-Biblical)", res["markdown"])

        # Item 6: Frozen holdout readiness now 4/4 traditions populated (draft_agent_gt pending scholar sign-off)
        self.assertTrue(val["holdout_readiness"]["all_traditions_ready"])
        self.assertIsNone(val["holdout_readiness"]["warning"])

        # Item 7: BL Add MS 15250 f.198r records verified marginal_qere on L4 and L7
        add15250 = json.loads((REFS_DIR / "eval_gt" / "bl-add-15250-198r.json").read_text(encoding="utf-8"))
        l4 = next(ln for ln in add15250["lines"] if ln["reading_order"] == 4)
        l7 = next(ln for ln in add15250["lines"] if ln["reading_order"] == 7)
        self.assertEqual(l4["marginal_qere"]["qere_text"], "עשה ק")
        self.assertEqual(l7["marginal_qere"]["qere_text"], "נשברו ק")

        # Item 8: Vat.ebr.30 verified as folio 51r (IIIF canvas/p0103)
        vat_entry = next(e for e in self.manifest["entries"] if e["id"] == "vat-ebr-30-50v")
        self.assertEqual(vat_entry["folio"], "51r")
        self.assertEqual(vat_entry["shelfmark"], "Vat.ebr.30 f. 51r")
        vat_gt = json.loads((REFS_DIR / "eval_gt" / "vat-ebr-30-50v.json").read_text(encoding="utf-8"))
        self.assertEqual(vat_gt["folio"], "51r")

        # Item 9: MiDRASH Zenodo 17734473 & mssearch.midrash.eu audit records in model_provenance.json
        ds = self.provenance["datasets"]
        self.assertIn("midrash_zenodo_17734473", ds)
        self.assertIn("mssearch_midrash_eu", ds)
        self.assertEqual(ds["mssearch_midrash_eu"]["overlap_with_clean_eval_manifest"]["bsb_munich_count_found"], 0)
        self.assertEqual(ds["mssearch_midrash_eu"]["overlap_with_clean_eval_manifest"]["british_library_count_found"], 0)
        self.assertIn("Vat.ebr.30", ds["mssearch_midrash_eu"]["overlap_with_clean_eval_manifest"]["vatican_matches_found"])

        # Item 10 & Hark audit #5: Layout polygons audit separates measured vs estimated bboxes
        self.assertEqual(val["layout_polygons_audit"]["total_gt_folios"], 27)
        self.assertEqual(val["layout_polygons_audit"]["folios_with_line_polygons"], 0)
        self.assertEqual(val["layout_polygons_audit"]["folios_with_estimated_bboxes"], 9)
        self.assertEqual(val["layout_polygons_audit"]["cod_hebr_95_status"], "pending_scholar_diplomatic_gt")

        # Item 11: Pairwise CI significance reports 'אין הכרעה' on overlapping intervals
        pw = ep.compute_pairwise_ci_significance({
            "M1": {"point": 0.05, "ci_low": 0.03, "ci_high": 0.07},
            "M2": {"point": 0.06, "ci_low": 0.04, "ci_high": 0.08},
            "M3": {"point": 0.15, "ci_low": 0.12, "ci_high": 0.18},
        })
        by_pair = {(c["model_a"], c["model_b"]): c for c in pw}
        self.assertEqual(by_pair[("M1", "M2")]["verdict"], "אין הכרעה")
        self.assertFalse(by_pair[("M1", "M2")]["statistically_significant"])
        self.assertEqual(by_pair[("M1", "M3")]["winner"], "M1")
        self.assertTrue(by_pair[("M1", "M3")]["statistically_significant"])

    def test_18_review_pack_crops_multi_engine_keys_and_doc_audit(self) -> None:
        # Item 3: normalize_for_disagreement ignores niqqud & final-letter variants, catches any letter diff
        self.assertEqual(
            ep.normalize_for_disagreement("שָׁלוֹם רַב"),
            ep.normalize_for_disagreement("שלומ רב"),
        )
        self.assertNotEqual(
            ep.normalize_for_disagreement("ומרדדין את הזהב"),
            ep.normalize_for_disagreement("ומרדדין את הוהב"),
        )
        # Disagreement check skips lines differing ONLY in niqqud/final-letter/filler, flags any letter diff
        pack_norm, _ = ep.build_blind_review_pack([
            {
                "folio_id": "f",
                "line_id": "L001",
                "tradition": "ashkenazi",
                "candidates": {"draft": "שָׁלוֹם ~", "eng1": "שלומ"},
            },
            {
                "folio_id": "f",
                "line_id": "L002",
                "tradition": "ashkenazi",
                "candidates": {"draft": "הזהב", "eng1": "הוהב"},
            },
        ], audit_rate=0.0, seed=42)
        self.assertEqual(len(pack_norm["items"]), 1)
        self.assertEqual(pack_norm["items"][0]["line_id"], "L002")
        self.assertEqual(pack_norm["items"][0]["review_mode"], "disagreement_only")

        # Items 1, 2, 3, 4: All 18 generated review packs have crops, real disagreements, and separated keys
        packs_dir = ROOT / "benchmarks" / "review_packs"
        keys_dir = ROOT / "benchmarks" / "review_keys"
        leaked_keys = list(packs_dir.rglob("*blinding_key*"))
        self.assertEqual(leaked_keys, [], msg=f"Blinding keys leaked inside review_packs: {leaked_keys}")

        key_files = sorted(keys_dir.glob("*_blinding_key.json"))
        self.assertEqual(len(key_files), 27)

        idx_doc = json.loads((packs_dir / "review_index.json").read_text(encoding="utf-8"))
        self.assertEqual(idx_doc["folios_generated"], 27)
        self.assertEqual(idx_doc["totals"]["items_with_crop"], idx_doc["totals"]["review_items"])
        self.assertGreater(idx_doc["totals"]["disagreement_only_items"], 400)

        # Verify BSB Cod.hebr.5(1) 72r specifically (Items 1, 2, 3, 5)
        bsb_pack = json.loads((packs_dir / "bsb-cod-hebr-5-1-72r" / "review_pack.json").read_text(encoding="utf-8"))
        bsb_pack_raw = json.dumps(bsb_pack, ensure_ascii=False)
        for secret_model in ("MiDRASH_Gen_01", "rediscover_codex_biblia_ft", "BiblIA_01"):
            self.assertNotIn(secret_model, bsb_pack_raw)
        self.assertGreaterEqual(bsb_pack["disagreement_only_items"], 80)
        for it in bsb_pack["items"]:
            self.assertTrue(it["crop_url"].startswith("https://api.digitale-sammlungen.de/iiif/image/v2/bsb00036327_00152/"))
        multi_opts = [it for it in bsb_pack["items"] if len(it["options"]) >= 2]
        self.assertGreaterEqual(len(multi_opts), 90)

        # Item 4: merge_review_decisions unblinds via review_keys and updates gt_status when approved
        bsb_gt = json.loads((REFS_DIR / "eval_gt" / "bsb-cod-hebr-5-1-72r.json").read_text(encoding="utf-8"))
        bsb_key = json.loads((keys_dir / "bsb-cod-hebr-5-1-72r_blinding_key.json").read_text(encoding="utf-8"))
        first_item = bsb_pack["items"][0]
        merged = ep.merge_review_decisions(
            bsb_gt,
            {
                "approved": True,
                "verified_by": "Dr. Test Scholar",
                "verified_date": "2026-12-31",
                "review_minutes_per_page": 7.5,
                "total_items": 1,
                "decisions": [{
                    "review_id": first_item["review_id"],
                    "line_id": first_item["line_id"],
                    "review_mode": first_item["review_mode"],
                    "resolved": True,
                    "chosen_option_id": first_item["options"][0]["option_id"],
                    "edited": False,
                    "diplomatic_gt_text": first_item["options"][0]["text"],
                }],
            },
            bsb_key,
        )
        self.assertEqual(merged["gt_status"], "verified_diplomatic_gt")
        self.assertEqual(merged["verified_by"], "Dr. Test Scholar")
        self.assertTrue(merged["scholar_merge_summary"]["unblinded_source_selections"])

        # Item 6: bsb-cod-hebr-5-1-72r uses external_agent_audit_fixes (not scholar_partial_fixes)
        self.assertNotIn("scholar_partial_fixes", bsb_gt)
        self.assertIn("external_agent_audit_fixes", bsb_gt)
        self.assertIn("Hark", " ".join(bsb_gt["external_agent_audit_fixes"]))

        # Item 7: clean_eval_manifest.json has zero 'visually verified' claims and explicitly states 0 human-verified lines
        manifest_raw = (REFS_DIR / "clean_eval_manifest.json").read_text(encoding="utf-8")
        self.assertNotIn("visually verified", manifest_raw.lower())
        self.assertIn("draft_agent_gt", self.manifest["description"])
        self.assertIn("= 0", self.manifest["description"])

        # Item 8: Clean Genizah two-track policy locked before Step 3 in manifest & provenance
        gen_cat = self.manifest["non_biblical_expansion_targets"]["categories"]["genizah_diverse"]
        self.assertIn("clean_genizah_policy_before_step3", gen_cat)
        self.assertIn("seen_for_midrash_only", gen_cat["clean_genizah_policy_before_step3"]["option_b_fallback"])
        self.assertIn("clean_genizah_evaluation_policy", self.provenance["models"]["MiDRASH_Gen_01"])

    def test_19_no_diplomatic_blinding_leak_and_export_review_bundle(self) -> None:
        # 1. Strict blinding check: ZERO diplomatic or engine-specific markup (⟦⟧, ~, <>, {}, etc.)
        #    in ANY option of ANY review_pack.json across all 18 folios, while keeping raw diplomatic
        #    readings privately in benchmarks/review_keys/.
        packs_dir = ROOT / "benchmarks" / "review_packs"
        keys_dir = ROOT / "benchmarks" / "review_keys"
        forbidden_chars = set("⟦⟧~<>{}[]()/:.˙↑׳״")
        pack_files = sorted(packs_dir.glob("*/review_pack.json"))
        self.assertEqual(len(pack_files), 27)
        for pf in pack_files:
            pack = json.loads(pf.read_text(encoding="utf-8"))
            self.assertTrue(pack.get("diplomatic_markup_stripped"))
            for it in pack.get("items") or []:
                for opt in it.get("options") or []:
                    txt = str(opt.get("text") or "")
                    self.assertNotIn("⟦", txt, msg=f"Blinding leak '⟦' in {pf.parent.name}/{it['review_id']}")
                    self.assertNotIn("⟧", txt, msg=f"Blinding leak '⟧' in {pf.parent.name}/{it['review_id']}")
                    bad = [ch for ch in txt if ch in forbidden_chars]
                    self.assertEqual(
                        bad,
                        [],
                        msg=f"Diplomatic/engine markup leaked in {pf.parent.name}/{it['review_id']}: {bad!r} in {txt!r}",
                    )

        # Verify rev_00033 in BSB 72r specifically: clean public options, diplomatic marks preserved in key
        bsb_pack = json.loads((packs_dir / "bsb-cod-hebr-5-1-72r" / "review_pack.json").read_text(encoding="utf-8"))
        rev33 = next(it for it in bsb_pack["items"] if it["review_id"] == "rev_00033")
        for opt in rev33["options"]:
            self.assertNotIn("⟦", opt["text"])
            self.assertNotIn("⟧", opt["text"])
            self.assertNotIn("~", opt["text"])
        bsb_key = json.loads((keys_dir / "bsb-cod-hebr-5-1-72r_blinding_key.json").read_text(encoding="utf-8"))
        rev33_diplo = json.dumps(bsb_key["items"]["rev_00033"]["option_diplomatic_readings"], ensure_ascii=False)
        self.assertIn("⟦בז⟧", rev33_diplo)

        # Merge preserves draft_agent_gt's diplomatic markup when scholar confirms draft option unedited
        bsb_gt = json.loads((REFS_DIR / "eval_gt" / "bsb-cod-hebr-5-1-72r.json").read_text(encoding="utf-8"))
        draft_opt_id = next(
            oid
            for oid, srcs in bsb_key["items"]["rev_00033"]["option_sources"].items()
            if "draft_agent_gt" in srcs
        )
        draft_opt_txt = next(o["text"] for o in rev33["options"] if o["option_id"] == draft_opt_id)
        merged = ep.merge_review_decisions(
            bsb_gt,
            {
                "approved": False,
                "total_items": 1,
                "decisions": [{
                    "review_id": "rev_00033",
                    "line_id": rev33["line_id"],
                    "review_mode": rev33["review_mode"],
                    "resolved": True,
                    "chosen_option_id": draft_opt_id,
                    "edited": False,
                    "diplomatic_gt_text": draft_opt_txt,
                }],
            },
            bsb_key,
        )
        merged_l34 = next(ln for ln in merged["lines"] if f"L{ln['reading_order']:03d}" == rev33["line_id"])
        self.assertIn("⟦בה⟧", merged_l34["gt_text"])

        # 2. Offline export-review-bundle: local JPEG crops + double-click index.html + zero blinding keys
        gitignore_txt = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("review_bundle/", gitignore_txt)

        import shutil
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory(prefix="test_bundle_") as td:
            td_path = Path(td)
            cache_dir = td_path / "masters"
            cache_dir.mkdir()
            bundle_dir = td_path / "review_bundle"
            # Create a tiny synthetic master JPEG for an OPenn folio (no network required in tests)
            sample_fid = "bl-add-26973-20r"
            sample_master = cache_dir / f"{sample_fid}.jpg"
            try:
                from PIL import Image  # type: ignore

                Image.new("RGB", (600, 800), color=(240, 232, 214)).save(sample_master, format="JPEG")
            except ImportError:
                convert_bin = shutil.which("convert")
                self.assertIsNotNone(convert_bin, "Neither Pillow nor ImageMagick convert available for bundle test")
                subprocess.run([convert_bin, "-size", "600x800", "xc:#f0e8d6", str(sample_master)], check=True)

            summary = ep.export_review_bundle(
                packs_dir=packs_dir,
                out_dir=bundle_dir,
                folio_ids=[sample_fid],
                include_iiif_local=False,
                master_cache_dir=cache_dir,
            )
            self.assertEqual(summary["folios_exported"], 1)
            self.assertTrue(summary["offline_bundle"])
            self.assertFalse(summary["blinding_keys_included"])
            self.assertEqual(summary["total_local_jpegs"], summary["total_review_items"])
            self.assertGreater(summary["total_local_jpegs"], 0)
            self.assertTrue((bundle_dir / "index.html").is_file())
            self.assertEqual(list(bundle_dir.rglob("*blinding_key*")), [])

            b_pack = json.loads((bundle_dir / sample_fid / "review_pack.json").read_text(encoding="utf-8"))
            for it in b_pack["items"]:
                self.assertTrue(it["crop_url"].startswith("crops/"))
                self.assertTrue(it["crop_url"].endswith(".jpg"))
                crop_file = bundle_dir / sample_fid / it["crop_url"]
                self.assertTrue(crop_file.is_file())
                self.assertGreater(crop_file.stat().st_size, 200)

            b_html = (bundle_dir / sample_fid / "review_disagreements.html").read_text(encoding="utf-8")
            self.assertIn("crops/rev_", b_html)
            self.assertNotIn("http://", b_html)

    def test_20_hark_audit_diplomatic_tags_double_read_and_recompute(self) -> None:
        """
        End-to-end verification of all 7 Hark blind-audit requirements:
        1. Anti-normalization & plene/defective (כתיב מלא/חסר) surfacing in edition_witness & review packs.
        2. Expanded diplomatic layer tags excluded from base `letters` CER and scored separately.
        3. Review packs: next_line_start context, native full-res IIIF (no /1200,/0/), 2x bundle upscale,
           zoom presets (1x/2x/3x), and diplomatic flag buttons (ראשית מילה, מילוי, לא ודאי).
        4. merge_review_decisions attribution by verified_by + agent_double_read gate (gt_status stays draft).
        5. import_and_recompute_agent_reviews from ZIP (with zip-slip protection) -> benchmarks/agent_reviews + side-by-side CER & silent error.
        6. Stage 6 fine-tuning corpus error targets (א->יו, צ->יכ, סימן השם->ש) locked behind scholar approval outside eval/holdout.
        7. Open coverage gaps documented in clean_eval_manifest.json (80% biblical, Genizah two-track, 0-line holdout).
        """
        import importlib.util
        import shutil
        import subprocess
        import tempfile
        import zipfile

        # 1. Anti-normalization & plene/defective (כתיב מלא/חסר)
        ew_spec = importlib.util.spec_from_file_location(
            "edition_witness",
            ROOT / ".agents" / "skills" / "manuscripts-genizah" / "scripts" / "edition_witness.py",
        )
        assert ew_spec and ew_spec.loader
        ew = importlib.util.module_from_spec(ew_spec)
        ew_spec.loader.exec_module(ew)

        aligned = ew.align_draft_to_edition(
            [(1, "אחתם שלחה דיוי")],
            "אחותם שלוחה דיי",
            min_similarity=0.35,
        )
        self.assertTrue(aligned["anti_normalization_guard"])
        sugs = aligned["lines"][0]["word_suggestions"]
        plene_sugs = [s for s in sugs if s["kind"] == "plene_defective_orthography"]
        self.assertEqual(len(plene_sugs), 3, msg=f"Expected all 3 plene/defective diffs flagged, got {sugs}")
        for s in plene_sugs:
            self.assertTrue(s["requires_review_item"])
            self.assertTrue(s["forbid_copy_from_edition"])

        self.assertTrue(ep.is_plene_defective_diff("אחתם", "אחותם"))
        self.assertTrue(ep.is_plene_defective_diff("שלחה", "שלוחה"))
        self.assertTrue(ep.is_plene_defective_diff("דיוי", "דיי"))
        self.assertFalse(ep.is_plene_defective_diff("בראשית", "בראשית"))

        plene_pack, plene_key = ep.build_blind_review_pack(
            [
                {
                    "folio_id": "plene-test",
                    "line_id": "L001",
                    "reading_order": 1,
                    "candidates": {
                        "draft_agent_gt": "אחותם שלוחה דיי",
                        "MiDRASH_Gen_01": "אחתם שלחה דיוי",
                    },
                }
            ],
            audit_rate=0.0,
            seed=42,
        )
        self.assertEqual(plene_pack["total_review_items"], 1)
        plene_rid = plene_pack["items"][0]["review_id"]
        self.assertTrue(plene_key["items"][plene_rid]["plene_defective_disagreement"])

        # 2. Expanded diplomatic layer tags: excluded from `letters` CER, tracked separately, stripped in blind display
        raw_diplo = "ויאמר [שם:משולש] <אל> ⟨משה⟩ ישר\u0305 אל‿הר ⟦בז⟧ ~"
        ch = ep.extract_channels(raw_diplo)
        self.assertEqual(ch["letters"], "ויאמר אל משה ישר אלהר")
        self.assertIn("DIVINE_NAME:משולש", ch["diplomatic_marks"])
        self.assertIn("ADD_OPEN", ch["diplomatic_marks"])
        self.assertIn("SUPRALINEAR_CORR_OPEN", ch["diplomatic_marks"])
        self.assertIn("FUSED_WORD", ch["diplomatic_marks"])
        self.assertIn("ANTICIPATION", ch["diplomatic_marks"])
        self.assertIn("LINEFILLER", ch["diplomatic_marks"])
        self.assertIn("ABBREV_OVERLINE", ch["diplomatic_marks"])
        self.assertIn("ר:\u0305", ch["abbreviations"])

        # Letters CER is 0.0 when only diplomatic tags differ, while diplomatic_marks F1 captures the tag gap
        sc = ep.score_line(raw_diplo, {"text": "ויאמר אל משה ישר אלהר"})
        self.assertEqual(sc["letters"]["cer"], 0.0)
        self.assertGreater(sc["diplomatic_marks"]["ref_len"], 0)
        self.assertEqual(sc["diplomatic_marks"]["tp"], 0)

        # Blind display strips all new diplomatic tags cleanly
        blind_txt = ep.normalize_for_blind_display(raw_diplo)
        for bad_tok in ("⟦", "⟧", "~", "<", ">", "⟨", "⟩", "‿", "[", "]", "\u0305"):
            self.assertNotIn(bad_tok, blind_txt)

        # 3. Review packs & UI: blind next-line IMAGE crop (zero draft text), native full-res IIIF, zoom presets & flag buttons
        packs_dir = ROOT / "benchmarks" / "review_packs"
        bsb_pack = json.loads((packs_dir / "bsb-cod-hebr-5-1-72r" / "review_pack.json").read_text(encoding="utf-8"))
        with_next_crop = [it for it in bsb_pack["items"] if str(it.get("next_line_start_crop_url") or "").strip()]
        self.assertGreater(len(with_next_crop), 50)
        for it in bsb_pack["items"]:
            self.assertNotIn("next_line_start", it)
            self.assertNotIn("/1200,/0/", str(it.get("crop_url") or ""))
            self.assertTrue(str(it.get("crop_url") or "").endswith("/full/0/default.jpg"))

        ui_html = (ROOT / ".agents" / "skills" / "manuscripts-genizah" / "scripts" / "review_disagreements.html").read_text(encoding="utf-8")
        for needle in ("ראשית מילה", "מילוי", "לא ודאי", "data-zoom=\"2\"", "data-zoom=\"3\"", "nextLineCropFrame"):
            self.assertIn(needle, ui_html)

        # Verify export_review_bundle defaults to 2x magnification
        with tempfile.TemporaryDirectory(prefix="test_upscale_") as td:
            td_path = Path(td)
            cache_dir = td_path / "masters"
            cache_dir.mkdir()
            sample_fid = "bl-add-26973-20r"
            sample_master = cache_dir / f"{sample_fid}.jpg"
            try:
                from PIL import Image  # type: ignore

                Image.new("RGB", (600, 800), color=(240, 232, 214)).save(sample_master, format="JPEG")
            except ImportError:
                convert_bin = shutil.which("convert")
                self.assertIsNotNone(convert_bin)
                subprocess.run([convert_bin, "-size", "600x800", "xc:#f0e8d6", str(sample_master)], check=True)

            b_out = td_path / "bundle_2x"
            b_sum = ep.export_review_bundle(
                packs_dir=packs_dir,
                out_dir=b_out,
                folio_ids=[sample_fid],
                include_iiif_local=False,
                master_cache_dir=cache_dir,
            )
            self.assertEqual(b_sum["upscale_factor"], 2.0)
            self.assertEqual(b_sum["max_width"], 2800)
            first_crop = b_out / sample_fid / "crops" / "rev_00001.jpg"
            w_out, _ = ep._get_image_dimensions(first_crop)
            self.assertGreater(w_out, 600)

        # 4. merge_review_decisions attribution by verified_by & agent_double_read gate
        bsb_gt = json.loads((REFS_DIR / "eval_gt" / "bsb-cod-hebr-5-1-72r.json").read_text(encoding="utf-8"))
        bsb_key = json.loads((ROOT / "benchmarks" / "review_keys" / "bsb-cod-hebr-5-1-72r_blinding_key.json").read_text(encoding="utf-8"))
        first_item = bsb_pack["items"][0]
        second_item = bsb_pack["items"][1]
        third_item = bsb_pack["items"][2]
        fourth_item = bsb_pack["items"][3]

        # Standard merge by an AI agent MUST NOT credit scholar_custom_edits and MUST keep gt_status = draft_agent_gt
        agent_std = ep.merge_review_decisions(
            bsb_gt,
            {
                "approved": True,
                "verified_by": "Hark Agent v1",
                "total_items": 1,
                "decisions": [{
                    "review_id": first_item["review_id"],
                    "line_id": first_item["line_id"],
                    "review_mode": first_item["review_mode"],
                    "resolved": True,
                    "chosen_option_id": "custom_edit",
                    "edited": True,
                    "diplomatic_gt_text": first_item["options"][0]["text"],
                }],
            },
            bsb_key,
        )
        self.assertEqual(agent_std["gt_status"], "draft_agent_gt")
        self.assertNotIn("scholar_merge_summary", agent_std)
        self.assertEqual(agent_std["agent_merge_summary"]["scholar_custom_edits"], 0)
        self.assertEqual(agent_std["agent_merge_summary"]["agent_custom_edits"], 1)
        self.assertEqual(agent_std["agent_merge_summary"]["custom_edits_by_reviewer"]["Hark Agent v1"], 1)

        # agent_double_read: accept ONLY when 2 independent blind reads agree at high confidence
        dec_a = {
            "folio_id": "bsb-cod-hebr-5-1-72r",
            "verified_by": "Hark-Reader-A",
            "decisions": [
                {
                    "review_id": first_item["review_id"],
                    "line_id": first_item["line_id"],
                    "chosen_option_id": "custom_edit",
                    "edited": True,
                    "confidence": "high",
                    "diplomatic_gt_text": "אחתם שלחה דיוי",
                },
                {
                    "review_id": second_item["review_id"],
                    "line_id": second_item["line_id"],
                    "chosen_option_id": "custom_edit",
                    "edited": True,
                    "confidence": "high",
                    "diplomatic_gt_text": "קריאה א",
                },
                {
                    "review_id": third_item["review_id"],
                    "line_id": third_item["line_id"],
                    "chosen_option_id": "custom_edit",
                    "edited": True,
                    "confidence": "medium",
                    "diplomatic_gt_text": "קריאה בספק",
                },
                {
                    "review_id": fourth_item["review_id"],
                    "line_id": fourth_item["line_id"],
                    "chosen_option_id": "custom_edit",
                    "edited": True,
                    "confidence": "high",
                    "diplomatic_gt_text": "קריאה יחידה",
                },
            ],
        }
        dec_b = {
            "folio_id": "bsb-cod-hebr-5-1-72r",
            "verified_by": "Hark-Reader-B",
            "decisions": [
                {
                    "review_id": first_item["review_id"],
                    "line_id": first_item["line_id"],
                    "chosen_option_id": "custom_edit",
                    "edited": True,
                    "confidence": 0.96,
                    "diplomatic_gt_text": "אחתם שלחה דיוי",
                },
                {
                    "review_id": second_item["review_id"],
                    "line_id": second_item["line_id"],
                    "chosen_option_id": "custom_edit",
                    "edited": True,
                    "confidence": "high",
                    "diplomatic_gt_text": "קריאה ב שונה",
                },
                {
                    "review_id": third_item["review_id"],
                    "line_id": third_item["line_id"],
                    "chosen_option_id": "custom_edit",
                    "edited": True,
                    "confidence": "high",
                    "diplomatic_gt_text": "קריאה בספק",
                },
            ],
        }
        dbl = ep.merge_agent_double_read(bsb_gt, dec_a, second_decisions_doc=dec_b, blinding_key=bsb_key)
        self.assertEqual(dbl["gt_status"], "draft_agent_gt")
        dsum = dbl["agent_double_read_summary"]
        self.assertEqual(dsum["accepted_high_confidence_agreements"], 1)
        self.assertEqual(dsum["escalated_to_scholar_count"], 3)
        self.assertEqual(dsum["scholar_custom_edits"], 0)
        self.assertEqual(dsum["agent_custom_edits"], 1)
        esc_reasons = {e["line_id"]: e["reason"] for e in dsum["escalated_to_scholar"]}
        self.assertEqual(esc_reasons[second_item["line_id"]], "double_read_disagreement")
        self.assertEqual(esc_reasons[third_item["line_id"]], "low_or_uncertain_confidence")
        self.assertEqual(esc_reasons[fourth_item["line_id"]], "missing_second_read")
        l1_after = next(ln for ln in dbl["lines"] if f"L{ln['reading_order']:03d}" == first_item["line_id"])
        self.assertEqual(l1_after["gt_text"], "אחתם שלחה דיוי")

        # 5. import_and_recompute_agent_reviews from ZIP with zip-slip protection + side-by-side CER & silent error
        with tempfile.TemporaryDirectory(prefix="test_hark_zip_") as td:
            td_path = Path(td)
            zpath = td_path / "hark_agent_review.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("for_antigravity/decisions/bsb_reader_a_agent_decisions.json", json.dumps(dec_a, ensure_ascii=False))
                zf.writestr("for_antigravity/decisions/bsb_reader_b_agent_decisions.json", json.dumps(dec_b, ensure_ascii=False))
                # Malicious zip-slip entry MUST be ignored
                zf.writestr("../evil_escape.json", json.dumps({"bad": True}))

            ar_dir = td_path / "agent_reviews"
            out_json = td_path / "recomputed.json"
            out_md = td_path / "recomputed.md"
            rep = ep.import_and_recompute_agent_reviews(
                self.manifest,
                references_dir=REFS_DIR,
                keys_dir=ROOT / "benchmarks" / "review_keys",
                engine_preds_dir=ROOT / "benchmarks" / "engine_predictions",
                agent_reviews_dir=ar_dir,
                zip_path=zpath,
                out_json=out_json,
                out_md=out_md,
                apply_to_drafts=False,
            )
            self.assertEqual(rep["gt_status"], "draft_agent_gt")
            self.assertEqual(rep["imported_decision_files"], 2)
            self.assertFalse((td_path / "evil_escape.json").exists())
            self.assertEqual(rep["double_read_gate_summary"]["accepted_high_confidence_agreements"], 1)
            self.assertIn("original_draft_gt", rep["side_by_side"])
            self.assertIn("revised_draft_gt_after_double_read", rep["side_by_side"])
            self.assertIn("MiDRASH_Gen_01", rep["side_by_side"]["original_draft_gt"]["models"])
            self.assertIn("silent_error_rate", rep["side_by_side"]["revised_draft_gt_after_double_read"]["stage3_consensus"])
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            md_txt = out_md.read_text(encoding="utf-8")
            self.assertIn("מול טיוטה מקורית", md_txt)
            self.assertIn("agent_double_read", md_txt)

        # 6. Stage 6 fine-tuning error targets recorded in ashkenazi_semicursive_training_plan.json
        tplan = json.loads((REFS_DIR / "ashkenazi_semicursive_training_plan.json").read_text(encoding="utf-8"))
        ft_targets = tplan.get("hark_audit_stage6_finetune_targets") or {}
        preconds_txt = " ".join(ft_targets.get("strict_preconditions") or [])
        self.assertIn("human-scholar approved", preconds_txt)
        self.assertIn("strictly outside clean_eval and clean_holdout", preconds_txt)
        patterns_dump = json.dumps(ft_targets.get("systematic_engine_error_patterns") or [], ensure_ascii=False)
        for token in ("יו", "יכ", "ש"):
            self.assertIn(token, patterns_dump)

        # 7. Open coverage gaps documented in clean_eval_manifest.json + benchmarks/agent_reviews/README.md exists
        nb_exp = self.manifest.get("non_biblical_expansion_targets") or {}
        self.assertLess((nb_exp.get("current_draft_gt_split") or {}).get("clean_eval_biblical_share_pct", 100.0), 75.0)
        gaps = nb_exp.get("open_coverage_gaps") or {}
        self.assertGreaterEqual(gaps.get("frozen_holdout_gt_lines", 0), 215)
        self.assertIn("clean_genizah_policy_before_step3", gaps.get("genizah_and_judeo_arabic_policy", ""))
        self.assertTrue((ROOT / "benchmarks" / "agent_reviews" / "README.md").is_file())

    def test_21_step3_non_biblical_judeo_arabic_genizah_and_holdout_expansion(self) -> None:
        """
        Verify Step 3 non-biblical & holdout expansion:
        - BSB Cod.hebr.342 f.50v (23 Italian philosophical prose lines, anticipation + supralinear correction)
        - BL Or 2525 f.72v (18 non-Genizah Karaite Judeo-Arabic lines, CLEAN for MiDRASH_Gen_01 & BiblIA_01)
        - CUDL T-S 13J13.3 (18 fluent cursive Cairo Genizah lines, tagged seen_for_midrash_only)
        - BL Add MS 26955 f.30r (16 Italian square Mahzor lines, first frozen clean_holdout draft GT)
        """
        by_id = {e["id"]: e for e in self.manifest["entries"]}
        packs_dir = ROOT / "benchmarks" / "review_packs"

        # 1. Two-track Clean Genizah policy enforced programmatically on real manifest entries
        ts_entry = by_id["ts-13j13-3"]
        self.assertIn("seen_for_midrash_only", ts_entry["dataset_tags"])
        ts_mid = ep.check_folio_contamination(ts_entry, "MiDRASH_Gen_01", self.provenance)
        self.assertEqual(ts_mid["status"], "seen")
        self.assertTrue(ts_mid["exclude_from_clean_avg"])
        ts_bib = ep.check_folio_contamination(ts_entry, "BiblIA_01", self.provenance)
        self.assertEqual(ts_bib["status"], "clean")

        # 2. BL Or 2525 f.72v (non-Genizah Judeo-Arabic) is clean for BOTH MiDRASH_Gen_01 & BiblIA_01
        or_entry = by_id["bl-or-2525-72v"]
        self.assertEqual(ep.check_folio_contamination(or_entry, "MiDRASH_Gen_01", self.provenance)["status"], "clean")
        self.assertEqual(ep.check_folio_contamination(or_entry, "BiblIA_01", self.provenance)["status"], "clean")

        # 3. BSB Cod.hebr.342 f.50v preserves supralinear correction & anticipation in GT, stripped in blind pack
        bsb342_gt = json.loads((REFS_DIR / "eval_gt" / "bsb-cod-hebr-342-50v.json").read_text(encoding="utf-8"))
        self.assertEqual(len(bsb342_gt["lines"]), 23)
        self.assertIn("⟨הדמיונים⟩", bsb342_gt["lines"][7]["gt_text"])
        self.assertIn("⟦וי⟧", bsb342_gt["lines"][4]["gt_text"])
        bsb342_pack = json.loads((packs_dir / "bsb-cod-hebr-342-50v" / "review_pack.json").read_text(encoding="utf-8"))
        for it in bsb342_pack["items"]:
            self.assertTrue(it["crop_url"].startswith("https://api.digitale-sammlungen.de/iiif/image/v2/bsb00117580_00101/"))

        # 4. First frozen clean_holdout GT (BL Add MS 26955 f.30r Italian Mahzor)
        hold_entry = by_id["bl-add-26955-30r"]
        self.assertEqual(hold_entry["split"], "clean_holdout")
        self.assertEqual(hold_entry["gt_status"], "draft_agent_gt")
        self.assertEqual(hold_entry["verified_gt_lines"], 16)
        hold_gt = json.loads((REFS_DIR / "eval_gt" / "bl-add-26955-30r.json").read_text(encoding="utf-8"))
        self.assertIn("חושבנ<נ>א", hold_gt["lines"][8]["gt_text"])
        self.assertIn("ונאמ׳", hold_gt["lines"][12]["gt_text"])

        # 5. All 4 new Step 3 folios have real per-line bbox geometry & working 3-line review crops
        for fid in ("bsb-cod-hebr-342-50v", "bl-or-2525-72v", "ts-13j13-3", "bl-add-26955-30r"):
            gdoc = json.loads((REFS_DIR / "eval_gt" / f"{fid}.json").read_text(encoding="utf-8"))
            self.assertEqual(gdoc["gt_status"], "draft_agent_gt")
            self.assertIsNone(gdoc["verified_by"])
            for ln in gdoc["lines"]:
                self.assertEqual(len(ln["bbox"]), 4)
            pdoc = json.loads((packs_dir / fid / "review_pack.json").read_text(encoding="utf-8"))
            self.assertGreater(len(pdoc["items"]), 0)
            for it in pdoc["items"]:
                self.assertTrue(bool(it["crop_url"]), msg=f"Missing crop_url in {fid}/{it['review_id']}")

    def test_22_step4_frozen_holdout_4_of_4_and_judeo_arabic_expansion(self) -> None:
        """
        Verify Step 4 completion of ALL 4 frozen clean_holdout traditions (215 lines total)
        plus second non-Genizah Karaite Judeo-Arabic folio (BL Or 2525 f.62v):
        - bl-or-2525-62v (18 Judeo-Arabic clean_eval lines, clean for MiDRASH_Gen_01 & BiblIA_01)
        - ts-e1-1 (15 Cairo Genizah Mishnah Berakhot 1:1 clean_holdout lines, seen_for_midrash_only)
        - bl-or-2626-94r (46 Sephardi Lisbon Bible 1482 clean_holdout lines)
        - bl-or-2348-80r (48 Yemenite Pentateuch 1469 clean_holdout lines, clean for MiDRASH_Gen_01)
        - bl-add-15282-181r (90 Ashkenazi Pentateuch + Onkelos clean_holdout lines)
        """
        by_id = {e["id"]: e for e in self.manifest["entries"]}
        packs_dir = ROOT / "benchmarks" / "review_packs"
        val = ep.validate_manifest(self.manifest, self.provenance, references_dir=REFS_DIR)

        # 1. All 4 frozen holdout traditions ready (215 lines), human-verified lines still strictly 0
        self.assertTrue(val["holdout_readiness"]["all_traditions_ready"])
        self.assertEqual(val["human_verified_gt_lines"], 0)
        for trad, exp_hold in [
            ("ashkenazi", 90),
            ("sephardi", 46),
            ("italian", 16),
            ("oriental_genizah_yemenite", 63),
        ]:
            self.assertEqual(val["traditions"][trad]["clean_holdout_verified_gt_lines"], exp_hold)

        # 2. Two-track Clean Genizah policy enforced on ts-e1-1 vs clean non-Genizah bl-or-2525-62v & bl-or-2348-80r
        self.assertEqual(ep.check_folio_contamination(by_id["ts-e1-1"], "MiDRASH_Gen_01", self.provenance)["status"], "seen")
        self.assertEqual(ep.check_folio_contamination(by_id["ts-e1-1"], "BiblIA_01", self.provenance)["status"], "clean")
        for clean_fid in ("bl-or-2525-62v", "bl-or-2348-80r"):
            self.assertEqual(ep.check_folio_contamination(by_id[clean_fid], "MiDRASH_Gen_01", self.provenance)["status"], "clean")
            self.assertEqual(ep.check_folio_contamination(by_id[clean_fid], "BiblIA_01", self.provenance)["status"], "clean")

        # 3. Diplomatic anti-normalization details preserved in GT files
        tse1_gt = json.loads((REFS_DIR / "eval_gt" / "ts-e1-1.json").read_text(encoding="utf-8"))
        self.assertIn("⟦מ⟧", tse1_gt["lines"][1]["gt_text"])
        self.assertIn("קרינו", tse1_gt["lines"][8]["gt_text"])
        self.assertIn("מותרין", tse1_gt["lines"][9]["gt_text"])
        self.assertIn("ואברין", tse1_gt["lines"][12]["gt_text"])

        add15282_gt = json.loads((REFS_DIR / "eval_gt" / "bl-add-15282-181r.json").read_text(encoding="utf-8"))
        # Authentic scribal error in col 2 L21 (reading_order 51): בנימן instead of מנשה
        self.assertIn("לבני בנימן תולדתם", add15282_gt["lines"][50]["gt_text"])
        self.assertIn("⟦פקד⟧", add15282_gt["lines"][8]["gt_text"])

        or2626_gt = json.loads((REFS_DIR / "eval_gt" / "bl-or-2626-94r.json").read_text(encoding="utf-8"))
        self.assertEqual(or2626_gt["lines"][7]["gt_text"], "ויקרא")
        self.assertIn("ניחוח", or2626_gt["lines"][31]["gt_text"])
        self.assertIn("ניחח", or2626_gt["lines"][44]["gt_text"])

        # 4. All 5 new Step 4 folios have per-line bbox geometry & 100% review crop URLs
        for fid, exp_n in [
            ("bl-or-2525-62v", 18),
            ("ts-e1-1", 15),
            ("bl-or-2626-94r", 46),
            ("bl-or-2348-80r", 48),
            ("bl-add-15282-181r", 90),
        ]:
            gdoc = json.loads((REFS_DIR / "eval_gt" / f"{fid}.json").read_text(encoding="utf-8"))
            self.assertEqual(len(gdoc["lines"]), exp_n)
            self.assertEqual(gdoc["gt_status"], "draft_agent_gt")
            self.assertIsNone(gdoc["verified_by"])
            for ln in gdoc["lines"]:
                self.assertEqual(len(ln["bbox"]), 4)
            pdoc = json.loads((packs_dir / fid / "review_pack.json").read_text(encoding="utf-8"))
            self.assertGreater(len(pdoc["items"]), 0)
            for it in pdoc["items"]:
                self.assertTrue(bool(it["crop_url"]), msg=f"Missing crop_url in {fid}/{it['review_id']}")

    def test_23_hark_second_audit_all_8_fixes(self) -> None:
        """
        Comprehensive enforcement of all 8 fixes from the second Hark audit (commit 6e66fc3):
        1. Re-tag ALL 27 GT files with v5.1.1 diplomatic tags (⟦⟧ anticipations + [שם:] Divine Names);
           FAIL if bare יי / ייי appears anywhere outside [שם:...]!
        2. Enforce anti-normalization on existing drafts (no דיי in Or 1467 58r, no אחותם in 15423-23r,
           no שלוחה in 15283-30r) and guarantee EVERY plene/defective diff vs engines is a review item.
        3. Zero `next_line_start` draft text in ANY review_pack.json across all 27 folios; blind image
           crop (`next_line_start_crop_url`) provided instead.
        4. Zero numeric-width BSB IIIF URLs (`/\d+,/0/default.jpg`) in review packs (all `/full/0/default.jpg`),
           AND server.ts permits max 1 same-host HTTPS redirect on `/api/v5/image-proxy`.
        5. All 9 new folios marked `layout_status: "estimated"`, excluded from measured layout counts
           (`folios_with_line_polygons == 0`), and skipped in `evaluate_predictions()` Line F1 scoring.
        6. `import_and_recompute_agent_reviews` strictly filters ZIP by decision filename + schema
           (ignoring summaries/metadata) and requires distinct `verified_by` (`hark_agent_r1` vs `hark_agent_r2`).
        7. Stage 3 calibrated per-(tradition, genre) doubt gate achieves Silent Error Rate < 1.0%
           in EVERY `(tradition, genre)` group and overall.
        8. `ts-e1-1` (`clean_holdout`, `seen_for_midrash_only`) strictly excluded from `MiDRASH_Gen_01`
           scoring in BOTH `evaluate_predictions` and `_score_engine_suite_against_gt`, and all 5
           `clean_holdout` entries document `holdout_selection_provenance` (`pre_run_before_holdout_eval`).
        """
        import re
        import tempfile
        import zipfile

        eval_gt_dir = REFS_DIR / "eval_gt"
        packs_dir = ROOT / "benchmarks" / "review_packs"
        preds_dir = ROOT / "benchmarks" / "engine_predictions"

        # 1. Zero bare יי / ייי outside [שם:...] across ALL 27 GT files, and ⟦⟧ + [שם:] present in legacy files
        bare_yy_re = re.compile(r"(?<![א-ת])ייי?(?![א-ת])")
        tagged_name_re = re.compile(r"\[שם:[^\[\]]+\]")
        total_anticipation = 0
        total_divine_tags = 0
        gt_files = sorted(eval_gt_dir.glob("*.json"))
        self.assertEqual(len(gt_files), 27)
        for gf in gt_files:
            doc = json.loads(gf.read_text(encoding="utf-8"))
            for ln in doc.get("lines") or []:
                txt = str(ln.get("gt_text") or "")
                total_anticipation += txt.count("⟦")
                total_divine_tags += len(tagged_name_re.findall(txt))
                stripped = tagged_name_re.sub(" ", txt)
                m_bare = bare_yy_re.search(stripped)
                self.assertIsNone(
                    m_bare,
                    msg=f"Bare untagged Divine Name {m_bare.group(0) if m_bare else ''!r} found in {gf.name} L{ln.get('reading_order')}: {txt!r}",
                )
        self.assertGreaterEqual(total_anticipation, 80)
        self.assertGreaterEqual(total_divine_tags, 30)
        # BSB 72r specifically converted legacy trailing anticipations to ⟦⟧
        bsb72_raw = (eval_gt_dir / "bsb-cod-hebr-5-1-72r.json").read_text(encoding="utf-8")
        self.assertGreaterEqual(bsb72_raw.count("⟦"), 40)

        # 2. Anti-normalization enforced on existing drafts (in line gt_text) + every plene/defective diff vs engines in review_pack
        or1467_gt_txt = "\n".join(
            ln["gt_text"] for ln in json.loads((eval_gt_dir / "bl-or-1467-58r.json").read_text(encoding="utf-8"))["lines"]
        )
        self.assertNotIn("דיי", or1467_gt_txt)
        self.assertGreaterEqual(or1467_gt_txt.count("ד[שם:יוי]"), 3)
        add15423_23_gt_txt = "\n".join(
            ln["gt_text"] for ln in json.loads((eval_gt_dir / "bl-add-15423-23r.json").read_text(encoding="utf-8"))["lines"]
        )
        self.assertNotIn("אחותם", add15423_23_gt_txt)
        self.assertIn("אחתם", add15423_23_gt_txt)
        add15283_30_gt_txt = "\n".join(
            ln["gt_text"] for ln in json.loads((eval_gt_dir / "bl-add-15283-30r.json").read_text(encoding="utf-8"))["lines"]
        )
        self.assertNotIn("שלוחה", add15283_30_gt_txt)
        self.assertIn("שלחה", add15283_30_gt_txt)

        # Every line with any plene/defective difference between draft_agent_gt and any engine MUST appear in review_pack.json
        for ep_file in sorted(preds_dir.glob("*.json")):
            fid = ep_file.stem
            gt_fp = eval_gt_dir / f"{fid}.json"
            rp_fp = packs_dir / fid / "review_pack.json"
            if not (gt_fp.is_file() and rp_fp.is_file()):
                continue
            gdoc = json.loads(gt_fp.read_text(encoding="utf-8"))
            epd = json.loads(ep_file.read_text(encoding="utf-8"))
            rpd = json.loads(rp_fp.read_text(encoding="utf-8"))
            reviewed_lids = {str(it["line_id"]) for it in rpd.get("items") or []}
            ep_by_lid = {
                str(ln.get("line_id") or f"L{int(ln.get('reading_order', idx)):03d}"): ln
                for idx, ln in enumerate(epd.get("lines") or [], start=1)
            }
            for idx, gln in enumerate(gdoc.get("lines") or [], start=1):
                lid = f"L{int(gln.get('reading_order', idx)):03d}"
                gt_txt = str(gln.get("gt_text") or "")
                cands = (ep_by_lid.get(lid) or {}).get("candidates") or {}
                for eng_txt in cands.values():
                    if ep.has_word_level_plene_defective_diff(gt_txt, str(eng_txt or "")):
                        self.assertIn(
                            lid,
                            reviewed_lids,
                            msg=f"Plene/defective diff in {fid}/{lid} was NOT surfaced as a review item!",
                        )

        # 3 & 4. Zero `next_line_start` text leak in ALL 27 review packs; blind next-line image crop present;
        #        ZERO numeric-width BSB IIIF URLs (all /full/0/default.jpg)
        bsb_numeric_re = re.compile(r"api\.digitale-sammlungen\.de/.+/\d+,/0/default\.jpg$")
        total_next_crops = 0
        for pf in sorted(packs_dir.glob("*/review_pack.json")):
            pack = json.loads(pf.read_text(encoding="utf-8"))
            for it in pack.get("items") or []:
                self.assertNotIn(
                    "next_line_start",
                    it,
                    msg=f"Draft text leak `next_line_start` found in {pf.parent.name}/{it['review_id']}",
                )
                if it.get("next_line_start_crop_url"):
                    total_next_crops += 1
                    self.assertIsNone(bsb_numeric_re.search(str(it["next_line_start_crop_url"])))
                self.assertIsNone(
                    bsb_numeric_re.search(str(it.get("crop_url") or "")),
                    msg=f"Numeric-width BSB IIIF URL would 301->502: {it.get('crop_url')}",
                )
        self.assertGreater(total_next_crops, 500)

        server_src = (ROOT / "server.ts").read_text(encoding="utf-8")
        self.assertIn("nextUrl.hostname.toLowerCase() !== parsed.hostname.toLowerCase()", server_src)

        # 5. All 9 new folios marked `layout_status: "estimated"` & skipped from Line F1 scoring
        estimated_ids = [
            "bsb-cod-hebr-342-50v",
            "bl-add-26955-30r",
            "bl-or-2525-72v",
            "ts-13j13-3",
            "bl-or-2525-62v",
            "ts-e1-1",
            "bl-or-2626-94r",
            "bl-or-2348-80r",
            "bl-add-15282-181r",
        ]
        for fid in estimated_ids:
            gdoc = json.loads((eval_gt_dir / f"{fid}.json").read_text(encoding="utf-8"))
            self.assertEqual(gdoc.get("layout_status"), "estimated", msg=f"{fid} missing layout_status='estimated'")
        val = ep.validate_manifest(self.manifest, self.provenance, references_dir=REFS_DIR)
        self.assertEqual(val["layout_polygons_audit"]["folios_with_line_polygons"], 0)
        self.assertEqual(val["layout_polygons_audit"]["folios_with_estimated_bboxes"], 9)
        est_eval = ep.evaluate_predictions(
            self.manifest,
            {
                "dialect": "canonical",
                "pages": [{
                    "folio_id": "bsb-cod-hebr-342-50v",
                    "layout_status": "estimated",
                    "gt_line_geoms": [[10, 10, 400, 40], [10, 50, 400, 80]],
                    "pred_line_geoms": [[10, 10, 400, 40], [10, 50, 400, 80]],
                    "lines": [{"gt_text": "אבג", "text": "אבג"}],
                }],
            },
            self.provenance,
            "BiblIA_01",
            seed=42,
            n_resamples=50,
        )
        self.assertIsNone(est_eval["folios"][0]["line_f1_iou05"])
        self.assertEqual(est_eval["folios"][0]["layout_eval_skipped_reason"], "layout_status_estimated")
        self.assertEqual(est_eval["overall_clean"]["layout"]["pages_with_layout"], 0)

        # 6. `import_and_recompute_agent_reviews` filters mixed ZIP strictly by filename + schema
        #    and requires DISTINCT `verified_by` (`hark_agent_r1` vs `hark_agent_r2`)
        bsb_pack = json.loads((packs_dir / "bsb-cod-hebr-5-1-72r" / "review_pack.json").read_text(encoding="utf-8"))
        it0 = bsb_pack["items"][0]
        dec_r1 = {
            "folio_id": "bsb-cod-hebr-5-1-72r",
            "verified_by": "hark_agent_r1",
            "decisions": [{
                "review_id": it0["review_id"],
                "line_id": it0["line_id"],
                "chosen_option_id": "custom_edit",
                "edited": True,
                "confidence": "high",
                "diplomatic_gt_text": "טקסט מאומת דו קריאה",
            }],
        }
        dec_r1_dup = {**dec_r1}  # SAME verified_by -> MUST NOT count as second independent reader!
        dec_r2 = {**dec_r1, "verified_by": "hark_agent_r2"}

        with tempfile.TemporaryDirectory(prefix="test_zip_filter_") as td:
            tdp = Path(td)
            z1 = tdp / "single_reader_noisy.zip"
            with zipfile.ZipFile(z1, "w") as zf:
                zf.writestr("for_antigravity/decisions/bsb-cod-hebr-5-1-72r_agent_decisions.json", json.dumps(dec_r1, ensure_ascii=False))
                zf.writestr("for_antigravity/decisions/bsb-cod-hebr-5-1-72r_dup_agent_decisions.json", json.dumps(dec_r1_dup, ensure_ascii=False))
                # 5 non-decision junk/summary/metadata files that MUST be skipped
                zf.writestr("for_antigravity/summary.json", json.dumps({"total": 581}))
                zf.writestr("for_antigravity/metrics_report.json", json.dumps({"cer": 0.04}))
                zf.writestr("for_antigravity/review_index.json", json.dumps({"folios": []}))
                zf.writestr("for_antigravity/decisions/index.json", json.dumps({"files": []}))
                zf.writestr("for_antigravity/decisions/bad_schema_agent_decisions.json", json.dumps({"folio_id": "x", "decisions": []}))

            rep1 = ep.import_and_recompute_agent_reviews(
                self.manifest,
                references_dir=REFS_DIR,
                keys_dir=ROOT / "benchmarks" / "review_keys",
                engine_preds_dir=preds_dir,
                agent_reviews_dir=tdp / "ar1",
                zip_path=z1,
            )
            self.assertEqual(rep1["imported_decision_files"], 2)
            self.assertEqual(rep1["skipped_non_decision_files_count"], 5)
            # Duplicate same `verified_by` -> 0 accepted, escalated to scholar!
            self.assertEqual(rep1["folios_with_two_independent_readers"], [])
            self.assertEqual(rep1["double_read_gate_summary"]["accepted_high_confidence_agreements"], 0)
            self.assertEqual(rep1["double_read_gate_summary"]["escalated_to_scholar_count"], 1)

            z2 = tdp / "two_readers.zip"
            with zipfile.ZipFile(z2, "w") as zf:
                zf.writestr("for_antigravity/decisions/r1/bsb-cod-hebr-5-1-72r_agent_decisions.json", json.dumps(dec_r1, ensure_ascii=False))
                zf.writestr("for_antigravity/decisions/r2/bsb-cod-hebr-5-1-72r_agent_decisions.json", json.dumps(dec_r2, ensure_ascii=False))
                zf.writestr("for_antigravity/audit_summary.json", json.dumps({"meta": True}))
            rep2 = ep.import_and_recompute_agent_reviews(
                self.manifest,
                references_dir=REFS_DIR,
                keys_dir=ROOT / "benchmarks" / "review_keys",
                engine_preds_dir=preds_dir,
                agent_reviews_dir=tdp / "ar2",
                zip_path=z2,
            )
            self.assertEqual(rep2["imported_decision_files"], 2)
            self.assertEqual(rep2["skipped_non_decision_files_count"], 1)
            self.assertEqual(rep2["folios_with_two_independent_readers"], ["bsb-cod-hebr-5-1-72r"])
            self.assertEqual(rep2["double_read_gate_summary"]["accepted_high_confidence_agreements"], 1)
            self.assertEqual(rep2["gt_status"], "draft_agent_gt")

        # 7. Stage 3 honest 3-tuple + manuscript-level LOMO calibration across ALL manifest (tradition, genre) groups
        gt_by_folio = {
            e["id"]: json.loads((REFS_DIR / e["gt_path"]).read_text(encoding="utf-8"))
            for e in self.manifest["entries"]
            if e.get("gt_path") and (REFS_DIR / e["gt_path"]).is_file()
        }
        suite = ep._score_engine_suite_against_gt(self.manifest, gt_by_folio, preds_dir, provenance=self.provenance)
        s3 = suite["stage3_consensus"]
        self.assertIn("lomo_out_of_sample", s3)
        self.assertGreaterEqual(len(s3["by_tradition_genre"]), 7)
        for tg, bucket in s3["by_tradition_genre"].items():
            self.assertGreater(bucket["total_gt_lines"], 0, msg=f"Empty GT lines in {tg}")
            self.assertGreater(bucket["total_gt_chars"], 0, msg=f"Empty GT chars in {tg}")
            if bucket["verified_chars"] == 0:
                self.assertIsNone(bucket["silent_error_rate"], msg=f"0 verified chars must report None SER in {tg}")
            if bucket["review_burden_pct"] is not None and bucket["review_burden_pct"] > 0.50:
                self.assertFalse(bucket["system_readable"])
                self.assertEqual(bucket["readability_status"], "unsupported_burden_over_50pct")

        # 8. ts-e1-1 excluded from MiDRASH_Gen_01 scoring (even if predictions exist), clean for BiblIA_01,
        #    and all 5 clean_holdout entries carry holdout_selection_provenance
        with tempfile.TemporaryDirectory(prefix="test_tse1_excl_") as td:
            ep_tmp = Path(td)
            ts_gt = gt_by_folio["ts-e1-1"]
            fake_ts_pred = {
                "folio_id": "ts-e1-1",
                "lines": [
                    {
                        "line_id": f"L{int(ln['reading_order']):03d}",
                        "candidates": {
                            "MiDRASH_Gen_01": "שגיאה מוחלטת לבדיקת החרגה",
                            "rediscover_codex_biblia_ft": ln["gt_text"],
                            "BiblIA_01": ln["gt_text"],
                        },
                    }
                    for ln in ts_gt["lines"]
                ],
            }
            (ep_tmp / "ts-e1-1.json").write_text(json.dumps(fake_ts_pred, ensure_ascii=False), encoding="utf-8")
            ts_suite = ep._score_engine_suite_against_gt(
                self.manifest, {"ts-e1-1": ts_gt}, ep_tmp, provenance=self.provenance
            )
            mid_excl_ids = [x["folio_id"] for x in ts_suite["models"]["MiDRASH_Gen_01"]["excluded_folios"]]
            self.assertIn("ts-e1-1", mid_excl_ids)
            self.assertEqual(ts_suite["models"]["MiDRASH_Gen_01"]["ref_chars"], 0)
            self.assertEqual(ts_suite["models"]["BiblIA_01"]["excluded_folios"], [])
            self.assertGreater(ts_suite["models"]["BiblIA_01"]["ref_chars"], 0)

        holdout_entries = [e for e in self.manifest["entries"] if e.get("split") == "clean_holdout"]
        self.assertEqual(len(holdout_entries), 5)
        for he in holdout_entries:
            hp = he.get("holdout_selection_provenance") or {}
            self.assertTrue(hp.get("selected_by"), msg=f"Missing selected_by on holdout {he['id']}")
            self.assertTrue(hp.get("selected_date"), msg=f"Missing selected_date on holdout {he['id']}")
            self.assertEqual(hp.get("selection_timing"), "pre_run_before_holdout_eval")
        self.assertIn("holdout_governance", self.manifest)
        self.assertFalse(self.manifest["holdout_governance"]["holdout_evaluated_yet"])

    def test_24_da09c82_audit_all_5_fixes(self) -> None:
        """
        Comprehensive enforcement of all 5 scientific-rigor fixes from the da09c82 audit:
        1. Honest holdout dates & commit provenance: zero fabricated dates earlier than
           project start 2026-12-27; real commit 6e66fc3 (2026-12-31) and explicit
           `independent_selection: false` (agent-selected, NOT independent).
        2. Manuscript-level Leave-One-Manuscript-Out (LOMO) Stage 3 calibration with
           zero manuscript overlap, mandatory 3-tuple `(silent_error_rate, flag_recall,
           review_burden_pct)` in every bucket, `silent_error_rate=None` when
           `verified_chars == 0`, and explicit `unsupported_burden_over_50pct` whenever
           `review_burden_pct > 50%`.
        3. Canonical `genre` synced across ALL 27 `eval_gt/*.json` files & manifest;
           `ashkenazi::non_biblical` (BSB 5(1) 72r) and `italian::non_biblical`
           (BSB 342 50v + BL Add 26955 30r) present with real non-zero GT chars;
           FAIL if any `(tradition, genre)` group is empty!
        4. `import_and_recompute_agent_reviews` accepts `*_r2_decisions.json`, infers
           `hark_agent_r2` when `verified_by` is omitted, and pairs sequential Round 1 +
           Round 2 imports saved in the same `agent_reviews_dir` into `agent_double_read`.
        5. `build_stage6_finetune_corpus()` admits ONLY human-scholar verified or
           independent `agent_double_read` approved lines, and ALWAYS hard-rejects
           100% of `clean_holdout` folios (even if artificially verified).
        """
        import copy
        import re
        import tempfile
        import zipfile

        eval_gt_dir = REFS_DIR / "eval_gt"
        packs_dir = ROOT / "benchmarks" / "review_packs"
        preds_dir = ROOT / "benchmarks" / "engine_predictions"

        # 1. Zero fabricated dates (< 2026-12-27) in clean_eval_manifest.json + real 6e66fc3 / 2026-12-31 provenance
        manifest_raw = (REFS_DIR / "clean_eval_manifest.json").read_text(encoding="utf-8")
        iso_dates = re.findall(r"\b202\d-\d{2}-\d{2}\b", manifest_raw)
        self.assertGreater(len(iso_dates), 0)
        for d in iso_dates:
            self.assertGreaterEqual(
                d,
                "2026-12-27",
                msg=f"Fabricated date earlier than project start 2026-12-27 found in manifest: {d}",
            )
        hg = self.manifest["holdout_governance"]
        self.assertEqual(hg["project_start_date"], "2026-12-27")
        self.assertEqual(hg["holdout_added_date"], "2026-12-31")
        self.assertEqual(hg["holdout_added_commit"], "6e66fc3")
        self.assertFalse(hg["independent_selection"])
        self.assertIn("agent", hg["selected_by"].lower())
        for he in [e for e in self.manifest["entries"] if e.get("split") == "clean_holdout"]:
            hp = he["holdout_selection_provenance"]
            self.assertFalse(hp["independent_selection"])
            self.assertEqual(hp["added_in_commit"], "6e66fc3")
            self.assertEqual(hp["selected_date"], "2026-12-31")
            self.assertEqual(hp["drafted_date"], "2026-12-31")
            self.assertEqual(hp["project_start_date"], "2026-12-27")

        # 2. Manuscript-level LOMO Stage 3 calibration: zero overlap + 3-tuple + >50% unsupported status
        gt_by_folio = {
            e["id"]: json.loads((REFS_DIR / e["gt_path"]).read_text(encoding="utf-8"))
            for e in self.manifest["entries"]
            if e.get("gt_path") and (REFS_DIR / e["gt_path"]).is_file()
        }
        lomo = ep.evaluate_stage3_lomo_manuscript_split(
            self.manifest, gt_by_folio, preds_dir, provenance=self.provenance
        )
        self.assertEqual(lomo["calibration_method"], "leave_one_manuscript_out_zero_line_splitting")
        self.assertTrue(lomo["zero_manuscript_overlap_verified"])
        self.assertGreaterEqual(lomo["evaluated_manuscripts_count"], 11)
        for fold in lomo["per_manuscript_folds"]:
            self.assertTrue(fold["zero_manuscript_overlap"])
            self.assertNotIn(fold["evaluated_manuscript"], fold["calibration_manuscripts"])
            self.assertIn("silent_error_rate", fold["metrics"])
            self.assertIn("flag_recall", fold["metrics"])
            self.assertIn("review_burden_pct", fold["metrics"])

        # Every bucket MUST carry 3-tuple and explicit unsupported status when burden > 50%
        for tg, b in lomo["by_tradition_genre"].items():
            for req_key in (
                "silent_error_rate",
                "flag_recall",
                "review_burden_pct",
                "total_gt_lines",
                "total_gt_chars",
                "system_readable",
                "readability_status",
                "readability_note_he",
            ):
                self.assertIn(req_key, b, msg=f"Missing {req_key} in LOMO bucket {tg}")
            self.assertGreater(b["total_gt_lines"], 0, msg=f"Empty group {tg} in LOMO")
            self.assertGreater(b["total_gt_chars"], 0, msg=f"Zero GT chars in {tg} in LOMO")
            if b["verified_chars"] == 0:
                self.assertIsNone(b["silent_error_rate"], msg=f"0 verified chars must NOT report 0.0 SER in {tg}")
            if b["review_burden_pct"] is not None and b["review_burden_pct"] > 0.50:
                self.assertFalse(b["system_readable"])
                self.assertEqual(b["readability_status"], "unsupported_burden_over_50pct")
                self.assertIn("50%", b["readability_note_he"])

        # Specifically verify ashkenazi::non_biblical (BSB 5(1) 72r: 93 scored + 33 agent_uncertain excluded = 126)
        ash_nb = lomo["by_tradition_genre"]["ashkenazi::non_biblical"]
        self.assertEqual(ash_nb["total_gt_lines"] + ash_nb["excluded_uncertain_lines"], 126)
        self.assertEqual(ash_nb["total_gt_lines"], 93)
        self.assertEqual(ash_nb["excluded_uncertain_lines"], 33)
        self.assertGreater(ash_nb["total_gt_chars"] + ash_nb["excluded_uncertain_chars"], 2000)
        self.assertFalse(ash_nb["system_readable"])
        self.assertEqual(ash_nb["readability_status"], "unsupported_burden_over_50pct")

        ita_nb = lomo["by_tradition_genre"]["italian::non_biblical"]
        self.assertEqual(ita_nb["total_gt_lines"], 39)
        self.assertGreater(ita_nb["total_gt_chars"], 500)
        self.assertGreater(ita_nb["total_pred_chars"], 1000)
        self.assertIn(ita_nb["readability_status"], ("readable", "unsupported_burden_over_50pct"))

        # 3. Genre labels synced across ALL 27 GT files & empty-group failure enforcement
        val = ep.validate_manifest(self.manifest, self.provenance, references_dir=REFS_DIR)
        self.assertTrue(val["valid"])
        self.assertEqual(val["gt_genre_mismatches"], [])
        self.assertEqual(val["empty_tradition_genre_groups"], [])
        for tg, st in val["by_tradition_genre"].items():
            self.assertGreater(st["total_gt_lines"], 0, msg=f"Empty group {tg} in validate_manifest")
            self.assertGreater(st["total_gt_chars"], 0, msg=f"Zero GT chars in {tg} in validate_manifest")
        for e in self.manifest["entries"]:
            if not e.get("gt_path"):
                continue
            gdoc = json.loads((REFS_DIR / e["gt_path"]).read_text(encoding="utf-8"))
            self.assertIn(gdoc.get("genre"), ("biblical", "non_biblical"), msg=f"Bad genre in {e['id']}")
            self.assertEqual(gdoc.get("genre"), e["genre"], msg=f"Genre mismatch in {e['id']}")

        # Negative test: injecting an empty (tradition, genre) group MUST fail validate_manifest()
        bad_manifest = copy.deepcopy(self.manifest)
        bad_manifest["entries"].append({
            "id": "synthetic-empty-sephardi-nb",
            "manuscript_id": "SYNTH_EMPTY_MS",
            "tradition": "sephardi",
            "genre": "non_biblical",
            "split": "clean_eval",
            "expected_lines": 10,
            "verified_gt_lines": 0,
            "gt_path": None,
        })
        bad_val = ep.validate_manifest(bad_manifest, self.provenance, references_dir=REFS_DIR)
        self.assertFalse(bad_val["valid"])
        self.assertIn("sephardi::non_biblical", bad_val["empty_tradition_genre_groups"])

        # 4. `import_and_recompute_agent_reviews` accepts `*_r2_decisions.json` & pairs sequential r1 + r2 imports
        self.assertTrue(ep._is_valid_agent_decision_filename(Path("bsb-cod-hebr-5-1-72r_r2_decisions.json")))
        self.assertTrue(ep._is_valid_agent_decision_filename(Path("r2/bl-or-1467-58r_r2_decisions.json")))
        bsb_pack = json.loads((packs_dir / "bsb-cod-hebr-5-1-72r" / "review_pack.json").read_text(encoding="utf-8"))
        it0 = bsb_pack["items"][0]
        dec_r1 = {
            "folio_id": "bsb-cod-hebr-5-1-72r",
            "verified_by": "hark_agent_r1",
            "decisions": [{
                "review_id": it0["review_id"],
                "line_id": it0["line_id"],
                "chosen_option_id": "custom_edit",
                "edited": True,
                "confidence": "high",
                "diplomatic_gt_text": "קריאה כפולה מאושרת",
            }],
        }
        # Omit `verified_by` in r2 file to test automatic filename inference (`*_r2_decisions.json` -> `hark_agent_r2`)
        dec_r2_no_field = {
            "folio_id": "bsb-cod-hebr-5-1-72r",
            "decisions": [{
                "review_id": it0["review_id"],
                "line_id": it0["line_id"],
                "chosen_option_id": "custom_edit",
                "edited": True,
                "confidence": 0.97,
                "diplomatic_gt_text": "קריאה כפולה מאושרת",
            }],
        }
        with tempfile.TemporaryDirectory(prefix="test_r2_seq_") as td:
            tdp = Path(td)
            ar_dir = tdp / "agent_reviews"
            z_r1 = tdp / "round1.zip"
            z_r2 = tdp / "round2.zip"
            with zipfile.ZipFile(z_r1, "w") as zf:
                zf.writestr("decisions/bsb-cod-hebr-5-1-72r_agent_decisions.json", json.dumps(dec_r1, ensure_ascii=False))
            with zipfile.ZipFile(z_r2, "w") as zf:
                zf.writestr("bsb-cod-hebr-5-1-72r_r2_decisions.json", json.dumps(dec_r2_no_field, ensure_ascii=False))

            rep_r1 = ep.import_and_recompute_agent_reviews(
                self.manifest,
                references_dir=REFS_DIR,
                keys_dir=ROOT / "benchmarks" / "review_keys",
                engine_preds_dir=preds_dir,
                agent_reviews_dir=ar_dir,
                zip_path=z_r1,
            )
            self.assertEqual(rep_r1["double_read_gate_summary"]["accepted_high_confidence_agreements"], 0)
            self.assertEqual(rep_r1["folios_with_two_independent_readers"], [])

            out_md = tdp / "recomputed_r2.md"
            rep_r2 = ep.import_and_recompute_agent_reviews(
                self.manifest,
                references_dir=REFS_DIR,
                keys_dir=ROOT / "benchmarks" / "review_keys",
                engine_preds_dir=preds_dir,
                agent_reviews_dir=ar_dir,
                zip_path=z_r2,
                out_md=out_md,
            )
            self.assertEqual(rep_r2["imported_decision_files"], 1)
            self.assertEqual(rep_r2["total_stored_decision_files"], 2)
            self.assertEqual(rep_r2["distinct_reviewers_detected"], ["hark_agent_r1", "hark_agent_r2"])
            self.assertEqual(rep_r2["folios_with_two_independent_readers"], ["bsb-cod-hebr-5-1-72r"])
            self.assertEqual(rep_r2["double_read_gate_summary"]["accepted_high_confidence_agreements"], 1)
            self.assertEqual(rep_r2["gt_status"], "draft_agent_gt")
            md_txt = out_md.read_text(encoding="utf-8")
            self.assertIn("Leave-One-Manuscript-Out", md_txt)
            self.assertIn("עומס ביקורת מעל 50%", md_txt)
            self.assertIn("italian::non_biblical", md_txt)

        # 5. Stage 6 fine-tuning corpus gate: ONLY double-read or human-verified lines, ZERO holdout leakage
        unapproved_overrides = {}
        for fid_k, gdoc_k in gt_by_folio.items():
            clean_g = copy.deepcopy(gdoc_k)
            clean_g["gt_status"] = "draft_agent_gt"
            for ln_k in clean_g.get("lines") or []:
                ln_k.pop("double_read_approved", None)
                ln_k.pop("double_read_reviewers", None)
            unapproved_overrides[fid_k] = clean_g

        s6_unapproved = ep.build_stage6_finetune_corpus(self.manifest, REFS_DIR, gt_overrides=unapproved_overrides)
        self.assertFalse(s6_unapproved["ready_for_stage6"])
        self.assertEqual(s6_unapproved["admitted_lines_count"], 0)
        self.assertEqual(len(s6_unapproved["rejected_holdout_folios"]), 5)

        # Simulate: 1 non-holdout double-read line (via merge_agent_double_read) + 1 human-verified non-holdout folio
        # + 1 artificially human-verified clean_holdout folio (MUST STILL BE REJECTED!)
        bsb_gt = copy.deepcopy(unapproved_overrides["bsb-cod-hebr-5-1-72r"])
        bsb_key = json.loads((ROOT / "benchmarks" / "review_keys" / "bsb-cod-hebr-5-1-72r_blinding_key.json").read_text(encoding="utf-8"))
        merged_dr = ep.merge_agent_double_read(
            bsb_gt,
            dec_r1,
            second_decisions_doc={**dec_r2_no_field, "verified_by": "hark_agent_r2"},
            blinding_key=bsb_key,
        )
        human_ok_folio = copy.deepcopy(unapproved_overrides["vat-ebr-30-50v"])
        human_ok_folio["gt_status"] = "verified_diplomatic_gt"
        human_ok_folio["verified_by"] = "Prof. D. Scholar"

        fake_verified_holdout = copy.deepcopy(unapproved_overrides["bl-add-15282-181r"])
        fake_verified_holdout["gt_status"] = "verified_diplomatic_gt"
        fake_verified_holdout["verified_by"] = "Prof. D. Scholar"

        mixed_overrides = {
            **unapproved_overrides,
            "bsb-cod-hebr-5-1-72r": merged_dr,
            "vat-ebr-30-50v": human_ok_folio,
            "bl-add-15282-181r": fake_verified_holdout,
        }
        s6_mixed = ep.build_stage6_finetune_corpus(
            self.manifest,
            REFS_DIR,
            gt_overrides=mixed_overrides,
        )
        self.assertTrue(s6_mixed["ready_for_stage6"])
        self.assertEqual(s6_mixed["admitted_by_source"]["agent_double_read"], 1)
        self.assertEqual(s6_mixed["admitted_by_source"]["human_scholar"], len(human_ok_folio["lines"]))
        self.assertEqual(s6_mixed["admitted_lines_count"], 1 + len(human_ok_folio["lines"]))
        admitted_fids = {ln["folio_id"] for ln in s6_mixed["admitted_lines"]}
        self.assertEqual(admitted_fids, {"bsb-cod-hebr-5-1-72r", "vat-ebr-30-50v"})
        self.assertNotIn("bl-add-15282-181r", admitted_fids)
        for he in [e["id"] for e in self.manifest["entries"] if e.get("split") == "clean_holdout"]:
            self.assertNotIn(he, admitted_fids)

    def test_25_r1_r2_double_read_scholar_185_and_bsb342_engines(self) -> None:
        """
        Verify Hark R1+R2 blind double-read integration, 185-item blind scholar pack,
        and real 3-engine HTR predictions on BSB Cod.hebr.342 50v:
        1. `benchmarks/agent_reviews/` has 18 R1 files in `decisions/`, 18 R2 files in `decisions_r2/`,
           and `r1_r2_disagreements.json`.
        2. Recomputed comparison report records 36 decision files, 2 readers
           (`hark_agent_r2`, `hark_agent_review`), 26 approved lines, 185 escalated to scholar,
           and `gt_status == "draft_agent_gt"` across the report and ALL 27 GT files.
        3. `build_stage6_finetune_corpus()` admits exactly 26 `agent_double_read` lines (0 holdout).
        4. `benchmarks/scholar_review_pack/` contains ONLY the 185 unapproved blind items across 16 folios
           (both per-folio and `all_185_review_pack.json`), with ZERO agent decisions, agent notes,
           reader IDs, blinding keys, `next_line_start` text, or diplomatic bracket leaks.
        5. `benchmarks/engine_predictions/bsb-cod-hebr-342-50v.json` contains real 3-engine predictions
           (`MiDRASH_Gen_01`, `rediscover_codex_biblia_ft`, `BiblIA_01`) for all 23 lines and `/full/` URLs.
        """
        import re

        ar_root = ROOT / "benchmarks" / "agent_reviews"
        self.assertEqual(len(list((ar_root / "decisions").glob("*.json"))), 18)
        self.assertEqual(len(list((ar_root / "decisions_r2").glob("*.json"))), 18)
        self.assertTrue((ar_root / "r1_r2_disagreements.json").is_file())

        comp = json.loads(
            (ROOT / "benchmarks" / "results" / "agent_review_recomputed_comparison.json").read_text(encoding="utf-8")
        )
        self.assertEqual(comp["imported_decision_files"], 52)
        self.assertEqual(comp["total_stored_decision_files"], 52)
        self.assertEqual(
            comp["distinct_reviewers_detected"],
            ["hark_agent_r2", "hark_agent_r3_adjudicator", "hark_agent_review"],
        )
        self.assertEqual(comp["gt_status"], "draft_agent_gt")
        self.assertEqual(comp["line_status_breakdown"]["agent_majority"], 143)
        self.assertEqual(comp["line_status_breakdown"]["agent_uncertain"], 68)
        self.assertEqual(comp["line_status_breakdown"]["unreviewed_draft"], 841)
        self.assertEqual(comp["line_status_breakdown"]["total_gt_lines"], 1052)

        eval_gt_dir = REFS_DIR / "eval_gt"
        gt_approved_count = 0
        for gf in sorted(eval_gt_dir.glob("*.json")):
            gdoc = json.loads(gf.read_text(encoding="utf-8"))
            self.assertEqual(gdoc.get("gt_status"), "draft_agent_gt", msg=f"{gf.name} must remain draft_agent_gt")
            gt_approved_count += sum(1 for ln in gdoc.get("lines") or [] if ln.get("double_read_approved") is True)
        self.assertEqual(gt_approved_count, 143)

        # Stage 6 corpus admits ONLY the 143 non-holdout agent_majority lines and ZERO uncertain / holdout lines
        s6_real = ep.build_stage6_finetune_corpus(self.manifest, REFS_DIR)
        self.assertTrue(s6_real["ready_for_stage6"])
        self.assertEqual(s6_real["admitted_lines_count"], 143)
        self.assertEqual(s6_real["admitted_by_source"]["agent_double_read"], 143)
        self.assertEqual(s6_real["admitted_by_source"]["human_scholar"], 0)
        self.assertEqual(len(s6_real["rejected_holdout_folios"]), 5)
        holdout_ids = {e["id"] for e in self.manifest["entries"] if e.get("split") == "clean_holdout"}
        for ln in s6_real["admitted_lines"]:
            self.assertNotIn(ln["folio_id"], holdout_ids)

        # Blind 185-item scholar escalation review pack
        sr_root = ROOT / "benchmarks" / "scholar_review_pack"
        sr_idx = json.loads((sr_root / "review_index.json").read_text(encoding="utf-8"))
        sr_all = json.loads((sr_root / "all_185_review_pack.json").read_text(encoding="utf-8"))
        self.assertTrue(sr_idx["blinded"])
        self.assertTrue(sr_idx["agent_decisions_excluded"])
        self.assertFalse(sr_idx["source_labels_exposed"])
        self.assertEqual(sr_idx["total_review_items"], 185)
        self.assertEqual(sr_idx["approved_items_excluded"], 26)
        self.assertEqual(len(sr_all["items"]), 185)
        per_folio_total = sum(
            len(json.loads(p.read_text(encoding="utf-8"))["items"])
            for p in sorted(sr_root.glob("*/review_pack.json"))
        )
        self.assertEqual(per_folio_total, 185)
        self.assertTrue((sr_root / "index.html").is_file())
        self.assertTrue((sr_root / "all_185_review_disagreements.html").is_file())

        forbidden_markers = (
            "hark_agent", "read_a", "read_b", "confidence_a", "confidence_b",
            "double_read_disagreement", "low_or_uncertain_confidence", "single_read_only",
            "option_sources", "blinding_key", "MiDRASH_Gen_01", "rediscover_codex_biblia_ft",
            "BiblIA_01", "draft_agent_gt", "⟦", "⟧", "[שם:",
        )
        for jf in [sr_root / "all_185_review_pack.json", *sorted(sr_root.glob("*/review_pack.json"))]:
            doc = json.loads(jf.read_text(encoding="utf-8"))
            items_blob = json.dumps(doc["items"], ensure_ascii=False)
            for marker in forbidden_markers:
                self.assertNotIn(marker, items_blob, msg=f"Blindness leak {marker!r} inside {jf}")
            for it in doc["items"]:
                for bad_key in ("next_line_start", "read_a", "read_b", "reason", "verified_by", "note", "agent_decisions"):
                    self.assertNotIn(bad_key, it, msg=f"Forbidden key {bad_key!r} inside {jf}")

        # Real 3-engine predictions for BSB Cod.hebr.342 50v
        bsb342_ep_path = ROOT / "benchmarks" / "engine_predictions" / "bsb-cod-hebr-342-50v.json"
        self.assertTrue(bsb342_ep_path.is_file())
        bsb342_ep = json.loads(bsb342_ep_path.read_text(encoding="utf-8"))
        self.assertEqual(bsb342_ep["folio_id"], "bsb-cod-hebr-342-50v")
        self.assertEqual(
            bsb342_ep["recognition_models"],
            ["MiDRASH_Gen_01", "rediscover_codex_biblia_ft", "BiblIA_01"],
        )
        self.assertEqual(len(bsb342_ep["lines"]), 23)
        self.assertEqual(bsb342_ep["matched_lines"], 23)
        bsb_numeric_re = re.compile(r"api\.digitale-sammlungen\.de/.+/\d+,/0/default\.jpg$")
        for ln in bsb342_ep["lines"]:
            cands = ln.get("candidates") or {}
            for m in ("MiDRASH_Gen_01", "rediscover_codex_biblia_ft", "BiblIA_01"):
                self.assertTrue(bool(str(cands.get(m) or "").strip()), msg=f"Empty {m} on {ln['line_id']}")
            self.assertIsNone(bsb_numeric_re.search(str(ln.get("crop_url") or "")))
        # Italian non-biblical bucket now has real predicted chars (> 1000) in LOMO summary
        it_nb = comp["side_by_side"]["revised_draft_gt_after_double_read"]["stage3_consensus"]["lomo_out_of_sample"]["by_tradition_genre"]["italian::non_biblical"]
        self.assertGreater(it_nb["total_pred_chars"], 1000)

    def test_26_r3_three_agent_adjudication_and_fixes(self) -> None:
        """
        Verify all 7 Hark R3 adjudicator requirements:
        1. `decisions_r3/` has 16 folio files, 187 decisions, `verified_by == "hark_agent_r3_adjudicator"`,
           and no uploaded review JSON remains in `public/assets/aistudio/` (which is in `.gitignore`).
        2. Cross-reference by `(folio_id, line_id)` produces exact 3-agent breakdown
           (143 `agent_majority`, 68 `agent_uncertain`, 841 `unreviewed_draft`) with `gt_status == "draft_agent_gt"`.
        3. `agent_uncertain` (68 lines) are strictly excluded from Stage 3 LOMO numerator & denominator.
        4. `bsb-cod-hebr-5-1-72r` L110 crop bug is fixed (y≈3375..3506, NOT 2978) across
           `engine_predictions`, `review_packs`, and `scholar_review_pack`, with monotonic Column 3.
        5. Divine Name tags are unified per manuscript (`Or 2211 -> [שם:ייי]`, `Vat 30 -> [שם:יי]`,
           `Or 1467 -> [שם:יוי]`, `BSB 2 98r L055 -> [שם:משולש]`), and `[שם:יוי]` is in `TRANSCRIPTION_CONVENTIONS.md`.
        6. `classify_reviewer_role` classifies `hark_agent_*` as `"agent"` (`scholar_custom_edits == 0`,
           `agent_custom_edits > 0`), and cumulative changes vs original pre-review draft are non-zero.
        7. Report header states the exact 3-agent / non-independent holdout caveat.
        """
        import re

        # 1. R3 unpacked files & public/assets/aistudio cleanup + .gitignore
        r3_dir = ROOT / "benchmarks" / "agent_reviews" / "decisions_r3"
        r3_files = sorted(r3_dir.glob("*_r3_decisions.json"))
        self.assertEqual(len(r3_files), 16)
        r3_total = 0
        for rf in r3_files:
            rdoc = json.loads(rf.read_text(encoding="utf-8"))
            self.assertEqual(rdoc.get("verified_by"), "hark_agent_r3_adjudicator")
            r3_total += len(rdoc.get("decisions") or [])
        self.assertEqual(r3_total, 187)

        pub_ai = ROOT / "public" / "assets" / "aistudio"
        if pub_ai.exists():
            self.assertEqual(list(pub_ai.glob("*.json")), [])
        gitignore_txt = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("public/assets/aistudio/", gitignore_txt)

        # 2 & 6. Agent role classification, zero scholar_custom_edits, cumulative diffs, report header
        for rid in ("hark_agent_review", "hark_agent_r2", "hark_agent_r3_adjudicator"):
            self.assertEqual(ep.classify_reviewer_role(rid), "agent")

        comp = json.loads(
            (ROOT / "benchmarks" / "results" / "agent_review_recomputed_comparison.json").read_text(encoding="utf-8")
        )
        comp_md = (ROOT / "benchmarks" / "results" / "agent_review_recomputed_comparison.md").read_text(encoding="utf-8")
        self.assertIn("אמת מידה של שלושה קוראים סוכנים, ללא אימות חוקר; ה-holdout נבחר על ידי סוכן ואינו עצמאי", comp_md)
        self.assertEqual(comp["double_read_gate_summary"]["scholar_custom_edits"], 0)
        self.assertGreater(comp["double_read_gate_summary"]["agent_custom_edits"], 0)
        self.assertGreaterEqual(comp["double_read_gate_summary"]["cumulative_changed_lines_vs_original_draft"], 40)
        self.assertGreaterEqual(comp["double_read_gate_summary"]["cumulative_changed_chars_vs_original_draft"], 59)

        # 3. Stage 3 LOMO strictly excludes all 68 agent_uncertain lines overall AND per fold
        lomo = comp["side_by_side"]["revised_draft_gt_after_double_read"]["stage3_consensus"]["lomo_out_of_sample"]
        self.assertEqual(lomo["excluded_uncertain_lines"], 68)
        self.assertEqual(lomo["total_gt_lines"], 1052 - 68)
        fold_excl_sum = sum(f["metrics"]["excluded_uncertain_lines"] for f in lomo["per_manuscript_folds"])
        self.assertEqual(fold_excl_sum, 68)

        # 4. BSB 5(1) 72r L110 crop fix + Column 3 monotonicity
        ep72 = json.loads((ROOT / "benchmarks" / "engine_predictions" / "bsb-cod-hebr-5-1-72r.json").read_text(encoding="utf-8"))
        col3 = [ln for ln in ep72["lines"] if ln.get("column") == 3]
        self.assertEqual(len(col3), 43)
        for a, b in zip(col3, col3[1:]):
            self.assertGreater(b["bbox"][1], a["bbox"][1], msg=f"Non-monotonic Col 3: {a['line_id']} -> {b['line_id']}")
        l110 = next(ln for ln in ep72["lines"] if ln["line_id"] == "L110")
        self.assertGreaterEqual(l110["bbox"][1], 3350)
        self.assertLessEqual(l110["bbox"][1], 3450)
        self.assertIn("305,3230,955,422/full/0/default.jpg", l110["crop_url"])

        for pack_path in (
            ROOT / "benchmarks" / "review_packs" / "bsb-cod-hebr-5-1-72r" / "review_pack.json",
            ROOT / "benchmarks" / "scholar_review_pack" / "bsb-cod-hebr-5-1-72r" / "review_pack.json",
            ROOT / "benchmarks" / "scholar_review_pack" / "all_185_review_pack.json",
        ):
            pdoc = json.loads(pack_path.read_text(encoding="utf-8"))
            it110 = next(
                it for it in pdoc["items"]
                if it.get("folio_id") == "bsb-cod-hebr-5-1-72r" and it.get("line_id") == "L110"
            )
            self.assertIn("305,3230,955,422/full/0/default.jpg", it110["crop_url"])
            self.assertNotIn("2922", it110["crop_url"])

        # 5. Per-manuscript Divine Name unification + [שם:יוי] in TRANSCRIPTION_CONVENTIONS.md
        def _divine_tags(fid: str) -> set:
            gdoc = json.loads((REFS_DIR / "eval_gt" / f"{fid}.json").read_text(encoding="utf-8"))
            return set(re.findall(r"\[שם:[^\]]+\]", "\n".join(l["gt_text"] for l in gdoc["lines"])))

        self.assertEqual(_divine_tags("bl-or-2211-148r"), {"[שם:ייי]"})
        self.assertEqual(_divine_tags("bl-or-2211-149r"), {"[שם:ייי]"})
        self.assertEqual(_divine_tags("vat-ebr-30-50v"), {"[שם:יי]"})
        self.assertEqual(_divine_tags("bl-or-1467-58r"), {"[שם:יוי]"})
        gt98 = json.loads((REFS_DIR / "eval_gt" / "bsb-cod-hebr-2-98r.json").read_text(encoding="utf-8"))
        l055 = next(l for l in gt98["lines"] if l["reading_order"] == 55)
        self.assertIn("[שם:משולש]", l055["gt_text"])
        conv_txt = (REFS_DIR / "TRANSCRIPTION_CONVENTIONS.md").read_text(encoding="utf-8")
        self.assertIn("[שם:יוי]", conv_txt)


if __name__ == "__main__":
    unittest.main()




