#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CI Unit & Regression Test Suite for manuscripts-genizah v3.5.
Verifies all v3.3 + v3.4 + v3.5 accuracy-first & Judeo-Arabic/Oriental-Karaite upgrades
without requiring Kraken or internet access:
  1. SKILL.md contains zero hardcoded Windows/local paths AND preserves all v3.2 + v3.4 + v3.5 protocols.
  2. run_htr.py exposes `geniza` (MiDRASH_Gen_01, Zenodo 17931017), `sofer_mahir` segmentation
     models (CC-BY-NC-SA-4.0), `batch-transcribe`, `align-glosses`, and `route-model`.
  3. ALTO-XML confidence + pixel bbox parsing and automatic gloss-to-main-line alignment.
  4. Confidence-gated & paleography-aware HTR <-> Vision consensus (catches ב/כ, ד/ר traps
     while still suppressing random low-conf cursive noise).
  5. export-ketos-gt filters uncertain lines ([?]/[...]).
  6. scribe_anchor.py v3.3 add-glyph & confusion_pairs using a REAL valid PNG (passes WITH Pillow!).
  7. disambiguate_word.py expands bracket patterns like `ו[בכ]ת[דר]`.
  8. enhance_manuscript.py syntax + (when Pillow is installed) verifies `--word-quad`, `--pca`,
     `--crop-boxes`, `--channels`, `--margins`, `--clahe`, `--sauvola`, `--lines`, AND v3.5
     `--ink-mode bled` (no Sauvola, best bled channel, dark top caption trim, catchword detection).
  9. Conservative accuracy-first triage (`pre-finetune` never skips Vision; exports `word_quad` targets).
 10. Greedy 27-letter Active-Learning `ketos` GT selector maximizes alphabet coverage.
 11. Multi-folio Scribal Hand-Shift detector catches Hand A -> Hand B transitions.
 12. Arabic-to-Judeo-Arabic scientific edition transliteration & abridgment witness alignment
     (al-Qirqisani *Kitab al-Anwar* sample).
 13. OPenn TEI master/ full-res prioritization (4584x6076 over 1358 web), web->master URL upgrade,
     and pure-stdlib `< 2500px` low-resolution guard.
 14. Automatic tradition/language HTR routing (`oriental-karaite`/`yemenite`/`judeo-arabic` -> `geniza`).
 15. Judeo-Arabic lexicon + proclitic stripping (`ואלבתאב` -> `ואלכתאב`) + Arabic `--edition-file`.
"""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILL_DIR = ROOT / ".agents" / "skills" / "manuscripts-genizah"
SCRIPTS = SKILL_DIR / "scripts"

sys.path.insert(0, str(SCRIPTS))
import edition_witness as ew  # noqa: E402
import fetch_iiif as fi  # noqa: E402
import run_htr  # noqa: E402
import triage_manuscript as tm  # noqa: E402
import verify_htr_consensus as vhc  # noqa: E402


def _make_valid_png_bytes(width: int = 16, height: int = 16, rgb: tuple[int, int, int] = (45, 35, 28)) -> bytes:
    """Builds a 100% spec-compliant RGB PNG in pure Python stdlib (passes PIL.Image.open!)."""
    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    raw_rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw_rows))
        + chunk(b"IEND", b"")
    )


class TestManuscriptsV35(unittest.TestCase):
    def test_01_skill_md_paths_and_restored_protocols(self) -> None:
        text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
        self.assertNotIn("C:\\Users\\", text, "Hardcoded Windows user path must be removed from SKILL.md")
        for required in (
            "expand_abbreviations.py",
            "verify_htr_consensus.py",
            "triage_manuscript.py",
            "edition_witness.py",
            "fetch_iiif.py",
            "OPenn",
            "--ink-mode bled",
            "judeo_arabic_lexicon.json",
            "route-model",
            "batch-transcribe",
            "align-glosses",
            "--pca",
            "--crop-boxes",
            "prune",
            "קריאה מקבילית",
            "מרובי דפים",
            "דפדפן",
            "CC-BY-NC-SA-4.0",
        ):
            self.assertIn(required, text, f"SKILL.md missing required protocol/reference: {required}")

    def test_02_run_htr_models_geniza_and_sofer_mahir(self) -> None:
        self.assertIn("geniza", run_htr.VERIFIED_MODELS)
        geniza = run_htr.VERIFIED_MODELS["geniza"]
        self.assertEqual(geniza["record_id"], "17931017")
        self.assertEqual(geniza["filename"], "MiDRASH_Gen_01.mlmodel")
        self.assertIn("CC-BY-NC-SA-4.0", geniza["license"])

        self.assertIn("sofer-mahir", run_htr.VERIFIED_SEG_MODELS)
        sm = run_htr.VERIFIED_SEG_MODELS["sofer-mahir"]
        self.assertEqual(sm["filename"], "SoferMahirCleanFL06Eb_83_tl.mlmodel")
        self.assertIn("CC-BY-NC-SA-4.0", sm["license"])

        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / "run_htr.py"), "list-models"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        self.assertIn("MiDRASH_Gen_01.mlmodel", proc.stdout)
        self.assertIn("SoferMahirCleanFL06Eb_83_tl.mlmodel", proc.stdout)

    def test_03_alto_xml_confidence_bbox_and_gloss_alignment(self) -> None:
        sample_alto = """<?xml version="1.0" encoding="UTF-8"?>
        <alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
          <Tags>
            <OtherTag ID="BT1" LABEL="Main"/>
            <OtherTag ID="BT2" LABEL="Margin"/>
            <OtherTag ID="LT3" LABEL="Correction"/>
          </Tags>
          <Layout><Page ID="P1">
            <PrintSpace>
              <TextBlock ID="B1" TAGREFS="BT1">
                <TextLine ID="L1" HPOS="200" VPOS="100" WIDTH="500" HEIGHT="36">
                  <String CONTENT="אמר" WC="0.93" HPOS="560" VPOS="100" WIDTH="120" HEIGHT="34"/>
                  <String CONTENT="רבי" WC="0.88" HPOS="420" VPOS="100" WIDTH="110" HEIGHT="34"/>
                  <String CONTENT="יוחנן" WC="0.41" HPOS="220" VPOS="100" WIDTH="170" HEIGHT="34"/>
                </TextLine>
                <TextLine ID="L2" HPOS="200" VPOS="180" WIDTH="500" HEIGHT="36">
                  <String CONTENT="וכתב" WC="0.90" HPOS="540" VPOS="180" WIDTH="140" HEIGHT="34"/>
                  <String CONTENT="רשי" WC="0.89" HPOS="380" VPOS="180" WIDTH="130" HEIGHT="34"/>
                </TextLine>
                <TextLine ID="L3" TAGREFS="LT3" HPOS="390" VPOS="160" WIDTH="110" HEIGHT="20">
                  <String CONTENT="זל" WC="0.84" HPOS="390" VPOS="160" WIDTH="110" HEIGHT="20"/>
                </TextLine>
              </TextBlock>
              <TextBlock ID="B2" TAGREFS="BT2">
                <TextLine ID="L4" HPOS="740" VPOS="178" WIDTH="180" HEIGHT="30">
                  <String CONTENT="עיין" WC="0.82" HPOS="840" VPOS="178" WIDTH="70" HEIGHT="28"/>
                  <String CONTENT="בתוספות" WC="0.79" HPOS="745" VPOS="178" WIDTH="90" HEIGHT="28"/>
                </TextLine>
              </TextBlock>
            </PrintSpace>
          </Page></Layout>
        </alto>"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.alto.xml"
            p.write_text(sample_alto, encoding="utf-8")
            parsed = run_htr.parse_alto_xml(p)
            self.assertEqual(len(parsed), 4)
            self.assertEqual(parsed[0]["bbox"], [200, 100, 500, 36])
            self.assertEqual(parsed[0]["words"][2]["bbox"], [220, 100, 170, 34])
            self.assertEqual(parsed[2]["zone"], "Correction")
            self.assertEqual(parsed[3]["zone"], "Margin")

            aligned = run_htr.align_margins_to_main(parsed)
            self.assertEqual(aligned["main_line_count"], 2)
            self.assertEqual(aligned["aux_line_count"], 2)
            line2_glosses = aligned["ordered_lines"][1]["attached_glosses"]
            self.assertEqual(len(line2_glosses), 2)
            sides = {g["side"] for g in line2_glosses}
            self.assertIn("right-margin", sides)
            self.assertIn("interlinear", sides)

    def test_04_confidence_gated_and_paleographic_pair_consensus(self) -> None:
        htr_lines = [
            {
                "line_no": 1,
                "zone": "Main",
                "text": "אמר רבי לולא מותר כדבר",
                "mean_conf": 0.72,
                "words": [
                    {"text": "אמר", "conf": 0.94},
                    {"text": "רבי", "conf": 0.92},
                    {"text": "לולא", "conf": 0.35},
                    {"text": "מותר", "conf": 0.91},
                    {"text": "כדבר", "conf": 0.64},
                ],
            },
            {
                "line_no": 2,
                "zone": "Main",
                "text": "שורה שנשמטה בתעתוק",
                "mean_conf": 0.80,
                "words": [
                    {"text": "שורה", "conf": 0.82},
                    {"text": "שנשמטה", "conf": 0.78},
                    {"text": "בתעתוק", "conf": 0.80},
                ],
            },
        ]
        vision_lines = [(1, "אמר רבי יוחנן אסור בדבר")]

        pre = vhc.compare_htr_and_vision(htr_lines, vision_lines, stage="pre-finetune", min_confidence=0.78)
        ln1_pre = pre["lines"][0]
        self.assertEqual(ln1_pre["suppressed_low_conf"], 1)
        self.assertEqual(len(ln1_pre["flagged_words"]), 2)
        self.assertIn("אסור[?]", ln1_pre["annotated_text"])
        self.assertIn("בדבר[?]", ln1_pre["annotated_text"])
        self.assertNotIn("יוחנן[?]", ln1_pre["annotated_text"])
        pair_reasons = [fw["reason"] for fw in ln1_pre["flagged_words"]]
        self.assertTrue(any("paleographic-pair(ב/כ)" in r for r in pair_reasons))
        self.assertEqual(pre["lines"][1]["status"], "possible-skipped-line")

        post = vhc.compare_htr_and_vision(htr_lines, vision_lines, stage="post-finetune", min_confidence=0.30)
        self.assertEqual(len(post["lines"][0]["flagged_words"]), 3)

    def test_05_export_ketos_gt_filters_uncertain_lines(self) -> None:
        png_bytes = _make_valid_png_bytes(32, 12)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lines_dir = root / "lines"
            lines_dir.mkdir()
            for i in (1, 2, 3):
                (lines_dir / f"line_{i:02d}.png").write_bytes(png_bytes)
            vis = root / "diplomatic.md"
            vis.write_text(
                "1. אמר רבי יוחנן משום רבי שמעון\n"
                "2. וכתב רש״י דמותר[?] לכתחילה\n"
                "3. והלכה כדברי חכמים בכל מקום\n",
                encoding="utf-8",
            )
            out_dir = root / "ketos_gt"
            manifest = vhc.export_ketos_gt(vis, lines_dir, out_dir, folio="14r")
            self.assertEqual(manifest["exported_count"], 2)
            self.assertEqual(manifest["skipped_count"], 1)
            self.assertTrue((out_dir / "14r_L001.gt.txt").exists())
            self.assertFalse((out_dir / "14r_L002.gt.txt").exists())
            self.assertTrue((out_dir / "14r_L003.gt.txt").exists())

    def test_06_scribe_anchor_add_glyph_with_real_valid_png(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real_glyph = root / "b.png"
            real_glyph.write_bytes(_make_valid_png_bytes(24, 24, (35, 28, 22)))
            anchor_dir = root / "anchor"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "scribe_anchor.py"),
                    "add-glyph",
                    "--dir",
                    str(anchor_dir),
                    "--image",
                    str(real_glyph),
                    "--letter",
                    "ב",
                    "--anchor-word",
                    "בני",
                    "--folio",
                    "1r",
                    "--line",
                    "4",
                    "--notes",
                    "בסיס ימני בולט בבירור לעומת כ",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertIn("Added glyph 'ב' (ב/כ)", proc.stdout)
            md = (anchor_dir / "confusion_pairs.md").read_text(encoding="utf-8")
            self.assertIn("ב/כ", md)
            self.assertIn("בני", md)

    def test_07_disambiguate_word_pattern(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "disambiguate_word.py"),
                "--pattern",
                "ו[בכ]ת[דר]",
                "--tradition",
                "ashkenazi-cursive",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        self.assertIn("|", proc.stdout)

    def test_08_enhance_manuscript_pca_bled_ink_and_word_quad(self) -> None:
        subprocess.run(
            [sys.executable, "-m", "py_compile", str(SCRIPTS / "enhance_manuscript.py")],
            check=True,
        )
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed in this environment; syntax verified via py_compile")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_path = root / "folio.png"
            im = Image.new("RGB", (420, 340), (242, 236, 224))
            dr = ImageDraw.Draw(im)
            # Dark library caption strip at top (should be trimmed in v3.5!)
            dr.rectangle([0, 0, 420, 22], fill=(12, 12, 12))
            for y in (60, 110, 160, 210):
                for x in range(60, 350, 16):
                    dr.rectangle([x, y, x + 9, y + 14], fill=(40, 32, 24))
            # Bottom-left catchword ("עלי")
            for x in range(70, 126, 12):
                dr.rectangle([x, 268, x + 7, 282], fill=(45, 36, 28))
            im.save(img_path)

            targets_path = root / "targets.json"
            targets_path.write_text(
                json.dumps({"targets": [{"line_no": 1, "word_index": 2, "bbox": [80, 56, 90, 24], "conf": 0.42}]}),
                encoding="utf-8",
            )

            # Standard mode with Sauvola + PCA + crop-boxes
            out_dir = root / "out_std"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input", str(img_path),
                    "--out-dir", str(out_dir),
                    "--lines", "--channels", "--pca", "--margins", "--clahe", "--sauvola",
                    "--word-quad", "20,18,25,10",
                    "--crop-boxes", str(targets_path),
                ],
                capture_output=True, text=True, encoding="utf-8", check=True,
            )
            self.assertTrue((out_dir / "word_quad_3x.png").exists())
            self.assertTrue((out_dir / "word_quads" / "L01_W02_quad_3x.png").exists())
            self.assertTrue((out_dir / "07_lines_overview.png").exists())
            self.assertTrue((out_dir / "06_binarized.png").exists())
            self.assertTrue((out_dir / "channels" / "pca_pc2_primary_ink.png").exists())
            self.assertTrue((out_dir / "margins" / "margin_right.png").exists())
            self.assertIn("pca=PC1/PC2/PC3", proc.stdout)

            # v3.5/v3.6 bled-ink paper mode: skips Sauvola, trims paper-edge shadows, detects catchword
            out_bled = root / "out_bled"
            proc_bled = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input", str(img_path),
                    "--out-dir", str(out_bled),
                    "--lines", "--ink-mode", "bled", "--sauvola",
                ],
                capture_output=True, text=True, encoding="utf-8", check=True,
            )
            self.assertTrue((out_bled / "03_best_bled_channel.png").exists())
            self.assertFalse((out_bled / "06_binarized.png").exists(), "bled mode must NOT run Sauvola binarization")
            self.assertTrue((out_bled / "catchword.png").exists(), "Bottom-left catchword must be detected and saved")
            self.assertIn("LOW-RES", proc_bled.stderr)

    def test_09_conservative_triage_and_quad_target_export(self) -> None:
        payload = {
            "folio": "12r",
            "detailed_lines": [
                {
                    "line_no": 1,
                    "zone": "Main",
                    "text": "אמר רבי יוחנן משום רבי שמעון",
                    "mean_conf": 0.96,
                    "words": [
                        {"text": "אמר", "conf": 0.97, "bbox": [500, 100, 80, 30]},
                        {"text": "רבי", "conf": 0.96, "bbox": [410, 100, 75, 30]},
                        {"text": "יוחנן", "conf": 0.95, "bbox": [300, 100, 95, 30]},
                    ],
                },
                {
                    "line_no": 2,
                    "zone": "Main",
                    "text": "וכתב קשיא לכתחילה",
                    "mean_conf": 0.68,
                    "words": [
                        {"text": "וכתב", "conf": 0.91, "bbox": [500, 160, 85, 30]},
                        {"text": "קשיא", "conf": 0.44, "bbox": [380, 160, 95, 30]},
                        {"text": "לכתחילה", "conf": 0.70, "bbox": [220, 160, 140, 30]},
                    ],
                },
            ],
        }
        pre = tm.run_triage(payload, stage="pre-finetune")
        self.assertEqual(pre["tier_counts"]["VERIFY-FAST"], 0)
        self.assertEqual(pre["tier_counts"]["DEEP-LINE"], 1)
        self.assertEqual(pre["tier_counts"]["MICRO-QUAD"], 1)
        self.assertEqual(pre["quad_targets"][0]["text"], "קשיא")

        post = tm.run_triage(payload, stage="post-finetune")
        self.assertEqual(post["tier_counts"]["VERIFY-FAST"], 1)
        self.assertEqual(post["tier_counts"]["MICRO-QUAD"], 1)

    def test_10_active_learning_27_letter_gt_selector(self) -> None:
        folios = [
            {
                "folio": "1r",
                "detailed_lines": [
                    {"line_no": 1, "zone": "Main", "mean_conf": 0.97, "text": "אמר רבי אמר רבי אמר רבי אמר רבי"},
                    {"line_no": 2, "zone": "Main", "mean_conf": 0.64, "text": "זהב כסף צדק טהור גמל נחש עץ פה"},
                ],
            },
            {
                "folio": "2r",
                "detailed_lines": [
                    {"line_no": 1, "zone": "Main", "mean_conf": 0.66, "text": "מלך שמן דבש חכם תורה קדש סוד יין"},
                    {"line_no": 2, "zone": "Main", "mean_conf": 0.62, "text": "ארץ חפץ דרך שלום אבן כף עוף זית"},
                ],
            },
        ]
        res = tm.select_active_learning_gt(folios, target_count=3)
        self.assertEqual(res["selected_count"], 3)
        selected_texts = [ln["text"] for ln in res["selected_lines"]]
        self.assertNotIn("אמר רבי אמר רבי אמר רבי אמר רבי", selected_texts)
        self.assertGreaterEqual(res["alphabet_covered_count"], 25)

    def test_11_hand_shift_detector_flags_scribe_change(self) -> None:
        def make_folio(name: str, conf: float, height: int, txt: str) -> dict:
            return {
                "folio": name,
                "detailed_lines": [
                    {"line_no": i, "zone": "Main", "mean_conf": conf, "bbox": [100, i * 60, 500, height], "text": txt}
                    for i in range(1, 6)
                ],
            }

        folios = [
            make_folio("1r", 0.91, 34, "אמר רבי יוחנן משום רבי שמעון בן יוחאי"),
            make_folio("1v", 0.90, 35, "וכתב רשי בפירוש התלמוד פרק אלו טרפות"),
            make_folio("2r", 0.92, 34, "והלכה כדברי חכמים בכל מקום שדנו בו"),
            make_folio("2v", 0.63, 52, "כך מצאתי כתוב בספר ישן"),
        ]
        res = tm.detect_hand_shifts(folios)
        self.assertEqual(res["alerts_count"], 1)
        self.assertEqual(res["alerts"][0]["folio"], "2v")
        self.assertEqual(res["alerts"][0]["kind"], "probable-hand-shift")

    def test_12_arabic_to_judeo_arabic_transliteration_and_edition_alignment(self) -> None:
        nemoy_arabic = (
            "قال القرقساني في كتاب الأنوار والمراقب في المقالة الأولى على وجوب النظر والقياس "
            "فإن الله تعالى أمر بالعلم والبرهان كما قال בתורה ומצותיו."
        )
        ja = ew.transliterate_arabic_to_judeo_arabic(nemoy_arabic, use_diacritics=False)
        self.assertIn("קאל אלקרקסאני פי כתאב אלאנואר ואלמראקב", ja)
        self.assertIn("עלי וגוב אלנטר ואלקיאס", ja)
        self.assertIn("בתורה ומצותיו", ja)

        draft = [
            (1, "קאל אלקרקסאני פי בתאב[?] אלאנואר"),
            (2, "פאן אללה תעאלי אמר באלעלם ואלברהאן"),
        ]
        report = ew.align_draft_to_edition(draft, nemoy_arabic)
        self.assertTrue(report["edition_was_arabic"])
        self.assertEqual(report["aligned_line_count"], 2)
        self.assertIn("כתאב", report["lines"][0]["edition_candidate"])
        self.assertIn("אמר באלעלם ואלברהאן", report["lines"][1]["edition_candidate"])

    def test_13_openn_tei_master_url_upgrade_and_low_res_guard(self) -> None:
        sample_tei = """<?xml version="1.0" encoding="UTF-8"?>
        <TEI xmlns="http://www.tei-c.org/ns/1.0">
          <teiHeader><fileDesc><titleStmt><title>BL Or. 2524 Kitab al-Anwar Abridgment</title></titleStmt></fileDesc></teiHeader>
          <facsimile>
            <surface n="1r" xml:id="s1">
              <graphic height="6076px" url="master/0001_0001.tif" width="4584px"/>
              <graphic height="1800px" url="web/0001_0001_web.jpg" width="1358px"/>
            </surface>
          </facsimile>
        </TEI>"""
        tei_url = "https://openn.library.upenn.edu/Data/0023/bl_or_2524/data/bl_or_2524_TEI.xml"
        parsed = fi.parse_openn_tei_xml(sample_tei, tei_url, prefer_master=True)
        self.assertEqual(parsed["source"], "openn-tei")
        self.assertEqual(parsed["total_pages"], 1)
        cv = parsed["canvases"][0]
        self.assertEqual(cv["tier"], "master")
        self.assertEqual(cv["width"], 4584)
        self.assertEqual(cv["height"], 6076)
        self.assertTrue(cv["image_url"].endswith("/data/master/0001_0001.tif"))

        upgraded, changed = fi.upgrade_openn_web_url_to_master(
            "https://openn.library.upenn.edu/Data/0023/bl_or_2524/data/web/0001_0001_web.jpg"
        )
        self.assertTrue(changed)
        self.assertEqual(
            upgraded,
            "https://openn.library.upenn.edu/Data/0023/bl_or_2524/data/master/0001_0001.tif",
        )

        with tempfile.TemporaryDirectory() as td:
            small_png = Path(td) / "web_1358.png"
            small_png.write_bytes(_make_valid_png_bytes(1358, 16))
            w, h = fi.inspect_image_dimensions(small_png)
            self.assertEqual((w, h), (1358, 16))
            warn = fi.check_resolution_warning(small_png)
            self.assertIsNotNone(warn)
            self.assertIn("LOW-RES", warn or "")

    def test_14_auto_model_routing_karaite_judeo_arabic_to_geniza(self) -> None:
        for trad, lang in (
            ("oriental-karaite", "judeo-arabic"),
            ("karaite", "auto"),
            ("yemenite", "auto"),
            ("oriental", "auto"),
            ("persian", "auto"),
            ("", "judeo-arabic"),
            ("ashkenazi-cursive", "hebrew"),
            ("sephardi", "hebrew"),
            ("italian", "hebrew"),
        ):
            rec = run_htr.resolve_recommended_model(trad, lang)
            self.assertEqual(rec, "geniza", f"Expected v5.1 geniza for ({trad}, {lang})")

        # Legacy v3.5 policy remains explicitly accessible for backward compatibility
        self.assertEqual(
            run_htr.resolve_recommended_model("ashkenazi-cursive", "hebrew", policy="legacy_v35"),
            "ashkenazi",
        )
        self.assertEqual(
            run_htr.resolve_recommended_model("sephardi", "hebrew", policy="legacy_v35"),
            "sephardi",
        )

        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "run_htr.py"),
                "route-model",
                "--tradition",
                "oriental-karaite",
                "--language",
                "judeo-arabic",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        self.assertIn('"recommended_model": "geniza"', proc.stdout)
        self.assertIn('"v5_routing_plan"', proc.stdout)

    def test_15_disambiguate_judeo_arabic_lexicon_and_proclitics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ed_file = Path(td) / "nemoy.txt"
            ed_file.write_text("في كتاب الأنوار والقياس على وجوب النظر", encoding="utf-8")

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "disambiguate_word.py"),
                    "--word",
                    "ואלבתאב",
                    "--tradition",
                    "oriental-karaite",
                    "--language",
                    "judeo-arabic",
                    "--edition-file",
                    str(ed_file),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertIn("ואלכתאב", proc.stdout)
            self.assertIn("ערבית-יהודית", proc.stdout)
            self.assertIn("كتاب", proc.stdout)

            proc2 = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "disambiguate_word.py"),
                    "--word",
                    "ואלקיאץ",
                    "--tradition",
                    "oriental-karaite",
                    "--language",
                    "judeo-arabic",
                    "--edition-file",
                    str(ed_file),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertIn("ואלקיאס", proc2.stdout)
            self.assertIn("עד מהדורה מדעית", proc2.stdout)

    def test_16_all_cli_help_flags_and_restored_assets(self) -> None:
        # Guards permanently against argparse unescaped '%' crashes in --help
        for script_name in (
            "fetch_iiif.py",
            "edition_witness.py",
            "run_htr.py",
            "verify_htr_consensus.py",
            "triage_manuscript.py",
            "scribe_anchor.py",
            "disambiguate_word.py",
        ):
            subprocess.run(
                [sys.executable, str(SCRIPTS / script_name), "--help"],
                capture_output=True,
                check=True,
            )

        # Restored setup_htr_linux.sh & references/visual_charts/ & Colab GPU notebook
        setup_sh = SCRIPTS / "setup_htr_linux.sh"
        self.assertTrue(setup_sh.exists(), "setup_htr_linux.sh must be restored")
        subprocess.run(["bash", "-n", str(setup_sh)], check=True)

        vc_png = SKILL_DIR / "references" / "visual_charts" / "provencal_sephardi_cursive_17c.png"
        self.assertTrue(vc_png.exists(), "references/visual_charts/provencal_sephardi_cursive_17c.png must be restored")
        self.assertGreater(vc_png.stat().st_size, 10000)

        nb_path = ROOT / "notebooks" / "hebrew_manuscript_gpu_htr.ipynb"
        self.assertTrue(nb_path.exists(), "Google Colab GPU notebook must exist")
        nb_json = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb_json.get("metadata", {}).get("accelerator"), "GPU")
        self.assertGreaterEqual(len(nb_json.get("cells", [])), 6)

    def test_17_fetch_iiif_retry_on_connection_reset(self) -> None:
        from unittest import mock

        class _FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self) -> bytes:
                return b"OK-TIFF-DATA"

        calls = {"n": 0}

        def flaky_urlopen(req, timeout=120):
            calls["n"] += 1
            if calls["n"] < 3:
                raise ConnectionResetError("OPenn connection reset by peer")
            return _FakeResp()

        with mock.patch("urllib.request.urlopen", side_effect=flaky_urlopen), mock.patch("time.sleep"):
            data = fi._urlopen_with_retry(
                "https://openn.library.upenn.edu/Data/0023/bl_or_2525/data/master/0001_0001.tif",
                retries=3,
                backoff_base=0.01,
            )
            self.assertEqual(data, b"OK-TIFF-DATA")
            self.assertEqual(calls["n"], 3)

    def test_18_adaptive_tta_rover_voting_and_fastpath_gate(self) -> None:
        # 1. Character-level ROVER voting corrects a single-letter ב/כ error when 2/3 views agree
        merged_txt, merged_conf, meta = run_htr.rover_merge_candidates(
            [
                ("קאל אלקרקסאני פי ואלבתאב", 0.72),
                ("קאל אלקרקסאני פי ואלכתאב", 0.85),
                ("קאל אלקרקסאני פי ואלכתאב", 0.88),
            ]
        )
        self.assertEqual(merged_txt, "קאל אלקרקסאני פי ואלכתאב")
        self.assertGreater(merged_conf, 0.82)
        self.assertTrue(meta["changed_from_primary"])

        # 2. Confidence-gated merger leaves clean lines (>= 0.88) untouched (fast-path) and escalates ONLY hard lines
        v1 = {
            "folio": "f62v",
            "lines": [
                {"line_no": 1, "text": "שורה נקיה לגמרי", "confidence": 0.95},
                {"line_no": 2, "text": "פי ואלבתאב אלמראקב", "confidence": 0.71},
            ],
        }
        v2 = {
            "folio": "f62v",
            "lines": [
                {"line_no": 1, "text": "שורה שונה שלא תיגע", "confidence": 0.99},
                {"line_no": 2, "text": "פי ואלכתאב אלמראקב", "confidence": 0.84},
            ],
        }
        v3 = {
            "folio": "f62v",
            "lines": [
                {"line_no": 1, "text": "שורה אחרת שלא תיגע", "confidence": 0.99},
                {"line_no": 2, "text": "פי ואלכתאב אלמראקב", "confidence": 0.87},
            ],
        }
        res = run_htr.merge_htr_views_rover([v1, v2, v3], confidence_gate=0.88)
        summary = res["tta_rover_summary"]
        self.assertEqual(summary["fastpath_skipped"], 1)
        self.assertEqual(summary["escalated_hard_lines"], 1)
        self.assertEqual(summary["lines_improved_or_changed"], 1)
        # Line 1 was clean (>=0.88) -> untouched fast-path!
        self.assertFalse(res["lines"][0]["tta_escalated"])
        self.assertEqual(res["lines"][0]["text"], "שורה נקיה לגמרי")
        # Line 2 was hard (<0.88) -> ROVER fixed ב -> כ!
        self.assertTrue(res["lines"][1]["tta_escalated"])
        self.assertEqual(res["lines"][1]["text"], "פי ואלכתאב אלמראקב")

    def test_19_augment_gt_auto_skip_and_new_subcommands(self) -> None:
        # Verify --help works on new subcommands (guards against argparse '%' regressions)
        for subcmd in ("tta-rover", "augment-gt"):
            subprocess.run(
                [sys.executable, str(SCRIPTS / "run_htr.py"), subcmd, "--help"],
                capture_output=True,
                check=True,
            )

        # Verify auto-skip gate when base_pairs >= max_auto_lines (0 wasted augmentation)
        with tempfile.TemporaryDirectory() as td:
            gt_dir = Path(td) / "gt"
            out_dir = Path(td) / "gt_out"
            gt_dir.mkdir()
            sample_png = _make_valid_png_bytes(16, 16)
            for i in range(5):
                (gt_dir / f"line_{i:02d}.png").write_bytes(sample_png)
                (gt_dir / f"line_{i:02d}.gt.txt").write_text(f"שורה {i}\n", encoding="utf-8")
            summary = run_htr.augment_gt_dataset(gt_dir, out_dir, max_auto_lines=5, variants=2)
            self.assertTrue(summary["skipped"])
            self.assertEqual(summary["base_pairs"], 5)
            self.assertEqual(summary["augmented_added"], 0)
            self.assertEqual(summary["total_pairs"], 5)

    def test_20_rover_spatial_bbox_matching_prevents_line_shift(self) -> None:
        # View 2 has an extra spurious top paper-edge fragment at y=10..35; spatial bbox matching
        # MUST pair Line 1 (y=100) with Line 1 (y=102) and Line 2 (y=200) with Line 2 (y=201)
        # instead of shifting Line 2 onto Line 1!
        v1 = {
            "folio": "or2525_62v",
            "lines": [
                {"line_no": 1, "text": "פי ואלבתאב אלאול", "confidence": 0.72, "bbox": [300, 100, 2800, 90]},
                {"line_no": 2, "text": "עלי וגוב אלנטד", "confidence": 0.70, "bbox": [300, 200, 2800, 90]},
            ],
        }
        v2_shifted = {
            "folio": "or2525_62v",
            "lines": [
                {"line_no": 1, "text": "רעש קצה דף עליון", "confidence": 0.99, "bbox": [50, 10, 3200, 28]},
                {"line_no": 2, "text": "פי ואלכתאב אלאול", "confidence": 0.86, "bbox": [305, 102, 2790, 88]},
                {"line_no": 3, "text": "עלי וגוב אלנטר", "confidence": 0.87, "bbox": [298, 201, 2805, 92]},
            ],
        }
        v3 = {
            "folio": "or2525_62v",
            "lines": [
                {"line_no": 1, "text": "פי ואלכתאב אלאול", "confidence": 0.89, "bbox": [302, 99, 2800, 90]},
                {"line_no": 2, "text": "עלי וגוב אלנטר", "confidence": 0.88, "bbox": [300, 199, 2800, 90]},
            ],
        }
        merged = run_htr.merge_htr_views_rover([v1, v2_shifted, v3], confidence_gate=0.88)
        self.assertEqual(merged["lines"][0]["text"], "פי ואלכתאב אלאול")
        self.assertEqual(merged["lines"][1]["text"], "עלי וגוב אלנטר")
        self.assertNotIn("רעש", merged["lines"][0]["text"])

        # Without bboxes AND mismatched line counts, ROVER must refuse unsafe index-shift voting
        no_bbox_v1 = {"folio": "x", "lines": [{"line_no": 1, "text": "שורה אחת", "confidence": 0.65}]}
        no_bbox_v2 = {
            "folio": "x",
            "lines": [
                {"line_no": 1, "text": "קצה דף", "confidence": 0.95},
                {"line_no": 2, "text": "שורה אחת מתוקנת", "confidence": 0.95},
            ],
        }
        safe = run_htr.merge_htr_views_rover([no_bbox_v1, no_bbox_v2], confidence_gate=0.88)
        self.assertEqual(safe["lines"][0]["text"], "שורה אחת")

    def test_21_segmentation_quality_gate_catches_or2525_fragmentation(self) -> None:
        # Simulate BL Or. 2525 f. 62v Kraken blla failure: 26 narrow fragments, bottom 5 lines missing
        shattered = [
            {"line_no": i + 1, "bbox": [500, 300 + (i // 2) * 260, 1200, 110]}
            for i in range(26)
        ]
        bad = run_htr.evaluate_segmentation_quality(
            shattered,
            text_block_width=3200,
            expected_strip_count=18,
            min_width_ratio=0.70,
            page_height=6076,
        )
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["recommended_fallback"], "recognize-strips")
        self.assertGreaterEqual(len(bad["reasons"]), 2)

        # Clean 18 full-width lines covering the folio must pass the gate
        clean = [
            {"line_no": i + 1, "bbox": [450, 350 + i * 260, 2900, 130]}
            for i in range(18)
        ]
        good = run_htr.evaluate_segmentation_quality(
            clean,
            text_block_width=3200,
            expected_strip_count=18,
            min_width_ratio=0.70,
            page_height=6076,
        )
        self.assertTrue(good["passed"])
        self.assertEqual(good["recommended_fallback"], "ok")

    def test_22_setup_htr_linux_pins_versions_and_colab_v43_fixes(self) -> None:
        sh_txt = (SCRIPTS / "setup_htr_linux.sh").read_text(encoding="utf-8")
        self.assertIn("--extra-index-url https://pypi.org/simple", sh_txt)
        self.assertIn("torch<=2.14", sh_txt)
        self.assertIn("kraken==7.3", sh_txt)

        nb_txt = (ROOT / "notebooks" / "hebrew_manuscript_gpu_htr.ipynb").read_text(encoding="utf-8")
        self.assertIn("Data/0047/or_2525/data/or_2525_TEI.xml", nb_txt)
        self.assertNotIn("Data/0023/bl_or_2525", nb_txt)
        self.assertIn("kraken==7.3", nb_txt)
        self.assertIn("check-seg", nb_txt)
        self.assertIn("recognize-strips", nb_txt)
        self.assertIn("verify-model", nb_txt)
        self.assertIn("ketos segtrain", nb_txt)
        self.assertIn("evaluate-cer", nb_txt)
        self.assertNotIn("עד פי ~10", nb_txt)
        self.assertNotIn("לכ-~1%", nb_txt)

    def test_23_heldout_cer_evaluator_exact_levenshtein(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gt_dir = root / "heldout_gt"
            gt_dir.mkdir()
            (gt_dir / "f62v_L001.gt.txt").write_text("קאל אלקרקסאני פי כתאב אלאנואר\n", encoding="utf-8")
            (gt_dir / "f62v_L002.gt.txt").write_text("עלי וגוב אלנטר ואלקיאס\n", encoding="utf-8")

            before_json = root / "before.json"
            before_json.write_text(
                json.dumps(
                    {
                        "lines": [
                            "קאל אלקרקסאני פי בתאב אלאנואד",  # 2 char errors
                            "עלי וגוב אלנטד ואלקיאץ",        # 2 char errors
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            after_json = root / "after.json"
            after_json.write_text(
                json.dumps(
                    {
                        "lines": [
                            "קאל אלקרקסאני פי כתאב אלאנואר",  # 0 char errors
                            "עלי וגוב אלנטר ואלקיאס",        # 0 char errors
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "verify_htr_consensus.py"),
                    "evaluate-cer",
                    "--gt",
                    str(gt_dir),
                    "--before-htr",
                    str(before_json),
                    "--htr",
                    str(after_json),
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            rep = json.loads(proc.stdout)
            self.assertEqual(rep["evaluated_lines"], 2)
            self.assertEqual(rep["cer"], 0.0)
            self.assertEqual(rep["wer"], 0.0)
            self.assertGreater(rep["before"]["cer"], 0.05)
            self.assertLess(rep["cer_delta_pct"], -5.0)

    def test_24_jabert_graceful_fallback_and_v43_cli_help(self) -> None:
        # All new v4.3 subcommands must print --help cleanly (zero argparse '%' crashes)
        for script_name, subcmd in (
            ("run_htr.py", "check-seg"),
            ("run_htr.py", "recognize-strips"),
            ("run_htr.py", "verify-model"),
            ("verify_htr_consensus.py", "evaluate-cer"),
        ):
            subprocess.run(
                [sys.executable, str(SCRIPTS / script_name), subcmd, "--help"],
                capture_output=True,
                check=True,
            )

        # --use-jabert must gracefully fall back to the 272-entry Judeo-Arabic lexicon when transformers is absent
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "disambiguate_word.py"),
                "--word",
                "ואלבתאב",
                "--tradition",
                "oriental-karaite",
                "--language",
                "judeo-arabic",
                "--use-jabert",
                "--context-line",
                "קאל אלקרקסאני פי ואלבתאב אלאול",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        self.assertIn("ואלכתאב", proc.stdout)
        self.assertIn("JABERT", proc.stdout)

    def test_25_or2525_thin_band_absorption_horizontal_crop_and_catchword(self) -> None:
        # 1. Pure-Python verification of merge_thin_bands (works even without Pillow)
        src = (SCRIPTS / "enhance_manuscript.py").read_text(encoding="utf-8")
        self.assertIn("def merge_thin_bands(", src)
        self.assertIn("def detect_horizontal_text_bounds(", src)
        self.assertIn("blue_full", src)

        import ast
        tree = ast.parse(src)
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "merge_thin_bands")
        ns: dict = {"List": list, "Tuple": tuple}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<merge_thin_bands>", "exec"), ns)
        merge_thin_bands = ns["merge_thin_bands"]

        # Simulate BL Or. 2525 f. 62v: 18 real ~250px lines + 1 spurious 134px sliver between Line 2 and Line 3
        real_18 = [(300 + i * 320, 300 + i * 320 + 235) for i in range(18)]
        real_18_tall = [(300 + i * 400, 300 + i * 400 + 250) for i in range(18)]
        sliver = (real_18_tall[1][1] + 4, real_18_tall[1][1] + 4 + 134)  # 134 / 250 = 53.6% < 55%, 4px below L2, 12px above L3
        with_sliver = real_18_tall[:2] + [sliver] + real_18_tall[2:]
        self.assertEqual(len(with_sliver), 19)
        merged = merge_thin_bands(with_sliver, min_height_ratio=0.55)
        self.assertEqual(len(merged), 18, "Spurious 134px ascender/descender sliver must be absorbed into its neighbor")
        # Neighbor (Line 2) expanded to absorb the sliver so tall ascenders are preserved, never lost
        self.assertGreaterEqual(merged[1][1], sliver[1])
        self.assertEqual(len(merge_thin_bands(real_18, min_height_ratio=0.55)), 18)

        # 2. Full end-to-end imaging test when Pillow is installed (runs in GitHub CI & local machines)
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_path = root / "or2525_62v_synth.png"
            out_dir = root / "out"
            W, H = 1200, 1600
            # Aged parchment with subtle water-stain gradient across bottom
            im = Image.new("RGB", (W, H), (218, 205, 172))
            dr = ImageDraw.Draw(im)
            # Dark studio borders on all sides
            dr.rectangle((0, 0, W, 18), fill=(25, 25, 25))
            dr.rectangle((0, H - 18, W, H), fill=(25, 25, 25))
            # Left facing-page text (0..5% width) that MUST be cropped out horizontally
            for y in range(110, 1460, 40):
                dr.rectangle((16, y, 52, y + 18), fill=(72, 58, 42))
            # Right book clip (96..100% width) that MUST be cropped out horizontally
            dr.rectangle((1158, 620, 1198, 700), fill=(55, 55, 55))
            # 18 main Hebrew/Judeo-Arabic text lines inside [150..1010]
            for i in range(18):
                y0 = 120 + i * 72
                for x in range(150, 1010, 26):
                    dr.rectangle((x, y0, x + 16, y0 + 36), fill=(78, 60, 40))
            # Thin inter-line ascender/descender sliver between Line 2 and Line 3 (absorbed by merge_thin_bands!)
            for x in range(220, 940, 28):
                dr.rectangle((x, 120 + 72 + 46, x + 10, 120 + 72 + 60), fill=(92, 74, 52))
            # Faint brown iron-gall catchword ("עלי") at bottom-left below Line 18 (y ~ 1435..1468)
            for x in (175, 215, 255):
                dr.rectangle((x, 1435, x + 24, 1468), fill=(115, 86, 56))
            im.save(img_path)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(img_path),
                    "--out-dir",
                    str(out_dir),
                    "--lines",
                    "--ink-mode",
                    "bled",
                    "--bg-normalize",
                    "auto",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            line_files = sorted((out_dir / "lines").glob("line_*.png"))
            self.assertEqual(
                len(line_files),
                18,
                f"Expected exactly 18 main lines on synthetic Or. 2525 f. 62v, got {len(line_files)} ({proc.stdout})",
            )
            self.assertIn("catchwords=1", proc.stdout, f"Faint brown bottom-left catchword ('עלי') must be detected ({proc.stdout})")
            self.assertTrue((out_dir / "catchword.png").exists(), "catchword.png must be written")

            # Verify horizontal strip cropping removed left facing-page text & right clip
            strip1 = Image.open(line_files[0])
            self.assertLess(
                strip1.width,
                int(W * 0.88),
                f"Strip width {strip1.width}px is too wide for page {W}px (facing-page margin was not cropped!)",
            )

    def test_26_check_seg_reads_kraken_baseline_and_boundary_json(self) -> None:
        # Raw Kraken segmentation JSON has ONLY `baseline` / `boundary` (no `bbox`) and 18 shattered fragments!
        # Previously check-seg returned median_width_ratio=None and falsely passed when count == 18.
        shattered_18 = []
        for i in range(18):
            y = 200 + i * 240
            x0 = 400 if (i % 2 == 0) else 2200
            x1 = x0 + 1100  # Each fragment covers only ~38% of full 2900px text block
            shattered_18.append(
                {
                    "baseline": [[x0, y], [x1, y]],
                    "boundary": [[x0, y - 60], [x1, y - 60], [x1, y + 30], [x0, y + 30]],
                }
            )
        with tempfile.TemporaryDirectory() as td:
            seg_json = Path(td) / "kraken_seg.json"
            seg_json.write_text(json.dumps({"lines": shattered_18}), encoding="utf-8")

            # Run CLI WITHOUT --text-block-width -> must auto-infer text block width and catch shattered 18 fragments!
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "run_htr.py"),
                    "check-seg",
                    "--htr",
                    str(seg_json),
                    "--expected-strips",
                    "18",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            gate = json.loads(proc.stdout)
            self.assertFalse(gate["passed"], "18 narrow shattered fragments must FAIL check-seg even when count matches 18!")
            self.assertIsNotNone(gate["median_width_ratio"], "median_width_ratio must NEVER be null on Kraken baseline/boundary JSON")
            self.assertLess(gate["median_width_ratio"], 0.50)
            self.assertEqual(gate["width_source"], "inferred_from_lines")
            self.assertEqual(gate["recommended_fallback"], "recognize-strips")

        # Also verify baseline-only JSON (no boundary, no bbox) works in BOTH check-seg AND ROVER spatial alignment
        full_18_baselines = [{"baseline": [[300, 200 + i * 220], [3200, 200 + i * 220]]} for i in range(18)]
        good_gate = run_htr.evaluate_segmentation_quality(full_18_baselines, expected_strip_count=18)
        self.assertTrue(good_gate["passed"])
        self.assertAlmostEqual(good_gate["median_width_ratio"], 1.0, places=2)

        v1 = {"lines": [{"text": "ואלבתאב", "confidence": 0.70, "baseline": [[300, 500], [3200, 500]]}]}
        v2 = {
            "lines": [
                {"text": "קצה דף", "confidence": 0.90, "baseline": [[300, 40], [3200, 40]]},
                {"text": "ואלכתאב", "confidence": 0.86, "baseline": [[305, 502], [3195, 502]]},
            ]
        }
        v3 = {"lines": [{"text": "ואלכתאב", "confidence": 0.88, "baseline": [[298, 499], [3202, 499]]}]}
        merged = run_htr.merge_htr_views_rover([v1, v2, v3], confidence_gate=0.88)
        self.assertEqual(merged["lines"][0]["text"], "ואלכתאב")
        self.assertEqual(merged["tta_rover_summary"]["spatial_bbox_matches"], 2)

    def test_27_jabert_joint_pll_margin_doubt_flag_and_sort_order(self) -> None:
        import disambiguate_word as dw
        # Guard against regression back to mean PLL (which rewarded gibberish subword shattering)
        dw_src = (SCRIPTS / "disambiguate_word.py").read_text(encoding="utf-8")
        self.assertNotIn("log_prob_sum / len(cand_ids)", dw_src)

        ja_entries, ja_proclitics, ja_article = dw.load_judeo_arabic_lexicon()
        cands = [
            ("ואלבתאב", 0),  # Input HTR reading, lower PLL (-20.96)
            ("ואלכתאב", 1),  # Correct word, in JA lexicon, highest PLL (-17.54)
            ("זאלבתאב", 1),  # Gibberish, close PLL (-17.84 -> Δ = 0.30 < 1.0 -> doubtful!)
            ("יאלבתאב", 1),  # Unattested, higher PLL (-20.85) than ואלבתאב (-20.96)
        ]
        jabert_scores = {
            "ואלכתאב": -17.54,
            "זאלבתאב": -17.84,
            "יאלבתאב": -20.85,
            "ואלבתאב": -20.96,
        }
        res = dw.rank_candidates(
            cands,
            ja_entries=ja_entries,
            ja_proclitics=ja_proclitics,
            ja_article=ja_article,
            jabert_scores=jabert_scores,
            use_ja=True,
        )
        ordered = [r["candidate"] for r in res["ranked"]]
        self.assertEqual(ordered[0], "ואלכתאב", "Correct attested word must rank #1")
        # Fix QA sorting bug: יאלבתאב (-20.85) MUST sort strictly ABOVE ואלבתאב (-20.96)
        self.assertLess(
            ordered.index("יאלבתאב"),
            ordered.index("ואלבתאב"),
            f"יאלבתאב (-20.85) must sort above ואלבתאב (-20.96); got {ordered}",
        )
        # Fix QA margin warning: Δ = 0.30 < 1.0 must flag is_doubtful=True
        self.assertAlmostEqual(res["jabert_margin"], 0.30, places=2)
        self.assertTrue(res["is_doubtful"], "JABERT margin < 1.0 must mark candidate as doubtful")

        # When JABERT margin is wide (>= 1.0), is_doubtful must be False
        wide = dw.rank_candidates(
            cands,
            ja_entries=ja_entries,
            ja_proclitics=ja_proclitics,
            ja_article=ja_article,
            jabert_scores={"ואלכתאב": -14.0, "זאלבתאב": -19.5, "יאלבתאב": -20.85, "ואלבתאב": -20.96},
            use_ja=True,
        )
        self.assertFalse(wide["is_doubtful"])
        self.assertGreaterEqual(wide["jabert_margin"], 5.0)

    def test_28_dependency_pins_and_isolated_jabert_venv(self) -> None:
        setup_sh = (SCRIPTS / "setup_htr_linux.sh").read_text(encoding="utf-8")
        self.assertIn("click<8.3", setup_sh)
        self.assertIn("safetensors~=0.7.0", setup_sh)
        self.assertIn("jabert_venv", setup_sh)
        self.assertIn("--with-jabert", setup_sh)
        subprocess.run(["bash", "-n", str(SCRIPTS / "setup_htr_linux.sh")], check=True)

        nb_text = (ROOT / "notebooks" / "hebrew_manuscript_gpu_htr.ipynb").read_text(encoding="utf-8")
        nb_json = json.loads(nb_text)
        self.assertGreaterEqual(len(nb_json.get("cells", [])), 6)
        self.assertIn("click<8.3", nb_text)
        self.assertIn("safetensors~=0.7.0", nb_text)
        self.assertIn("/content/jabert_venv", nb_text)

    def test_29_catchword_detected_on_water_stained_background_and_tight_crop(self) -> None:
        # 1. Static guard: scale-free distribution thresholds (no hardcoded 24.0/11.0 or 60.0/30.0 caps!)
        #    + speckle-resistant connected horizontal ink-run crop
        src = (SCRIPTS / "enhance_manuscript.py").read_text(encoding="utf-8")
        self.assertNotIn("min(24.0,", src)
        self.assertNotIn("min(11.0,", src)
        self.assertIn("d_p998", src)
        self.assertIn("rp_p70", src)
        self.assertIn("valid_runs", src)

        # 2. Full end-to-end imaging regression test with blotchy water stains across bottom margin
        #    (runs on GitHub CI & local machines where Pillow is installed)
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_path = root / "stained_catchword_folio.png"
            blank_path = root / "stained_blank_bottom_folio.png"
            out_dir = root / "out"
            out_blank = root / "out_blank"
            W, H = 1200, 1600
            im = Image.new("RGB", (W, H), (222, 208, 174))
            dr = ImageDraw.Draw(im)

            # Heavy mottled water-stain blotches across the bottom margin (delta ~45 gray levels,
            # breaking any naive fixed cap!)
            for by in range(1340, 1545, 18):
                for bx in range(140, 1020, 28):
                    if ((bx // 28) + (by // 18)) % 2 == 0:
                        dr.rectangle((bx, by, bx + 16, by + 11), fill=(176, 161, 128))

            # 18 main text lines inside [150..1010]
            for i in range(18):
                y0 = 110 + i * 68
                for x in range(150, 1010, 26):
                    dr.rectangle((x, y0, x + 16, y0 + 34), fill=(62, 46, 30))

            # Save a control copy with heavy water stains ONLY (NO catchword -> must yield catchwords=0!)
            im.save(blank_path)

            # Now add a distant dark stain spot left of catchword + compact catchword ("עלי")
            dr.rectangle((165, 1442, 192, 1464), fill=(138, 122, 94))
            for x in (310, 348, 386):
                dr.rectangle((x, 1428, x + 24, 1464), fill=(48, 34, 20))
            im.save(img_path)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(img_path),
                    "--out-dir",
                    str(out_dir),
                    "--lines",
                    "--ink-mode",
                    "bled",
                    "--bg-normalize",
                    "on",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertIn(
                "catchwords=1",
                proc.stdout,
                f"Catchword must be detected even on water-stained normalized background ({proc.stdout})",
            )
            cw_path = out_dir / "catchword.png"
            self.assertTrue(cw_path.exists(), "catchword.png must be written on stained folio")
            cw_im = Image.open(cw_path)
            self.assertLess(
                cw_im.width,
                300,
                f"Catchword crop ({cw_im.width}px) stretched into distant left water stain instead of tight ink run",
            )

            proc_blank = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(blank_path),
                    "--out-dir",
                    str(out_blank),
                    "--lines",
                    "--ink-mode",
                    "bled",
                    "--bg-normalize",
                    "on",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertIn(
                "catchwords=0",
                proc_blank.stdout,
                f"Blank water-stained bottom margin must NOT trigger false catchword ({proc_blank.stdout})",
            )

    def test_30_disambiguate_word_auto_reexecs_isolated_jabert_venv(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as td:
            venv_dir = Path(td) / "jabert_venv"
            bin_dir = venv_dir / "bin"
            bin_dir.mkdir(parents=True)
            fake_py = bin_dir / "python3"
            fake_py.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "print('REEXEC_OK:' + json.dumps({'reexec': os.environ.get('_JABERT_VENV_REEXEC'), 'args': sys.argv[1:]}))\n",
                encoding="utf-8",
            )
            os.chmod(fake_py, 0o755)

            env = dict(os.environ)
            env["JABERT_VENV_DIR"] = str(venv_dir)
            env.pop("_JABERT_VENV_REEXEC", None)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "disambiguate_word.py"),
                    "--word",
                    "ואלבתאב",
                    "--tradition",
                    "oriental-karaite",
                    "--use-jabert",
                    "--context-line",
                    "קאל אלקרקסאני פי ואלבתאב אלאול",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=env,
                check=True,
            )
            # Only expect re-exec when active Python lacks transformers/torch (the standard case)
            import importlib.util
            if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("torch") is None:
                self.assertIn("REEXEC_OK:", proc.stdout)
                payload = json.loads(proc.stdout.split("REEXEC_OK:", 1)[1].strip())
                self.assertEqual(payload["reexec"], "1")
                self.assertIn("--use-jabert", payload["args"])
                self.assertIn("ואלבתאב", payload["args"])

    def test_31_microfilm_ink_retention_and_yellow_shelfmark_label_rejection(self) -> None:
        # Static verification: zero scipy dependency, center-relative mask + yellow label rejection exist
        src = (SCRIPTS / "enhance_manuscript.py").read_text(encoding="utf-8")
        self.assertNotIn("import scipy", src)
        self.assertNotIn("from scipy", src)
        self.assertIn("def detect_fragment_masks(", src)
        self.assertIn("def _is_effectively_grayscale(", src)
        self.assertIn("is_yellow_label", src)
        self.assertIn("is_rect_ruler_or_label", src)

        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return

        import enhance_manuscript as em

        # 1. Grayscale B&W microfilm (white page with dark ink inside black microfilm frame)
        W, H = 900, 1200
        mf = Image.new("L", (W, H), 12)  # black microfilm frame
        dr = ImageDraw.Draw(mf)
        dr.rectangle((90, 90, 810, 1110), fill=236)  # bright white page!
        ink_boxes = []
        for i in range(18):
            y0 = 140 + i * 50
            for x in range(140, 760, 26):
                dr.rectangle((x, y0, x + 14, y0 + 20), fill=28)
                ink_boxes.append((x, y0, x + 14, y0 + 20))

        m_info = em.detect_fragment_masks(mf, mode="auto")
        self.assertTrue(m_info["applied"], "Microfilm black border must trigger mask")
        self.assertTrue(m_info["is_grayscale"], "Microfilm must be detected as grayscale")
        masked_mf, _ = em.apply_fragment_mask(
            mf, m_info["combined_mask_small"], m_info["fill_color"], crop_bbox=None
        )
        # Measure ink retention on page interior: must be >= 85%
        orig_ink = sum(1 for v in mf.crop((95, 95, 805, 1105)).tobytes() if v < 100)
        kept_ink = sum(1 for v in masked_mf.crop((95, 95, 805, 1105)).tobytes() if v < 100)
        self.assertGreater(orig_ink, 1000)
        self.assertGreaterEqual(kept_ink / orig_ink, 0.85, "Microfilm mask must retain >= 85% of page ink")

        # 2. Genizah blue mount + parchment + large (> 5% area!) saturated-yellow Cambridge shelfmark label
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gen_p = root / "genizah_yellow_label.png"
            out_dir = root / "out"
            g = Image.new("RGB", (1000, 1200), (42, 74, 138))  # blue museum mount
            gd = ImageDraw.Draw(g)
            # Parchment fragment (42% of frame)
            gd.polygon([(140, 130), (850, 145), (840, 830), (160, 815)], fill=(214, 198, 166))
            for i in range(12):
                y0 = 180 + i * 50
                for x in range(210, 780, 24):
                    gd.rectangle((x, y0, x + 14, y0 + 22), fill=(52, 38, 24))
            # Large Cambridge yellow shelfmark label (> 5.5% of frame: 460x150 = 69,000 / 1,200,000 = 5.75%!)
            gd.rectangle((260, 960, 720, 1110), fill=(235, 206, 54))
            for x in range(300, 680, 32):
                gd.rectangle((x, 1010, x + 18, 1055), fill=(25, 25, 25))
            g.save(gen_p)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(gen_p),
                    "--out-dir",
                    str(out_dir),
                    "--fragment-mask",
                    "auto",
                    "--lines",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertIn("catchwords=0", proc.stdout, f"Label text must NOT produce a fake catchword ({proc.stdout})")
            meta = json.loads((out_dir / "prep_metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["fragment_mask_applied"])
            self.assertEqual(meta["fragments_count"], 1, "Yellow shelfmark label must NOT be counted as a second fragment")
            self.assertGreaterEqual(meta["rejected_labels_count"], 1, "Stripped yellow shelfmark label must be recorded")
            self.assertLess(meta["fragment_bbox"][3], 950, "Bottom yellow shelfmark label must be cropped out of fragment_bbox")

    def test_32_multi_fragment_independent_deskew_and_prep_metadata(self) -> None:
        src = (SCRIPTS / "enhance_manuscript.py").read_text(encoding="utf-8")
        self.assertIn("prep_metadata.json", src)
        self.assertIn("00_masked_deskewed.png", src)
        self.assertIn("fragments_count", src)

        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img_p = root / "two_fragments.png"
            out_dir = root / "out"
            canvas = Image.new("RGB", (1100, 1300), (36, 68, 132))  # blue backing

            # Fragment 1 (top, tilted +3deg)
            f1 = Image.new("RGB", (760, 420), (216, 200, 168))
            d1 = ImageDraw.Draw(f1)
            for i in range(7):
                y0 = 40 + i * 52
                for x in range(60, 700, 22):
                    d1.rectangle((x, y0, x + 13, y0 + 20), fill=(48, 34, 22))
            f1_rot = f1.rotate(-3.0, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(36, 68, 132))
            canvas.paste(f1_rot, (150, 70))

            # Fragment 2 (bottom, tilted -4deg)
            f2 = Image.new("RGB", (760, 420), (212, 196, 164))
            d2 = ImageDraw.Draw(f2)
            for i in range(7):
                y0 = 40 + i * 52
                for x in range(60, 700, 22):
                    d2.rectangle((x, y0, x + 13, y0 + 20), fill=(48, 34, 22))
            f2_rot = f2.rotate(4.0, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(36, 68, 132))
            canvas.paste(f2_rot, (150, 700))
            canvas.save(img_p)

            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(img_p),
                    "--out-dir",
                    str(out_dir),
                    "--fragment-mask",
                    "auto",
                    "--deskew",
                    "--lines",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            meta = json.loads((out_dir / "prep_metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["fragment_mask_applied"])
            self.assertEqual(meta["fragments_count"], 2, f"Expected 2 fragments, got {meta}")
            self.assertEqual(len(meta["fragments"]), 2)
            self.assertTrue((out_dir / "00_masked_deskewed.png").exists())
            self.assertTrue((out_dir / "fragments" / "frag_01" / "prep_metadata.json").exists())
            self.assertTrue((out_dir / "fragments" / "frag_02" / "prep_metadata.json").exists())
            # Independent deskew angles must point in opposite signs
            a1 = meta["fragments"][0]["deskew_angle"]
            a2 = meta["fragments"][1]["deskew_angle"]
            self.assertGreater(a1, 1.0, f"Fragment 1 should recover positive tilt, got {a1}")
            self.assertLess(a2, -1.0, f"Fragment 2 should recover negative tilt, got {a2}")

    def test_33_coarse_to_fine_deskew_blue_mount_and_boundary_rejection(self) -> None:
        src = (SCRIPTS / "enhance_manuscript.py").read_text(encoding="utf-8")
        self.assertIn("def auto_deskew_detailed(", src)
        self.assertIn("DESKEW-BOUNDARY", src)
        self.assertIn("estimate_kraken_baseline_slope_deg", src)
        self.assertIn("--deskew-min-gain", src)

        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return

        import enhance_manuscript as em

        # 1. Straight text on dark blue mount MUST stay ~0 deg (fixes old ±5° white-triangle bug!)
        straight = Image.new("RGB", (900, 1100), (34, 62, 128))
        ds = ImageDraw.Draw(straight)
        ds.rectangle((140, 140, 760, 960), fill=(214, 200, 170))
        for i in range(14):
            y0 = 185 + i * 52
            for x in range(180, 720, 22):
                ds.rectangle((x, y0, x + 13, y0 + 20), fill=(52, 38, 24))
        _, ang0, _gain0, rej0 = em.auto_deskew_detailed(straight, max_angle=10.0, min_gain_pct=2.0)
        self.assertFalse(rej0)
        self.assertLessEqual(abs(ang0), 0.75, f"Straight blue-mount text must NOT skew to extreme angle (got {ang0})")

        # 2. 3.0-degree tilted fragment -> recovered accurately with positive gain_pct
        tilted = straight.rotate(-3.0, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(34, 62, 128))
        _, ang3, gain3, rej3 = em.auto_deskew_detailed(tilted, max_angle=10.0, min_gain_pct=2.0)
        self.assertFalse(rej3)
        self.assertAlmostEqual(ang3, 3.0, delta=0.8, msg=f"Expected ~+3.0 deg recovery, got {ang3}")
        self.assertGreaterEqual(gain3, 2.0, f"Expected positive deskew gain_pct, got {gain3}")

        # 3. Extreme 12-degree tilt with max_angle=10.0 -> optimum hits ±10° boundary -> rejected back to 0.0°!
        extreme = straight.rotate(-12.0, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(34, 62, 128))
        _, ang_ext, _gain_ext, rej_ext = em.auto_deskew_detailed(extreme, max_angle=10.0, min_gain_pct=2.0)
        self.assertTrue(rej_ext, "Boundary-clamped optimum at ±10deg must set boundary_rejected=True")
        self.assertEqual(ang_ext, 0.0, "Boundary-clamped optimum must leave image at 0.0deg")

    def test_34_two_sided_check_seg_judge_terni_or2525_and_manual_review(self) -> None:
        import run_htr

        # 1. Ben-Zvi 4051 (Terni): 66 full-width main lines + 15 narrow marginal glosses = 81 total vs 39 merged strips
        # Note: list bbox format is ALTO `[x, y, w, h]`
        terni_lines = []
        for i in range(66):
            y = 100 + i * 28
            terni_lines.append({"text": "תשובה", "bbox": [300, y, 1450, 22]})
        for i in range(15):
            y = 140 + i * 85
            terni_lines.append({"text": "הגהה", "bbox": [40, y, 200, 20]})

        g_terni = run_htr.evaluate_segmentation_quality(
            terni_lines,
            text_block_width=1500,
            expected_strip_count=39,
            page_height=2100,
        )
        self.assertTrue(g_terni["passed"], f"Terni dense cursive must pass when Kraken outperforms merged strips: {g_terni}")
        self.assertEqual(g_terni["winner"], "kraken")
        self.assertEqual(g_terni["main_lines_count"], 66)
        self.assertEqual(g_terni["marginal_lines_count"], 15)
        self.assertGreaterEqual(g_terni["pitch_ratio"], 1.45)

        # 2. BL Or. 2525 f. 62v: 26 shattered narrow fragments vs 18 strips + dropped bottom -> strips win
        or_lines = [{"text": "קטע", "bbox": [200 + (i % 4) * 500, 100 + i * 65, 380, 40]} for i in range(26)]
        g_or = run_htr.evaluate_segmentation_quality(
            or_lines,
            text_block_width=2400,
            expected_strip_count=18,
            page_height=3600,
        )
        self.assertFalse(g_or["passed"])
        self.assertEqual(g_or["winner"], "strips")
        self.assertEqual(g_or["recommended_fallback"], "recognize-strips")

        # 3. Equal-count shattered (18 narrow fragments vs 18 strips) -> strips MUST still win!
        shat18 = [{"text": "קטע", "bbox": [200 + (i % 3) * 600, 100 + i * 100, 360, 50]} for i in range(18)]
        g_shat = run_htr.evaluate_segmentation_quality(shat18, text_block_width=0, expected_strip_count=18)
        self.assertFalse(g_shat["passed"])
        self.assertEqual(g_shat["winner"], "strips")

        # 4. Ambiguous mismatch (12 healthy wide lines vs 18 strips -> pitch_ratio < 1.0) -> manual-review!
        ambig = [{"text": "שורה", "bbox": [100, 100 + i * 120, 1500, 60]} for i in range(12)]
        g_amb = run_htr.evaluate_segmentation_quality(ambig, text_block_width=1600, expected_strip_count=18, page_height=1800)
        self.assertFalse(g_amb["passed"])
        self.assertEqual(g_amb["winner"], "manual-review")
        self.assertEqual(g_amb["recommended_fallback"], "manual-review")

    def test_35_fgp_diplomatic_normalization_and_partial_word_brackets(self) -> None:
        import verify_htr_consensus as vhc

        cleaned, info = vhc.normalize_fgp_text("שלום [השלמה] [וי]אמר {מחיקה} ... & # רבנו אמ[ר]")
        self.assertEqual(cleaned, "שלום אמר רבנו אמ")
        self.assertEqual(info["partial_word_bracket_tokens"], 2)
        self.assertEqual(info["partial_word_indices"], [1, 3])

        # Verify evaluate_cer_against_gt with normalize_fgp=True reports partial-word-safe WER
        gt = [("L01", "שלום [השלמה] [וי]אמר {מחיקה} ... רבנו")]
        htr = [{"line_no": 1, "text": "שלום ויאמר רבנו"}]
        rep = vhc.evaluate_cer_against_gt(gt, htr, normalize_fgp=True)
        self.assertTrue(rep["normalize_fgp"])
        self.assertEqual(rep["partial_word_bracket_tokens"], 1)
        # Standard WER counts "אמר" vs "ויאמר" (1/3 = 33.33%), while partial-bracket-safe WER is 0.0%!
        self.assertAlmostEqual(rep["wer_pct"], 33.33, places=1)
        self.assertEqual(rep["wer_excluding_partial_brackets_pct"], 0.0)

        # CLI check with --normalize-fgp
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gt_f = root / "gt.md"
            htr_f = root / "htr.md"
            gt_f.write_text("1. שלום [וי]אמר & ... רבנו\n", encoding="utf-8")
            htr_f.write_text("1. שלום ויאמר רבנו\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "verify_htr_consensus.py"),
                    "evaluate-cer",
                    "--gt",
                    str(gt_f),
                    "--htr",
                    str(htr_f),
                    "--normalize-fgp",
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["partial_word_bracket_tokens"], 1)
            self.assertEqual(payload["wer_excluding_partial_brackets_pct"], 0.0)

    def test_36_nli_referer_and_benchmark_manifest(self) -> None:
        import fetch_iiif

        nli_url = "https://iiif.nli.org.il/IIIFv21/DOCID/21171073120005171/manifest"
        self.assertEqual(fetch_iiif.default_referer_for_url(nli_url), "https://www.nli.org.il/")
        hdrs = fetch_iiif.build_request_headers(nli_url)
        self.assertEqual(hdrs.get("Referer"), "https://www.nli.org.il/")

        # Non-NLI URL should not attach an NLI Referer unless explicitly requested
        cudl_url = "https://cudl.lib.cam.ac.uk/iiif/MS-TS-00013-J-00013-00003"
        self.assertIsNone(fetch_iiif.default_referer_for_url(cudl_url))
        self.assertNotIn("Referer", fetch_iiif.build_request_headers(cudl_url))
        self.assertEqual(
            fetch_iiif.build_request_headers(cudl_url, referer="https://example.org/").get("Referer"),
            "https://example.org/",
        )

        # Verify --help & --list on benchmark_manuscripts.py
        subprocess.run(
            [sys.executable, str(SCRIPTS / "benchmark_manuscripts.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / "benchmark_manuscripts.py"), "--list"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        targets = json.loads(proc.stdout)
        self.assertEqual(len(targets), 9, f"Expected 9 benchmark targets, got {len(targets)}")
        by_id = {t["id"]: t for t in targets}
        self.assertEqual(by_id["ts-as-105-140"]["expected_lines"], 12)
        self.assertEqual(by_id["ts-ns-329-156"]["expected_lines"], 15)
        self.assertEqual(by_id["ts-as-103-157"]["expected_lines"], 9)
        self.assertEqual(by_id["ts-as-110-281"]["expected_lines"], 12)
        self.assertEqual(by_id["ts-h-5-153"]["expected_lines"], 36)
        self.assertEqual(by_id["ts-13j13-3"]["expected_lines"], 18)
        self.assertEqual(by_id["bl-or-2525-62v"]["expected_lines"], 18)
        self.assertEqual(by_id["bl-or-2525-62v"]["expected_catchwords"], 1)
        self.assertIn("Data/0047/or_2525/data/or_2525_TEI.xml", by_id["bl-or-2525-62v"]["openn_tei_url"])
        self.assertEqual(by_id["benzvi-4051-132"]["nli_docid"], "21171073120005171")
        self.assertEqual(by_id["benzvi-4051-132"]["expected_check_seg_winner"], "kraken")

    def test_37_local_bg_two_column_detection_and_export(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import enhance_manuscript as em

        # 1. Aged/stained 2-column Genizah fragment (T-S H 5.153-style) with asymmetric split (~38%)
        #    and strong left-to-right lighting gradient + brownish stain across the gutter
        w, h = 840, 820
        img = Image.new("RGB", (w, h), (222, 206, 178))
        px = img.load()
        for y in range(h):
            for x in range(w):
                grad = int(-28.0 * (x / float(w)))
                stain = -26 if (260 <= x <= 420 and 180 <= y <= 620) else 0
                r = max(80, min(245, 224 + grad + stain))
                g = max(70, min(235, 208 + grad + stain))
                b = max(60, min(215, 178 + grad + stain))
                px[x, y] = (r, g, b)
        draw = ImageDraw.Draw(img)

        # Left column: x in [50..280] (width 230), Gutter: [280..360] (center ~320 = 38.1% < old 40%!),
        # Right column: x in [360..790] (width 430)
        for li in range(12):
            yy = 70 + li * 56
            # Left column crisp Hebrew-like vertical & horizontal strokes
            for gx in range(60, 272, 12):
                draw.rectangle([gx, yy, gx + 6, yy + 18], fill=(38, 28, 20))
                draw.rectangle([gx + 2, yy + 3, gx + 4, yy + 14], fill=(205, 188, 160))
            # Right column crisp Hebrew-like strokes
            for gx in range(372, 780, 12):
                draw.rectangle([gx, yy, gx + 6, yy + 18], fill=(38, 28, 20))
                draw.rectangle([gx + 2, yy + 3, gx + 4, yy + 14], fill=(196, 180, 152))

        cols = em.detect_columns_rtl(img.convert("L"), "auto")
        self.assertEqual(len(cols), 2, f"Expected 2 columns on asymmetric stained spread, got {cols}")
        # RTL order: col1 is right (larger x0), col2 is left (x0 == 0)
        self.assertGreater(cols[0][0], cols[1][0])
        self.assertEqual(cols[1][0], 0)
        split_frac = cols[0][0] / float(w)
        self.assertGreaterEqual(split_frac, 0.32)
        self.assertLessEqual(split_frac, 0.44)

        # Run full CLI and verify columns/col1.png, columns/col2.png, prep_metadata.json, and lines/col{1,2}
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "two_col_stained.png"
            out = root / "out_2col"
            img.save(inp)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(inp),
                    "--out-dir",
                    str(out),
                    "--fragment-mask",
                    "off",
                    "--lines",
                    "--columns",
                    "auto",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertIn("columns=2", proc.stdout)
            self.assertTrue((out / "columns" / "col1.png").exists())
            self.assertTrue((out / "columns" / "col2.png").exists())
            meta = json.loads((out / "prep_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(len(meta["columns"]), 2)
            self.assertEqual(meta["columns"][0]["side"], "right")
            self.assertEqual(meta["columns"][1]["side"], "left")
            c1_lines = list((out / "lines" / "col1").glob("line_*.png"))
            c2_lines = list((out / "lines" / "col2").glob("line_*.png"))
            self.assertGreaterEqual(len(c1_lines), 11, f"Expected ~12 right-column lines, got {len(c1_lines)}")
            self.assertGreaterEqual(len(c2_lines), 11, f"Expected ~12 left-column lines, got {len(c2_lines)}")

        # 2. Single-column stained folio must NOT false-split
        single = Image.new("RGB", (w, h), (225, 212, 188))
        sd = ImageDraw.Draw(single)
        for li in range(12):
            yy = 70 + li * 56
            for gx in range(70, 770, 14):
                sd.rectangle([gx, yy, gx + 7, yy + 18], fill=(35, 25, 18))
        cols_single = em.detect_columns_rtl(single.convert("L"), "auto")
        self.assertEqual(len(cols_single), 1, f"Single-column page must not false-split: {cols_single}")

    def test_38_bimodal_split_tall_bands_and_non_split_guards(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import enhance_manuscript as em

        w, h = 600, 760
        # Case A: 6 normal lines + 1 closely-bridged 2-line merged band (total 8 true lines)
        img = Image.new("L", (w, h), 238)
        d = ImageDraw.Draw(img)

        def _draw_text_row(draw_obj, y_top: int, height: int = 20, x0: int = 70, x1: int = 530) -> None:
            for gx in range(x0, x1, 13):
                draw_obj.rectangle([gx, y_top, gx + 6, y_top + height], fill=32)

        ys = [60, 125, 190, 260, 286, 365, 435, 505]
        for y in ys:
            _draw_text_row(d, y, height=20)
        # Draw a few light descender bridges connecting lines at y=260 and y=286 so projection stays > thresh
        for bx in (150, 290, 420):
            d.rectangle([bx, 279, bx + 4, 287], fill=115)

        bands = em.segment_lines(img, min_line_height=12, pad_ratio=0.38)
        self.assertEqual(len(bands), 8, f"Expected merged pair to split into 8 total lines, got {len(bands)}: {bands}")
        # Verify generous >= 35% top padding on the split halves (line 4 at y=260, line 5 at y=286)
        self.assertLessEqual(bands[3][0], 254, f"Top padding clipped on upper split line: {bands[3]}")
        self.assertLessEqual(bands[4][0], 280, f"Top padding clipped on lower split line: {bands[4]}")

        # Case B: Non-split guards — (1) tall solid decorative heading (height 44px, continuous stems),
        # and (2) normal line with 2 tall lamed ascenders extending 28px upward
        img_guard = Image.new("L", (w, h), 238)
        dg = ImageDraw.Draw(img_guard)
        # Tall decorative heading at y=60..104 (solid vertical strokes throughout, NO deep valley)
        _draw_text_row(dg, 60, height=44)
        # 5 normal lines (height 20px)
        for y in (160, 225, 290, 355, 420):
            _draw_text_row(dg, y, height=20)
        # Add 2 tall lamed ascenders above line at y=290 (only 2 strokes -> fails top-half transition guard!)
        for lx in (180, 390):
            dg.rectangle([lx, 260, lx + 4, 291], fill=32)

        bands_guard = em.segment_lines(img_guard, min_line_height=12, pad_ratio=0.38)
        self.assertEqual(
            len(bands_guard),
            6,
            f"Tall heading + tall lamed ascenders must NOT be falsely split (expected 6 lines, got {len(bands_guard)}): {bands_guard}",
        )

        # Case C: All-pairs-merged folio (T-S AS 103.157-style: 4 pairs with light inter-line bridges -> 8 lines!)
        img_pairs = Image.new("L", (w, h), 238)
        dp = ImageDraw.Draw(img_pairs)
        pair_starts = [70, 210, 350, 490]
        for py in pair_starts:
            _draw_text_row(dp, py, height=20)
            _draw_text_row(dp, py + 26, height=20)
            for bx in (160, 310, 440):
                dp.rectangle([bx, py + 19, bx + 4, py + 27], fill=115)
        bands_pairs = em.segment_lines(img_pairs, min_line_height=12, pad_ratio=0.38)
        self.assertEqual(
            len(bands_pairs),
            8,
            f"Expected 4 merged pairs to split into 8 lines (T-S AS 103.157 guard), got {len(bands_pairs)}: {bands_pairs}",
        )

    def test_39_short_opening_line_rescue_without_catchword_regression(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")

        w, h = 760, 920
        img = Image.new("RGB", (w, h), (236, 226, 206))
        d = ImageDraw.Draw(img)

        # Short 1-2 word opening heading (~16% width, right-aligned like "טומנין" / "כי רם ייי") at y=72..94
        for gx in range(525, 645, 11):
            d.rectangle([gx, 72, gx + 5, 92], fill=(35, 25, 18))

        # 10 full-width main text lines starting at y=145
        for li in range(10):
            yy = 145 + li * 58
            for gx in range(90, 670, 12):
                d.rectangle([gx, yy, gx + 6, yy + 20], fill=(35, 25, 18))

        # Bottom-left catchword below the last line (y=755..775) — must remain catchword, NOT main line!
        for gx in range(110, 185, 11):
            d.rectangle([gx, 755, gx + 5, 775], fill=(42, 30, 22))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "short_opening.png"
            out = root / "prep_out"
            img.save(inp)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(inp),
                    "--out-dir",
                    str(out),
                    "--fragment-mask",
                    "off",
                    "--lines",
                    "--columns",
                    "1",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertIn("lines=11", proc.stdout, f"Expected 11 lines (10 main + 1 rescued short opening), got: {proc.stdout}")
            self.assertIn("catchwords=1", proc.stdout, f"Catchword must still be preserved separately: {proc.stdout}")
            self.assertTrue((out / "catchword.png").exists())

    def test_40_uncovered_ink_eroded_mask_and_auto_oriented_marginalia(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import run_htr

        # Blue Genizah mount around parchment with:
        #   - 10 main horizontal lines in the right/center body
        #   - 45-deg diagonal marginal note in the left margin (T-S 13J13.3-style)
        #   - Smooth low-transition water stain at top (must be IGNORED)
        #   - Outer-edge pencil mark inside the 1% boundary (must be IGNORED by 2% inward erosion)
        w, h = 920, 960
        img = Image.new("RGB", (w, h), (38, 72, 128))  # museum blue backing
        d = ImageDraw.Draw(img)
        px0, py0, px1, py1 = 90, 80, 830, 880
        d.rectangle([px0, py0, px1, py1], fill=(230, 218, 194))

        # Smooth water stain blob in top margin (no sharp stroke transitions -> must be rejected!)
        d.ellipse([360, 110, 560, 175], fill=(195, 180, 152))

        # Outer-edge mark sitting within 1% of the right parchment edge (must be eroded away!)
        for ey in range(180, 240, 8):
            d.rectangle([px1 - 6, ey, px1 - 2, ey + 4], fill=(45, 35, 25))

        # 10 main horizontal lines in right-center body x in [310..770]
        for li in range(10):
            yy = 215 + li * 58
            for gx in range(315, 765, 13):
                d.rectangle([gx, yy, gx + 6, yy + 20], fill=(34, 24, 18))

        # Diagonal (~45deg) marginal note inside left parchment margin (x ~135..265, y ~290..440)
        diag_note = Image.new("RGBA", (170, 64), (0, 0, 0, 0))
        dd = ImageDraw.Draw(diag_note)
        for gx in range(8, 160, 11):
            dd.rectangle([gx, 10, gx + 5, 26], fill=(32, 22, 16, 255))
            dd.rectangle([gx, 36, gx + 5, 52], fill=(32, 22, 16, 255))
        diag_rot = diag_note.rotate(42, expand=True, resample=Image.Resampling.BICUBIC)
        img.paste(diag_rot, (125, 275), diag_rot)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "genizah_diag_margin.png"
            out = root / "prep_out"
            img.save(inp)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(inp),
                    "--out-dir",
                    str(out),
                    "--fragment-mask",
                    "auto",
                    "--lines",
                    "--columns",
                    "1",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertIn("WARNING [UNCOVERED-INK]", proc.stderr, f"Expected UNCOVERED-INK warning in stderr: {proc.stderr}")
            manifest_p = out / "uncovered_regions" / "uncovered_manifest.json"
            self.assertTrue(manifest_p.exists(), "Expected uncovered_manifest.json to be written")
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            regions = manifest.get("regions", [])
            self.assertGreaterEqual(len(regions), 1)
            # Only the diagonal left marginalia should be flagged (water stain & edge mark rejected)
            left_regs = [r for r in regions if r["position"] == "left"]
            self.assertEqual(len(left_regs), 1, f"Expected 1 left marginal region, got {regions}")
            self.assertGreaterEqual(
                abs(left_regs[0]["rotation_deg"]),
                20.0,
                f"Expected diagonal marginalia to auto-rotate upright, got {left_regs[0]}",
            )
            self.assertTrue((out / "uncovered_regions" / left_regs[0]["file"]).exists())
            top_regs = [r for r in regions if r["position"] == "top"]
            self.assertEqual(len(top_regs), 0, f"Smooth water stain must not trigger uncovered region: {regions}")

            meta = json.loads((out / "prep_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["uncovered_regions_count"], len(regions))
            self.assertEqual(meta["uncovered_manifest"], "uncovered_regions/uncovered_manifest.json")

            # Verify run_htr.collect_strip_targets(--include-uncovered) auto-discovers & tags marginalia
            targets = run_htr.collect_strip_targets(out / "lines", include_uncovered=True)
            uncov_targets = [t for t in targets if t["zone"].startswith("Uncovered-")]
            self.assertEqual(len(uncov_targets), len(regions))
            self.assertEqual(uncov_targets[0]["zone"], "Uncovered-left")
            self.assertGreaterEqual(abs(uncov_targets[0]["rotation_deg"]), 20.0)

    def test_41_htr_handoff_resolve_inputs_and_vision_crops(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import run_htr

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_img = root / "raw.png"
            im = Image.new("RGB", (600, 420), (242, 236, 222))
            dr = ImageDraw.Draw(im)
            for li in range(6):
                yy = 40 + li * 55
                for gx in range(40, 540, 14):
                    dr.rectangle([gx, yy, gx + 7, yy + 20], fill=(30, 22, 16))
            im.save(raw_img)

            # 1. resolve_htr_inputs priority: columns (RTL col1, col2) > 00_masked_deskewed.png > raw
            prep = root / "prep"
            prep.mkdir()
            res_raw = run_htr.resolve_htr_inputs(input_path=raw_img, prep_dir=prep)
            self.assertEqual(res_raw["mode"], "raw")
            self.assertEqual(res_raw["inputs"][0]["path"], raw_img)

            masked = prep / "00_masked_deskewed.png"
            im.save(masked)
            res_masked = run_htr.resolve_htr_inputs(input_path=raw_img, prep_dir=prep)
            self.assertEqual(res_masked["mode"], "masked")
            self.assertEqual(res_masked["inputs"][0]["path"], masked)

            col_dir = prep / "columns"
            col_dir.mkdir()
            col1 = col_dir / "col1.png"
            col2 = col_dir / "col2.png"
            im.crop((300, 0, 600, 420)).save(col1)
            im.crop((0, 0, 300, 420)).save(col2)
            res_cols = run_htr.resolve_htr_inputs(input_path=raw_img, prep_dir=prep)
            self.assertEqual(res_cols["mode"], "columns")
            self.assertEqual([x["column"] for x in res_cols["inputs"]], [1, 2])
            self.assertEqual([x["side"] for x in res_cols["inputs"]], ["right", "left"])
            self.assertEqual(res_cols["inputs"][0]["path"], col1)
            self.assertEqual(res_cols["inputs"][1]["path"], col2)

            # 2. Focused 2-4 line polygon groups (clamped to 2..4) + isolated word-only crops + confusion_pairs.png
            alto_p = root / "sample.alto.xml"
            alto_lines = []
            for li in range(6):
                y0 = 36 + li * 55
                y1 = y0 + 28
                alto_lines.append(
                    f'<TextLine ID="L{li + 1}" HPOS="36" VPOS="{y0}" WIDTH="520" HEIGHT="28">'
                    f'<Shape><Polygon POINTS="36 {y0} 556 {y0} 556 {y1} 36 {y1}"/></Shape>'
                    f'<String CONTENT="שלום" WC="0.90" HPOS="40" VPOS="{y0}" WIDTH="80" HEIGHT="24"/>'
                    f"</TextLine>"
                )
            alto_p.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#"><Layout><Page WIDTH="600" HEIGHT="420">'
                '<PrintSpace><TextBlock ID="TB1">' + "".join(alto_lines) + "</TextBlock></PrintSpace>"
                "</Page></Layout></alto>\n",
                encoding="utf-8",
            )

            wt_p = root / "word_targets.json"
            wt_p.write_text(
                json.dumps(
                    {
                        "targets": [
                            {"line_no": 2, "word_index": 1, "bbox": [40, 95, 70, 22], "htr_word": "דבר", "vision_word": "רבר"},
                            {"line_no": 4, "word_index": 3, "bbox": [220, 205, 65, 22], "htr_word": "בני", "vision_word": "כני"},
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            vc_out = root / "vision_crops"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "run_htr.py"),
                    "export-vision-crops",
                    "--image",
                    str(raw_img),
                    "--alto",
                    str(alto_p),
                    "--vision-group-size",
                    "3",
                    "--word-targets",
                    str(wt_p),
                    "--pad-px",
                    "4",
                    "--out-dir",
                    str(vc_out),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            rep = json.loads(proc.stdout)
            self.assertEqual(rep["polygon_groups"]["group_size"], 3)
            self.assertEqual(rep["polygon_groups"]["lines_extracted"], 6)
            self.assertEqual(rep["polygon_groups"]["groups_written"], 2)
            self.assertEqual(rep["isolated_words"]["total_words"], 2)
            self.assertTrue(rep["isolated_words"]["context_stripped"])
            # Tight word crop width (~78px * 3 = 234px) is strictly smaller than full line width (520px * 3)!
            self.assertLess(rep["isolated_words"]["words"][0]["crop_size"][0], 320)
            self.assertTrue((vc_out / "isolated_words" / "confusion_pairs.png").exists())
            self.assertTrue((vc_out / "isolated_words" / "isolated_words_manifest.json").exists())

            # Verify clamping to [2..4] when out-of-range group_size is passed
            clamped_hi = run_htr.export_focused_polygon_groups(raw_img, alto_p, root / "vc_hi", group_size=9)
            self.assertEqual(clamped_hi["group_size"], 4)
            clamped_lo = run_htr.export_focused_polygon_groups(raw_img, alto_p, root / "vc_lo", group_size=1)
            self.assertEqual(clamped_lo["group_size"], 2)

    def test_42_irregular_torn_parchment_polygon_and_blue_fringe_mask_projection(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import enhance_manuscript as em

        # Irregular torn parchment polygon occupying <= 58% of the canvas width on blue museum backing,
        # with an interior lacuna hole showing blue backing and blue tear fringes (B - R > 25)
        w, h = 900, 1000
        img = Image.new("RGB", (w, h), (36, 68, 128))
        d = ImageDraw.Draw(img)

        poly = [
            (220, 75),
            (695, 95),
            (720, 320),
            (665, 580),
            (710, 880),
            (250, 910),
            (195, 610),
            (235, 310),
        ]
        d.polygon(poly, fill=(228, 214, 188))

        # Draw 10 crisp text lines across the torn parchment (y = 140..815, pitch ~75px)
        line_ys = [140 + i * 74 for i in range(10)]
        for idx, yy in enumerate(line_ys):
            x0 = 265 if idx % 2 == 0 else 255
            x1 = 640 if idx < 7 else 620
            for gx in range(x0, x1, 14):
                # Skip over an interior tear hole around x in [415..510], y in [390..515]
                if 405 <= gx <= 520 and 385 <= yy <= 515:
                    continue
                d.rectangle([gx, yy, gx + 6, yy + 22], fill=(38, 28, 20))

        # Punch an interior irregular blue tear hole with pale-blue anti-aliased fringe (B - R > 25)
        d.ellipse([412, 392, 512, 502], fill=(95, 120, 162))
        d.ellipse([420, 400, 504, 494], fill=(36, 68, 128))

        # Run detect_fragment_masks + mask-aware segment_lines
        mask_info = em.detect_fragment_masks(img, mode="auto")
        self.assertTrue(mask_info["applied"], f"Expected fragment mask to activate on blue backing: {mask_info}")
        self.assertGreaterEqual(len(mask_info["fragments"]), 1)
        frag0 = mask_info["fragments"][0]
        bbox = frag0["bbox"]
        cropped_rgb = img.crop(bbox)
        cropped_mask = frag0["mask_small"]
        diag: Dict[str, Any] = {}
        bands = em.segment_lines(
            cropped_rgb.convert("L"),
            min_line_height=12,
            pad_ratio=0.38,
            mask_small=cropped_mask,
            rgb_col=cropped_rgb,
            diagnostics=diag,
        )
        self.assertGreaterEqual(len(bands), 9, f"Torn parchment must NOT collapse into 1-2 bands (got {len(bands)}): {diag}")
        self.assertLessEqual(len(bands), 11, f"Expected ~10 lines on torn parchment, got {len(bands)}: {diag}")
        self.assertFalse(diag.get("stripe_disagreement", True), f"Interior tear hole must not trigger stripe_disagreement: {diag}")
        self.assertIsNotNone(diag.get("pitch_px"), f"Expected anchored pitch_px to be estimated: {diag}")

    def test_43_anchored_pitch_harmonic_snap_fallback_and_tear_aware_stripes(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import math
        import enhance_manuscript as em

        # 1. Harmonic snap: periodic profile with strong 2*P (140px, within lag_max=156) and weaker P (70px) peak
        #    When h_char = 30px, valid Hebrew pitch window is [1.6*30, 3.5*30] = [48, 105].
        #    Autocorrelation peak at lag 140px must snap cleanly to P/2 = 70px!
        prof_2p = [
            10.0 + 4.5 * max(0.0, math.cos(2.0 * math.pi * y / 140.0)) ** 6
            + 7.5 * max(0.0, math.cos(2.0 * math.pi * y / 70.0)) ** 6
            for y in range(960)
        ]
        res_snap = em.estimate_anchored_line_pitch(prof_2p, h_char=30.0)
        self.assertFalse(res_snap["fallback"], f"Strong periodic signal should not fall back: {res_snap}")
        self.assertTrue(res_snap["harmonic_snapped"], f"Expected harmonic snap from 2*P=140px to P=70px: {res_snap}")
        self.assertIsNotNone(res_snap["pitch"])
        self.assertGreaterEqual(res_snap["pitch"], 48.0)
        self.assertLessEqual(res_snap["pitch"], 105.0)
        self.assertAlmostEqual(res_snap["pitch"], 70.0, delta=6.0)

        # 2. Weak autocorrelation peak (< 0.25) -> automatic fallback (pitch=None, fallback=True)
        prof_weak = [5.0 for _ in range(600)]
        for sp in (42, 131, 289, 341, 517):
            for dy in range(-5, 6):
                prof_weak[sp + dy] = 18.0 - abs(dy) * 2.0
        res_weak = em.estimate_anchored_line_pitch(prof_weak, h_char=26.0, min_autocorr_peak=0.25)
        self.assertTrue(res_weak["fallback"], f"Aperiodic weak-peak profile must trigger fallback: {res_weak}")
        self.assertIsNone(res_weak["pitch"])

        # 3. Tear-aware vertical stripes: a line visible ONLY in the right stripe because the left side is torn away
        #    must be retained WITHOUT falsely marking stripe_disagreement!
        w, h = 840, 860
        img_tear = Image.new("RGB", (w, h), (36, 68, 128))
        dt = ImageDraw.Draw(img_tear)
        # L-shaped torn parchment: top 3 lines only exist on the right half (x=460..790);
        # bottom 7 lines span full width (x=70..790)
        dt.polygon([(450, 50), (800, 50), (800, 810), (60, 810), (60, 275), (450, 275)], fill=(230, 218, 194))
        for li in range(10):
            yy = 90 + li * 70
            x0 = 475 if li < 3 else 90
            for gx in range(x0, 775, 13):
                dt.rectangle([gx, yy, gx + 6, yy + 20], fill=(35, 25, 18))

        mi = em.detect_fragment_masks(img_tear, mode="auto")
        self.assertTrue(mi["applied"])
        f_tear = mi["fragments"][0]
        crop_tear = img_tear.crop(f_tear["bbox"])
        diag_tear: Dict[str, Any] = {}
        bands_tear = em.segment_lines(
            crop_tear.convert("L"),
            min_line_height=12,
            mask_small=f_tear["mask_small"],
            rgb_col=crop_tear,
            diagnostics=diag_tear,
        )
        self.assertGreaterEqual(len(bands_tear), 9, f"Expected torn-corner lines to be preserved (got {len(bands_tear)}): {diag_tear}")
        self.assertLessEqual(len(bands_tear), 11, f"Expected ~10 lines on L-shaped tear, got {len(bands_tear)}: {diag_tear}")
        self.assertFalse(
            diag_tear.get("stripe_disagreement", False),
            f"Lines missing only due to torn parchment must NOT trigger stripe_disagreement: {diag_tear}",
        )

    def test_44_opposing_tilt_bifolium_per_column_deskew_and_orig_coord_check_seg(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import enhance_manuscript as em
        import run_htr

        # Build a 2-column bifolium with opposing page tilts (+3.0 deg on right page, -2.5 deg on left page)
        col_w, col_h = 560, 780
        bg = (228, 216, 192)

        def _make_page(tilt_deg: float) -> Image.Image:
            p = Image.new("RGB", (col_w, col_h), bg)
            dp = ImageDraw.Draw(p)
            for li in range(10):
                yy = 85 + li * 62
                for gx in range(55, col_w - 55, 14):
                    dp.rectangle([gx, yy, gx + 6, yy + 20], fill=(34, 24, 18))
            return p.rotate(tilt_deg, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=bg)

        left_col = _make_page(-2.5)
        right_col = _make_page(3.0)
        gutter = 110
        spread = Image.new("RGB", (col_w * 2 + gutter, col_h), bg)
        spread.paste(left_col, (0, 0))
        spread.paste(right_col, (col_w + gutter, 0))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "bifolium_opposing.png"
            out = root / "prep_bifolium"
            spread.save(inp)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(inp),
                    "--out-dir",
                    str(out),
                    "--fragment-mask",
                    "off",
                    "--deskew",
                    "--lines",
                    "--columns",
                    "auto",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertIn("columns=2", proc.stdout, f"Expected auto 2-column split on bifolium: {proc.stdout}")
            meta = json.loads((out / "prep_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(len(meta["columns"]), 2)
            # Gutter cut should sit near the center of the empty gutter (~col_w + gutter/2 = 615)
            right_x0 = meta["columns"][0]["bbox"][0]
            self.assertGreaterEqual(right_x0, col_w - 25)
            self.assertLessEqual(right_x0, col_w + gutter + 25)
            # Independent per-column deskew should recover ~10 lines on EACH column (~20 total)
            orig_boxes = meta.get("original_image_line_boxes") or []
            self.assertGreaterEqual(len(orig_boxes), 18, f"Expected >= 18 total lines across opposing-tilt columns, got {len(orig_boxes)}")
            self.assertLessEqual(len(orig_boxes), 22, f"Expected <= 22 total lines across opposing-tilt columns, got {len(orig_boxes)}")

            # Verify invert_point_through_chain round-trip accuracy on crop + rotate chain
            chain = [
                {"op": "crop", "dx": 40, "dy": 30},
                {"op": "rotate", "angle_deg": 3.5, "in_size": [500, 600], "out_size": [536, 630]},
            ]
            ox, oy = em.invert_point_through_chain(268.0, 315.0, chain)
            self.assertAlmostEqual(ox, 290.0, delta=1.5)
            self.assertAlmostEqual(oy, 330.0, delta=1.5)

            # Verify run_htr.py check-seg --prep-meta compares ALTO lines in original_image coordinate space
            alto_lines = []
            for idx, ob in enumerate(orig_boxes):
                x0, y0, x1, y1 = ob["bbox"]
                alto_lines.append(
                    f'<TextLine ID="L{idx + 1}" HPOS="{x0}" VPOS="{y0}" WIDTH="{max(10, x1 - x0)}" HEIGHT="{max(8, y1 - y0)}">'
                    f'<String CONTENT="שורה" WC="0.92" HPOS="{x0}" VPOS="{y0}" WIDTH="{max(10, x1 - x0)}" HEIGHT="{max(8, y1 - y0)}"/>'
                    f"</TextLine>"
                )
            alto_p = root / "bifolium.alto.xml"
            alto_p.write_text(
                f'<?xml version="1.0" encoding="UTF-8"?><alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">'
                f'<Layout><Page WIDTH="{spread.width}" HEIGHT="{spread.height}"><PrintSpace><TextBlock ID="TB1">'
                + "".join(alto_lines)
                + "</TextBlock></PrintSpace></Page></Layout></alto>\n",
                encoding="utf-8",
            )
            cs_proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "run_htr.py"),
                    "check-seg",
                    "--htr",
                    str(alto_p),
                    "--prep-meta",
                    str(out / "prep_metadata.json"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            cs_rep = json.loads(cs_proc.stdout)
            self.assertEqual(cs_rep["coord_space"], "original_image")
            self.assertGreaterEqual(cs_rep["orig_coord_y_match_ratio"], 0.85, f"Expected original-coord Y-match >= 0.85: {cs_rep}")

    def test_45_cardboard_mat_white_ruler_rejection_and_diagonal_marginalia_guard(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import enhance_manuscript as em

        # 1. Border-connected pale-gray cardboard mat + white shelfmark/ruler card must be stripped by detect_fragment_masks
        w, h = 920, 1080
        img = Image.new("RGB", (w, h), (208, 206, 202))  # pale-gray cardboard mat border
        d = ImageDraw.Draw(img)
        # Inner dark/blue cutout well
        d.rectangle([70, 75, 850, 995], fill=(42, 66, 114))
        # White rectangular ruler/shelfmark card at bottom of cutout
        d.rectangle([160, 885, 740, 965], fill=(246, 246, 244))
        for rx in range(190, 710, 20):
            d.rectangle([rx, 900, rx + 3, 940], fill=(35, 35, 35))
        # Warm parchment fragment inside cutout
        d.rectangle([170, 130, 760, 825], fill=(224, 206, 174))
        for li in range(9):
            yy = 175 + li * 66
            for gx in range(215, 720, 14):
                d.rectangle([gx, yy, gx + 6, yy + 20], fill=(40, 28, 20))

        m = em.detect_fragment_masks(img, mode="auto")
        self.assertTrue(m["applied"], f"Cardboard mat + white ruler must be masked out: {m}")
        self.assertGreaterEqual(len(m["fragments"]), 1)
        bx0, by0, bx1, by1 = m["fragments"][0]["bbox"]
        self.assertGreaterEqual(bx0, 120, f"Left cardboard frame was not stripped: bbox={(bx0, by0, bx1, by1)}")
        self.assertLessEqual(bx1, 800, f"Right cardboard frame was not stripped: bbox={(bx0, by0, bx1, by1)}")
        self.assertLessEqual(by1, 865, f"Bottom white ruler/cardboard was not stripped: bbox={(bx0, by0, bx1, by1)}")

        # 2. Diagonal marginalia guard: horizontal body lines grazed at one edge are preserved,
        #    while a pure >60% diagonal (>=18deg) note in the margin is rejected from main body lines
        #    and captured in uncovered_regions with non-zero rotation!
        w2, h2 = 900, 940
        img2 = Image.new("RGB", (w2, h2), (38, 70, 124))
        d2 = ImageDraw.Draw(img2)
        d2.rectangle([80, 70, 820, 870], fill=(230, 218, 194))
        # 10 horizontal body lines in the main body [290..760]
        for li in range(10):
            yy = 165 + li * 62
            for gx in range(295, 755, 13):
                d2.rectangle([gx, yy, gx + 6, yy + 20], fill=(34, 24, 18))
        # Diagonal ~40deg marginal block in left margin grazing lines 3..5 at the left edge
        diag_note = Image.new("RGBA", (175, 62), (0, 0, 0, 0))
        dd = ImageDraw.Draw(diag_note)
        for gx in range(8, 165, 11):
            dd.rectangle([gx, 10, gx + 5, 25], fill=(32, 22, 16, 255))
            dd.rectangle([gx, 36, gx + 5, 51], fill=(32, 22, 16, 255))
        diag_rot = diag_note.rotate(40, expand=True, resample=Image.Resampling.BICUBIC)
        img2.paste(diag_rot, (115, 270), diag_rot)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp2 = root / "diag_guard.png"
            out2 = root / "prep_diag"
            img2.save(inp2)
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(inp2),
                    "--out-dir",
                    str(out2),
                    "--fragment-mask",
                    "auto",
                    "--lines",
                    "--columns",
                    "1",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            meta2 = json.loads((out2 / "prep_metadata.json").read_text(encoding="utf-8"))
            orig_lines_2 = meta2.get("original_image_line_boxes") or []
            self.assertEqual(len(orig_lines_2), 10, f"All 10 horizontal body lines must be preserved: {len(orig_lines_2)}")
            um = json.loads((out2 / "uncovered_regions" / "uncovered_manifest.json").read_text(encoding="utf-8"))
            rot_regs = [r for r in (um.get("regions") or []) if abs(float(r.get("rotation_deg", 0.0))) >= 15.0]
            self.assertGreaterEqual(len(rot_regs), 1, f"Diagonal marginalia must be exported with non-zero rotation: {um}")

    def test_46_split_spread_microfilm_ink_retention_no_check_and_nli_fl_id(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import benchmark_manuscripts as bm

        # 1. Wide B&W 2-page microfilm spread with dark central spine gutter -> --split-spread splits into 2 RTL pages
        #    and retains >= 85% grayscale ink!
        w, h = 1520, 920
        spread = Image.new("L", (w, h), 226)
        ds = ImageDraw.Draw(spread)
        # Outer dark microfilm borders + dark central spine band at x in [725..795]
        ds.rectangle([0, 0, 45, h], fill=18)
        ds.rectangle([w - 45, 0, w, h], fill=18)
        ds.rectangle([0, 0, w, 35], fill=18)
        ds.rectangle([0, h - 35, w, h], fill=18)
        ds.rectangle([725, 0, 795, h], fill=28)

        # Left page (folio verso): 9 lines; Right page (folio recto): 9 lines
        for li in range(9):
            yy = 100 + li * 82
            for gx in range(95, 685, 14):
                ds.rectangle([gx, yy, gx + 6, yy + 20], fill=32)
            for gx in range(835, 1425, 14):
                ds.rectangle([gx, yy, gx + 6, yy + 20], fill=32)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "microfilm_spread.png"
            out = root / "prep_spread"
            spread.save(inp)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(inp),
                    "--out-dir",
                    str(out),
                    "--fragment-mask",
                    "auto",
                    "--split-spread",
                    "--lines",
                    "--columns",
                    "1",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertIn("split_spread=2pages", proc.stdout.lower(), f"Expected split_spread in CLI output: {proc.stdout}")
            meta = json.loads((out / "prep_metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["split_spread"])
            self.assertIsNotNone(meta.get("split_x"))
            self.assertGreaterEqual(meta["split_x"], 680)
            self.assertLessEqual(meta["split_x"], 840)
            self.assertGreaterEqual(float(meta.get("grayscale_ink_retention_pct") or 0.0), 85.0)
            self.assertEqual(len(meta.get("spread_pages") or []), 2)
            self.assertTrue((out / "07_lines_overview.png").exists())
            self.assertGreaterEqual(len(meta.get("original_image_line_boxes") or []), 16)

        # 2. Honest "no-check" status in benchmark_manuscripts when zero assertions are configured
        status_nc, _checks_nc = bm.evaluate_target_assertions(
            {"id": "unverified-sample"}, detected_lines=25, catchwords=0, meta={}
        )
        self.assertEqual(status_nc, "no-check")

        # 3. _select_nli_canvas matches explicit nli_fl_id (FL21914919) regardless of canvas label/index
        fake_canvases = [
            {"id": "https://iiif.nli.org.il/canvas/c1", "label": "Page 131", "image_url": "https://iiif.nli.org.il/IIIFv21/FL00000001/full/max/0/default.jpg"},
            {"id": "https://iiif.nli.org.il/canvas/c2", "label": "Page 999", "image_url": "https://iiif.nli.org.il/IIIFv21/FL21914919/full/max/0/default.jpg"},
        ]
        chosen = bm._select_nli_canvas(fake_canvases, {"id": "benzvi-4051-132", "nli_fl_id": "FL21914919", "page_index": 1})
        self.assertIn("FL21914919", chosen["image_url"])

        # 4. --list --split holdout returns the 3 frozen held-out Genizah targets
        proc_h = subprocess.run(
            [sys.executable, str(SCRIPTS / "benchmark_manuscripts.py"), "--list", "--split", "holdout"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        holdouts = json.loads(proc_h.stdout)
        self.assertEqual(len(holdouts), 3)
        self.assertEqual({t["id"] for t in holdouts}, {"ts-e1-1", "ts-g1-1", "ts-13j13-1"})

    def test_47_interior_short_square_script_paragraph_ending_rescue(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import enhance_manuscript as em

        # Simulate a classical square-script Hebrew Mishnah/Genizah folio (like T-S AS 105.140)
        # where letters are hollow rectangles (heavy top roof + bottom base + thin vertical stems),
        # and line 4 is a short 1-word paragraph-ending line (~11% width, e.g. "בלבד") sitting at
        # grid position 1*P below line 3 and 1*P above line 5!
        w, h = 920, 1020
        img = Image.new("RGB", (w, h), (36, 68, 128))
        d = ImageDraw.Draw(img)
        d.rectangle([50, 45, 870, 975], fill=(230, 218, 192))

        def _draw_hollow_square_word(x_start: int, y_top: int, n_letters: int, lh: int = 30) -> None:
            for k in range(n_letters):
                lx = x_start + k * 24
                # Top horizontal roof bar (5px)
                d.rectangle([lx, y_top, lx + 17, y_top + 5], fill=(32, 22, 16))
                # Bottom horizontal base bar (5px)
                d.rectangle([lx, y_top + lh - 5, lx + 17, y_top + lh], fill=(32, 22, 16))
                # Thin vertical walls leaving a hollow white interior (~18px tall)
                d.rectangle([lx + 14, y_top, lx + 17, y_top + lh], fill=(32, 22, 16))
                d.rectangle([lx, y_top + 10, lx + 3, y_top + lh], fill=(32, 22, 16))

        pitch = 88
        for li in range(10):
            yy = 85 + li * pitch
            if li == 3:
                # Short 1-word paragraph ending (~96px = 11.7% of text width)
                _draw_hollow_square_word(235, yy, n_letters=4, lh=30)
            else:
                # Full-width text line (25 square letters)
                for gx in range(110, 810, 110):
                    _draw_hollow_square_word(gx, yy, n_letters=4, lh=30)

        mi = em.detect_fragment_masks(img, mode="auto")
        self.assertTrue(mi["applied"])
        f0 = mi["fragments"][0]
        crop = img.crop(f0["bbox"])
        diag: Dict[str, Any] = {}
        bands = em.segment_lines(
            crop.convert("L"),
            min_line_height=12,
            mask_small=f0["mask_small"],
            rgb_col=crop,
            diagnostics=diag,
        )
        self.assertEqual(
            len(bands),
            10,
            f"Short 1-word hollow square-script paragraph ending must be rescued cleanly into 10 lines (got {len(bands)}): {diag}",
        )

    def test_48_benchmark_evaluate_cer_multiline_concat_and_raw_ab_delta(self) -> None:
        import benchmark_manuscripts as bm

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gt_dir = root / "gt"
            htr_dir = root / "htr"
            raw_dir = root / "htr_raw"
            gt_dir.mkdir()
            (htr_dir / "ts-h-5-153").mkdir(parents=True)
            (raw_dir / "ts-h-5-153").mkdir(parents=True)

            # Ground truth with FGP diplomatic brackets
            (gt_dir / "ts-h-5-153.txt").write_text(
                "1. שלום [השלמה] [וי]אמר רבנו\n"
                "2. כל היוצא מן העץ אין מדליקין בו\n",
                encoding="utf-8",
            )
            # Multi-column RTL HTR outputs (col1 + col2 -> must concatenate in order!)
            (htr_dir / "ts-h-5-153" / "col1_htr_lines.json").write_text(
                json.dumps({"lines": [{"line_no": 1, "text": "שלום ויאמר רבנו"}]}, ensure_ascii=False),
                encoding="utf-8",
            )
            (htr_dir / "ts-h-5-153" / "col2_htr_lines.json").write_text(
                json.dumps({"lines": [{"line_no": 1, "text": "כל היוצא מן העץ אין מדליקין בו"}]}, ensure_ascii=False),
                encoding="utf-8",
            )
            # Noisier raw-scan HTR baseline (higher CER/WER)
            (raw_dir / "ts-h-5-153" / "raw_htr_lines.json").write_text(
                json.dumps(
                    {
                        "lines": [
                            {"line_no": 1, "text": "שלוס יאמר רבו"},
                            {"line_no": 2, "text": "כל היצא מן העץ אן מדלקין בי"},
                        ]
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            # Verify CLI evaluate-cer JSON output + raw-vs-v4.6 A/B ΔCER
            proc_json = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "benchmark_manuscripts.py"),
                    "evaluate-cer",
                    "--htr-dir",
                    str(htr_dir),
                    "--gt-dir",
                    str(gt_dir),
                    "--raw-htr-dir",
                    str(raw_dir),
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            rep = json.loads(proc_json.stdout)
            self.assertEqual(rep["evaluated_count"], 1)
            row = rep["rows"][0]
            self.assertEqual(row["id"], "ts-h-5-153")
            self.assertEqual(row["htr_lines"], 2, "Multi-column HTR JSONs must be concatenated into 2 lines")
            self.assertEqual(row["wer_excl_partial_pct"], 0.0)
            self.assertLess(row["cer_pct"], row["raw_cer_pct"])
            self.assertLess(row["cer_delta_pct"], 0.0, f"Expected negative ΔCER improvement vs raw: {row}")

            # Verify Markdown rendering includes CER/WER and ΔCER columns
            md = bm.render_cer_summary_md(rep)
            self.assertIn("Raw CER", md)
            self.assertIn("ΔCER", md)
            self.assertIn("ts-h-5-153", md)

            # Verify render_summary_md displays CER / WER column when present on benchmark rows
            sum_md = bm.render_summary_md(
                [
                    {
                        "id": "ts-h-5-153",
                        "split": "dev",
                        "shelfmark": "T-S H 5.153",
                        "status": "pass",
                        "detected_lines": 36,
                        "expected_lines": 36,
                        "line_tolerance": 2,
                        "deskew_angle": -2.0,
                        "deskew_gain_pct": 33.2,
                        "download_source": "CUDL-IIIF",
                        "image_dimensions": "2000x1077",
                        "elapsed_s": 14.5,
                        "checks": ["lines=36 (ok vs 36±2)"],
                        "cer_pct": 4.2,
                        "wer_pct": 11.5,
                        "cer_delta_pct": -9.8,
                    }
                ]
            )
            self.assertIn("CER / WER", sum_md)
            self.assertIn("4.20% / 11.50%", sum_md)
            self.assertIn("Δ-9.80pp", sum_md)

    def test_49_v47_three_column_rtl_and_decoration_not_fourth_col(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import enhance_manuscript as em

        # 3-column Catalan-style Bible page + dense left micrography carpet (should NOT become a 4th column)
        w, h = 1500, 1200
        img = Image.new("RGB", (w, h), (236, 226, 204))
        d = ImageDraw.Draw(img)

        # Left micrography carpet: dense diagonal/crosshatch mesh with no regular body line pitch
        for yy in range(180, 1020, 7):
            d.line([(65, yy), (215, yy + 4)], fill=(45, 36, 28), width=2)
        for xx in range(70, 215, 9):
            d.line([(xx, 180), (xx + 3, 1020)], fill=(55, 44, 34), width=2)

        # 3 genuine RTL columns (Col 3 left: 320..610, Col 2 center: 710..1000, Col 1 right: 1100..1390)
        col_spans = [(320, 610), (710, 1000), (1100, 1390)]
        for x0, x1 in col_spans:
            for li in range(20):
                yy = 140 + li * 46
                for wx in range(x0 + 8, x1 - 36, 44):
                    d.rectangle([wx, yy, wx + 32, yy + 16], fill=(28, 22, 18))

        det = em._detect_columns_detailed(img.convert("L"), mode="auto")
        cols = det["columns"]
        decos = det["decoration_blocks_full"]
        self.assertEqual(len(cols), 3, f"Expected strictly 3 RTL columns (micrography rejected), got {len(cols)}: cols={cols}, decos={decos}")
        # Verify RTL ordering: Col 1 rightmost, Col 2 center, Col 3 leftmost
        self.assertGreater(cols[0][0], cols[1][0])
        self.assertGreater(cols[1][0], cols[2][0])
        self.assertGreaterEqual(len(decos), 1, f"Expected left micrography carpet in decoration_blocks, got {decos}")

    def test_50_v47_pre_column_full_width_bands_isolation(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")

        # 2-column Bible folio with 1 top Masora Magna full-width line + 2 bottom Masora Magna lines
        w, h = 1100, 1350
        img = Image.new("RGB", (w, h), (236, 225, 200))
        d = ImageDraw.Draw(img)

        def _draw_script_line(x0: int, x1: int, y0: int, lh: int = 16, step: int = 18) -> None:
            for lx in range(x0, x1 - 12, step):
                # Open-legged Hebrew-like glyph (~35% ink fill across every row, no vertical hollow waist)
                d.rectangle([lx, y0, lx + 11, y0 + 2], fill=(28, 22, 16))
                d.rectangle([lx + 2, y0, lx + 4, y0 + lh], fill=(28, 22, 16))
                d.rectangle([lx + 8, y0, lx + 10, y0 + lh], fill=(28, 22, 16))

        # Top full-width Masora Magna band (crosses central gutter!)
        _draw_script_line(130, 960, 95, lh=16, step=18)

        # 2 body columns: 16 lines each (y=210..990)
        for x0, x1 in [(130, 480), (610, 960)]:
            for li in range(16):
                yy = 210 + li * 48
                _draw_script_line(x0 + 6, x1 - 6, yy, lh=18, step=18)

        # 2 bottom full-width Masora Magna bands (cross central gutter!)
        for bi in range(2):
            yy = 1090 + bi * 34
            _draw_script_line(130, 960, yy, lh=14, step=18)

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "fw_2col.png"
            out = Path(td) / "out"
            img.save(inp)
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(inp),
                    "--out-dir",
                    str(out),
                    "--lines",
                    "--columns",
                    "auto",
                    "--no-trim-borders",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            meta = json.loads((out / "prep_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(len(meta["columns"]), 2, f"Expected 2 columns: {meta.get('columns')}")
            col_counts = [int(c["lines_count"]) for c in meta["columns"]]
            self.assertEqual(col_counts, [16, 16], f"Full-width bands must NOT be duplicated into columns: {col_counts}")
            fw_bands = meta.get("full_width_bands") or []
            self.assertEqual(len(fw_bands), 3, f"Expected 3 isolated full-width bands (1 top + 2 bottom), got {len(fw_bands)}: {fw_bands}")
            for fb in fw_bands:
                self.assertTrue((out / fb["file"]).exists(), f"Missing exported FW strip: {fb}")

    def test_51_v47_display_line_giant_glyph_protection(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import enhance_manuscript as em

        # Single column with 10 normal body lines + 2 giant hollow-square display headers (~2.5x normal height)
        w, h = 680, 1280
        img = Image.new("RGB", (w, h), (235, 224, 200))
        d = ImageDraw.Draw(img)

        def _draw_normal_line(y0: int) -> None:
            for wx in range(80, 580, 44):
                d.rectangle([wx, y0, wx + 30, y0 + 18], fill=(28, 22, 16))

        def _draw_giant_hollow_word(y0: int, lh: int = 62) -> None:
            # Draw 4 giant hollow-square letters (heavy roof + heavy base + thin vertical stems)
            for k in range(4):
                lx = 200 + k * 68
                d.rectangle([lx, y0, lx + 48, y0 + 11], fill=(22, 16, 12))
                d.rectangle([lx, y0 + lh - 11, lx + 48, y0 + lh], fill=(22, 16, 12))
                d.rectangle([lx + 40, y0, lx + 48, y0 + lh], fill=(22, 16, 12))
                d.rectangle([lx, y0 + 14, lx + 8, y0 + lh], fill=(22, 16, 12))

        y = 70
        for idx in range(12):
            if idx in (4, 8):
                y += 14
                _draw_giant_hollow_word(y, lh=62)
                y += 96
            else:
                _draw_normal_line(y)
                y += 54

        diag: Dict[str, Any] = {}
        bands = em.segment_lines(img.convert("L"), min_line_height=12, rgb_col=img, diagnostics=diag)
        self.assertEqual(len(bands), 12, f"Expected 12 total lines (10 body + 2 intact display headers), got {len(bands)}: {diag}")
        self.assertGreaterEqual(
            int(diag.get("display_lines_count", 0)),
            2,
            f"Expected >= 2 display_lines tagged without splitting: {diag}",
        )

    def test_52_v47_review_gate_inset_frame_and_recognize_strips_block(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")

        # Synthetic Munich-Talmud style page: full-width Gemara lines at top & bottom,
        # middle zone has a left narrow inset Mishnah block (tighter pitch) beside wider right Gemara block.
        w, h = 1100, 1450
        img = Image.new("RGB", (w, h), (235, 224, 198))
        d = ImageDraw.Draw(img)

        # Top 9 full-width Gemara lines (y=40..380)
        for i in range(9):
            yy = 40 + i * 38
            for wx in range(100, 990, 26):
                d.rectangle([wx, yy, wx + 18, yy + 24], fill=(28, 22, 16))
                d.rectangle([wx + 4, yy + 5, wx + 13, yy + 19], fill=(235, 224, 198))

        # Middle L-shaped inset zone (y=390..870, cleanly spanning [0.28..0.56] window):
        # Right wide Gemara block (x=490..990), pitch=40, tall glyphs (24px)
        for i in range(12):
            yy = 392 + i * 40
            for wx in range(490, 990, 26):
                d.rectangle([wx, yy, wx + 18, yy + 24], fill=(28, 22, 16))
                d.rectangle([wx + 4, yy + 5, wx + 13, yy + 19], fill=(235, 224, 198))
        # Left inset Mishnah block (x=100..400), tighter pitch=25, smaller glyphs (12px) + phase offset
        for i in range(19):
            yy = 404 + i * 25
            for wx in range(100, 400, 18):
                d.rectangle([wx, yy, wx + 12, yy + 12], fill=(32, 24, 18))
                d.rectangle([wx + 3, yy + 3, wx + 9, yy + 9], fill=(235, 224, 198))

        # Bottom 14 full-width Gemara lines (y=885..1410)
        for i in range(14):
            yy = 885 + i * 38
            for wx in range(100, 990, 26):
                d.rectangle([wx, yy, wx + 18, yy + 24], fill=(28, 22, 16))
                d.rectangle([wx + 4, yy + 5, wx + 13, yy + 19], fill=(235, 224, 198))

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "talmud_inset.png"
            out = Path(td) / "out"
            img.save(inp)
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(inp),
                    "--out-dir",
                    str(out),
                    "--lines",
                    "--columns",
                    "auto",
                    "--no-trim-borders",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            meta_p = out / "prep_metadata.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            self.assertTrue(
                meta.get("segmentation_review_required"),
                f"Inset-frame Talmud page must trigger segmentation_review_required=True: {meta.get('review_reasons')}",
            )
            self.assertEqual(meta.get("recommended_engine"), "kraken")
            reasons_s = " ".join(meta.get("review_reasons") or [])
            self.assertIn("complex_inset_frame", reasons_s, f"Expected complex_inset_frame reason, got {meta.get('review_reasons')}")

            # Verify run_htr.py recognize-strips blocks flagged prep_metadata.json with exit code 2!
            blk = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "run_htr.py"),
                    "recognize-strips",
                    "--lines-dir",
                    str(out / "lines"),
                    "--prep-meta",
                    str(meta_p),
                    "--out-dir",
                    str(Path(td) / "htr_out"),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(blk.returncode, 2, f"Expected exit code 2 on review-flagged strips, got {blk.returncode}: {blk.stderr}")
            self.assertIn("ERROR [REVIEW-REQUIRED]", blk.stderr)

    def test_53_v47_masora_parva_horizontal_trim_to_uncovered(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")

        # 2-column codex with vertical Masora Parva marginal notes in outer right & inter-column margins
        w, h = 1280, 1200
        img = Image.new("RGB", (w, h), (236, 226, 204))
        d = ImageDraw.Draw(img)

        # 2 body columns: left x=220..550, right x=720..1050 (20 dense lines each)
        for x0, x1 in [(220, 550), (720, 1050)]:
            for li in range(20):
                yy = 130 + li * 46
                for wx in range(x0 + 4, x1 - 30, 40):
                    d.rectangle([wx, yy, wx + 28, yy + 18], fill=(26, 20, 15))

        # Sparse outer-right Masora Parva notes (x=1100..1155) at 3 heights
        for yy in (260, 540, 820):
            d.rectangle([1100, yy, 1148, yy + 13], fill=(42, 34, 26))
            d.rectangle([1105, yy + 18, 1145, yy + 30], fill=(42, 34, 26))

        # Sparse outer-left Masora Parva notes (x=105..158) at 3 heights
        for yy in (310, 610, 870):
            d.rectangle([105, yy, 154, yy + 13], fill=(42, 34, 26))
            d.rectangle([110, yy + 18, 150, yy + 30], fill=(42, 34, 26))

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "masora_parva.png"
            out = Path(td) / "out"
            img.save(inp)
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(inp),
                    "--out-dir",
                    str(out),
                    "--lines",
                    "--columns",
                    "auto",
                    "--no-trim-borders",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            meta = json.loads((out / "prep_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(len(meta["columns"]), 2)
            # Column 1 (right) text width should stay tight (~330px), excluding x=1100..1155 Masora Parva
            col1_tw = int(meta["columns"][0]["text_width_px"])
            self.assertLess(col1_tw, 405, f"Masora Parva should be trimmed out of Col 1 width (got {col1_tw}px)")
            self.assertGreaterEqual(
                int(meta.get("uncovered_regions_count", 0)),
                1,
                f"Trimmed Masora Parva should be captured in uncovered_regions: {meta.get('uncovered_regions_count')}",
            )

    def test_54_v47_adjacent_page_classification_and_catchword_stain_guard(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import enhance_manuscript as em

        # 1. Full unmasked folio with a facing-page sliver along the extreme right edge (x=965..995)
        w, h = 1000, 1200
        img = Image.new("RGB", (w, h), (236, 226, 204))
        d = ImageDraw.Draw(img)
        for li in range(18):
            yy = 120 + li * 48
            for wx in range(180, 810, 44):
                d.rectangle([wx, yy, wx + 32, yy + 18], fill=(28, 22, 16))
        # Adjacent facing-page sliver of handwriting along the extreme right edge (x=925..985, within <=5.5% of right edge)
        for li in range(8):
            yy = 260 + li * 48
            for lx in (928, 944, 960):
                d.rectangle([lx, yy, lx + 11, yy + 3], fill=(32, 24, 18))
                d.rectangle([lx + 8, yy, lx + 11, yy + 18], fill=(32, 24, 18))
                d.rectangle([lx, yy + 15, lx + 11, yy + 18], fill=(32, 24, 18))
        # Small isolated round ink stain below the last line (NOT a catchword!)
        d.ellipse([240, 1020, 266, 1036], fill=(45, 36, 28))

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "adj_and_stain.png"
            out = Path(td) / "out"
            img.save(inp)
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(inp),
                    "--out-dir",
                    str(out),
                    "--lines",
                    "--columns",
                    "1",
                    "--no-trim-borders",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            meta = json.loads((out / "prep_metadata.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(
                int(meta.get("adjacent_page_count", 0)),
                1,
                f"Extreme right edge sliver must be classified as adjacent_page: {meta.get('adjacent_page_regions')}",
            )
            self.assertEqual(
                int(meta.get("uncovered_regions_count", 0)),
                0,
                f"Adjacent facing-page sliver must NOT trigger uncovered marginalia warnings: {meta.get('uncovered_regions_count')}",
            )

        # 2. Direct unit check of H_char-anchored catchword stain guard
        cw_img = Image.new("L", (600, 300), 235)
        cd = ImageDraw.Draw(cw_img)
        # Body text line at y=40..62
        for wx in range(80, 520, 40):
            cd.rectangle([wx, 40, wx + 28, 62], fill=25)
        # Small isolated ink spot below left margin (< 0.45 * H_char tall, < 0.72 * H_char wide)
        cd.ellipse([110, 102, 122, 109], fill=40)
        rej = em.detect_catchword_box(cw_img, 62, 34.0, text_bounds=(80, 520), h_char_px=22.0)
        self.assertIsNone(rej, f"Isolated solid blotch must be rejected by H_char catchword guard: {rej}")

        # Replace with a genuine multi-letter catchword (multiple vertical strokes + height >= 0.65 * H_char)
        cd.rectangle([100, 90, 190, 140], fill=235)
        for lx in (110, 128, 146, 164):
            cd.rectangle([lx, 96, lx + 12, 118], fill=25)
            cd.rectangle([lx + 3, 100, lx + 9, 114], fill=235)
        ok_cw = em.detect_catchword_box(cw_img, 62, 34.0, text_bounds=(80, 520), h_char_px=22.0)
        self.assertIsNotNone(ok_cw, "Genuine multi-letter catchword must be detected cleanly")

    def test_55_v47_benchmark_external_and_holdout_splits(self) -> None:
        import benchmark_manuscripts as bm

        # Default dev split remains 9 targets (backward-compatible with test_36)
        self.assertEqual(len(bm.get_targets_for_split("dev")), 9)
        self.assertEqual(len(bm.get_targets_for_split("holdout")), 3)
        self.assertEqual(len(bm.get_targets_for_split("external")), 8)
        self.assertEqual(len(bm.get_targets_for_split("external_holdout")), 3)
        self.assertEqual(len(bm.get_targets_for_split("all")), 23)

        # CLI --list --split external and --split external_holdout
        proc_ext = subprocess.run(
            [sys.executable, str(SCRIPTS / "benchmark_manuscripts.py"), "--list", "--split", "external"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        ext_list = json.loads(proc_ext.stdout)
        self.assertEqual(len(ext_list), 8)
        self.assertIn("bsb-cod-hebr-95-151r", {t["id"] for t in ext_list})

        # Verify new v4.7 assertions in evaluate_target_assertions
        t_3col = {
            "id": "demo-3col",
            "expected_columns": 3,
            "expected_lines": 90,
            "line_tolerance": 3,
            "expected_column_lines": [30, 30, 30],
            "expected_full_width_bands": 6,
            "expect_manual_review": False,
        }
        st_ok, _ = bm.evaluate_target_assertions(
            t_3col,
            detected_lines=90,
            catchwords=0,
            meta={
                "columns": [{"lines_count": 30}, {"lines_count": 30}, {"lines_count": 30}],
                "full_width_bands": [{}] * 6,
                "segmentation_review_required": False,
            },
        )
        self.assertEqual(st_ok, "pass")

        st_bad, ch_bad = bm.evaluate_target_assertions(
            t_3col,
            detected_lines=90,
            catchwords=0,
            meta={
                "columns": [{"lines_count": 30}, {"lines_count": 30}, {"lines_count": 30}],
                "full_width_bands": [{}] * 6,
                "segmentation_review_required": True,
                "review_reasons": ["low_autocorr_peak"],
            },
        )
        self.assertEqual(st_bad, "fail", f"Unexpected review flag must fail assertion: {ch_bad}")

        # Verify 4-section Markdown rendering
        md4 = bm.render_summary_md(
            [
                {"id": "d1", "split": "dev", "shelfmark": "D1", "status": "pass", "detected_lines": 12, "checks": []},
                {"id": "h1", "split": "holdout", "shelfmark": "H1", "status": "pass", "detected_lines": 15, "checks": []},
                {"id": "e1", "split": "external", "shelfmark": "E1", "status": "pass", "detected_lines": 90, "checks": []},
                {"id": "eh1", "split": "external_holdout", "shelfmark": "EH1", "status": "pass", "detected_lines": 48, "checks": []},
            ]
        )
        self.assertIn("Development Benchmark Set", md4)
        self.assertIn("Held-Out Validation Set", md4)
        self.assertIn("External Cross-Tradition Benchmark Set", md4)
        self.assertIn("External Held-Out Validation Set", md4)

    def test_56_v47_bled_channel_excludes_pca_pc3_and_cuts_color_line_groups(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import random
        import enhance_manuscript as em

        # Warm sepia paper with crisp brown iron-gall text + chromatic RGB pepper noise (which hits PC3!)
        rng = random.Random(42)
        w, h = 760, 880
        img = Image.new("RGB", (w, h), (234, 212, 174))
        px = img.load()
        for y in range(0, h, 2):
            for x in range(0, w, 2):
                jitter = rng.randint(-9, 9)
                px[x, y] = (
                    max(0, min(255, 234 + jitter)),
                    max(0, min(255, 212 - jitter)),
                    max(0, min(255, 174 + jitter)),
                )
        d = ImageDraw.Draw(img)
        # Thin dark scan frame (realistic codex scan so autocontrast preserves warm paper & rubric hue)
        d.rectangle([0, 0, w - 1, 14], fill=(18, 16, 15))
        for li in range(12):
            yy = 80 + li * 62
            ink_col = (182, 34, 28) if li == 0 else (84, 52, 26)
            for wx in range(100, 650, 42):
                d.rectangle([wx, yy, wx + 28, yy + 18], fill=ink_col)

        ch_name, _ch_im = em.select_best_bled_ink_channel(img)
        self.assertNotEqual(ch_name, "pca_pc3", "pca_pc3 must NEVER be selected as the primary bled-ink channel")

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "bled_folio.png"
            out = Path(td) / "out"
            img.save(inp)
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(inp),
                    "--out-dir",
                    str(out),
                    "--lines",
                    "--pca",
                    "--seam-lines",
                    "--ink-mode",
                    "bled",
                    "--columns",
                    "1",
                    "--no-trim-borders",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertTrue((out / "03_best_bled_channel.png").exists())
            self.assertTrue((out / "channels" / "pca_pc3_undertext_faded.png").exists())
            grp_files = sorted((out / "line_groups").glob("group_*.png"))
            self.assertGreaterEqual(len(grp_files), 1)
            # Verify line_groups/ is cut in sharp FULL COLOR from 01_enhanced.png (NOT grayscale 03_best_bled_channel.png!)
            with Image.open(grp_files[0]) as gim:
                rgb_g = gim.convert("RGB")
                rb = rgb_g.tobytes()
                color_diff = sum(abs(rb[i] - rb[i + 2]) for i in range(0, len(rb), 30)) / max(1, len(rb) // 30)
                self.assertGreater(
                    color_diff,
                    12.0,
                    f"line_groups/ in --ink-mode bled must preserve full enhanced color (mean |R-B|={color_diff:.1f})",
                )

    def test_57_v47_page_edge_stripes_rejected_and_adjacent_vertical_gloss_rotated(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")
        import time
        import enhance_manuscript as em

        # Single-column codex with:
        # 1) 16 justified horizontal body lines (x=170..710)
        # 2) Stacked empty book-page edge stripes along the far right margin (x=905..955) -> MUST be rejected!
        # 3) A vertical right-margin gloss opposite lines 2..9 (x=755..805, narrow ~4.5% gap) -> MUST be trimmed & rotated ±90deg!
        w, h = 1000, 1220
        img = Image.new("RGB", (w, h), (235, 224, 200))
        d = ImageDraw.Draw(img)

        for li in range(16):
            yy = 120 + li * 62
            for lx in range(170, 705, 22):
                d.rectangle([lx, yy, lx + 14, yy + 3], fill=(28, 22, 16))
                d.rectangle([lx + 10, yy, lx + 14, yy + 20], fill=(28, 22, 16))
                d.rectangle([lx, yy + 17, lx + 14, yy + 20], fill=(28, 22, 16))

        # Stacked empty book-page edges: continuous vertical parallel dark lines near outer right edge
        for sx in (908, 918, 928, 938, 948):
            d.line([(sx, 95), (sx, 1110)], fill=(75, 65, 55), width=2)

        # Adjacent vertical gloss opposite lines 2..9 (x=750..784, y=220..680): vertical column of rotated letters!
        for gy in range(225, 675, 22):
            # Rotated 90-deg letter strokes (distinct vertical breaks every 22px!)
            d.rectangle([752, gy, 774, gy + 4], fill=(32, 24, 18))
            d.rectangle([752, gy, 756, gy + 13], fill=(32, 24, 18))
            d.rectangle([768, gy + 5, 774, gy + 13], fill=(32, 24, 18))

        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "vert_gloss_and_edges.png"
            out = Path(td) / "out"
            img.save(inp)
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "enhance_manuscript.py"),
                    "--input",
                    str(inp),
                    "--out-dir",
                    str(out),
                    "--lines",
                    "--columns",
                    "1",
                    "--no-trim-borders",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            meta = json.loads((out / "prep_metadata.json").read_text(encoding="utf-8"))
            # Body text width must trim off the adjacent vertical gloss (710 - 170 = 540px, well below 640px)
            tw = int(meta["columns"][0]["text_width_px"])
            self.assertLess(tw, 610, f"Adjacent vertical gloss must be trimmed out of body lines (got tw={tw}px)")

            mp = out / "uncovered_regions" / "uncovered_manifest.json"
            self.assertTrue(mp.exists(), "Adjacent vertical gloss must be exported in uncovered_regions")
            regs = json.loads(mp.read_text(encoding="utf-8")).get("regions") or []
            # Stacked empty page edges (x > 890) must NOT appear in uncovered_regions!
            edge_hits = [r for r in regs if r["bbox"][0] >= 880]
            self.assertEqual(edge_hits, [], f"Stacked empty book-page edges must be filtered out: {edge_hits}")
            # Vertical gloss (x ~ 750..784) must be captured AND rotated upright (±90deg)!
            gloss_hits = [r for r in regs if 700 <= r["bbox"][0] <= 840 and abs(float(r.get("rotation_deg", 0.0))) >= 80.0]
            self.assertGreaterEqual(len(gloss_hits), 1, f"Vertical right-margin gloss must be captured & rotated ±90deg: {regs}")

        # Performance sanity: wide 4200x110 master-scale seam DP + C-speed polygon crop finishes in < 0.8s
        wide_g = Image.new("L", (4200, 110), 235)
        wide_rgb = Image.new("RGB", (4200, 220), (235, 224, 200))
        t0 = time.perf_counter()
        s_top = em._find_valley_seam(wide_g)
        s_bot = [160 + (v // 2) for v in s_top]
        cropped = em._crop_line_with_seams(wide_rgb, 0, 4200, 0, 220, s_top, s_bot)
        dt = time.perf_counter() - t0
        self.assertEqual(cropped.size, (4200, 220))
        self.assertLess(dt, 0.8, f"Master-scale seam DP + polygon crop must run in <0.8s (took {dt:.2f}s)")


if __name__ == "__main__":
    unittest.main()
