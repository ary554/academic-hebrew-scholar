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
        ):
            rec = run_htr.resolve_recommended_model(trad, lang)
            self.assertEqual(rec, "geniza", f"Expected geniza for ({trad}, {lang})")

        self.assertEqual(run_htr.resolve_recommended_model("ashkenazi-cursive", "hebrew"), "ashkenazi")
        self.assertEqual(run_htr.resolve_recommended_model("sephardi", "hebrew"), "sephardi")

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


if __name__ == "__main__":
    unittest.main()
