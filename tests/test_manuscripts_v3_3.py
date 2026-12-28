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


if __name__ == "__main__":
    unittest.main()
