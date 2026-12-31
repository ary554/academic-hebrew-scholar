#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optional Live Manuscript Benchmark Runner (v4.7).
Pure Python 3 stdlib — downloads real Cairo Genizah, British Library (OPenn),
National Library of Israel (Ktiv), Vatican (BAV), and Bavarian State Library (BSB Munich)
benchmark folios on demand into a local working directory (NEVER committed to git), runs
`enhance_manuscript.py` (and optionally `run_htr.py` + `verify_htr_consensus.py --normalize-fgp`),
and emits a structured pass/fail/no-check report with per-column line counts, full-width bands,
display lines, review-gate diagnostics, deskew angles/gains, grayscale ink retention,
download provenance, image dimensions, and separate Dev / Holdout / External / External-Holdout tables.

Usage:
    python3 benchmark_manuscripts.py --list
    python3 benchmark_manuscripts.py --list --split all
    python3 benchmark_manuscripts.py run --work-dir /tmp/ms_bench --targets all --split dev
    python3 benchmark_manuscripts.py run --work-dir /tmp/ms_bench --targets all --split holdout
    python3 benchmark_manuscripts.py run --work-dir /tmp/ms_bench --targets all --split external
    python3 benchmark_manuscripts.py run --work-dir /tmp/ms_bench --targets all --split external_holdout
"""

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fetch_iiif  # noqa: E402


BENCHMARK_TARGETS: List[Dict[str, Any]] = [
    {
        "id": "ts-as-105-140",
        "split": "dev",
        "shelfmark": "T-S AS 105.140",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-AS-00105-00140",
        "dicta_query": "T-S AS 105.140",
        "page_index": 1,
        "expected_lines": 12,
        "line_tolerance": 1,
        "columns": "1",
        "ink_mode": "auto",
        "must_reject_label": True,
        "notes": "Torn Genizah fragment on blue mount with Cambridge yellow shelfmark label.",
    },
    {
        "id": "ts-ns-329-156",
        "split": "dev",
        "shelfmark": "T-S NS 329.156",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-NS-00329-00156",
        "dicta_query": "T-S NS 329.156",
        "page_index": 1,
        "expected_lines": 15,
        "line_tolerance": 1,
        "columns": "1",
        "ink_mode": "faded",
        "must_reject_label": True,
        "notes": "Stained & faded Genizah fragment with pale-gray cardboard frame & white ruler/label card.",
    },
    {
        "id": "ts-as-103-157",
        "split": "dev",
        "shelfmark": "T-S AS 103.157",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-AS-00103-00157",
        "dicta_query": "T-S AS 103.157",
        "page_index": 1,
        "expected_lines": 9,
        "line_tolerance": 1,
        "columns": "1",
        "ink_mode": "auto",
        "must_reject_label": False,
        "notes": "Heavily torn triangular Genizah fragment; tests mask-aware line projection.",
    },
    {
        "id": "ts-as-110-281",
        "split": "dev",
        "shelfmark": "T-S AS 110.281",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-AS-00110-00281",
        "dicta_query": "T-S AS 110.281",
        "page_index": 1,
        "expected_lines": 12,
        "line_tolerance": 1,
        "columns": "1",
        "ink_mode": "faded",
        "must_reject_label": False,
        "notes": "Stained & faded fragment with wide blank right half and short opening line.",
    },
    {
        "id": "ts-h-5-153",
        "split": "dev",
        "shelfmark": "T-S H 5.153",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-H-00005-00153",
        "dicta_query": "T-S H 5.153",
        "page_index": 1,
        "expected_lines": 36,
        "line_tolerance": 2,
        "expected_columns": 2,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "notes": "2-column liturgical bifolium (2 x 18 lines) with opposing leaf tilts; tests auto 2-col split & per-column deskew.",
    },
    {
        "id": "ts-13j13-3",
        "split": "dev",
        "shelfmark": "T-S 13J13.3",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-00013-J-00013-00003",
        "dicta_query": "T-S 13J13.3",
        "page_index": 1,
        "expected_lines": 18,
        "line_tolerance": 1,
        "require_rotated_uncovered": True,
        "columns": "1",
        "ink_mode": "auto",
        "must_reject_label": True,
        "notes": "Fluent letter with steep top/margin diagonal writing & Cambridge yellow label; 18 body lines + rotated uncovered marginalia.",
    },
    {
        "id": "ts-misc-14-37-4",
        "split": "dev",
        "shelfmark": "T-S Misc. 14.37.4",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-MISC-00014-00037-00004",
        "dicta_query": "T-S Misc. 14.37.4",
        "page_index": 1,
        "expected_lines": 30,
        "line_tolerance": 1,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "notes": "Bavli Chullin 7b (verified directly line-by-line on scan = exact 30 lines).",
    },
    {
        "id": "bl-or-2525-62v",
        "split": "dev",
        "shelfmark": "BL Or. 2525 f. 62v",
        "collection": "British Library via OPenn (CC Public Domain Mark 1.0)",
        "source_type": "openn_tei",
        "openn_tei_url": "https://openn.library.upenn.edu/Data/0047/or_2525/data/or_2525_TEI.xml",
        "folio_label": "62v",
        "expected_lines": 18,
        "line_tolerance": 0,
        "expected_catchwords": 1,
        "expect_manual_review": False,
        "columns": "1",
        "ink_mode": "bled",
        "must_reject_label": False,
        "notes": "Karaite Judeo-Arabic bled-ink paper folio: exact 18 lines + catchword 'עלי', no false review flag.",
    },
    {
        "id": "benzvi-4051-132",
        "split": "dev",
        "shelfmark": "Ben-Zvi 4051 f. 157r (Siman 108, FL21914919)",
        "collection": "National Library of Israel / Ktiv (F 27717)",
        "source_type": "nli_iiif",
        "nli_docid": "21171073120005171",
        "nli_fl_id": "FL21914919",
        "nli_manifest": "https://iiif.nli.org.il/IIIFv21/DOCID/21171073120005171/manifest",
        "referer": "https://www.nli.org.il/",
        "page_index": 159,
        "expected_lines": None,
        "line_tolerance": 3,
        "columns": "1",
        "split_spread": True,
        "ink_mode": "auto",
        "is_grayscale": True,
        "min_grayscale_ink_retention_pct": 85.0,
        "expected_check_seg_winner": "kraken",
        "must_reject_label": False,
        "notes": "Verified NLI canvas FL21914919 (f.157r, heading 'סי' ק\"ח', envelope 'R. Daniel Terni / Firenze'); opt-in --split-spread + >=85% ink retention asserted.",
    },
]


# Frozen Held-Out Validation Set (pre-declared from scans BEFORE running v4.6 — NEVER used for parameter tuning!)
HOLDOUT_TARGETS: List[Dict[str, Any]] = [
    {
        "id": "ts-e1-1",
        "split": "holdout",
        "shelfmark": "T-S E1.1",
        "collection": "Cairo Genizah (CUDL / Held-Out)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-E-00001-00001",
        "dicta_query": "T-S E1.1",
        "page_index": 1,
        "expected_lines": 15,
        "line_tolerance": 1,
        "columns": "1",
        "ink_mode": "auto",
        "must_reject_label": True,
        "notes": "Held-out vocalized (niqqud) Mishnah Berakhot 1:1 (exact 15 lines verified on scan).",
    },
    {
        "id": "ts-g1-1",
        "split": "holdout",
        "shelfmark": "T-S G1.1",
        "collection": "Cairo Genizah (CUDL / Held-Out)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-G-00001-00001",
        "dicta_query": "T-S G1.1",
        "page_index": 1,
        "expected_lines": 15,
        "line_tolerance": 1,
        "columns": "1",
        "ink_mode": "auto",
        "must_reject_label": True,
        "notes": "Held-out single-column unvocalized Judeo-Arabic prose fragment (exact 15 lines verified on scan).",
    },
    {
        "id": "ts-13j13-1",
        "split": "holdout",
        "shelfmark": "T-S 13J13.1",
        "collection": "Cairo Genizah (CUDL / Held-Out)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-00013-J-00013-00001",
        "dicta_query": "T-S 13J13.1",
        "page_index": 1,
        "expected_lines": 17,
        "line_tolerance": 1,
        "columns": "1",
        "ink_mode": "auto",
        "must_reject_label": True,
        "notes": "Held-out fluent cursive Judeo-Arabic letter to Ephraim ha-Haver (exact 17 lines verified on scan).",
    },
]


# Cross-Tradition External Benchmark Set (v4.7: Vatican, BSB Munich, BL/OPenn; 1-col, 2-col, 3-col, Talmud inset)
EXTERNAL_TARGETS: List[Dict[str, Any]] = [
    {
        "id": "vat-ebr-30-50v",
        "split": "external",
        "shelfmark": "Vat.ebr.30 f. 51r",
        "collection": "Biblioteca Apostolica Vaticana (IIIF)",
        "source_type": "iiif_manifest",
        "iiif_manifest": "https://digi.vatlib.it/iiif/MSS_Vat.ebr.30/manifest.json",
        "page_index": 102,
        "expected_columns": 1,
        "expected_lines": 26,
        "line_tolerance": 1,
        "expected_column_lines": [26],
        "expected_full_width_bands": 0,
        "expect_manual_review": False,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "opening_closing": {
            "col1": ["לכרכד שפעת קורות...", "וישלח את לוט..."],
        },
        "notes": "Oriental Midrash (Bereshit Rabbah), 1 col, 26 lines; verified f. 51r (IIIF canvas/p0103 = 0-indexed page_index 102; legacy id vat-ebr-30-50v retained). Must have no false review flag.",
    },
    {
        "id": "bsb-cod-hebr-342",
        "split": "external",
        "shelfmark": "BSB Cod.hebr.342 f. 50v",
        "collection": "Bayerische Staatsbibliothek Munich (IIIF)",
        "source_type": "iiif_manifest",
        "iiif_manifest": "https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb00117580/manifest",
        "page_index": 101,
        "expected_columns": 1,
        "expected_lines": 23,
        "line_tolerance": 1,
        "expected_column_lines": [23],
        "expected_catchwords": 1,
        "expected_full_width_bands": 0,
        "expect_manual_review": False,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "opening_closing": {
            "col1": ["בנפשנה ותריכנה...", "לדעת ערירות הכוחות הצפונות..."],
            "catchword": "הצפונות / ה",
        },
        "notes": "Italian semi-cursive B&W microfilm, 23 lines + catchword/quire signature; no false review flag.",
    },
    {
        "id": "bl-or-2211-148r",
        "split": "external",
        "shelfmark": "BL Or. 2211 f. 148r",
        "collection": "British Library via OPenn (CC Public Domain Mark 1.0)",
        "source_type": "openn_tei",
        "openn_tei_url": "https://openn.library.upenn.edu/Data/0047/or_2211/data/or_2211_TEI.xml",
        "folio_label": "148r",
        "expected_columns": 2,
        "expected_lines": 48,
        "line_tolerance": 2,
        "expected_column_lines": [24, 24],
        "expected_full_width_bands": 1,
        "expected_catchwords": 0,
        "expect_manual_review": False,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "opening_closing": {
            "col1": ["מפרא למקדשא...", "יעשו הכהנים על המזבח את"],
            "col2": ["עולותיכם ואת שלמיכם...", "ואעלני באורח תרע צפונא דקדם"],
            "fw_bottom": ["ידיו ה' חס' וסימנהו'..."],
        },
        "notes": "Yemenite 1475 Prophets+Targum, 24+24 + 1 bottom FW Masora line, 0 CW (reject stain), right adjacent_page, no review flag.",
    },
    {
        "id": "bl-or-1467-58r",
        "split": "external",
        "shelfmark": "BL Or. 1467 f. 58r",
        "collection": "British Library via OPenn (CC Public Domain Mark 1.0)",
        "source_type": "openn_tei",
        "openn_tei_url": "https://openn.library.upenn.edu/Data/0047/or_1467/data/or_1467_TEI.xml",
        "folio_label": "58r",
        "expected_columns": 2,
        "expected_lines": 52,
        "line_tolerance": 2,
        "expected_column_lines": [26, 26],
        "expected_full_width_bands": 2,
        "expect_manual_review": False,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "opening_closing": {
            "col1": ["ועל כל הכלים...", "הראשון וישב העם בקדש ותמת שם מרים"],
            "col2": ["ותקבר שם...", "והוצאת להם מים מן הסלע והשקית את"],
        },
        "notes": "Persian 11th-12th c. Pentateuch, 26+26 + 2 bottom FW Masora lines; Masora Parva trimmed to uncovered_regions.",
    },
    {
        "id": "bl-add-15250-198r",
        "split": "external",
        "shelfmark": "BL Add MS 15250 f. 198r",
        "collection": "British Library via OPenn (CC Public Domain Mark 1.0)",
        "source_type": "openn_tei",
        "openn_tei_url": "https://openn.library.upenn.edu/Data/0047/add_ms_15250/data/add_ms_15250_TEI.xml",
        "folio_label": "198r",
        "expected_columns": 3,
        "expected_lines": 93,
        "line_tolerance": 3,
        "expected_column_lines": [31, 31, 31],
        "min_full_width_bands": 4,
        "expect_manual_review": False,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "opening_closing": {
            "col1": ["ויתר הקדש...", "אשר בשמרון ויחל"],
            "col2": ["וישלח מלאכים...", "בעל שער ואזור עור אזור"],
            "col3": ["במתניו ויאמר...", "בעיניך הנה ירדה אש"],
        },
        "notes": "Catalan 3-col Bible (31x3) + top/bottom Masora Magna FW; left micrography carpet must NOT become a 4th column.",
    },
    {
        "id": "bsb-cod-hebr-2-98r",
        "split": "external",
        "shelfmark": "BSB Cod.hebr.2 f. 98r",
        "collection": "Bayerische Staatsbibliothek Munich (IIIF)",
        "source_type": "iiif_manifest",
        "iiif_manifest": "https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb00036307/manifest",
        "page_index": 201,
        "expected_columns": 3,
        "expected_lines": 90,
        "line_tolerance": 3,
        "expected_column_lines": [30, 30, 30],
        "expected_full_width_bands": 6,
        "expect_manual_review": False,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "opening_closing": {
            "col1": ["ויעיו ומזרקתיו...", "והובא את בדיו בטבעת"],
            "col2": ["והיו הבדים...", "ועמדיו עשרים ואדניהם"],
            "col3": ["עשרים נחשת...", "תנינא חמש עסרי"],
        },
        "notes": "Ashkenazi 3-col Bible (30x3) + 2 top + 4 bottom Masora Magna FW bands.",
    },
    {
        "id": "bsb-cod-hebr-5-1-72r",
        "split": "external",
        "shelfmark": "BSB Cod.hebr.5(1) f. 72r",
        "collection": "Bayerische Staatsbibliothek Munich (IIIF)",
        "source_type": "iiif_manifest",
        "iiif_manifest": "https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb00036327/manifest",
        "page_index": 151,
        "expected_columns": 3,
        "expected_lines": 121,
        "line_tolerance": 3,
        "expected_column_lines": [33, 44, 44],
        "min_display_lines": 2,
        "expected_full_width_bands": 0,
        "expect_manual_review": False,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "opening_closing": {
            "col1": ["עשרים כסף...", "טוחן בריחים כדי שלא יהא"],
            "display_lines": ["חסלת", "ואתה", "תנחומא"],
            "col2": ["בו שמרים...", "כתאין ואפודיו לידע שהח'"],
            "col3": ["שהחשב הוא החגור...", "ממין הללו שזורין כל חוט וא'"],
        },
        "notes": "Wuerzburg 1233 Rashi commentary, 3 cols: Col 1 ~33 lines incl. 3 giant display_line headers ('חסלת','ואתה','תנחומא'), Col 2=44, Col 3=44.",
    },
    {
        "id": "bsb-cod-hebr-95-151r",
        "split": "external",
        "shelfmark": "BSB Cod.hebr.95 f. 151r",
        "collection": "Bayerische Staatsbibliothek Munich (IIIF)",
        "source_type": "iiif_manifest",
        "iiif_manifest": "https://api.digitale-sammlungen.de/iiif/presentation/v2/bsb00003409/manifest",
        "page_index": 301,
        "expected_lines": None,
        "line_tolerance": 0,
        "expect_manual_review": True,
        "expected_recommended_engine": "kraken",
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "notes": "Munich Talmud with inset Mishnah frame; must trigger segmentation_review_required=true and recommended_engine=kraken.",
    },
]


# Frozen External Held-Out Validation Set (3 unseen mid-codex OPenn folios — NEVER used for parameter tuning!)
EXTERNAL_HOLDOUT_TARGETS: List[Dict[str, Any]] = [
    {
        "id": "bl-or-2626-94r",
        "split": "external_holdout",
        "shelfmark": "BL Or. 2626 f. 94r",
        "collection": "British Library via OPenn (External Held-Out)",
        "source_type": "openn_tei",
        "openn_tei_url": "https://openn.library.upenn.edu/Data/0047/or_2626/data/or_2626_TEI.xml",
        "folio_label": "94r",
        "expected_columns": 2,
        "expected_lines": 46,
        "line_tolerance": 3,
        "expected_column_lines": [21, 25],
        "min_full_width_bands": 4,
        "expect_manual_review": False,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "notes": "Frozen external holdout: Lisbon Bible 1483, 2 cols (Col 1=20+gold 'ויקרא' panel, Col 2=25) + 2 top + 3 bottom FW.",
    },
    {
        "id": "bl-add-15282-181r",
        "split": "external_holdout",
        "shelfmark": "BL Add MS 15282 f. 181r",
        "collection": "British Library via OPenn (External Held-Out)",
        "source_type": "openn_tei",
        "openn_tei_url": "https://openn.library.upenn.edu/Data/0047/add_ms_15282/data/add_ms_15282_TEI.xml",
        "folio_label": "181r",
        "expected_columns": 3,
        "expected_lines": 90,
        "line_tolerance": 3,
        "expected_column_lines": [30, 30, 30],
        "min_full_width_bands": 4,
        "expect_manual_review": False,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "notes": "Frozen external holdout: Ashkenazi Pentateuch 1300-1324, 3 cols (30x3) + 2 top + 3 bottom FW; left micrography staff rejected.",
    },
    {
        "id": "bl-or-2348-80r",
        "split": "external_holdout",
        "shelfmark": "BL Or. 2348 f. 80r",
        "collection": "British Library via OPenn (External Held-Out)",
        "source_type": "openn_tei",
        "openn_tei_url": "https://openn.library.upenn.edu/Data/0047/or_2348/data/or_2348_TEI.xml",
        "folio_label": "80r",
        "expected_columns": 2,
        "expected_lines": 48,
        "line_tolerance": 2,
        "expected_column_lines": [24, 24],
        "min_full_width_bands": 4,
        "expect_manual_review": False,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "notes": "Frozen external holdout: Yemenite Torah 1469, 2 cols (24+24) + 2 top + 3 bottom FW.",
    },
]


def _resolve_dicta_fallback(
    query: str,
    retries: int = 3,
    sys_id: Optional[str] = None,
) -> Optional[Tuple[str, str]]:
    """
    Fallback resolver via Dicta Genizah Search when CUDL IIIF returns 404.
    Checks direct `sys_id` URL, `shelfmark` query page, and browse API; returns `(url, source_tag)`.
    """
    cand_urls: List[Tuple[str, str]] = []
    if sys_id:
        cand_urls.append((f"https://genizahsearch.com/manuscript/{urllib.parse.quote(str(sys_id))}", "Dicta-sys_id"))
    q_enc = urllib.parse.quote(query)
    cand_urls.append((f"https://genizahsearch.com/manuscript?shelfmark={q_enc}", "Dicta-shelfmark"))
    cand_urls.append((f"https://www.genizahsearch.com/api/browse?q={q_enc}", "Dicta-browse"))

    for api_url, tag in cand_urls:
        try:
            raw = fetch_iiif._fetch_text(api_url, timeout=30, retries=retries)
        except Exception:
            continue
        # Try JSON payload first
        try:
            payload = json.loads(raw)
            items = payload if isinstance(payload, list) else (payload.get("items") or payload.get("results") or [payload])
            for it in items:
                if not isinstance(it, dict):
                    continue
                for key in ("iiif", "iiif_url", "image_url", "imageUrl", "img", "url"):
                    val = it.get(key)
                    if isinstance(val, str) and fetch_iiif.is_safe_https_url(val):
                        return val, tag
        except Exception:
            # HTML page: scan for embedded HTTPS IIIF/JPG image URLs
            for m in re.findall(r"https://[^\s\"'<>]+(?:\.jpg|\.jpeg|\.png|/default\.jpg)", raw, flags=re.IGNORECASE):
                if fetch_iiif.is_safe_https_url(m):
                    return m, tag
    return None


def _probe_image_dimensions(path: Path) -> Optional[str]:
    """Returns `WxH` string using Pillow if available, else None."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            return f"{im.width}x{im.height}"
    except Exception:
        return None


def _select_nli_canvas(canvases: List[Dict[str, Any]], target: Dict[str, Any]) -> Dict[str, Any]:
    """Selects an NLI IIIF canvas strictly by verified `nli_fl_id` when specified, else `page_index`."""
    fl_id = str(target.get("nli_fl_id") or "").strip()
    if fl_id:
        fl_up = fl_id.upper()
        for cv in canvases:
            hay = " ".join(
                str(cv.get(k) or "") for k in ("image_url", "id", "label", "service_id")
            ).upper()
            if fl_up in hay:
                return cv
        raise RuntimeError(f"Verified NLI FL ID '{fl_id}' not found in manifest for {target['id']}")
    pidx = int(target.get("page_index", 1))
    return canvases[min(len(canvases) - 1, max(0, pidx - 1))]


def download_benchmark_target(
    target: Dict[str, Any],
    raw_dir: Path,
    retries: int = 3,
) -> Tuple[Path, str]:
    """Downloads a benchmark folio image to `raw_dir` (skips download if cached) and returns `(path, download_source)`."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    tid = target["id"]
    src_type = target["source_type"]
    default_src = (
        "OPenn-Master"
        if src_type == "openn_tei"
        else (
            "NLI-IIIF"
            if src_type == "nli_iiif"
            else ("IIIF-Manifest" if src_type == "iiif_manifest" else "CUDL-IIIF")
        )
    )
    meta_sidecar = raw_dir / f"{tid}.source.json"
    for existing in raw_dir.glob(f"{tid}.*"):
        if existing.name.endswith(".source.json"):
            continue
        if existing.is_file() and existing.stat().st_size > 4096:
            # Verify NLI FL ID cache match so switching FL ID doesn't reuse a stale canvas!
            cached_src = default_src
            cached_fl = None
            if meta_sidecar.exists():
                try:
                    sc = json.loads(meta_sidecar.read_text(encoding="utf-8"))
                    cached_src = sc.get("download_source") or default_src
                    cached_fl = sc.get("nli_fl_id")
                except Exception:
                    pass
            want_fl = target.get("nli_fl_id")
            if want_fl and cached_fl != want_fl:
                continue
            return existing, cached_src

    if src_type == "openn_tei":
        info = fetch_iiif.inspect_source(target["openn_tei_url"], prefer_master=True, retries=retries)
        folio_lbl = target["folio_label"].lower()
        chosen = None
        for cv in info["canvases"]:
            if folio_lbl in cv["label"].lower():
                chosen = cv
                break
        if chosen is None:
            raise RuntimeError(f"Could not find folio '{folio_lbl}' in OPenn TEI {target['openn_tei_url']}")
        raw = fetch_iiif._urlopen_with_retry(chosen["image_url"], timeout=180, retries=retries)
        ext = ".tif" if chosen["image_url"].lower().endswith((".tif", ".tiff")) else ".jpg"
        dest = raw_dir / f"{tid}{ext}"
        dest.write_bytes(raw)
        meta_sidecar.write_text(
            json.dumps({"download_source": "OPenn-Master", "url": chosen["image_url"]}, indent=2),
            encoding="utf-8",
        )
        return dest, "OPenn-Master"

    if src_type == "nli_iiif":
        ref = target.get("referer", "https://www.nli.org.il/")
        info = fetch_iiif.inspect_source(target["nli_manifest"], width="full", retries=retries, referer=ref)
        canvases = info.get("canvases") or []
        if not canvases:
            raise RuntimeError(f"Empty NLI IIIF manifest for {tid}")
        cv = _select_nli_canvas(canvases, target)
        raw = fetch_iiif._urlopen_with_retry(cv["image_url"], timeout=180, retries=retries, referer=ref)
        dest = raw_dir / f"{tid}.jpg"
        dest.write_bytes(raw)
        src_tag = f"NLI-IIIF({target.get('nli_fl_id') or 'idx' + str(target.get('page_index'))})"
        meta_sidecar.write_text(
            json.dumps(
                {
                    "download_source": src_tag,
                    "nli_fl_id": target.get("nli_fl_id"),
                    "url": cv["image_url"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return dest, src_tag

    if src_type == "iiif_manifest":
        murl = target["iiif_manifest"]
        ref = target.get("referer")
        info = fetch_iiif.inspect_source(murl, width="full", retries=retries, referer=ref)
        canvases = info.get("canvases") or []
        if not canvases:
            raise RuntimeError(f"Empty IIIF manifest for {tid}: {murl}")
        pidx = int(target.get("page_index", 1))
        cv = canvases[min(len(canvases) - 1, max(0, pidx - 1))]
        raw = fetch_iiif._urlopen_with_retry(cv["image_url"], timeout=180, retries=retries, referer=ref)
        dest = raw_dir / f"{tid}.jpg"
        dest.write_bytes(raw)
        low_url = murl.lower()
        src_tag = (
            "Vatican-IIIF"
            if "vatlib" in low_url
            else ("BSB-IIIF" if "digitale-sammlungen" in low_url else "IIIF-Manifest")
        )
        meta_sidecar.write_text(
            json.dumps(
                {
                    "download_source": src_tag,
                    "page_index": pidx,
                    "canvas_label": cv.get("label"),
                    "url": cv["image_url"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return dest, src_tag

    # CUDL full-res IIIF first -> Dicta fallback
    try:
        info = fetch_iiif.inspect_source(target["cudl_manifest"], width="full", retries=retries)
        canvases = info.get("canvases") or []
        if canvases:
            pidx = int(target.get("page_index", 1))
            cv = canvases[min(len(canvases) - 1, max(0, pidx - 1))]
            raw = fetch_iiif._urlopen_with_retry(cv["image_url"], timeout=180, retries=retries)
            dest = raw_dir / f"{tid}.jpg"
            dest.write_bytes(raw)
            meta_sidecar.write_text(
                json.dumps({"download_source": "CUDL-IIIF", "url": cv["image_url"]}, indent=2),
                encoding="utf-8",
            )
            return dest, "CUDL-IIIF"
    except Exception as exc:
        print(f"NOTICE [{tid}]: CUDL IIIF fetch failed ({exc}); trying Dicta fallback...", file=sys.stderr)

    fallback = _resolve_dicta_fallback(
        target["dicta_query"], retries=retries, sys_id=target.get("dicta_sys_id")
    )
    if not fallback:
        raise RuntimeError(f"Both CUDL IIIF and Dicta fallback failed for {target['shelfmark']}")
    fallback_url, fb_tag = fallback
    raw = fetch_iiif._urlopen_with_retry(fallback_url, timeout=180, retries=retries)
    dest = raw_dir / f"{tid}.jpg"
    dest.write_bytes(raw)
    meta_sidecar.write_text(
        json.dumps({"download_source": fb_tag, "url": fallback_url}, indent=2),
        encoding="utf-8",
    )
    return dest, fb_tag


def evaluate_target_assertions(
    target: Dict[str, Any],
    detected_lines: int,
    catchwords: int,
    meta: Dict[str, Any],
    out_dir: Optional[Path] = None,
) -> Tuple[str, List[str]]:
    """
    Evaluates all configured assertions on a benchmark target and returns `(status, checks)`:
    - Returns `"no-check"` whenever a target has ZERO active assertions (never falsely marks PASS!).
    - Returns `"pass"` when >= 1 assertion ran and all succeeded.
    - Returns `"fail"` when any assertion failed.
    """
    checks: List[str] = []
    active_assertions = 0
    passed = True

    exp = target.get("expected_lines")
    tol = int(target.get("line_tolerance", 1))
    if exp is not None:
        active_assertions += 1
        if abs(detected_lines - int(exp)) > tol:
            passed = False
            checks.append(f"lines={detected_lines} outside expected {exp}±{tol}")
        else:
            checks.append(f"lines={detected_lines} (ok vs {exp}±{tol})")
    else:
        checks.append(f"lines={detected_lines}")

    exp_cols = target.get("expected_columns")
    cols_detected = len(meta.get("columns") or []) or 1
    if exp_cols is not None:
        active_assertions += 1
        if cols_detected != int(exp_cols):
            passed = False
            checks.append(f"columns={cols_detected} != expected {exp_cols}")
        else:
            checks.append(f"columns={cols_detected} (ok)")

    exp_cw = target.get("expected_catchwords")
    if exp_cw is not None:
        active_assertions += 1
        if catchwords != int(exp_cw):
            passed = False
            checks.append(f"catchwords={catchwords} != expected {exp_cw}")
        else:
            checks.append(f"catchwords={catchwords} (ok)")

    min_ret = target.get("min_grayscale_ink_retention_pct")
    if min_ret is not None:
        active_assertions += 1
        got_ret = meta.get("grayscale_ink_retention_pct")
        if got_ret is None or float(got_ret) < float(min_ret):
            passed = False
            checks.append(f"ink_retention={got_ret}% < {min_ret}%")
        else:
            checks.append(f"ink_retention={float(got_ret):.1f}% (ok >= {min_ret}%)")

    if target.get("split_spread"):
        active_assertions += 1
        if meta.get("split_spread"):
            checks.append(f"split_spread=ok(x={meta.get('split_x')})")
        else:
            passed = False
            checks.append("split_spread=not-triggered")

    if target.get("require_rotated_uncovered"):
        active_assertions += 1
        rot_cnt = 0
        if out_dir is not None and meta.get("uncovered_manifest"):
            mp = out_dir / str(meta["uncovered_manifest"])
            if mp.exists():
                try:
                    mdata = json.loads(mp.read_text(encoding="utf-8"))
                    rot_cnt = sum(
                        1
                        for r in (mdata.get("regions") or [])
                        if abs(float(r.get("rotation_deg", 0.0))) >= 6.0
                    )
                except Exception:
                    rot_cnt = 0
        if rot_cnt >= 1:
            checks.append(f"rotated_uncovered={rot_cnt} (ok)")
        else:
            passed = False
            checks.append("rotated_uncovered=0 (expected >= 1)")

    exp_col_lines = target.get("expected_column_lines")
    cols_meta = meta.get("columns") or []
    col_counts = [int(c.get("lines_count", 0)) for c in cols_meta]
    if exp_col_lines is not None:
        active_assertions += 1
        col_tol = int(target.get("column_line_tolerance", 1))
        if len(col_counts) != len(exp_col_lines):
            passed = False
            checks.append(f"col_lines={col_counts} (len mismatch vs {exp_col_lines})")
        else:
            bad = [
                f"c{i+1}={got}(exp {want}±{col_tol})"
                for i, (got, want) in enumerate(zip(col_counts, exp_col_lines))
                if abs(got - int(want)) > col_tol
            ]
            if bad:
                passed = False
                checks.append("col_lines=" + "/".join(str(x) for x in col_counts) + " FAIL[" + ",".join(bad) + "]")
            else:
                checks.append("col_lines=" + "/".join(str(x) for x in col_counts) + " (ok)")

    fw_cnt = len(meta.get("full_width_bands") or [])
    exp_fw = target.get("expected_full_width_bands")
    if exp_fw is not None:
        active_assertions += 1
        fw_tol = int(target.get("full_width_tolerance", 0))
        if abs(fw_cnt - int(exp_fw)) > fw_tol:
            passed = False
            checks.append(f"fw={fw_cnt} != expected {exp_fw}±{fw_tol}")
        else:
            checks.append(f"fw={fw_cnt} (ok)")
    elif target.get("min_full_width_bands") is not None:
        active_assertions += 1
        min_fw = int(target["min_full_width_bands"])
        if fw_cnt < min_fw:
            passed = False
            checks.append(f"fw={fw_cnt} < min {min_fw}")
        else:
            checks.append(f"fw={fw_cnt} (ok >= {min_fw})")

    min_disp = target.get("min_display_lines")
    if min_disp is not None:
        active_assertions += 1
        disp_cnt = sum(int(c.get("display_lines_count", 0)) for c in cols_meta)
        if disp_cnt < int(min_disp):
            passed = False
            checks.append(f"display_lines={disp_cnt} < min {min_disp}")
        else:
            checks.append(f"display_lines={disp_cnt} (ok >= {min_disp})")

    exp_rev = target.get("expect_manual_review")
    if exp_rev is not None:
        active_assertions += 1
        got_rev = bool(meta.get("segmentation_review_required", False))
        if got_rev != bool(exp_rev):
            passed = False
            reasons = ",".join(meta.get("review_reasons") or [])
            checks.append(f"review={got_rev} != expected {bool(exp_rev)}" + (f" [{reasons}]" if reasons else ""))
        else:
            checks.append(f"review={got_rev} (ok)")

    exp_eng = target.get("expected_recommended_engine")
    if exp_eng is not None:
        active_assertions += 1
        got_eng = str(meta.get("recommended_engine", "strips"))
        if got_eng != str(exp_eng):
            passed = False
            checks.append(f"engine={got_eng} != expected {exp_eng}")
        else:
            checks.append(f"engine={got_eng} (ok)")

    if target.get("must_reject_label") and meta.get("rejected_labels_count", 0) < 1:
        checks.append("label_rejection_notice=0(verify visually)")

    if active_assertions == 0:
        return "no-check", checks
    return ("pass" if passed else "fail"), checks


def _combine_htr_line_jsons(htr_jsons: List[Path], out_path: Path) -> Path:
    """
    Concatenates 1 or more `*_htr_lines.json` files (e.g. RTL `col1` + `col2` or
    `--split-spread` right/left pages) into a single ordered JSON payload compatible with
    both `run_htr.py check-seg` and `verify_htr_consensus.py evaluate-cer`.
    """
    clean_jsons = [p for p in sorted(htr_jsons) if p.name != out_path.name]
    if not clean_jsons:
        clean_jsons = list(sorted(htr_jsons))
    if len(clean_jsons) == 1:
        return clean_jsons[0]
    merged_detailed: List[Dict[str, Any]] = []
    merged_texts: List[str] = []
    next_no = 1
    for jp in clean_jsons:
        try:
            payload = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict) and payload.get("detailed_lines"):
            items = payload["detailed_lines"]
        elif isinstance(payload, dict):
            items = payload.get("lines") or []
        elif isinstance(payload, list):
            items = payload
        else:
            items = []
        for item in items:
            if isinstance(item, dict):
                row = dict(item)
                txt_s = str(row.get("text", "")).strip()
            else:
                txt_s = str(item).strip()
                row = {"text": txt_s}
            row["line_no"] = next_no
            row.setdefault("zone", "Main")
            row["text"] = txt_s
            row.setdefault("mean_conf", 0.65)
            row.setdefault("words", [{"text": t, "conf": 0.65} for t in txt_s.split() if t])
            row.setdefault("source_file", jp.name)
            merged_detailed.append(row)
            merged_texts.append(txt_s)
            next_no += 1
    out_path.write_text(
        json.dumps(
            {
                "lines": merged_texts,
                "detailed_lines": merged_detailed,
                "sources": [p.name for p in clean_jsons],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path


def _find_gt_file(gt_dir: Path, target_id: str) -> Optional[Path]:
    for ext in (".txt", ".md"):
        cand = gt_dir / f"{target_id}{ext}"
        if cand.exists():
            return cand
    return None


def _run_cer_eval_subprocess(gt_path: Path, htr_path: Path, normalize_fgp: bool = True) -> Optional[Dict[str, Any]]:
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "verify_htr_consensus.py"),
        "evaluate-cer",
        "--gt",
        str(gt_path),
        "--htr",
        str(htr_path),
        "--format",
        "json",
    ]
    if normalize_fgp:
        cmd.append("--normalize-fgp")
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def evaluate_cer_directory(
    htr_dir: Path,
    gt_dir: Path,
    split: str = "all",
    raw_htr_dir: Optional[Path] = None,
    normalize_fgp: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates CER / WER (and optional raw-vs-preprocessed CER/WER delta) across all
    benchmark targets that have both a diplomatic GT file in `gt_dir` and a transcription
    file (`<id>.json`, `<id>.txt`, `<id>.md`, or `<id>/*_htr_lines.json`) in `htr_dir`.
    """
    targets = get_targets_for_split(split)
    rows: List[Dict[str, Any]] = []

    def _locate_htr(base: Path, tid: str) -> Optional[Path]:
        for name in (f"{tid}_htr_lines.json", f"{tid}.json", f"{tid}.txt", f"{tid}.md"):
            p = base / name
            if p.exists():
                return p
        sub = base / tid
        if sub.is_dir():
            js = [p for p in sorted(sub.glob("*_htr_lines.json")) if p.name != "_combined_htr_lines.json"]
            if js:
                return _combine_htr_line_jsons(js, sub / "_combined_htr_lines.json")
            for ext in ("*.json", "*.txt", "*.md"):
                cands = sorted(sub.glob(ext))
                if cands:
                    return cands[0]
        return None

    for t in targets:
        tid = t["id"]
        gt_p = _find_gt_file(gt_dir, tid)
        htr_p = _locate_htr(htr_dir, tid)
        if gt_p is None or htr_p is None:
            continue
        rep = _run_cer_eval_subprocess(gt_p, htr_p, normalize_fgp=normalize_fgp)
        if rep is None:
            continue
        row: Dict[str, Any] = {
            "id": tid,
            "split": t.get("split", "dev"),
            "shelfmark": t["shelfmark"],
            "gt_file": str(gt_p),
            "htr_file": str(htr_p),
            "gt_lines": rep.get("evaluated_lines", rep.get("gt_lines")),
            "htr_lines": rep.get("htr_lines_available", rep.get("htr_lines")),
            "cer_pct": rep.get("cer_pct"),
            "wer_pct": rep.get("wer_pct"),
            "wer_excl_partial_pct": rep.get("wer_excluding_partial_brackets_pct"),
            "partial_word_bracket_tokens": rep.get("partial_word_bracket_tokens", 0),
        }
        if raw_htr_dir is not None:
            raw_p = _locate_htr(raw_htr_dir, tid)
            if raw_p is not None:
                raw_rep = _run_cer_eval_subprocess(gt_p, raw_p, normalize_fgp=normalize_fgp)
                if raw_rep is not None:
                    row["raw_cer_pct"] = raw_rep.get("cer_pct")
                    row["raw_wer_pct"] = raw_rep.get("wer_pct")
                    if isinstance(row["cer_pct"], (int, float)) and isinstance(row["raw_cer_pct"], (int, float)):
                        row["cer_delta_pct"] = round(float(row["cer_pct"]) - float(row["raw_cer_pct"]), 2)
                    if isinstance(row["wer_pct"], (int, float)) and isinstance(row["raw_wer_pct"], (int, float)):
                        row["wer_delta_pct"] = round(float(row["wer_pct"]) - float(row["raw_wer_pct"]), 2)
        rows.append(row)

    def _mean(vals: List[float]) -> Optional[float]:
        return round(sum(vals) / float(len(vals)), 2) if vals else None

    cer_vals = [float(r["cer_pct"]) for r in rows if isinstance(r.get("cer_pct"), (int, float))]
    wer_vals = [float(r["wer_pct"]) for r in rows if isinstance(r.get("wer_pct"), (int, float))]
    wep_vals = [float(r["wer_excl_partial_pct"]) for r in rows if isinstance(r.get("wer_excl_partial_pct"), (int, float))]
    rcer_vals = [float(r["raw_cer_pct"]) for r in rows if isinstance(r.get("raw_cer_pct"), (int, float))]
    rwer_vals = [float(r["raw_wer_pct"]) for r in rows if isinstance(r.get("raw_wer_pct"), (int, float))]

    summary = {
        "evaluated_count": len(rows),
        "mean_cer_pct": _mean(cer_vals),
        "mean_wer_pct": _mean(wer_vals),
        "mean_wer_excl_partial_pct": _mean(wep_vals),
        "mean_raw_cer_pct": _mean(rcer_vals),
        "mean_raw_wer_pct": _mean(rwer_vals),
        "mean_cer_delta_pct": (
            round(_mean(cer_vals) - _mean(rcer_vals), 2)
            if _mean(cer_vals) is not None and _mean(rcer_vals) is not None
            else None
        ),
        "mean_wer_delta_pct": (
            round(_mean(wer_vals) - _mean(rwer_vals), 2)
            if _mean(wer_vals) is not None and _mean(rwer_vals) is not None
            else None
        ),
        "rows": rows,
    }
    return summary


def render_cer_summary_md(report: Dict[str, Any]) -> str:
    rows = report.get("rows") or []
    has_raw = any(r.get("raw_cer_pct") is not None for r in rows)
    lines = ["# Manuscript Transcription CER / WER Benchmark Report", ""]
    if not rows:
        lines.append("_No matching GT + HTR files found for evaluation._")
        return "\n".join(lines) + "\n"

    if has_raw:
        lines.extend(
            [
                "| ID | Split | Shelfmark | Raw CER | v4.6 CER | ΔCER | Raw WER | v4.6 WER | WER (no partial) |",
                "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in rows:
            rc = f"{r['raw_cer_pct']:.2f}%" if isinstance(r.get("raw_cer_pct"), (int, float)) else "-"
            vc = f"{r['cer_pct']:.2f}%" if isinstance(r.get("cer_pct"), (int, float)) else "-"
            dc = f"{r['cer_delta_pct']:+.2f}pp" if isinstance(r.get("cer_delta_pct"), (int, float)) else "-"
            rw = f"{r['raw_wer_pct']:.2f}%" if isinstance(r.get("raw_wer_pct"), (int, float)) else "-"
            vw = f"{r['wer_pct']:.2f}%" if isinstance(r.get("wer_pct"), (int, float)) else "-"
            vp = f"{r['wer_excl_partial_pct']:.2f}%" if isinstance(r.get("wer_excl_partial_pct"), (int, float)) else "-"
            lines.append(f"| `{r['id']}` | {r['split']} | {r['shelfmark']} | {rc} | **{vc}** | **{dc}** | {rw} | {vw} | {vp} |")
    else:
        lines.extend(
            [
                "| ID | Split | Shelfmark | Lines (GT/HTR) | CER | WER | WER (excl. partial brackets) |",
                "| :--- | :---: | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in rows:
            vc = f"{r['cer_pct']:.2f}%" if isinstance(r.get("cer_pct"), (int, float)) else "-"
            vw = f"{r['wer_pct']:.2f}%" if isinstance(r.get("wer_pct"), (int, float)) else "-"
            vp = f"{r['wer_excl_partial_pct']:.2f}%" if isinstance(r.get("wer_excl_partial_pct"), (int, float)) else "-"
            lines.append(
                f"| `{r['id']}` | {r['split']} | {r['shelfmark']} | {r.get('gt_lines', '-')}/{r.get('htr_lines', '-')} | **{vc}** | {vw} | {vp} |"
            )

    lines.append("")
    agg_parts = [f"Evaluated: **{report['evaluated_count']}** manuscripts"]
    if report.get("mean_cer_pct") is not None:
        agg_parts.append(f"Mean CER: **{report['mean_cer_pct']:.2f}%**")
    if report.get("mean_cer_delta_pct") is not None:
        agg_parts.append(f"Mean ΔCER vs raw: **{report['mean_cer_delta_pct']:+.2f}pp**")
    if report.get("mean_wer_pct") is not None:
        agg_parts.append(f"Mean WER: **{report['mean_wer_pct']:.2f}%**")
    if report.get("mean_wer_excl_partial_pct") is not None:
        agg_parts.append(f"Mean WER (no partial brackets): **{report['mean_wer_excl_partial_pct']:.2f}%**")
    lines.append("- " + " | ".join(agg_parts))
    lines.append("")
    return "\n".join(lines)


def run_single_benchmark(
    target: Dict[str, Any],
    work_dir: Path,
    run_htr: bool = False,
    model: str = "geniza",
    retries: int = 3,
    gt_dir: Optional[Path] = None,
    compare_raw_htr: bool = False,
) -> Dict[str, Any]:
    tid = target["id"]
    t0 = time.perf_counter()
    result: Dict[str, Any] = {
        "id": tid,
        "split": target.get("split", "dev"),
        "shelfmark": target["shelfmark"],
        "status": "error",
        "expected_lines": target.get("expected_lines"),
        "line_tolerance": target.get("line_tolerance", 1),
    }
    try:
        img_path, dl_source = download_benchmark_target(target, work_dir / "raw", retries=retries)
    except Exception as exc:
        result["error"] = f"Download failed: {exc}"
        result["elapsed_s"] = round(time.perf_counter() - t0, 2)
        return result

    img_dims = _probe_image_dimensions(img_path)
    out_dir = work_dir / "prep" / tid
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "enhance_manuscript.py"),
        "--input",
        str(img_path),
        "--out-dir",
        str(out_dir),
        "--fragment-mask",
        "auto",
        "--deskew",
        "--lines",
        "--columns",
        str(target.get("columns", "auto")),
        "--ink-mode",
        str(target.get("ink_mode", "auto")),
    ]
    if target.get("split_spread"):
        cmd.append("--split-spread")

    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        result["error"] = f"enhance_manuscript.py failed: {proc.stderr.strip()[:400]}"
        result["elapsed_s"] = round(time.perf_counter() - t0, 2)
        return result

    stdout = proc.stdout
    m_lines = re.search(r"lines=(\d+)", stdout)
    m_cw = re.search(r"catchwords=(\d+)", stdout)
    detected_lines = int(m_lines.group(1)) if m_lines else 0
    catchwords = int(m_cw.group(1)) if m_cw else 0

    meta_p = out_dir / "prep_metadata.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}

    status, checks = evaluate_target_assertions(
        target, detected_lines, catchwords, meta, out_dir=out_dir
    )

    cols_meta = meta.get("columns") or []
    result.update(
        {
            "image": str(img_path),
            "download_source": dl_source,
            "image_dimensions": img_dims or (
                f"{meta['orig_size'][0]}x{meta['orig_size'][1]}"
                if isinstance(meta.get("orig_size"), list) and len(meta["orig_size"]) == 2
                else None
            ),
            "detected_lines": detected_lines,
            "column_lines": [int(c.get("lines_count", 0)) for c in cols_meta],
            "display_lines_count": sum(int(c.get("display_lines_count", 0)) for c in cols_meta),
            "full_width_bands_count": len(meta.get("full_width_bands") or []),
            "decoration_blocks_count": len(meta.get("decoration_blocks") or []),
            "catchwords": catchwords,
            "columns_count": len(cols_meta) or 1,
            "split_spread": bool(meta.get("split_spread", False)),
            "grayscale_ink_retention_pct": meta.get("grayscale_ink_retention_pct"),
            "uncovered_regions_count": meta.get("uncovered_regions_count", 0),
            "adjacent_page_count": meta.get("adjacent_page_count", 0),
            "fragment_mask_applied": meta.get("fragment_mask_applied"),
            "fragments_count": meta.get("fragments_count"),
            "rejected_labels_count": meta.get("rejected_labels_count"),
            "deskew_angle": meta.get("deskew_angle"),
            "deskew_gain_pct": meta.get("deskew_gain_pct"),
            "deskew_boundary_rejected": meta.get("deskew_boundary_rejected"),
            "segmentation_review_required": bool(meta.get("segmentation_review_required", False)),
            "review_reasons": list(meta.get("review_reasons") or []),
            "recommended_engine": meta.get("recommended_engine", "strips"),
            "prep_elapsed_ms": meta.get("elapsed_ms"),
            "checks": checks,
        }
    )

    if run_htr:
        htr_dir = work_dir / "htr" / tid
        htr_proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "run_htr.py"),
                "transcribe",
                "--input",
                str(img_path),
                "--prep-dir",
                str(out_dir),
                "--model",
                model,
                "--out-dir",
                str(htr_dir),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if htr_proc.returncode == 0:
            htr_jsons = sorted(htr_dir.glob("*_htr_lines.json"))
            if htr_jsons:
                combined_htr = _combine_htr_line_jsons(htr_jsons, htr_dir / "_combined_htr_lines.json")
                cg_cmd = [
                    sys.executable,
                    str(SCRIPTS_DIR / "run_htr.py"),
                    "check-seg",
                    "--htr",
                    str(combined_htr),
                    "--expected-strips",
                    str(detected_lines),
                ]
                if meta_p.exists():
                    cg_cmd.extend(["--prep-meta", str(meta_p)])
                cg_proc = subprocess.run(
                    cg_cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )
                if cg_proc.returncode == 0:
                    try:
                        cg = json.loads(cg_proc.stdout)
                        result["check_seg_winner"] = cg.get("winner")
                        result["check_seg_passed"] = cg.get("passed")
                        result["check_seg_coord_space"] = cg.get("coord_space")
                    except json.JSONDecodeError:
                        pass
                # FGP/PGP CER & WER evaluation (concatenating all RTL columns/spread pages!)
                if gt_dir is not None:
                    cand_gt = _find_gt_file(gt_dir, tid)
                    if cand_gt is not None:
                        cer_rep = _run_cer_eval_subprocess(cand_gt, combined_htr, normalize_fgp=True)
                        if cer_rep is not None:
                            result["cer_pct"] = cer_rep.get("cer_pct")
                            result["wer_pct"] = cer_rep.get("wer_pct")
                            result["wer_excl_partial_pct"] = cer_rep.get("wer_excluding_partial_brackets_pct")
                        # Optional raw-scan HTR baseline for true end-to-end A/B CER/WER delta
                        if compare_raw_htr:
                            raw_htr_dir = work_dir / "htr_raw" / tid
                            raw_proc = subprocess.run(
                                [
                                    sys.executable,
                                    str(SCRIPTS_DIR / "run_htr.py"),
                                    "transcribe",
                                    "--input",
                                    str(img_path),
                                    "--model",
                                    model,
                                    "--out-dir",
                                    str(raw_htr_dir),
                                ],
                                capture_output=True,
                                text=True,
                                encoding="utf-8",
                            )
                            if raw_proc.returncode == 0:
                                raw_jsons = sorted(raw_htr_dir.glob("*_htr_lines.json"))
                                if raw_jsons:
                                    raw_comb = _combine_htr_line_jsons(raw_jsons, raw_htr_dir / "_combined_htr_lines.json")
                                    raw_rep = _run_cer_eval_subprocess(cand_gt, raw_comb, normalize_fgp=True)
                                    if raw_rep is not None:
                                        result["raw_cer_pct"] = raw_rep.get("cer_pct")
                                        result["raw_wer_pct"] = raw_rep.get("wer_pct")
                                        if isinstance(result.get("cer_pct"), (int, float)) and isinstance(result.get("raw_cer_pct"), (int, float)):
                                            result["cer_delta_pct"] = round(float(result["cer_pct"]) - float(result["raw_cer_pct"]), 2)
                                        if isinstance(result.get("wer_pct"), (int, float)) and isinstance(result.get("raw_wer_pct"), (int, float)):
                                            result["wer_delta_pct"] = round(float(result["wer_pct"]) - float(result["raw_wer_pct"]), 2)
        else:
            result["htr_error"] = htr_proc.stderr.strip()[:300]

    result["status"] = status
    result["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return result


def _render_result_table(rows: List[Dict[str, Any]]) -> List[str]:
    has_cer = any(isinstance(r.get("cer_pct"), (int, float)) for r in rows)
    if has_cer:
        out = [
            "| ID | Shelfmark | Status | Lines (Exp) | Deskew (Gain) | CER / WER | Source / Size | Time (s) | Notes |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    else:
        out = [
            "| ID | Shelfmark | Status | Lines (Exp) | Deskew (Gain) | Source / Size | Time (s) | Notes |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    for r in rows:
        exp = r.get("expected_lines")
        tol = r.get("line_tolerance", 1)
        exp_s = f"{exp}±{tol}" if exp is not None else "n/a"
        ang = r.get("deskew_angle")
        gain = r.get("deskew_gain_pct")
        d_s = f"{ang:+.2f}° ({gain:+.1f}%)" if isinstance(ang, (int, float)) and isinstance(gain, (int, float)) else "-"
        src_s = f"{r.get('download_source', '-')} / {r.get('image_dimensions', '-')}"
        note_s = r.get("error") or "; ".join(r.get("checks") or [])
        if r.get("check_seg_winner"):
            note_s = (note_s + "; " if note_s else "") + f"check_seg={r['check_seg_winner']}"
        if has_cer:
            if isinstance(r.get("cer_pct"), (int, float)):
                cer_s = f"{r['cer_pct']:.2f}% / {r.get('wer_pct', 0.0):.2f}%"
                if isinstance(r.get("cer_delta_pct"), (int, float)):
                    cer_s += f" (Δ{r['cer_delta_pct']:+.2f}pp)"
            else:
                cer_s = "-"
            out.append(
                f"| `{r['id']}` | {r['shelfmark']} | **{r['status'].upper()}** | {r.get('detected_lines', '-')} ({exp_s}) | {d_s} | {cer_s} | {src_s} | {r.get('elapsed_s', '-')} | {note_s} |"
            )
        else:
            out.append(
                f"| `{r['id']}` | {r['shelfmark']} | **{r['status'].upper()}** | {r.get('detected_lines', '-')} ({exp_s}) | {d_s} | {src_s} | {r.get('elapsed_s', '-')} | {note_s} |"
            )
    return out


def render_summary_md(results: List[Dict[str, Any]]) -> str:
    split_sections = [
        ("dev", "Development Benchmark Set"),
        ("holdout", "Held-Out Validation Set (Untouched — Frozen Parameters)"),
        ("external", "External Cross-Tradition Benchmark Set (v4.7)"),
        ("external_holdout", "External Held-Out Validation Set (Untouched — Frozen Parameters)"),
    ]
    by_split = {
        key: [r for r in results if r.get("split", "dev") == key]
        for key, _ in split_sections
    }
    present_splits = [key for key, _ in split_sections if by_split[key]]
    lines = ["# Live Manuscript Benchmark Summary (v4.7)", ""]
    for key, title in split_sections:
        rows = by_split[key]
        if not rows:
            continue
        if len(present_splits) > 1 or key != "dev":
            lines.extend([f"## {title}", ""])
        lines.extend(_render_result_table(rows))
        lines.append("")
    cer_vals = [float(r["cer_pct"]) for r in results if isinstance(r.get("cer_pct"), (int, float))]
    wer_vals = [float(r["wer_pct"]) for r in results if isinstance(r.get("wer_pct"), (int, float))]
    if cer_vals:
        m_cer = sum(cer_vals) / float(len(cer_vals))
        m_wer = sum(wer_vals) / float(len(wer_vals)) if wer_vals else 0.0
        deltas = [float(r["cer_delta_pct"]) for r in results if isinstance(r.get("cer_delta_pct"), (int, float))]
        delta_s = f" | Mean ΔCER vs raw: **{sum(deltas)/float(len(deltas)):+.2f}pp**" if deltas else ""
        lines.append(
            f"- **Macro-averaged HTR Quality ({len(cer_vals)} targets):** Mean CER: **{m_cer:.2f}%** | Mean WER: **{m_wer:.2f}%**{delta_s}"
        )
        lines.append("")
    return "\n".join(lines)


def get_targets_for_split(split: str = "dev") -> List[Dict[str, Any]]:
    if split == "holdout":
        return list(HOLDOUT_TARGETS)
    if split == "external":
        return list(EXTERNAL_TARGETS)
    if split == "external_holdout":
        return list(EXTERNAL_HOLDOUT_TARGETS)
    if split == "all":
        return (
            list(BENCHMARK_TARGETS)
            + list(HOLDOUT_TARGETS)
            + list(EXTERNAL_TARGETS)
            + list(EXTERNAL_HOLDOUT_TARGETS)
        )
    return list(BENCHMARK_TARGETS)


def main() -> None:
    split_choices = ["dev", "holdout", "external", "external_holdout", "all"]
    ap = argparse.ArgumentParser(
        description="Optional live manuscript benchmark runner across Dev (9), Holdout (3), External (8), and Frozen External-Holdout (3) folios (v4.7)."
    )
    ap.add_argument("--list", action="store_true", help="List configured benchmark manuscripts and exit.")
    ap.add_argument(
        "--split",
        choices=split_choices,
        default="dev",
        help="Target split for --list (default: dev = 9 targets; use `holdout`, `external`, `external_holdout`, or `all`).",
    )
    sub = ap.add_subparsers(dest="cmd")

    p_ls = sub.add_parser("list", help="List configured benchmark manuscripts.")
    p_ls.add_argument("--format", choices=["md", "json"], default="json")
    p_ls.add_argument("--split", choices=split_choices, default="dev")

    p_run = sub.add_parser("run", help="Download benchmark folios into --work-dir and run preprocessing (+ optional HTR & CER/WER).")
    p_run.add_argument("--work-dir", required=True, help="Local scratch directory for downloaded images and outputs (keep outside git).")
    p_run.add_argument("--targets", default="all", help="Comma-separated target IDs or 'all' (default: all).")
    p_run.add_argument("--split", choices=split_choices, default="dev", help="Target split when --targets=all (default: dev).")
    p_run.add_argument("--run-htr", action="store_true", help="Also run Kraken HTR + two-sided check-seg on each benchmark target.")
    p_run.add_argument("--compare-raw-htr", action="store_true", help="With --run-htr and --gt-dir, also run HTR on the raw un-preprocessed scan to compute exact ΔCER / ΔWER.")
    p_run.add_argument("--model", default="geniza", help="Kraken model key for --run-htr (default: geniza).")
    p_run.add_argument("--gt-dir", default="", help="Optional directory containing <target_id>.txt/.md diplomatic GT files for --normalize-fgp CER/WER evaluation.")
    p_run.add_argument("--retries", type=int, default=3, help="HTTP retry attempts with exponential backoff (default 3).")

    p_cer = sub.add_parser("evaluate-cer", help="Evaluate CER / WER across a directory of HTR or Vision transcriptions against diplomatic GT files.")
    p_cer.add_argument("--htr-dir", required=True, help="Directory containing <target_id>.json/.txt/.md or <target_id>/*_htr_lines.json transcriptions.")
    p_cer.add_argument("--gt-dir", required=True, help="Directory containing <target_id>.txt/.md diplomatic ground truth files.")
    p_cer.add_argument("--raw-htr-dir", default="", help="Optional directory of raw-scan baseline HTR transcriptions to compute ΔCER / ΔWER.")
    p_cer.add_argument("--split", choices=split_choices, default="all", help="Target split to evaluate (default: all).")
    p_cer.add_argument("--no-normalize-fgp", action="store_true", help="Disable FGP/PGP diplomatic bracket normalization.")
    p_cer.add_argument("--format", choices=["md", "json"], default="md")

    args = ap.parse_args()
    if args.list or args.cmd == "list":
        fmt = getattr(args, "format", "json")
        split_sel = getattr(args, "split", "dev")
        targets = get_targets_for_split(split_sel)
        if fmt == "md":
            md = [
                "| ID | Split | Shelfmark | Expected Lines | Collection | Notes |",
                "| :--- | :---: | :--- | :---: | :--- | :--- |",
            ]
            for t in targets:
                exp = f"{t['expected_lines']}±{t['line_tolerance']}" if t["expected_lines"] is not None else "dense"
                md.append(f"| `{t['id']}` | {t.get('split', 'dev')} | {t['shelfmark']} | {exp} | {t['collection']} | {t['notes']} |")
            sys.stdout.buffer.write(("\n".join(md) + "\n").encode("utf-8"))
        else:
            sys.stdout.buffer.write((json.dumps(targets, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        return

    if args.cmd == "evaluate-cer":
        rep = evaluate_cer_directory(
            htr_dir=Path(args.htr_dir),
            gt_dir=Path(args.gt_dir),
            split=args.split,
            raw_htr_dir=Path(args.raw_htr_dir) if args.raw_htr_dir else None,
            normalize_fgp=not args.no_normalize_fgp,
        )
        if args.format == "json":
            sys.stdout.buffer.write((json.dumps(rep, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        else:
            sys.stdout.buffer.write(render_cer_summary_md(rep).encode("utf-8"))
        return

    if args.cmd != "run":
        ap.print_help()
        return

    all_targets = get_targets_for_split("all")
    req_ids = [s.strip() for s in args.targets.split(",") if s.strip()]
    if "all" in req_ids:
        selected = get_targets_for_split(args.split)
    else:
        by_id = {t["id"]: t for t in all_targets}
        unknown = [x for x in req_ids if x not in by_id]
        if unknown:
            print(f"ERROR: Unknown benchmark target ID(s): {', '.join(unknown)}. Run `--list --split all` to view valid IDs.", file=sys.stderr)
            sys.exit(2)
        selected = [by_id[x] for x in req_ids]

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = Path(args.gt_dir) if args.gt_dir else None

    results: List[Dict[str, Any]] = []
    for t in selected:
        print(f"==> Running benchmark [{t.get('split', 'dev')}]: {t['id']} ({t['shelfmark']})...", file=sys.stderr)
        results.append(
            run_single_benchmark(
                t,
                work_dir=work_dir,
                run_htr=args.run_htr,
                model=args.model,
                retries=args.retries,
                gt_dir=gt_dir,
                compare_raw_htr=args.compare_raw_htr,
            )
        )

    (work_dir / "benchmark_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_out = render_summary_md(results)
    (work_dir / "benchmark_summary.md").write_text(md_out, encoding="utf-8")
    sys.stdout.buffer.write(md_out.encode("utf-8"))


if __name__ == "__main__":
    main()
