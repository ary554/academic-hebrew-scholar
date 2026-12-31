#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hebrew & Judeo-Arabic Manuscript HTR & Layout Segmentation Wrapper (run_htr.py, v3.5).
Built directly on `sefer-issur-ve-heter` (`4c7d9bc`).

Key v3.5 upgrades:
  - Automatic Tradition/Language Model Routing (`--model auto --tradition ... --language ...`
    + `route-model` subcommand): routes Oriental, Karaite, Yemenite, Persian, Byzantine,
    Genizah, or Judeo-Arabic manuscripts directly to `geniza` (`MiDRASH_Gen_01.mlmodel`,
    Zenodo `10.5281/zenodo.17931017`), and warns if a BiblIA European bookhand model is
    mistakenly chosen for Judeo-Arabic / Oriental hands.
  - Retains all v3.4/v3.3 features: single-load `batch-transcribe`, ALTO-XML pixel bbox
    extraction, automatic Tzurat HaDaf gloss-to-main-line anchoring (`align-glosses`),
    `sofer-mahir` & `biblia-main` segmentation models (`CC-BY-NC-SA-4.0`), and `ketos` finetune.
"""

import argparse
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

VERIFIED_MODELS: Dict[str, Dict[str, str]] = {
    "general": {
        "doi": "10.5281/zenodo.5468286",
        "record_id": "5468286",
        "filename": "BiblIA_01.mlmodel",
        "license": "CC-BY-SA-4.0",
        "scope": "bookhand (general)",
        "description": "General Medieval Hebrew manuscripts v1.0 (BiblIA / Stökl Ben Ezra et al.)",
    },
    "ashkenazi": {
        "doi": "10.5281/zenodo.5468478",
        "record_id": "5468478",
        "filename": "Ashkenazi_01.mlmodel",
        "license": "CC-BY-SA-4.0",
        "scope": "bookhand (Ashkenazi)",
        "description": "Medieval Hebrew manuscripts in Ashkenazi bookhand (BiblIA)",
    },
    "italian": {
        "doi": "10.5281/zenodo.5468573",
        "record_id": "5468573",
        "filename": "Italian_01.mlmodel",
        "license": "CC-BY-SA-4.0",
        "scope": "bookhand (Italian)",
        "description": "Medieval Hebrew manuscripts in Italian bookhand v1.0 (BiblIA)",
    },
    "sephardi": {
        "doi": "10.5281/zenodo.5468665",
        "record_id": "5468665",
        "filename": "Sephardi_01.mlmodel",
        "license": "CC-BY-SA-4.0",
        "scope": "bookhand (Sephardi)",
        "description": "Medieval Hebrew manuscripts in Sephardi bookhand v1.0 (BiblIA)",
    },
    "geniza": {
        "doi": "10.5281/zenodo.17931017",
        "record_id": "17931017",
        "filename": "MiDRASH_Gen_01.mlmodel",
        "license": "CC-BY-NC-SA-4.0 (Non-Commercial)",
        "needs_bin": "false",
        "scope": "Universal Hebrew / Aramaic / Judeo-Arabic (Stage 2 #1 across ALL 4 traditions: 6.10% clean CER)",
        "description": "MiDRASH Geniza 01 HTR model (ERC MiDRASH / Princeton HTR4PGP; Stage 2 winner across Ashkenazi, Sephardi, Italian & Oriental/Yemenite)",
    },
    "rediscover-codex": {
        "doi": "hf:frohrweck/rediscover-hebrew-genizah-nc",
        "url": "https://huggingface.co/frohrweck/rediscover-hebrew-genizah-nc/resolve/main/kraken/hebrew_codex_biblia_ft.mlmodel",
        "filename": "hebrew_codex_biblia_ft.mlmodel",
        "license": "CC-BY-NC-SA-4.0 (Non-Commercial)",
        "needs_bin": "false",
        "scope": "Medieval Hebrew Codices (Stage 2 #2 across ALL 4 traditions: 8.19% clean CER; ideal dual-engine consensus partner)",
        "description": "Rediscover Hebrew Codex BiblIA fine-tune (grayscale/RGB Kraken VGSL; secondary consensus verifier with MiDRASH_Gen_01)",
    },
    "rediscover-genizah": {
        "doi": "hf:frohrweck/rediscover-hebrew-genizah-nc",
        "url": "https://huggingface.co/frohrweck/rediscover-hebrew-genizah-nc/resolve/main/kraken/hebrew_genizah_ft.mlmodel",
        "filename": "hebrew_genizah_ft.mlmodel",
        "license": "CC-BY-NC-SA-4.0 (Non-Commercial)",
        "needs_bin": "false",
        "scope": "Cairo Genizah / Oriental fragments (grayscale/RGB Kraken VGSL)",
        "description": "Rediscover Hebrew Genizah fine-tune (high flag recall 70.5% on Oriental/Genizah scripts)",
    },
    "ashkenazi-semicursive": {
        "doi": "local:ketos-ft:MiDRASH_Gen_01",
        "release_url": "https://github.com/ary554/academic-hebrew-scholar/releases/latest/download/Ashkenazi_SemiCursive_v51.mlmodel",
        "zenodo_doi": "pending_gpu_training_and_double_gate_release",
        "publication_status": "plan_only_awaiting_colab_t4_training",
        "filename": "Ashkenazi_SemiCursive_v51.mlmodel",
        "license": "CC-BY-NC-SA-4.0 (Derived from MiDRASH_Gen_01)",
        "needs_bin": "false",
        "scope": "Ashkenazi semi-cursive Rashi / commentary / Talmud hands (Layer 4 ketos fine-tune of MiDRASH_Gen_01 on 300-500 non-manifest lines)",
        "description": "Dedicated Ashkenazi semi-cursive model trained via Colab T4 GPU notebook (Cell 5ג) and published as an external GitHub Release / Zenodo artifact (.mlmodel excluded from git via .gitignore); requires double-gate acceptance (CER + Silent Error Rate) before replacing MiDRASH_Gen_01.",
    },
}

VERIFIED_SEG_MODELS: Dict[str, Dict[str, str]] = {
    "sofer-mahir": {
        "source": "github:dstoekl/sofer_mahir",
        "url": "https://raw.githubusercontent.com/dstoekl/sofer_mahir/main/models/SoferMahirCleanFL06Eb_83_tl.mlmodel",
        "filename": "SoferMahirCleanFL06Eb_83_tl.mlmodel",
        "license": "CC-BY-NC-SA-4.0 (Non-Commercial)",
        "zones": "Main, Margin, Paratext, Correction (interlinear)",
        "description": "Sofer Mahir layout & zone segmentation (Tzurat HaDaf / margins / glosses)",
    },
    "biblia-main": {
        "source": "github:dstoekl/sofer_mahir",
        "url": "https://raw.githubusercontent.com/dstoekl/sofer_mahir/main/models/BiblIAlong02_se3_2_tl.mlmodel",
        "filename": "BiblIAlong02_se3_2_tl.mlmodel",
        "license": "CC-BY-NC-SA-4.0 (Non-Commercial)",
        "zones": "Main (ignores marginal commentary)",
        "description": "BiblIA main-column text segmentation (filters out surrounding glosses)",
    },
}

DEFAULT_MODELS_DIR = Path.home() / ".cache" / "academic-hebrew-scholar" / "htr_models"
DEFAULT_VENV_DIR = Path.home() / ".cache" / "academic-hebrew-scholar" / "htr_venv"
USER_AGENT = "academic-hebrew-scholar/3.5 (Kraken-HTR-Wrapper)"

GENIZA_ROUTED_TRADITIONS = {
    "oriental",
    "oriental-karaite",
    "karaite",
    "persian",
    "yemenite",
    "geniza",
    "genizah",
    "byzantine",
    "romaniote",
}
GENIZA_ROUTED_LANGUAGES = {"judeo-arabic", "judaeo-arabic", "arabic", "judeo-persian"}


STAGE2_EMPIRICAL_CER_BY_TRADITION: Dict[str, Dict[str, float]] = {
    "ashkenazi": {"geniza": 0.1152, "rediscover-codex": 0.1598, "general": 0.1718, "ashkenazi": 0.2465},
    "sephardi": {"geniza": 0.0360, "rediscover-codex": 0.0730, "general": 0.0903, "sephardi": 0.0892},
    "italian": {"geniza": 0.0638, "rediscover-codex": 0.0718, "general": 0.0847, "italian": 0.0826},
    "oriental_genizah_yemenite": {"geniza": 0.0378, "rediscover-codex": 0.0482, "general": 0.0612},
}


def resolve_recommended_model(tradition: str = "", language: str = "", *, policy: str = "v5.1") -> str:
    """
    Returns the empirically optimal Kraken recognition model key.
    - `policy="v5.1"` (default): Based on the Stage 2 non-contaminated benchmark (18 clean folios,
      760 lines, 95% bootstrap CI), `geniza` (`MiDRASH_Gen_01.mlmodel`, grayscale/RGB) won ALL 4
      traditions decisively (6.10% overall CER; 2.14x better than `Ashkenazi_01` on Ashkenazi and
      2.48x better than `Sephardi_01` on Sephardi), so all traditions route to `geniza` (or local
      `ashkenazi-semicursive` if explicitly trained and present in `DEFAULT_MODELS_DIR`).
    - `policy="legacy_v35"`: Preserves historical v3.5 routing (`ashkenazi`/`italian`/`sephardi`/`general`/`geniza`).
    """
    t = (tradition or "").strip().lower()
    if policy == "v5.1":
        is_ashk_semi = t in ("ashkenazi-cursive", "ashkenazi-semicursive", "ashkenazi-rashi", "yiddish-mashait")
        if is_ashk_semi and (DEFAULT_MODELS_DIR / VERIFIED_MODELS["ashkenazi-semicursive"]["filename"]).exists():
            return "ashkenazi-semicursive"
        return "geniza"
    lang = (language or "").strip().lower()
    if lang in GENIZA_ROUTED_LANGUAGES or t in GENIZA_ROUTED_TRADITIONS:
        return "geniza"
    if t.startswith("ashkenazi") or t == "yiddish-mashait":
        return "ashkenazi"
    if t.startswith("italian"):
        return "italian"
    if t.startswith("sephardi") or t in ("solitreo", "maghrebi", "provencal"):
        return "sephardi"
    return "general"


def resolve_v5_routing_plan(
    tradition: str = "",
    language: str = "",
    *,
    has_margins: bool = False,
    script_register: str = "",
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Dict[str, Any]:
    """
    Stage 3/4 empirically calibrated v5.1 routing plan derived from Stages 2–4:
      - Primary recognizer: `geniza` (`MiDRASH_Gen_01`, 6.10% clean CER, fastest at 20.7s/page),
        automatically upgrading to local `ashkenazi-semicursive` (`Ashkenazi_SemiCursive_v51.mlmodel`)
        when Ashkenazi semi-cursive register is requested and the local ketos checkpoint exists.
      - Secondary consensus partner: `rediscover-codex` (`hebrew_codex_biblia_ft`, 8.19% CER;
        Top-2 consensus cuts CER to 5.52% and halves silent error rate from 3.64% -> 1.78%)
      - Asymmetric 3rd sentinel (flagging only, never votes on text): `general` (`BiblIA_01`)
      - Default segmenter: `biblia-main` (`BiblIA_main_seg`: 99.54% Line F1, Kendall tau=0.998)
        with Layer 1 RTL column-order normalization & uncovered-ink gap rescue (`ashkenazi_pipeline.py`),
        switching to `sofer-mahir` when explicit marginalia/Tzurat HaDaf zones are requested,
        and `enhance_manuscript_v47` (91.39% Line F1, tau=1.000) as automatic fallback.
    """
    t = (tradition or "").strip().lower()
    reg = (script_register or "").strip().lower()
    norm_trad = "oriental_genizah_yemenite"
    if t.startswith("ashkenazi") or t == "yiddish-mashait":
        norm_trad = "ashkenazi"
    elif t.startswith("italian"):
        norm_trad = "italian"
    elif t.startswith("sephardi") or t in ("solitreo", "maghrebi", "provencal"):
        norm_trad = "sephardi"

    is_ashk_semi = (
        t in ("ashkenazi-cursive", "ashkenazi-semicursive", "ashkenazi-rashi", "yiddish-mashait")
        or (norm_trad == "ashkenazi" and reg in ("semi-cursive", "semicursive", "cursive", "rashi"))
    )
    local_ashk_ckpt = models_dir / VERIFIED_MODELS["ashkenazi-semicursive"]["filename"]
    primary_key = "ashkenazi-semicursive" if (is_ashk_semi and local_ashk_ckpt.exists()) else "geniza"

    seg_key = "sofer-mahir" if has_margins else "biblia-main"
    return {
        "policy": "v5.1",
        "normalized_tradition": norm_trad,
        "language": (language or "auto").strip().lower() or "auto",
        "primary_model": primary_key,
        "primary_filename": VERIFIED_MODELS[primary_key]["filename"],
        "secondary_model": "rediscover-codex",
        "secondary_filename": VERIFIED_MODELS["rediscover-codex"]["filename"],
        "sentinel_model": "general",
        "sentinel_filename": VERIFIED_MODELS["general"]["filename"],
        "recommended_seg_model": seg_key,
        "seg_filename": VERIFIED_SEG_MODELS[seg_key]["filename"],
        "seg_fallback": "enhance_manuscript_v47",
        "recommended_conf_threshold": 0.95 if norm_trad == "ashkenazi" else 0.92,
        "ashkenazi_alef_guard": norm_trad == "ashkenazi",
        "rtl_column_reorder_and_gap_rescue": True,
        "ink_first_vision_on_domain_shift": norm_trad == "ashkenazi" or is_ashk_semi,
        "auto_scribe_anchor": norm_trad == "ashkenazi",
        "default_escalation_profile": "stage3_high_recall",
        "vision_mode": "witness_flag_only",
        "recommended_vision_model": "gemini-helium",
        "ashkenazi_semicursive_checkpoint_ready": local_ashk_ckpt.exists(),
        "stage2_evidence": STAGE2_EMPIRICAL_CER_BY_TRADITION.get(norm_trad, {}),
    }


def _find_tool(name: str) -> str:
    """Finds kraken/ketos either on PATH or inside the isolated htr_venv created by setup_htr_linux.sh."""
    found = shutil.which(name)
    if found:
        return found
    for sub in ("bin", "Scripts"):
        for ext in ("", ".exe"):
            cand = DEFAULT_VENV_DIR / sub / (name + ext)
            if cand.exists():
                return str(cand)
    return ""


def fetch_zenodo_record(record_id: str, models_dir: Path, expected_filename: str = "") -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://zenodo.org/api/records/{record_id}"
    req = urllib.request.Request(api_url, headers={"User-Agent": USER_AGENT})
    rec = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    dl_url = None
    fname = expected_filename
    for f in rec.get("files") or []:
        key = f.get("key") or ""
        if expected_filename and key == expected_filename:
            dl_url = (f.get("links") or {}).get("self")
            break
        if not expected_filename and key.endswith(".mlmodel"):
            fname = key
            dl_url = (f.get("links") or {}).get("self")
            break
    if not dl_url or not fname:
        raise RuntimeError(
            f"Could not locate .mlmodel in Zenodo record {record_id}. "
            "(Tip: for MiDRASH Geniza 01, use record 17931017 — record 18732245 only contains metadata JSON.)"
        )
    dest = models_dir / fname
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Model already cached: {dest} ({dest.stat().st_size // 1024} KB)")
        return dest
    print(f"Downloading {fname} from Zenodo (record {record_id})...")
    req2 = urllib.request.Request(dl_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req2, timeout=180) as resp:
        dest.write_bytes(resp.read())
    print(f"Saved model: {dest} ({dest.stat().st_size // 1024} KB)")
    return dest


def fetch_model(model_key: str, models_dir: Path) -> Path:
    if model_key.startswith("10.5281/zenodo."):
        rec_id = model_key.split("zenodo.", 1)[1].strip()
        return fetch_zenodo_record(rec_id, models_dir)
    if model_key not in VERIFIED_MODELS:
        raise ValueError(
            f"Unknown model key '{model_key}'. Choose from: {', '.join(VERIFIED_MODELS)} "
            "or pass a Zenodo DOI (10.5281/zenodo.<id>)."
        )
    info = VERIFIED_MODELS[model_key]
    if "Non-Commercial" in info.get("license", ""):
        print(f"NOTICE: {info['filename']} is licensed under {info['license']} (academic / non-commercial use).")
    if info.get("url") and not info.get("record_id"):
        models_dir.mkdir(parents=True, exist_ok=True)
        dest = models_dir / info["filename"]
        if dest.exists() and dest.stat().st_size > 100_000:
            print(f"Model already cached: {dest} ({dest.stat().st_size // 1024} KB)")
            return dest
        print(f"Downloading {info['filename']} from {info['doi']}...")
        req = urllib.request.Request(info["url"], headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=180) as resp:
            dest.write_bytes(resp.read())
        print(f"Saved model: {dest} ({dest.stat().st_size // 1024} KB)")
        return dest
    return fetch_zenodo_record(info["record_id"], models_dir, info["filename"])


def fetch_seg_model(seg_key: str, models_dir: Path) -> Path:
    if seg_key not in VERIFIED_SEG_MODELS:
        raise ValueError(f"Unknown segmentation model '{seg_key}'. Choose from: {', '.join(VERIFIED_SEG_MODELS)}")
    info = VERIFIED_SEG_MODELS[seg_key]
    print(f"NOTICE: {info['filename']} ({info['source']}) is licensed under {info['license']}.")
    models_dir.mkdir(parents=True, exist_ok=True)
    dest = models_dir / info["filename"]
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Segmentation model already cached: {dest} ({dest.stat().st_size // 1024} KB)")
        return dest
    print(f"Downloading {info['filename']} from {info['source']}...")
    req = urllib.request.Request(info["url"], headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())
    print(f"Saved segmentation model: {dest} ({dest.stat().st_size // 1024} KB)")
    return dest


def _parse_bbox(elem: ET.Element) -> Optional[List[int]]:
    hpos = elem.attrib.get("HPOS")
    vpos = elem.attrib.get("VPOS")
    width = elem.attrib.get("WIDTH")
    height = elem.attrib.get("HEIGHT")
    if hpos is None or vpos is None or width is None or height is None:
        return None
    try:
        return [int(round(float(hpos))), int(round(float(vpos))), int(round(float(width))), int(round(float(height)))]
    except ValueError:
        return None


def parse_alto_xml(alto_path: Path) -> List[Dict[str, Any]]:
    """
    Parse Kraken ALTO-XML output to extract per-line text, region/zone label (Main/Margin/Paratext/Correction),
    pixel bounding boxes (`bbox: [x, y, w, h]`), and per-word confidence scores (`WC`).
    """
    tree = ET.parse(alto_path)
    root = tree.getroot()
    ns_uri = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
    ns = {"a": ns_uri} if ns_uri else {}
    q = (lambda tag: f"a:{tag}") if ns else (lambda tag: tag)

    # Map OtherTag IDs -> labels (Kraken encodes region types like Main/Margin/Paratext in Tags/OtherTag)
    tag_labels: Dict[str, str] = {}
    for ot in root.findall(f".//{q('OtherTag')}", ns):
        tid = ot.attrib.get("ID") or ""
        lbl = ot.attrib.get("LABEL") or ""
        if tid and lbl:
            tag_labels[tid] = lbl

    detailed: List[Dict[str, Any]] = []
    line_no = 0
    for block in root.findall(f".//{q('TextBlock')}", ns):
        btag_ref = block.attrib.get("TAGREFS", "")
        zone_name = tag_labels.get(btag_ref.split()[0], "Main") if btag_ref else "Main"
        for tl in block.findall(f".//{q('TextLine')}", ns):
            ltag_ref = tl.attrib.get("TAGREFS", "")
            line_zone = tag_labels.get(ltag_ref.split()[0], zone_name) if ltag_ref else zone_name
            line_bbox = _parse_bbox(tl)
            words: List[Dict[str, Any]] = []
            for st in tl.findall(f".//{q('String')}", ns):
                content = (st.attrib.get("CONTENT") or "").strip()
                if not content:
                    continue
                wc_raw = st.attrib.get("WC")
                conf = float(wc_raw) if wc_raw is not None else 0.75
                w_entry: Dict[str, Any] = {"text": content, "conf": round(conf, 4)}
                wb = _parse_bbox(st)
                if wb:
                    w_entry["bbox"] = wb
                words.append(w_entry)
            if not words:
                continue
            line_no += 1
            mean_conf = sum(w["conf"] for w in words) / len(words)
            rec: Dict[str, Any] = {
                "line_no": line_no,
                "zone": line_zone,
                "text": " ".join(w["text"] for w in words),
                "mean_conf": round(mean_conf, 4),
                "words": words,
            }
            if line_bbox:
                rec["bbox"] = line_bbox
            detailed.append(rec)
    return detailed


def align_margins_to_main(detailed: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Geometrically aligns Margin, Correction (interlinear), and Paratext lines from `sofer-mahir`
    to their closest Main-text line by vertical center (`vpos + height/2`) and horizontal side.
    Returns structured anchored reading order for Tzurat HaDaf & glossed manuscripts.
    """
    main_lines = [d for d in detailed if str(d.get("zone", "Main")).lower().startswith("main")]
    aux_lines = [d for d in detailed if d not in main_lines]

    if main_lines:
        main_xs = [m["bbox"][0] for m in main_lines if m.get("bbox")]
        main_x_ends = [m["bbox"][0] + m["bbox"][2] for m in main_lines if m.get("bbox")]
        main_left = min(main_xs) if main_xs else 0
        main_right = max(main_x_ends) if main_x_ends else 1000
    else:
        main_left, main_right = 0, 1000

    anchors: Dict[int, List[Dict[str, Any]]] = {m["line_no"]: [] for m in main_lines}
    unanchored: List[Dict[str, Any]] = []

    for aux in aux_lines:
        ab = aux.get("bbox")
        if not ab or not main_lines:
            unanchored.append({"line_no": aux["line_no"], "zone": aux["zone"], "side": "unlocated", "text": aux["text"], "mean_conf": aux["mean_conf"]})
            continue
        ax_mid = ab[0] + ab[2] / 2.0
        ay_mid = ab[1] + ab[3] / 2.0
        zone_l = str(aux.get("zone", "")).lower()

        if "correction" in zone_l or (main_left <= ax_mid <= main_right):
            side = "interlinear"
        elif ax_mid > main_right:
            side = "right-margin"
        elif ax_mid < main_left:
            side = "left-margin"
        else:
            side = "margin"

        best_main = None
        best_dist = 1e12
        for m in main_lines:
            mb = m.get("bbox")
            if not mb:
                continue
            my_mid = mb[1] + mb[3] / 2.0
            dist = abs(ay_mid - my_mid)
            if dist < best_dist:
                best_dist = dist
                best_main = m

        if best_main is None:
            unanchored.append({"line_no": aux["line_no"], "zone": aux["zone"], "side": side, "text": aux["text"], "mean_conf": aux["mean_conf"]})
            continue

        # Detect top-header or bottom-footer paratext far from main block
        first_y = main_lines[0]["bbox"][1] if main_lines[0].get("bbox") else 0
        last_y = (main_lines[-1]["bbox"][1] + main_lines[-1]["bbox"][3]) if main_lines[-1].get("bbox") else 10000
        if ay_mid < first_y - 40:
            side = "top-header"
        elif ay_mid > last_y + 40:
            side = "bottom-catchword"

        anchors[best_main["line_no"]].append(
            {
                "aux_line_no": aux["line_no"],
                "zone": aux["zone"],
                "side": side,
                "attached_to_main_line": best_main["line_no"],
                "y_distance_px": round(best_dist, 1),
                "text": aux["text"],
                "mean_conf": aux["mean_conf"],
            }
        )

    ordered: List[Dict[str, Any]] = []
    for m in main_lines:
        ordered.append(
            {
                "main_line_no": m["line_no"],
                "text": m["text"],
                "mean_conf": m["mean_conf"],
                "attached_glosses": anchors.get(m["line_no"], []),
            }
        )
    return {
        "main_line_count": len(main_lines),
        "aux_line_count": len(aux_lines),
        "ordered_lines": ordered,
        "unanchored": unanchored,
    }


def render_reading_order_md(image_name: str, aligned: Dict[str, Any]) -> str:
    md = [
        f"# סדר קריאה משולב (טקסט עיקרי + גלוסות שוליים ותיקונים) — {image_name}",
        "",
        f"- **שורות טקסט עיקרי (Main):** `{aligned['main_line_count']}`",
        f"- **גלוסות שוליים / תיקונים בין-שורתיים / כותרות:** `{aligned['aux_line_count']}`",
        "",
    ]
    for item in aligned["ordered_lines"]:
        md.append(f"{item['main_line_no']}. {item['text']}  *(conf={item['mean_conf']:.2f})*")
        for g in item["attached_glosses"]:
            md.append(f"   - [{g['zone']} · {g['side']} לשורה {item['main_line_no']} | conf={g['mean_conf']:.2f}] {g['text']}")
    if aligned["unanchored"]:
        md.append("")
        md.append("### רכיבי שוליים ללא מיקום Y מדויק")
        for u in aligned["unanchored"]:
            md.append(f"- [{u['zone']}] {u['text']}")
    return "\n".join(md) + "\n"


def _write_htr_outputs(
    image_path: Path,
    alto_path: Path,
    model_path: Path,
    out_dir: Path,
    seg_model_path: Optional[Path],
) -> Dict[str, Any]:
    detailed = parse_alto_xml(alto_path)
    lines = [d["text"] for d in detailed]
    zones_found = sorted({d["zone"] for d in detailed})
    aligned = align_margins_to_main(detailed)

    md = [
        f"# טיוטת HTR עוגן (Kraken + Confidence + Geometry v3.4) — {image_path.name}",
        "",
        f"- **מודל HTR:** `{model_path.name}`",
        f"- **מודל אזורים/סגמנטציה:** `{seg_model_path.name if seg_model_path else 'blla (default)'}`",
        f"- **אזורים שזוהו:** {', '.join(zones_found) if zones_found else 'Main'}",
        f"- **שורות שזוהו:** {len(lines)} (עיקרי: {aligned['main_line_count']}, שוליים/תיקונים: {aligned['aux_line_count']})",
        "- **הנחיה מחייבת:** לפני כוונון-עדין (`ketos`), הרץ `triage_manuscript.py` לחיתוך תקריבי `word_quad` למילים קשות ו-`verify_htr_consensus.py --stage pre-finetune`.",
        "",
    ]
    for d in detailed:
        md.append(f"{d['line_no']}. [{d['zone']} | conf={d['mean_conf']:.2f}] {d['text']}")

    md_path = out_dir / f"{image_path.stem}_htr_draft.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    ro_path = out_dir / f"{image_path.stem}_reading_order.md"
    if aligned["aux_line_count"] > 0:
        ro_path.write_text(render_reading_order_md(image_path.name, aligned), encoding="utf-8")

    payload = {
        "image": str(image_path),
        "model": model_path.name,
        "seg_model": seg_model_path.name if seg_model_path else "default",
        "zones": zones_found,
        "lines": lines,
        "detailed_lines": detailed,
        "aligned_reading_order": aligned,
    }
    json_path = out_dir / f"{image_path.stem}_htr_lines.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"HTR complete ({image_path.name}): {len(lines)} lines across {len(zones_found)} zone(s) -> {md_path.name} + {json_path.name}")
    return payload


def resolve_htr_inputs(
    input_path: Optional[Path] = None,
    prep_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Pure-logic HTR input resolver (v4.5):
    Automatically selects the cleanest image(s) produced by `enhance_manuscript.py`:
      1. If `columns/col1.png` and `columns/col2.png` exist -> per-column RTL order (`col1` right, `col2` left),
         preventing Kraken from merging lines across a 2-column Genizah spread (`T-S H 5.153`).
      2. Else if `00_masked_deskewed.png` exists -> feeds the masked & deskewed parchment directly
         (free of blue museum mounts, yellow labels, rulers & black microfilm borders).
      3. Else -> falls back to `input_path`.
    """
    eff_prep: Optional[Path] = None
    if prep_dir is not None and prep_dir.is_dir():
        eff_prep = prep_dir
    elif input_path is not None and input_path.is_dir():
        if (
            (input_path / "prep_metadata.json").exists()
            or (input_path / "00_masked_deskewed.png").exists()
            or (input_path / "columns").is_dir()
        ):
            eff_prep = input_path

    if eff_prep is not None:
        col1 = eff_prep / "columns" / "col1.png"
        col2 = eff_prep / "columns" / "col2.png"
        if col1.exists() and col2.exists():
            return {
                "mode": "columns",
                "prep_dir": str(eff_prep),
                "inputs": [
                    {"column": 1, "side": "right", "path": col1},
                    {"column": 2, "side": "left", "path": col2},
                ],
            }
        masked = eff_prep / "00_masked_deskewed.png"
        if masked.exists():
            return {
                "mode": "masked",
                "prep_dir": str(eff_prep),
                "inputs": [{"column": None, "side": "single", "path": masked}],
            }

    if input_path is None or not input_path.exists() or input_path.is_dir():
        raise FileNotFoundError(f"Could not resolve a valid HTR input image (input={input_path}, prep_dir={prep_dir})")
    return {
        "mode": "raw",
        "prep_dir": str(eff_prep) if eff_prep is not None else None,
        "inputs": [{"column": None, "side": "single", "path": input_path}],
    }


def run_kraken_transcribe(
    image_path: Optional[Path],
    model_path: Path,
    out_dir: Path,
    device: str,
    seg_model_path: Optional[Path] = None,
    prep_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    kraken_bin = _find_tool("kraken")
    if not kraken_bin:
        print(
            "ERROR: 'kraken' CLI is not installed.\n"
            "  Linux / Remote Agents: bash .agents/skills/manuscripts-genizah/scripts/setup_htr_linux.sh\n"
            "  Fast install (uv): uv pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && uv pip install kraken",
            file=sys.stderr,
        )
        sys.exit(2)
    resolved = resolve_htr_inputs(input_path=image_path, prep_dir=prep_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = resolved["inputs"]

    if resolved["mode"] == "columns":
        # Run Kraken ONCE across col1 (right) and col2 (left) in RTL order, then merge cleanly!
        cmd = [kraken_bin, "-d", device]
        col_pairs: List[Tuple[Dict[str, Any], Path, Path]] = []
        for item in targets:
            ci = item["column"]
            c_dir = out_dir / f"col{ci}"
            c_dir.mkdir(parents=True, exist_ok=True)
            alto_p = c_dir / f"{item['path'].stem}_htr.alto.xml"
            cmd.extend(["-i", str(item["path"]), str(alto_p)])
            col_pairs.append((item, c_dir, alto_p))
        cmd.extend(["-a", "segment", "-bl"])
        if seg_model_path:
            cmd.extend(["-i", str(seg_model_path)])
        cmd.extend(["ocr", "-m", str(model_path)])

        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"Kraken per-column HTR failed (exit {res.returncode}):\n{res.stderr[-800:]}")

        merged_lines: List[Dict[str, Any]] = []
        merged_detailed: List[Dict[str, Any]] = []
        zones_all: List[str] = []
        stem = (image_path.stem if image_path and image_path.is_file() else Path(resolved["prep_dir"]).name)
        md_parts = [f"# HTR Per-Column Draft (RTL) — `{stem}`", f"- **Model:** `{model_path.name}`", ""]

        line_counter = 0
        for item, c_dir, alto_p in col_pairs:
            if not alto_p.exists():
                continue
            ci = item["column"]
            side = item["side"]
            col_payload = _write_htr_outputs(item["path"], alto_p, model_path, c_dir, seg_model_path)
            md_parts.append(f"## Column {ci} ({side})")
            for z in col_payload.get("zones", []):
                if z not in zones_all:
                    zones_all.append(z)
            for ln in col_payload.get("lines", []):
                line_counter += 1
                ln_copy = dict(ln)
                ln_copy["column"] = ci
                ln_copy["column_side"] = side
                ln_copy["global_line_no"] = line_counter
                merged_lines.append(ln_copy)
                md_parts.append(f"{line_counter:02d}. [C{ci}] {ln_copy.get('text', '')}")
            for dl in col_payload.get("detailed_lines", []):
                dl_copy = dict(dl)
                dl_copy["column"] = ci
                dl_copy["column_side"] = side
                merged_detailed.append(dl_copy)
            md_parts.append("")

        combined = {
            "image": str(image_path) if image_path else str(resolved["prep_dir"]),
            "prep_dir": resolved["prep_dir"],
            "input_resolution_mode": "columns",
            "model": model_path.name,
            "seg_model": seg_model_path.name if seg_model_path else "default",
            "columns_processed": [item["column"] for item in targets],
            "zones": zones_all,
            "lines": merged_lines,
            "detailed_lines": merged_detailed,
        }
        (out_dir / f"{stem}_htr_lines.json").write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / f"{stem}_htr_draft.md").write_text("\n".join(md_parts), encoding="utf-8")
        print(f"HTR per-column complete ({stem}): {len(merged_lines)} total RTL lines across {len(targets)} columns")
        return combined

    chosen_img: Path = targets[0]["path"]
    alto_path = out_dir / f"{chosen_img.stem}_htr.alto.xml"
    cmd = [kraken_bin, "-d", device, "-i", str(chosen_img), str(alto_path), "-a", "segment", "-bl"]
    if seg_model_path:
        cmd.extend(["-i", str(seg_model_path)])
    cmd.extend(["ocr", "-m", str(model_path)])

    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not alto_path.exists():
        raise RuntimeError(f"Kraken failed (exit {res.returncode}):\n{res.stderr[-800:]}")
    payload = _write_htr_outputs(chosen_img, alto_path, model_path, out_dir, seg_model_path)
    payload["input_resolution_mode"] = resolved["mode"]
    payload["prep_dir"] = resolved["prep_dir"]
    return payload


def run_kraken_batch_transcribe(
    input_dir: Path,
    model_path: Path,
    out_dir: Path,
    device: str,
    seg_model_path: Optional[Path] = None,
) -> None:
    """
    Runs Kraken ONCE across an entire folder of folios (`-i img1 alto1 -i img2 alto2 ...`),
    loading PyTorch + segmentation + HTR weights only once (70-85% faster with identical accuracy).
    """
    kraken_bin = _find_tool("kraken")
    if not kraken_bin:
        print("ERROR: 'kraken' CLI is not installed.", file=sys.stderr)
        sys.exit(2)
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
    images = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not images:
        print(f"ERROR: No manuscript images found in {input_dir}", file=sys.stderr)
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [kraken_bin, "-d", device]
    pairs: List[tuple[Path, Path]] = []
    for img in images:
        alto_p = out_dir / f"{img.stem}_htr.alto.xml"
        cmd.extend(["-i", str(img), str(alto_p)])
        pairs.append((img, alto_p))
    cmd.extend(["-a", "segment", "-bl"])
    if seg_model_path:
        cmd.extend(["-i", str(seg_model_path)])
    cmd.extend(["ocr", "-m", str(model_path)])

    print(f"Batch HTR (single model load): {len(images)} folios with {model_path.name}...")
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"Kraken batch failed (exit {res.returncode}):\n{res.stderr[-800:]}")

    for img, alto_p in pairs:
        if alto_p.exists():
            _write_htr_outputs(img, alto_p, model_path, out_dir, seg_model_path)


def run_ketos_finetune(
    gt_dir: Path,
    base_model: Path,
    out_prefix: Path,
    epochs: int,
    device: str,
) -> None:
    """Fine-tunes a base Hebrew Kraken model on 30-90 verified ground-truth line pairs (.png + .gt.txt)."""
    ketos_bin = _find_tool("ketos")
    if not ketos_bin:
        print(
            "ERROR: 'ketos' CLI (bundled with kraken) is not installed.\n"
            "  Linux / Remote Agents: bash .agents/skills/manuscripts-genizah/scripts/setup_htr_linux.sh",
            file=sys.stderr,
        )
        sys.exit(2)
    gt_files = sorted(gt_dir.glob("*.png"))
    paired = [p for p in gt_files if p.with_suffix(".gt.txt").exists()]
    if len(paired) < 10:
        print(
            f"ERROR: Found only {len(paired)} paired (.png + .gt.txt) line files in {gt_dir}. "
            "Provide at least 10 (recommended: 30-90) 100%-verified ground-truth lines.",
            file=sys.stderr,
        )
        sys.exit(1)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ketos_bin,
        "-d",
        device,
        "train",
        "-f",
        "path",
        "--base-dir",
        "R",
        "-i",
        str(base_model),
        "--resize",
        "union",
        "-N",
        str(epochs),
        "-o",
        str(out_prefix),
    ] + [str(p) for p in paired]
    print(f"Fine-tuning {base_model.name} on {len(paired)} verified scribe lines ({epochs} epochs)...")
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"ketos train failed (exit {res.returncode}).")
    print(f"Fine-tuning complete! Models saved with prefix: {out_prefix}")


def rover_merge_candidates(
    candidates: List[Tuple[str, float]],
) -> Tuple[str, float, Dict[str, Any]]:
    """
    Character-level confidence-weighted ROVER (Recognizer Output Voting Error Reduction)
    across 2-N HTR views of the same manuscript line (e.g. raw, PCA best channel, bg-normalized).
    Eliminates single-character confusions (ב/כ, ד/ר, ו/י, ה/ח/ת) via aligned majority vote.
    """
    valid = [(t.strip(), max(0.05, min(1.0, float(c)))) for t, c in candidates if t and t.strip()]
    if not valid:
        return "", 0.0, {"views": 0, "disagreements": 0, "changed_from_primary": False}
    if len(valid) == 1:
        return valid[0][0], round(valid[0][1], 4), {"views": 1, "disagreements": 0, "changed_from_primary": False}

    # Pick anchor: view with highest confidence (tie-break: closest to median length)
    lengths = sorted(len(t) for t, _ in valid)
    med_len = lengths[len(lengths) // 2]
    anchor_idx = max(range(len(valid)), key=lambda i: (valid[i][1], -abs(len(valid[i][0]) - med_len)))
    anchor_text, anchor_conf = valid[anchor_idx]
    n = len(anchor_text)

    # Slots: per-anchor-char votes + between-char insertion votes
    slot_votes: List[Dict[str, float]] = [{anchor_text[i]: anchor_conf} for i in range(n)]
    ins_votes: List[Dict[str, float]] = [{} for _ in range(n + 1)]

    for idx, (text, conf) in enumerate(valid):
        if idx == anchor_idx:
            continue
        sm = difflib.SequenceMatcher(None, anchor_text, text, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    ch = text[j1 + k]
                    slot_votes[i1 + k][ch] = slot_votes[i1 + k].get(ch, 0.0) + conf
            elif tag == "replace":
                a_len = i2 - i1
                b_len = j2 - j1
                shared = min(a_len, b_len)
                for k in range(shared):
                    ch = text[j1 + k]
                    slot_votes[i1 + k][ch] = slot_votes[i1 + k].get(ch, 0.0) + conf
                for k in range(shared, a_len):
                    slot_votes[i1 + k][""] = slot_votes[i1 + k].get("", 0.0) + conf
                if b_len > shared:
                    extra = text[j1 + shared : j2]
                    ins_votes[i2][extra] = ins_votes[i2].get(extra, 0.0) + conf
            elif tag == "delete":
                for k in range(i1, i2):
                    slot_votes[k][""] = slot_votes[k].get("", 0.0) + conf
            elif tag == "insert":
                extra = text[j1:j2]
                ins_votes[i1][extra] = ins_votes[i1].get(extra, 0.0) + conf

    total_weight = sum(c for _, c in valid)
    out_chars: List[str] = []
    disagreements = 0
    margin_sum = 0.0

    for i in range(n):
        if ins_votes[i]:
            best_ins, best_ins_w = max(ins_votes[i].items(), key=lambda kv: kv[1])
            if best_ins_w > total_weight * 0.5:
                out_chars.append(best_ins)
                disagreements += 1
        votes = slot_votes[i]
        if len(votes) > 1:
            disagreements += 1
        best_ch, best_w = max(votes.items(), key=lambda kv: kv[1])
        margin_sum += best_w / max(total_weight, 1e-6)
        if best_ch:
            out_chars.append(best_ch)

    if ins_votes[n]:
        best_ins, best_ins_w = max(ins_votes[n].items(), key=lambda kv: kv[1])
        if best_ins_w > total_weight * 0.5:
            out_chars.append(best_ins)
            disagreements += 1

    merged = "".join(out_chars).strip()
    mean_agreement = margin_sum / max(n, 1)
    # Confidence reflects both base confidences and inter-view consensus agreement
    base_avg = sum(c for _, c in valid) / len(valid)
    merged_conf = round(min(0.995, max(base_avg * 0.85, base_avg * 0.55 + mean_agreement * 0.45)), 4)
    return merged, merged_conf, {
        "views": len(valid),
        "disagreements": disagreements,
        "agreement_ratio": round(mean_agreement, 4),
        "changed_from_primary": merged != valid[0][0],
    }


def compute_file_sha256(file_path: Path) -> str:
    """Computes SHA-256 hex digest of a model file for integrity verification across Drive/mirrors."""
    h = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _bbox_to_xyxy(bbox: Any) -> Optional[Tuple[float, float, float, float]]:
    """
    Normalizes ALTO `[x, y, w, h]` or dict `{x,y,w,h}` / `{x0,y0,x1,y1}` into `(x0, y0, x1, y1)`.
    """
    if not bbox:
        return None
    if isinstance(bbox, dict):
        if all(k in bbox for k in ("x0", "y0", "x1", "y1")):
            return (float(bbox["x0"]), float(bbox["y0"]), float(bbox["x1"]), float(bbox["y1"]))
        if all(k in bbox for k in ("x", "y", "w", "h")):
            x, y, w, h = float(bbox["x"]), float(bbox["y"]), float(bbox["w"]), float(bbox["h"])
            return (x, y, x + w, y + h)
        return None
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if w <= 0 or h <= 0:
            return None
        return (x, y, x + w, y + h)
    return None


def _points_to_xyxy(pts: Any) -> Optional[Tuple[float, float, float, float]]:
    """
    Converts a Kraken polygon (`boundary` or `baseline`, i.e. `[[x, y], ...]`) into `(x0, y0, x1, y1)`.
    For flat horizontal baselines (`y1 == y0`), guarantees non-zero height (`>= 1.0`) so width
    and geometry checks always succeed on raw Kraken JSON output.
    """
    if not isinstance(pts, (list, tuple)) or len(pts) < 2:
        return None
    xs: List[float] = []
    ys: List[float] = []
    for pt in pts:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            try:
                xs.append(float(pt[0]))
                ys.append(float(pt[1]))
            except (TypeError, ValueError):
                continue
    if len(xs) < 2:
        return None
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 <= x0:
        return None
    return (x0, y0, x1, max(y1, y0 + 1.0))


def _extract_line_xyxy(ln: Any) -> Optional[Tuple[float, float, float, float]]:
    """
    Extracts `(x0, y0, x1, y1)` from any Kraken/ALTO/run_htr line record:
    supports `bbox`, Kraken `boundary` polygon, Kraken `baseline` polyline, `box`,
    or raw legacy 4-tuple `[x0, y0, x1, y1]`.
    """
    if isinstance(ln, dict):
        for key in ("bbox", "box"):
            bb = _bbox_to_xyxy(ln.get(key))
            if bb is not None:
                return bb
        for key in ("boundary", "polygon", "baseline"):
            bb = _points_to_xyxy(ln.get(key))
            if bb is not None:
                return bb
        return None
    if isinstance(ln, (list, tuple)) and len(ln) == 4 and all(isinstance(v, (int, float)) for v in ln):
        x0, y0, x1, y1 = float(ln[0]), float(ln[1]), float(ln[2]), float(ln[3])
        if x1 > x0 and y1 > y0:
            return (x0, y0, x1, y1)
    return None


def _bbox_overlap_score(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> Tuple[float, float, float]:
    """
    Returns (combined_score, y_iou, x_iou) between two line boxes `(x0, y0, x1, y1)`.
    Heavy weight on vertical overlap (`y_iou`) guarantees Line 3 is NEVER shifted onto Line 4.
    If both inputs are baseline-only polylines (vertical span <= 6px), applies a gentle +/-15px
    vertical band around each baseline so identical baselines across views match reliably.
    """
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    if (ay1 - ay0) <= 6.0 and (by1 - by0) <= 6.0:
        ay0, ay1 = ay0 - 15.0, ay1 + 15.0
        by0, by1 = by0 - 15.0, by1 + 15.0
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    uy = max(ay1, by1) - min(ay0, by0)
    y_iou = iy / uy if uy > 0 else 0.0

    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ux = max(ax1, bx1) - min(ax0, bx0)
    x_iou = ix / ux if ux > 0 else 0.0

    inter_area = ix * iy
    union_area = max(1e-6, (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter_area)
    iou = inter_area / union_area
    return (0.55 * y_iou + 0.25 * x_iou + 0.20 * iou), y_iou, x_iou


def evaluate_segmentation_quality(
    lines: List[Dict[str, Any]],
    text_block_width: int = 0,
    expected_strip_count: int = 0,
    min_width_ratio: float = 0.70,
    page_height: int = 0,
    strip_boxes_orig: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Two-Sided Segmentation Quality Judge (v4.6):
    Decides `winner` in {"kraken", "strips", "manual-review"} instead of blindly assuming
    horizontal strips are always ground truth!
    - When `strip_boxes_orig` (from `prep_metadata.json -> original_image_line_boxes`) is
      supplied, compares Kraken baselines and deskewed/column-split strips in the unified
      original-image coordinate space and reports `coord_space="original_image"` +
      `orig_coord_y_match_ratio`.
    - Partitions short marginal gloss lines (`width < 0.50 * effective_tb_w`) ONLY when a
      coherent main text body exists (`>= max(4, 55% of lines)`), so Ben-Zvi 4051 (Terni:
      66 main lines + 15 marginalia vs 39 merged strips) is judged fairly while shattered
      outputs (Or. 2525 26 fragments or 18 shattered fragments) ALWAYS fail.
    - Compares `implied_strip_height = text_span_y / expected_strip_count` against Kraken's
      `kraken_median_pitch`: when Kraken main-body lines are wide, well-covered, and
      `implied_strip_height / kraken_median_pitch >= 1.45` (strips merged ~2 lines each),
      Kraken wins (`passed=True, winner="kraken"`).
    - When Kraken shatters lines (`median_width_ratio < min_width_ratio`), drops the bottom
      `> 28%`, or detects 0 lines -> `passed=False, winner="strips"`.
    - When counts diverge ambiguously without clear shattering or strip-merging ->
      `passed=False, winner="manual-review"`.
    """
    reasons: List[str] = []
    judge_notes: List[str] = []
    coord_space = "original_image" if strip_boxes_orig else "uncalibrated"
    if strip_boxes_orig and expected_strip_count <= 0:
        expected_strip_count = len(strip_boxes_orig)
    detected = len(lines)
    if detected == 0:
        reasons.append("Kraken detected 0 lines.")

    all_boxes: List[Tuple[float, float, float, float]] = []
    for ln in lines:
        bb = _extract_line_xyxy(ln)
        if bb and (bb[2] - bb[0]) > 0.0:
            all_boxes.append(bb)

    x0s = [b[0] for b in all_boxes]
    x1s = [b[2] for b in all_boxes]
    effective_tb_w = float(text_block_width) if text_block_width > 0 else 0.0
    width_source = "explicit" if text_block_width > 0 else "none"
    if effective_tb_w <= 0.0 and x0s and x1s:
        sx0 = sorted(x0s)
        sx1 = sorted(x1s)
        lo = sx0[int(0.02 * len(sx0))] if len(sx0) >= 20 else sx0[0]
        hi = sx1[min(len(sx1) - 1, int(0.98 * len(sx1)))] if len(sx1) >= 20 else sx1[-1]
        if hi > lo:
            effective_tb_w = hi - lo
            width_source = "inferred_from_lines"

    # Separate marginal lines (< 50% width) ONLY when a coherent main text body exists
    main_boxes = all_boxes
    marginal_boxes: List[Tuple[float, float, float, float]] = []
    if all_boxes and effective_tb_w > 0.0:
        cand_main = [b for b in all_boxes if (b[2] - b[0]) >= 0.50 * effective_tb_w]
        cand_marg = [b for b in all_boxes if (b[2] - b[0]) < 0.50 * effective_tb_w]
        if len(cand_main) >= max(4, int(len(all_boxes) * 0.55)):
            main_boxes = cand_main
            marginal_boxes = cand_marg
            if marginal_boxes:
                judge_notes.append(
                    f"Separated {len(marginal_boxes)} narrow marginal/gloss lines (< 50% width) from "
                    f"{len(main_boxes)} main-body lines."
                )

    widths = [b[2] - b[0] for b in main_boxes]
    max_y = max((b[3] for b in main_boxes), default=0.0)
    min_y = min((b[1] for b in main_boxes), default=0.0)

    median_width_ratio: Optional[float] = None
    narrow_fraction: Optional[float] = None
    bad_width = False
    if widths and effective_tb_w > 0.0:
        widths_sorted = sorted(widths)
        med_w = widths_sorted[len(widths_sorted) // 2]
        median_width_ratio = round(med_w / effective_tb_w, 4)
        narrow_cnt = sum(1 for w in widths if (w / effective_tb_w) < min_width_ratio)
        narrow_fraction = round(narrow_cnt / len(widths), 4)
        if median_width_ratio < min_width_ratio:
            bad_width = True
            reasons.append(
                f"Median line width ratio {median_width_ratio:.2f} < {min_width_ratio:.2f} "
                f"(lines are shattered into narrow fragments; {narrow_cnt}/{len(widths)} lines below threshold)."
            )

    bad_bottom = False
    if page_height > 0 and max_y > 0 and expected_strip_count >= 8:
        bottom_gap_ratio = (page_height - max_y) / page_height
        if bottom_gap_ratio > 0.28:
            bad_bottom = True
            reasons.append(
                f"Bottom {bottom_gap_ratio:.0%} of page has 0 Kraken baselines (likely dropped lower lines + catchword)."
            )

    # Vertical pitch vs implied strip height
    kraken_median_pitch: Optional[float] = None
    implied_strip_height: Optional[float] = None
    pitch_ratio: Optional[float] = None
    if len(main_boxes) >= 4:
        ys_mid = sorted((b[1] + b[3]) * 0.5 for b in main_boxes)
        gaps = [ys_mid[i + 1] - ys_mid[i] for i in range(len(ys_mid) - 1) if (ys_mid[i + 1] - ys_mid[i]) > 3.0]
        if len(gaps) >= 3:
            gaps.sort()
            kraken_median_pitch = round(gaps[len(gaps) // 2], 2)
        text_span_y = max(1.0, max_y - min_y)
        if expected_strip_count > 0:
            implied_strip_height = round(text_span_y / float(expected_strip_count), 2)
            if kraken_median_pitch and kraken_median_pitch > 0:
                pitch_ratio = round(implied_strip_height / kraken_median_pitch, 3)

    main_count = len(main_boxes) if main_boxes else detected
    kraken_structurally_healthy = (
        detected > 0
        and not bad_width
        and not bad_bottom
        and (narrow_fraction is None or narrow_fraction <= 0.35)
    )

    winner = "kraken"
    if detected == 0 or bad_width or bad_bottom:
        winner = "strips"
        if expected_strip_count > 0:
            diff = abs(detected - expected_strip_count)
            rel_diff = diff / max(1, expected_strip_count)
            if diff >= 3 and rel_diff > 0.22:
                reasons.append(
                    f"Line count mismatch: Kraken found {detected} segments vs {expected_strip_count} "
                    f"enhance_manuscript.py strips (delta={diff}, {rel_diff:.0%})."
                )
    elif expected_strip_count > 0:
        diff = abs(main_count - expected_strip_count)
        rel_diff = diff / max(1, expected_strip_count)
        if diff >= 3 and rel_diff > 0.22:
            # Dense cursive / merged strips check: Kraken main body is structurally clean and
            # horizontal strips imply >= 1.45x Kraken's median line spacing (merged multi-line strips!)
            if (
                kraken_structurally_healthy
                and main_count > expected_strip_count * 1.22
                and pitch_ratio is not None
                and pitch_ratio >= 1.45
            ):
                winner = "kraken"
                judge_notes.append(
                    f"Kraken won over horizontal strips: {main_count} full-width main lines "
                    f"(+{len(marginal_boxes)} marginal) vs {expected_strip_count} strips, with "
                    f"implied_strip_height/kraken_pitch={pitch_ratio:.2f}x (>= 1.45x -> strips merged crowded lines)."
                )
            else:
                winner = "manual-review"
                reasons.append(
                    f"Ambiguous line count mismatch: Kraken found {main_count} main lines "
                    f"(+{len(marginal_boxes)} marginal, {detected} total) vs {expected_strip_count} "
                    f"enhance_manuscript.py strips (delta={diff}, {rel_diff:.0%}). Inspect seg_comparison.png."
                )

    orig_coord_y_match_ratio: Optional[float] = None
    if strip_boxes_orig and main_boxes:
        strip_xyxy: List[Tuple[float, float, float, float]] = []
        for sb in strip_boxes_orig:
            bb_raw = sb.get("bbox") if isinstance(sb, dict) else sb
            if isinstance(bb_raw, (list, tuple)) and len(bb_raw) == 4:
                sx0, sy0, sx1, sy1 = [float(v) for v in bb_raw]
                if sx1 > sx0 and sy1 > sy0:
                    strip_xyxy.append((sx0, sy0, sx1, sy1))
        if strip_xyxy:
            matched_strips = 0
            for sb in strip_xyxy:
                best_yiou = 0.0
                for kb in main_boxes:
                    _, y_iou, x_iou = _bbox_overlap_score(sb, kb)
                    if x_iou > 0.15 and y_iou > best_yiou:
                        best_yiou = y_iou
                if best_yiou >= 0.30:
                    matched_strips += 1
            orig_coord_y_match_ratio = round(matched_strips / float(len(strip_xyxy)), 4)
            judge_notes.append(
                f"Unified original-image coord comparison: {matched_strips}/{len(strip_xyxy)} strips aligned "
                f"with Kraken baselines (match_ratio={orig_coord_y_match_ratio:.2f})."
            )

    passed = winner == "kraken"
    recommended_fallback = (
        "ok"
        if winner == "kraken"
        else ("recognize-strips" if winner == "strips" else "manual-review")
    )
    return {
        "passed": passed,
        "winner": winner,
        "coord_space": coord_space,
        "orig_coord_y_match_ratio": orig_coord_y_match_ratio,
        "detected_lines": detected,
        "main_lines_count": main_count,
        "marginal_lines_count": len(marginal_boxes),
        "lines_with_geometry": len(all_boxes),
        "expected_strip_count": expected_strip_count,
        "effective_text_block_width": round(effective_tb_w, 1) if effective_tb_w > 0 else None,
        "width_source": width_source,
        "median_width_ratio": median_width_ratio,
        "narrow_fraction": narrow_fraction,
        "min_width_ratio": min_width_ratio,
        "kraken_median_pitch": kraken_median_pitch,
        "implied_strip_height": implied_strip_height,
        "pitch_ratio": pitch_ratio,
        "reasons": reasons,
        "judge_notes": judge_notes,
        "recommended_fallback": recommended_fallback,
    }


def render_segmentation_comparison(
    image_path: Path,
    lines: List[Dict[str, Any]],
    gate: Dict[str, Any],
    out_path: Path,
) -> bool:
    """
    Renders a side-by-side diagnostic PNG (`seg_comparison.png`) comparing Kraken detected
    lines (left: blue=main, orange=marginal) against implied strip rows (right) for manual-review.
    Returns True if rendered, False if Pillow is unavailable.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return False

    with Image.open(image_path) as src:
        rgb = src.convert("RGB")
        scale = min(1.0, 1200.0 / max(rgb.width, rgb.height))
        w = max(16, int(round(rgb.width * scale)))
        h = max(16, int(round(rgb.height * scale)))
        panel = rgb.resize((w, h), Image.Resampling.BILINEAR)

    left = panel.copy()
    right = panel.copy()
    dl = ImageDraw.Draw(left)
    dr = ImageDraw.Draw(right)
    tb_w = float(gate.get("effective_text_block_width") or 0.0)
    for ln in lines:
        bb = _extract_line_xyxy(ln)
        if not bb:
            continue
        is_marg = tb_w > 0.0 and (bb[2] - bb[0]) < 0.50 * tb_w and gate.get("marginal_lines_count", 0) > 0
        col = (230, 130, 20) if is_marg else (30, 90, 220)
        dl.rectangle([bb[0] * scale, bb[1] * scale, bb[2] * scale, bb[3] * scale], outline=col, width=2)

    exp = int(gate.get("expected_strip_count") or 0)
    if exp > 0:
        step = h / float(exp)
        for i in range(1, exp):
            y = int(round(i * step))
            dr.line([(0, y), (w, y)], fill=(200, 30, 30), width=2)

    canvas = Image.new("RGB", (w * 2 + 12, h + 32), (245, 245, 245))
    canvas.paste(left, (0, 32))
    canvas.paste(right, (w + 12, 32))
    dc = ImageDraw.Draw(canvas)
    dc.text((8, 8), f"Kraken ({gate.get('main_lines_count', 0)} main + {gate.get('marginal_lines_count', 0)} marg) | winner={gate.get('winner')}", fill=(20, 20, 20))
    dc.text((w + 20, 8), f"Strips expected={exp} | pitch_ratio={gate.get('pitch_ratio')}", fill=(20, 20, 20))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return True


def collect_strip_targets(
    lines_dir: Path,
    catchword_path: Optional[Path] = None,
    include_uncovered: bool = False,
    uncovered_manifest: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Pure-logic strip collector for `recognize-strips` (v4.5):
    - Supports both flat `lines/line_*.png` and 2-column RTL `lines/col1/`, `lines/col2/`.
    - Appends optional `catchword.png` (or `catchword_col*.png`).
    - When `include_uncovered=True`, auto-discovers `uncovered_regions/uncovered_manifest.json`
      (or uses explicit `uncovered_manifest`) and appends auto-oriented marginalia crops
      tagged with `zone: "Uncovered-<position>"`, `position`, `rotation_deg`, and `bbox`.
    """
    targets: List[Dict[str, Any]] = []
    col_dirs = sorted(
        (d for d in lines_dir.iterdir() if d.is_dir() and re.match(r"^col\d+$", d.name)),
        key=lambda d: int(d.name[3:]),
    )
    if col_dirs:
        for cd in col_dirs:
            col_num = int(cd.name[3:])
            for sp in sorted(p for p in cd.glob("*.png") if p.is_file()):
                targets.append({"path": sp, "zone": f"Main-Col{col_num}", "column": col_num})
    else:
        for sp in sorted(p for p in lines_dir.glob("*.png") if p.is_file()):
            targets.append({"path": sp, "zone": "Main", "column": None})

    if catchword_path and catchword_path.exists():
        targets.append({"path": catchword_path, "zone": "Catchword", "column": None})

    if include_uncovered:
        m_path: Optional[Path] = uncovered_manifest
        if m_path is None:
            for cand in (
                lines_dir.parent / "uncovered_regions" / "uncovered_manifest.json",
                lines_dir.parent.parent / "uncovered_regions" / "uncovered_manifest.json",
            ):
                if cand.exists():
                    m_path = cand
                    break
        if m_path is not None and m_path.exists():
            data = json.loads(m_path.read_text(encoding="utf-8"))
            for reg in data.get("regions", []):
                fname = reg.get("file", "")
                fp = m_path.parent / fname if fname else None
                if fp is not None and fp.exists():
                    pos = str(reg.get("position", "margin"))
                    targets.append(
                        {
                            "path": fp,
                            "zone": f"Uncovered-{pos}",
                            "position": pos,
                            "rotation_deg": float(reg.get("rotation_deg", 0.0)),
                            "bbox": reg.get("bbox"),
                            "column": None,
                        }
                    )
    return targets


def check_prep_review_gate(
    lines_dir: Path,
    prep_meta: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    v4.7 Safety Gate for `recognize-strips`:
    Inspects sibling `prep_metadata.json` (or explicit `prep_meta`) and blocks strip-mode
    HTR when `segmentation_review_required` is True (e.g. Talmudic inset frames like BSB
    Cod.hebr.95, fused multi-columns, pitch_fallback, or low autocorr_peak), directing
    the workflow to Kraken / Sofer-Mahir instead of silently feeding broken strips to HTR.
    """
    cand_paths: List[Path] = []
    if prep_meta is not None:
        cand_paths.append(prep_meta / "prep_metadata.json" if prep_meta.is_dir() else prep_meta)
    else:
        cand_paths.extend(
            [
                lines_dir.parent / "prep_metadata.json",
                lines_dir.parent.parent / "prep_metadata.json",
            ]
        )
    for mp in cand_paths:
        if mp.exists() and mp.is_file():
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                continue
            blocked = bool(data.get("segmentation_review_required", False))
            reasons = list(data.get("review_reasons", []))
            if blocked and not reasons:
                for d in data.get("segmentation_diagnostics", []):
                    for rr in d.get("review_reasons", []):
                        if rr not in reasons:
                            reasons.append(rr)
                if not reasons:
                    reasons = ["segmentation_review_required"]
            return {
                "blocked": blocked,
                "reasons": reasons,
                "recommended_engine": str(data.get("recommended_engine", "kraken" if blocked else "strips")),
                "meta_path": str(mp),
            }
    return {"blocked": False, "reasons": [], "recommended_engine": "strips", "meta_path": None}


def recognize_presegmented_strips(
    lines_dir: Path,
    model_path: Path,
    out_dir: Path,
    device: str = "cpu",
    catchword_path: Optional[Path] = None,
    include_uncovered: bool = False,
    uncovered_manifest: Optional[Path] = None,
    prep_meta: Optional[Path] = None,
    force_review_strips: bool = False,
) -> Dict[str, Any]:
    """
    Fallback HTR mode when Kraken's automatic segmenter fails the quality gate on bled ink:
    transcribes each pre-segmented strip (`line_*.png` + optional `catchword.png` +
    optional auto-oriented `uncovered_regions/*.png` when `include_uncovered=True`)
    individually using `kraken ocr --no-segmentation` (no re-segmentation!).
    v4.7: Refuses to run when sibling `prep_metadata.json` has `segmentation_review_required=true`
    unless `force_review_strips=True`.
    """
    gate = check_prep_review_gate(lines_dir, prep_meta=prep_meta)
    if gate["blocked"] and not force_review_strips:
        reasons_str = ", ".join(gate["reasons"])
        raise RuntimeError(
            f"Refusing `recognize-strips`: `{gate['meta_path']}` is flagged "
            f"`segmentation_review_required=true` (reasons: {reasons_str}; "
            f"recommended_engine={gate['recommended_engine']}). "
            "Run Kraken / Sofer-Mahir region+line segmentation instead, or pass "
            "`--force-review-strips` to override after manual inspection."
        )

    kraken_bin = _find_kraken_binary()
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = collect_strip_targets(
        lines_dir,
        catchword_path=catchword_path,
        include_uncovered=include_uncovered,
        uncovered_manifest=uncovered_manifest,
    )
    if not targets:
        raise FileNotFoundError(f"No pre-segmented strip PNGs found in {lines_dir}")

    results: List[Dict[str, Any]] = []
    uncovered_count = 0
    for idx, tgt in enumerate(targets, start=1):
        sp: Path = tgt["path"]
        zone: str = tgt["zone"]
        txt_out = out_dir / f"{idx:03d}_{sp.stem}.txt"
        cmd = [
            kraken_bin,
            "-d",
            device,
            "-i",
            str(sp),
            str(txt_out),
            "ocr",
            "--no-segmentation",
            "-m",
            str(model_path),
        ]
        subprocess.run(cmd, check=True)
        text = txt_out.read_text(encoding="utf-8").strip() if txt_out.exists() else ""
        rec: Dict[str, Any] = {
            "line_no": idx,
            "file": sp.name,
            "zone": zone,
            "text": text,
            "confidence": 0.75,
            "mean_conf": 0.75,
            "mode": "presegmented-strip",
        }
        if tgt.get("column") is not None:
            rec["column"] = tgt["column"]
        if zone.startswith("Uncovered-"):
            uncovered_count += 1
            rec["position"] = tgt.get("position")
            rec["rotation_deg"] = tgt.get("rotation_deg", 0.0)
            rec["bbox"] = tgt.get("bbox")
        results.append(rec)

    payload = {
        "source_dir": str(lines_dir),
        "model": str(model_path),
        "mode": "recognize-strips",
        "include_uncovered": include_uncovered,
        "uncovered_lines": uncovered_count,
        "total_lines": len(results),
        "lines": results,
    }
    (out_dir / "htr_strips.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [f"# Strip-Mode HTR (`--no-segmentation`) — `{lines_dir.name}`", ""]
    for r in results:
        if r["zone"] == "Catchword":
            prefix = "[CW] "
        elif r["zone"].startswith("Uncovered-"):
            prefix = f"[{r['zone'].upper()}] "
        elif r.get("column") is not None:
            prefix = f"[C{r['column']}] "
        else:
            prefix = ""
        md.append(f"{r['line_no']:02d}. {prefix}{r['text']}")
    (out_dir / "htr_strips.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


def export_focused_polygon_groups(
    image_path: Path,
    alto_path: Path,
    out_dir: Path,
    group_size: int = 3,
) -> Dict[str, Any]:
    """
    Focused 2-4 Line Polygon Vision Group Exporter (v4.5):
    When `check-seg` crowns `winner == "kraken"` (e.g. dense cursive Terni folio), crops curved
    ALTO polygons into focused 2-4 line reading groups (`polygon_groups/`) so Vision reading
    never suffers line-skipping or multi-line bleed.
    """
    import importlib.util
    from PIL import Image, ImageOps

    clamped_gs = max(2, min(4, int(group_size)))
    em_path = Path(__file__).resolve().parent / "enhance_manuscript.py"
    spec = importlib.util.spec_from_file_location("_enhance_ms_poly_helper", em_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load enhance_manuscript.py from {em_path}")
    em_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(em_mod)

    with Image.open(image_path) as src:
        img = ImageOps.exif_transpose(src).convert("RGB")
    res = em_mod.extract_alto_polygon_lines(img, alto_path, out_dir, group_size=clamped_gs)
    res["group_size"] = clamped_gs
    return res


def export_isolated_word_crops(
    image_path: Path,
    targets: List[Dict[str, Any]],
    out_dir: Path,
    pad_px: int = 4,
    scale_factor: float = 3.0,
    render_confusion_sheet: bool = True,
) -> Dict[str, Any]:
    """
    Context-Stripped Isolated Word-Only Cropper & Confusion Pairs Sheet (v4.5):
    Given HTR-vs-Vision disagreement targets with pixel bounding boxes, crops EACH disputed
    word tightly with ZERO surrounding sentence context (preventing contextual LLM hallucination!)
    into `isolated_words/`, writes `isolated_words_manifest.json`, and renders a neutral
    `confusion_pairs.png` sheet for visual paleographic verification.
    """
    from PIL import Image, ImageDraw, ImageOps

    iso_dir = out_dir / "isolated_words"
    iso_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as src:
        img = ImageOps.exif_transpose(src).convert("RGB")
    w_img, h_img = img.size

    exported: List[Dict[str, Any]] = []
    cropped_imgs: List[Tuple[str, Any]] = []
    safe_pad = max(0, min(12, int(pad_px)))

    for idx, tgt in enumerate(targets, start=1):
        bb = _bbox_to_xyxy(tgt.get("bbox") or tgt.get("box"))
        if bb is None:
            continue
        x0 = max(0, int(round(bb[0])) - safe_pad)
        y0 = max(0, int(round(bb[1])) - safe_pad)
        x1 = min(w_img, int(round(bb[2])) + safe_pad)
        y1 = min(h_img, int(round(bb[3])) + safe_pad)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue

        crop = img.crop((x0, y0, x1, y1))
        zw = max(24, int(round(crop.width * scale_factor)))
        zh = max(18, int(round(crop.height * scale_factor)))
        zoomed = crop.resize((zw, zh), Image.Resampling.BICUBIC)
        line_no = int(tgt.get("line_no", 0))
        word_idx = int(tgt.get("word_index", idx))
        fname = f"word_{idx:02d}_L{line_no:02d}_W{word_idx:02d}.png"
        out_p = iso_dir / fname
        zoomed.save(out_p)
        label = f"#{idx:02d} L{line_no:02d} W{word_idx:02d}"
        cropped_imgs.append((label, zoomed))
        exported.append(
            {
                "index": idx,
                "file": fname,
                "line_no": line_no,
                "word_index": word_idx,
                "bbox_xyxy": [x0, y0, x1, y1],
                "crop_size": [zoomed.width, zoomed.height],
                "context_stripped": True,
                "htr_word": tgt.get("htr_word", tgt.get("text", "")),
                "vision_word": tgt.get("vision_word", ""),
            }
        )

    sheet_path: Optional[Path] = None
    if render_confusion_sheet and cropped_imgs:
        cols_n = min(3, len(cropped_imgs))
        rows_n = (len(cropped_imgs) + cols_n - 1) // cols_n
        cell_w = max(140, min(420, max(im.width for _, im in cropped_imgs) + 16))
        cell_h = max(60, min(220, max(im.height for _, im in cropped_imgs) + 28))
        pad = 10
        canvas_w = cols_n * cell_w + (cols_n + 1) * pad
        canvas_h = rows_n * cell_h + (rows_n + 1) * pad + 26
        sheet = Image.new("RGB", (canvas_w, canvas_h), (244, 242, 238))
        dr = ImageDraw.Draw(sheet)
        dr.rectangle([0, 0, canvas_w, 24], fill=(32, 38, 48))
        dr.text((10, 6), f"Isolated Word-Only Disagreement Crops ({len(cropped_imgs)} items, zero sentence context)", fill=(255, 255, 255))
        for i, (lbl, im) in enumerate(cropped_imgs):
            r = i // cols_n
            c = i % cols_n
            px = pad + c * (cell_w + pad)
            py = 26 + pad + r * (cell_h + pad)
            dr.rectangle([px, py, px + cell_w, py + cell_h], fill=(255, 255, 255), outline=(170, 165, 155), width=1)
            dr.rectangle([px, py, px + cell_w, py + 20], fill=(48, 54, 66))
            dr.text((px + 6, py + 4), lbl, fill=(255, 255, 255))
            fit_w = cell_w - 12
            fit_h = cell_h - 26
            if im.width > fit_w or im.height > fit_h:
                ratio = min(fit_w / float(im.width), fit_h / float(im.height))
                im_show = im.resize((max(8, int(im.width * ratio)), max(8, int(im.height * ratio))), Image.Resampling.BICUBIC)
            else:
                im_show = im
            ox = px + (cell_w - im_show.width) // 2
            oy = py + 22 + (fit_h - im_show.height) // 2
            sheet.paste(im_show, (ox, oy))
        sheet_path = iso_dir / "confusion_pairs.png"
        sheet.save(sheet_path)

    manifest_p = iso_dir / "isolated_words_manifest.json"
    summary = {
        "image": str(image_path),
        "context_stripped": True,
        "total_words": len(exported),
        "confusion_sheet": str(sheet_path) if sheet_path else None,
        "words": exported,
    }
    manifest_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def merge_htr_views_rover(
    view_payloads: List[Dict[str, Any]],
    confidence_gate: float = 0.88,
    min_y_iou: float = 0.45,
    min_x_iou: float = 0.30,
) -> Dict[str, Any]:
    """
    Confidence-gated ROVER merger across multiple HTR JSON payloads for the same folio (v4.3).
    - Lines in primary view with confidence >= `confidence_gate` take the fast-path UNTOUCHED.
    - Matches lines across views by SPATIAL BBOX OVERLAP (`y_iou >= 0.45`, `x_iou >= 0.30`)
      whenever bounding boxes exist so an extra/missing fragment in view 2 NEVER shifts Line 3
      onto Line 4!
    - If bounding boxes are absent, falls back to index matching ONLY when view line counts match
      exactly (otherwise skips the mismatched view safely instead of corrupting lines).
    """
    if not view_payloads:
        raise ValueError("At least one HTR view JSON is required.")
    primary = view_payloads[0]
    p_lines = primary.get("lines", [])
    other_lines_list = [vp.get("lines", []) for vp in view_payloads[1:]]

    merged_lines: List[Dict[str, Any]] = []
    escalated_count = 0
    changed_count = 0
    skipped_fastpath = 0
    spatial_matches = 0
    mismatched_views_skipped = 0

    for idx, pl in enumerate(p_lines):
        p_text = str(pl.get("text", "")).strip()
        p_conf = float(pl.get("confidence", pl.get("mean_conf", 0.0)))
        if p_conf >= confidence_gate or not other_lines_list:
            skipped_fastpath += 1
            merged_lines.append({**pl, "tta_escalated": False})
            continue

        escalated_count += 1
        p_box = _extract_line_xyxy(pl)
        cands: List[Tuple[str, float]] = [(p_text, p_conf)]
        for ol in other_lines_list:
            matched_line: Optional[Dict[str, Any]] = None
            if p_box is not None and any(_extract_line_xyxy(x) is not None for x in ol):
                best_score = -1.0
                for cand_ln in ol:
                    c_box = _extract_line_xyxy(cand_ln)
                    if c_box is None:
                        continue
                    score, y_iou, x_iou = _bbox_overlap_score(p_box, c_box)
                    if y_iou >= min_y_iou and x_iou >= min_x_iou and score > best_score:
                        best_score = score
                        matched_line = cand_ln
                if matched_line is not None:
                    spatial_matches += 1
            else:
                # Safe index fallback ONLY when line counts are identical (never shift lines!)
                if len(ol) == len(p_lines) and idx < len(ol):
                    matched_line = ol[idx]
                else:
                    mismatched_views_skipped += 1

            if matched_line is not None:
                ot = str(matched_line.get("text", "")).strip()
                oc = float(matched_line.get("confidence", matched_line.get("mean_conf", p_conf * 0.9)))
                if ot:
                    cands.append((ot, oc))

        new_text, new_conf, meta = rover_merge_candidates(cands)
        if meta["changed_from_primary"]:
            changed_count += 1
        merged_lines.append(
            {
                **pl,
                "text": new_text,
                "confidence": new_conf,
                "primary_text": p_text,
                "primary_confidence": p_conf,
                "tta_escalated": True,
                "rover_meta": meta,
            }
        )

    return {
        **primary,
        "tta_rover_summary": {
            "confidence_gate": confidence_gate,
            "total_lines": len(p_lines),
            "fastpath_skipped": skipped_fastpath,
            "escalated_hard_lines": escalated_count,
            "lines_improved_or_changed": changed_count,
            "spatial_bbox_matches": spatial_matches,
            "mismatched_views_skipped": mismatched_views_skipped,
            "views_count": len(view_payloads),
        },
        "lines": merged_lines,
    }


def run_adaptive_tta_rover(
    image_path: Path,
    primary_htr_json: Path,
    model_path: Path,
    out_dir: Path,
    confidence_gate: float = 0.88,
    device: str = "cpu",
    seg_model_path: Optional[Path] = None,
    shared_alto_xml: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Adaptive live TTA + ROVER escalation on a folio (v4.3):
    1. Inspects `primary_htr_json`. If 0 lines fall below `confidence_gate`, skips TTA
       completely (0 extra HTR calls, <0.05s overhead!).
    2. Generates 2 complementary enhanced views (bg-normalized + fast PCA/bled).
    3. Reuses a SINGLE shared segmentation (the primary ALTO XML / `--lines` or spatial bbox
       alignment) across all views so Line N is ALWAYS voted against Line N!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    primary = json.loads(primary_htr_json.read_text(encoding="utf-8"))
    lines = primary.get("lines", [])
    hard_lines = [ln for ln in lines if float(ln.get("confidence", ln.get("mean_conf", 0.0))) < confidence_gate]

    if not hard_lines:
        print(
            f"FAST-PATH [TTA-ROVER]: All {len(lines)} lines >= {confidence_gate:.2f} confidence. "
            "Skipping TTA completely (0 extra GPU/CPU calls)."
        )
        res = merge_htr_views_rover([primary], confidence_gate=confidence_gate)
        (out_dir / "htr_tta_rover.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return res

    print(
        f"ESCALATING [TTA-ROVER]: {len(hard_lines)}/{len(lines)} hard lines < {confidence_gate:.2f}; "
        "generating complementary views (bg-normalized + fast PCA/bled) with shared segmentation..."
    )
    enh_script = Path(__file__).resolve().parent / "enhance_manuscript.py"
    prep_dir = out_dir / "_tta_prep"
    subprocess.run(
        [
            sys.executable,
            str(enh_script),
            "--input",
            str(image_path),
            "--out-dir",
            str(prep_dir),
            "--bg-normalize",
            "on",
            "--ink-mode",
            "bled",
            "--pca",
            "--no-trim-borders",
        ],
        check=True,
    )
    view_images = [
        prep_dir / "02b_bg_normalized.png",
        prep_dir / "03_best_bled_channel.png",
    ]

    # Locate shared primary ALTO segmentation XML if not explicitly passed
    if shared_alto_xml is None:
        stem = primary_htr_json.stem.replace("_htr_lines", "").replace("_draft", "")
        for cand_xml in (
            primary_htr_json.with_suffix(".xml"),
            primary_htr_json.parent / f"{stem}_htr.xml",
            primary_htr_json.parent / "htr_draft.xml",
        ):
            if cand_xml.exists():
                shared_alto_xml = cand_xml
                break

    kraken_bin = _find_kraken_binary()
    view_payloads = [primary]
    for vi, vimg in enumerate(view_images, start=2):
        if not vimg.exists():
            continue
        vout = out_dir / f"_tta_view{vi}"
        vout.mkdir(parents=True, exist_ok=True)
        if shared_alto_xml and shared_alto_xml.exists():
            # Reuse the EXACT SAME segmentation polygons/baselines (no re-segmentation drift!)
            out_xml = vout / "htr_view.xml"
            cmd = [
                kraken_bin,
                "-d",
                device,
                "-x",
                "-i",
                str(vimg),
                str(out_xml),
                "ocr",
                "-m",
                str(model_path),
                "--lines",
                str(shared_alto_xml),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and out_xml.exists():
                parsed = parse_alto_xml(out_xml)
                view_payloads.append({"folio": vimg.name, "lines": parsed})
                continue
        # Fallback: full transcribe + spatial IoU bbox matching in merge_htr_views_rover
        run_kraken_transcribe(vimg, model_path, vout, device=device, seg_model_path=seg_model_path)
        vj = vout / "htr_draft.json"
        if vj.exists():
            view_payloads.append(json.loads(vj.read_text(encoding="utf-8")))

    merged = merge_htr_views_rover(view_payloads, confidence_gate=confidence_gate)
    (out_dir / "htr_tta_rover.json").write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    md_lines = [
        f"# TTA + ROVER Adaptive HTR — `{image_path.name}`",
        f"- Gate: `{confidence_gate:.2f}` | Fast-path skipped: `{merged['tta_rover_summary']['fastpath_skipped']}` | "
        f"Escalated: `{merged['tta_rover_summary']['escalated_hard_lines']}` | "
        f"Spatial matches: `{merged['tta_rover_summary']['spatial_bbox_matches']}` | "
        f"Changed: `{merged['tta_rover_summary']['lines_improved_or_changed']}`",
        "",
    ]
    for i, ln in enumerate(merged.get("lines", []), start=1):
        tag = " [ROVER]" if ln.get("tta_escalated") else ""
        md_lines.append(f"{i:02d}. {ln.get('text', '')}  <!-- conf={ln.get('confidence', ln.get('mean_conf', 0)):.2f}{tag} -->")
    (out_dir / "htr_tta_rover.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return merged


def augment_gt_dataset(
    gt_dir: Path,
    out_dir: Path,
    max_auto_lines: int = 80,
    variants: int = 2,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Auto-gated paleographic data augmentation for small ketos GT sets (<80 verified lines).
    If `gt_dir` already has >= `max_auto_lines` pairs (and `force` is False), skips
    augmentation automatically so training pays ZERO unnecessary overhead.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs: List[Tuple[Path, Path]] = []
    for txt_p in sorted(gt_dir.glob("*.gt.txt")):
        stem = txt_p.name[: -len(".gt.txt")]
        for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff"):
            img_p = gt_dir / f"{stem}{ext}"
            if img_p.exists():
                pairs.append((img_p, txt_p))
                break

    for img_p, txt_p in pairs:
        shutil.copy2(img_p, out_dir / img_p.name)
        shutil.copy2(txt_p, out_dir / txt_p.name)

    if not pairs or (len(pairs) >= max_auto_lines and not force):
        return {
            "base_pairs": len(pairs),
            "augmented_added": 0,
            "total_pairs": len(pairs),
            "skipped": True,
            "reason": f"Already have {len(pairs)} >= {max_auto_lines} verified GT pairs (auto-skip).",
        }

    try:
        from PIL import Image, ImageEnhance, ImageFilter
    except ImportError:
        return {
            "base_pairs": len(pairs),
            "augmented_added": 0,
            "total_pairs": len(pairs),
            "skipped": True,
            "reason": "Pillow not installed; copied base pairs only.",
        }

    added = 0
    for img_p, txt_p in pairs:
        stem = txt_p.name[: -len(".gt.txt")]
        gt_text = txt_p.read_text(encoding="utf-8")
        with Image.open(img_p) as im:
            rgb = im.convert("RGB")
            if variants >= 1:
                # Variant 1: mild contrast + feathered ink simulation (gentle blur + slight darken)
                v1 = ImageEnhance.Contrast(rgb).enhance(1.18)
                v1 = ImageEnhance.Brightness(v1).enhance(0.94)
                v1 = v1.filter(ImageFilter.GaussianBlur(radius=0.55))
                v1.save(out_dir / f"{stem}_aug1.png")
                (out_dir / f"{stem}_aug1.gt.txt").write_text(gt_text, encoding="utf-8")
                added += 1
            if variants >= 2:
                # Variant 2: subtle 1.1-degree scribe slant jitter + slight brightness lift
                v2 = rgb.rotate(1.1, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(242, 238, 228))
                v2 = ImageEnhance.Brightness(v2).enhance(1.06)
                v2.save(out_dir / f"{stem}_aug2.png")
                (out_dir / f"{stem}_aug2.gt.txt").write_text(gt_text, encoding="utf-8")
                added += 1

    return {
        "base_pairs": len(pairs),
        "augmented_added": added,
        "total_pairs": len(pairs) + added,
        "skipped": False,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Kraken Hebrew & Judeo-Arabic HTR & Sofer Mahir Zone Segmentation wrapper (v3.5)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list-models", help="List verified open-access Hebrew HTR & zone segmentation models.")

    p_rt = sub.add_parser("route-model", help="Show recommended v5.1 HTR & segmentation routing plan for a script tradition & language.")
    p_rt.add_argument("--tradition", default="", help="e.g. oriental, karaite, yemenite, ashkenazi, italian, sephardi")
    p_rt.add_argument("--language", default="", help="e.g. hebrew, aramaic, judeo-arabic, yiddish, ladino")
    p_rt.add_argument("--has-margins", action="store_true", help="Route segmentation to sofer-mahir for Tzurat HaDaf / glossed margins (default: biblia-main).")
    p_rt.add_argument("--policy", choices=["v5.1", "legacy_v35"], default="v5.1", help="Routing policy (default: v5.1 empirically calibrated).")

    p_f = sub.add_parser("fetch-model", help="Download a verified Hebrew Kraken HTR .mlmodel from Zenodo or HuggingFace.")
    p_f.add_argument("--model", required=True, help="Model key (geniza|rediscover-codex|rediscover-genizah|general|ashkenazi|italian|sephardi) or Zenodo DOI.")
    p_f.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))

    p_fs = sub.add_parser("fetch-seg-model", help="Download a verified Sofer Mahir / BiblIA Kraken layout/zone segmentation model.")
    p_fs.add_argument("--model", required=True, choices=list(VERIFIED_SEG_MODELS.keys()))
    p_fs.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))

    p_t = sub.add_parser("transcribe", help="Run zone/baseline segmentation + HTR with per-word confidence & bbox output.")
    p_t.add_argument("--input", default="", help="Path to manuscript image (optional if --prep-dir is provided).")
    p_t.add_argument("--prep-dir", default="", help="Optional enhance_manuscript.py output directory (auto-prefers columns/col1+col2 RTL, else 00_masked_deskewed.png).")
    p_t.add_argument("--model", default="auto", help="Model key (auto|geniza|rediscover-codex|rediscover-genizah|general|ashkenazi|italian|sephardi), DOI, or local .mlmodel.")
    p_t.add_argument("--tradition", default="", help="Script tradition for `--model auto` routing (e.g. karaite, oriental, yemenite, ashkenazi).")
    p_t.add_argument("--language", default="", help="Manuscript language for `--model auto` routing (e.g. judeo-arabic, hebrew, aramaic).")
    p_t.add_argument("--seg-model", default="auto", help="Zone segmentation model (auto|biblia-main|sofer-mahir|default|path/to/.mlmodel). Default auto -> biblia-main (or sofer-mahir with --has-margins).")
    p_t.add_argument("--has-margins", action="store_true", help="With `--seg-model auto`, prefer sofer-mahir for Tzurat HaDaf / marginal commentary.")
    p_t.add_argument("--out-dir", required=True, help="Output directory for HTR draft & confidence JSON.")
    p_t.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    p_t.add_argument("--device", default="cpu", help="Kraken device (cpu, cuda:0, mps).")

    p_bt = sub.add_parser("batch-transcribe", help="Run single-load batch HTR across an entire folder of folios (4-5x faster).")
    p_bt.add_argument("--input-dir", required=True, help="Directory of manuscript folio images.")
    p_bt.add_argument("--model", default="auto", help="Model key (auto|geniza|rediscover-codex|rediscover-genizah|general|ashkenazi|italian|sephardi), Zenodo DOI, or local .mlmodel.")
    p_bt.add_argument("--tradition", default="", help="Script tradition for `--model auto` routing.")
    p_bt.add_argument("--language", default="", help="Manuscript language for `--model auto` routing.")
    p_bt.add_argument("--seg-model", default="auto", help="Zone segmentation model (auto|biblia-main|sofer-mahir|default|path/to/.mlmodel).")
    p_bt.add_argument("--has-margins", action="store_true", help="With `--seg-model auto`, prefer sofer-mahir for Tzurat HaDaf / marginal commentary.")
    p_bt.add_argument("--out-dir", required=True, help="Output directory for per-folio HTR drafts & JSONs.")
    p_bt.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    p_bt.add_argument("--device", default="cpu", help="Kraken device (cpu, cuda:0, mps).")

    p_ag = sub.add_parser("align-glosses", help="Align Margin/Correction lines to nearest Main lines from an ALTO-XML file.")
    p_ag.add_argument("--alto", required=True, help="Path to Kraken ALTO-XML file.")
    p_ag.add_argument("--format", choices=["md", "json"], default="md")
    p_ag.add_argument("--output", default="", help="Optional output file path.")

    p_ft = sub.add_parser("finetune", help="Fine-tune a base model on 30-90 verified (.png + .gt.txt) lines of a specific scribe.")
    p_ft.add_argument("--gt-dir", required=True, help="Directory with paired line_XXX.png and line_XXX.gt.txt files.")
    p_ft.add_argument("--base-model", default="auto", help="Base model key (auto|geniza|ashkenazi|...), Zenodo DOI, or local .mlmodel.")
    p_ft.add_argument("--tradition", default="", help="Script tradition for `--base-model auto` routing.")
    p_ft.add_argument("--language", default="", help="Manuscript language for `--base-model auto` routing.")
    p_ft.add_argument("--out-prefix", required=True, help="Output model prefix (e.g., models/scribe_custom).")
    p_ft.add_argument("--epochs", type=int, default=20, help="Max fine-tuning epochs (default 20).")
    p_ft.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    p_ft.add_argument("--device", default="cpu", help="Training device (cpu, cuda:0, mps).")

    p_tta = sub.add_parser(
        "tta-rover",
        help="Confidence-gated TTA + character-level ROVER voting (0 extra calls on clean lines >= gate).",
    )
    p_tta.add_argument("--htr-views", nargs="+", default=[], help="Two or more pre-computed HTR JSON files to merge via ROVER.")
    p_tta.add_argument("--input", default="", help="Original folio image for live adaptive TTA escalation.")
    p_tta.add_argument("--primary-htr", default="", help="Primary pass HTR JSON for live adaptive TTA escalation.")
    p_tta.add_argument("--model", default="auto", help="Model key or local .mlmodel for live TTA escalation.")
    p_tta.add_argument("--tradition", default="", help="Script tradition for `--model auto`.")
    p_tta.add_argument("--language", default="", help="Manuscript language for `--model auto`.")
    p_tta.add_argument("--seg-model", default="", help="Optional segmentation model for live TTA.")
    p_tta.add_argument("--confidence-gate", type=float, default=0.88, help="Only escalate lines below this confidence (default 0.88).")
    p_tta.add_argument("--out", default="", help="Output JSON path (for --htr-views offline ROVER mode).")
    p_tta.add_argument("--out-dir", default="", help="Output directory (for live --input adaptive TTA mode).")
    p_tta.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    p_tta.add_argument("--device", default="cpu", help="Kraken device (cpu, cuda:0, mps).")

    p_aug = sub.add_parser(
        "augment-gt",
        help="Auto-gated paleographic GT augmentation (skips automatically if >= 80 verified lines exist).",
    )
    p_aug.add_argument("--gt-dir", required=True, help="Directory containing verified (.png + .gt.txt) pairs.")
    p_aug.add_argument("--out-dir", required=True, help="Output directory for base + augmented GT pairs.")
    p_aug.add_argument("--max-auto-lines", type=int, default=80, help="Auto-skip augmentation when base pairs >= this threshold (default 80).")
    p_aug.add_argument("--variants", type=int, default=2, help="Augmented variants per line when triggered (1 or 2, default 2).")
    p_aug.add_argument("--force", action="store_true", help="Run augmentation even if base pairs >= --max-auto-lines.")

    p_cg = sub.add_parser(
        "check-seg",
        help="Two-sided segmentation judge: decides kraken vs strips vs manual-review using main-body line width (>= 70%%), marginalia filtering & pitch ratio.",
    )
    p_cg.add_argument("--htr", required=True, help="Path to Kraken HTR JSON or ALTO XML.")
    p_cg.add_argument("--text-block-width", type=int, default=0, help="Text block width in pixels (for width-ratio check).")
    p_cg.add_argument("--expected-strips", type=int, default=0, help="Expected strip count from enhance_manuscript.py/lines/.")
    p_cg.add_argument("--min-width-ratio", type=float, default=0.70, help="Minimum median line-width ratio (default 0.70).")
    p_cg.add_argument("--page-height", type=int, default=0, help="Optional page height in pixels to detect dropped bottom lines.")
    p_cg.add_argument("--image", default="", help="Optional manuscript image path to render side-by-side comparison PNG.")
    p_cg.add_argument("--out-comparison", default="", help="Optional output PNG path (e.g. seg_comparison.png) for manual-review inspection.")
    p_cg.add_argument("--prep-meta", default="", help="Optional path to enhance_manuscript.py prep_metadata.json to compare deskewed/column-split strips in original image coordinates.")

    p_rs = sub.add_parser(
        "recognize-strips",
        help="Fallback strip-mode HTR (--no-segmentation) on pre-segmented lines/ + catchword.png + optional uncovered_regions/.",
    )
    p_rs.add_argument("--lines-dir", required=True, help="Directory of pre-segmented line_*.png strips (supports col1/col2 subdirs).")
    p_rs.add_argument("--catchword", default="", help="Optional catchword.png path to include.")
    p_rs.add_argument("--include-uncovered", action="store_true", help="Also transcribe auto-oriented marginalia crops from uncovered_regions/uncovered_manifest.json.")
    p_rs.add_argument("--uncovered-manifest", default="", help="Optional explicit path to uncovered_manifest.json (auto-discovered relative to --lines-dir when omitted).")
    p_rs.add_argument("--model", default="auto", help="Model key (auto|geniza|...) or local .mlmodel path.")
    p_rs.add_argument("--tradition", default="", help="Script tradition for `--model auto`.")
    p_rs.add_argument("--language", default="", help="Manuscript language for `--model auto`.")
    p_rs.add_argument("--out-dir", required=True, help="Output directory for htr_strips.json & htr_strips.md.")
    p_rs.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    p_rs.add_argument("--device", default="cpu", help="Kraken device (cpu, cuda:0, mps).")
    p_rs.add_argument("--prep-meta", default="", help="Optional explicit path to prep_metadata.json for segmentation_review_required gate.")
    p_rs.add_argument("--force-review-strips", action="store_true", help="Override segmentation_review_required=true block after manual verification.")

    p_vc = sub.add_parser(
        "export-vision-crops",
        help="Export focused 2-4 line ALTO polygon reading groups and/or context-stripped isolated word-only crops + confusion_pairs.png.",
    )
    p_vc.add_argument("--image", required=True, help="Path to folio image (e.g. 00_masked_deskewed.png).")
    p_vc.add_argument("--out-dir", required=True, help="Output directory for polygon_groups/ and/or isolated_words/.")
    p_vc.add_argument("--alto", default="", help="Optional Kraken ALTO-XML file to export focused 2-4 line polygon groups.")
    p_vc.add_argument("--vision-group-size", type=int, default=3, help="Lines per focused polygon Vision group (clamped to 2..4, default 3).")
    p_vc.add_argument("--word-targets", default="", help="Optional JSON file of disagreement word targets with pixel bbox for isolated word-only crops.")
    p_vc.add_argument("--pad-px", type=int, default=4, help="Tight padding in pixels around isolated word crops (default 4, zero neighbor context).")

    p_vm = sub.add_parser("verify-model", help="Compute and verify SHA-256 checksum of a local .mlmodel file.")
    p_vm.add_argument("--model-file", required=True, help="Path to local .mlmodel file.")
    p_vm.add_argument("--expected-sha256", default="", help="Optional expected SHA-256 hex digest.")

    args = ap.parse_args()
    if args.cmd == "list-models":
        out = [
            "### מודלי תעתוק (HTR — Kraken / Zenodo)",
            "| מפתח | קובץ מודל | DOI (Zenodo) | רישיון | תחום |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for k, v in VERIFIED_MODELS.items():
            out.append(f"| `{k}` | `{v['filename']}` | `{v['doi']}` | {v['license']} | {v['scope']} |")
        out.extend(
            [
                "",
                "### מודלי סגמנטציית אזורים ושוליים (Sofer Mahir — CC-BY-NC-SA-4.0)",
                "| מפתח | קובץ מודל | מקור | אזורים | רישיון |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for k, v in VERIFIED_SEG_MODELS.items():
            out.append(f"| `{k}` | `{v['filename']}` | `{v['source']}` | {v['zones']} | {v['license']} |")
        sys.stdout.buffer.write(("\n".join(out) + "\n").encode("utf-8"))
        return

    if args.cmd == "route-model":
        rec = resolve_recommended_model(args.tradition, args.language, policy=args.policy)
        info = VERIFIED_MODELS[rec]
        plan = resolve_v5_routing_plan(args.tradition, args.language, has_margins=bool(args.has_margins))
        print(json.dumps({"recommended_model": rec, **info, "v5_routing_plan": plan}, ensure_ascii=False, indent=2))
        return

    if args.cmd == "fetch-model":
        fetch_model(args.model, Path(args.models_dir))
        return

    if args.cmd == "fetch-seg-model":
        fetch_seg_model(args.model, Path(args.models_dir))
        return

    if args.cmd == "align-glosses":
        alto_p = Path(args.alto)
        detailed = parse_alto_xml(alto_p)
        aligned = align_margins_to_main(detailed)
        out_txt = json.dumps(aligned, ensure_ascii=False, indent=2) if args.format == "json" else render_reading_order_md(alto_p.name, aligned)
        if args.output:
            Path(args.output).write_text(out_txt, encoding="utf-8")
            print(f"Wrote aligned reading order to {args.output}")
        else:
            sys.stdout.buffer.write(out_txt.encode("utf-8"))
        return

    if args.cmd == "verify-model":
        mf = Path(args.model_file)
        if not mf.exists():
            print(f"ERROR: Model file not found: {mf}", file=sys.stderr)
            sys.exit(1)
        digest = compute_file_sha256(mf)
        ok = True
        if args.expected_sha256:
            ok = digest.lower() == args.expected_sha256.strip().lower()
        print(json.dumps({"file": str(mf), "size_bytes": mf.stat().st_size, "sha256": digest, "verified": ok}, indent=2))
        if not ok:
            sys.exit(1)
        return

    if args.cmd == "check-seg":
        hp = Path(args.htr)
        page_h = args.page_height
        if hp.suffix.lower() == ".xml":
            lines_data = parse_alto_xml(hp)
        else:
            raw_h = json.loads(hp.read_text(encoding="utf-8"))
            if isinstance(raw_h, dict):
                lines_data = raw_h.get("detailed_lines") or raw_h.get("lines") or raw_h.get("boxes") or []
                if page_h <= 0:
                    img_sz = raw_h.get("image_size") or raw_h.get("page_size")
                    if isinstance(img_sz, (list, tuple)) and len(img_sz) >= 2:
                        try:
                            page_h = int(img_sz[1])
                        except (TypeError, ValueError):
                            pass
            elif isinstance(raw_h, list):
                lines_data = raw_h
            else:
                lines_data = []
        strip_boxes_orig: Optional[List[Dict[str, Any]]] = None
        exp_strips = args.expected_strips
        if getattr(args, "prep_meta", ""):
            pm_p = Path(args.prep_meta)
            if pm_p.is_dir():
                pm_p = pm_p / "prep_metadata.json"
            if pm_p.exists():
                pm_data = json.loads(pm_p.read_text(encoding="utf-8"))
                sboxes = pm_data.get("original_image_line_boxes")
                if isinstance(sboxes, list) and sboxes:
                    strip_boxes_orig = sboxes
                    if exp_strips <= 0:
                        exp_strips = len(sboxes)
                if page_h <= 0:
                    osz = pm_data.get("orig_size")
                    if isinstance(osz, (list, tuple)) and len(osz) >= 2:
                        try:
                            page_h = int(osz[1])
                        except (TypeError, ValueError):
                            pass
        gate = evaluate_segmentation_quality(
            lines_data,
            text_block_width=args.text_block_width,
            expected_strip_count=exp_strips,
            min_width_ratio=args.min_width_ratio,
            page_height=page_h,
            strip_boxes_orig=strip_boxes_orig,
        )
        if args.image and args.out_comparison:
            img_p = Path(args.image)
            if img_p.exists():
                rendered = render_segmentation_comparison(img_p, lines_data, gate, Path(args.out_comparison))
                gate["comparison_image"] = args.out_comparison if rendered else None
        print(json.dumps(gate, ensure_ascii=False, indent=2))
        if gate["winner"] == "strips":
            print(
                "WARNING [SEG-GATE-FAILED]: Kraken segmentation failed quality gate — switch to `run_htr.py recognize-strips`!",
                file=sys.stderr,
            )
        elif gate["winner"] == "manual-review":
            print(
                "WARNING [SEG-GATE-REVIEW]: Ambiguous mismatch between Kraken and horizontal strips — inspect comparison image!",
                file=sys.stderr,
            )
        return

    if args.cmd == "recognize-strips":
        pm_arg = Path(args.prep_meta) if getattr(args, "prep_meta", "") else None
        gate = check_prep_review_gate(Path(args.lines_dir), prep_meta=pm_arg)
        if gate["blocked"] and not getattr(args, "force_review_strips", False):
            reasons_str = ", ".join(gate["reasons"])
            print(
                f"ERROR [REVIEW-REQUIRED]: Refusing `recognize-strips` on `{args.lines_dir}` because "
                f"`{gate['meta_path']}` has `segmentation_review_required=true` "
                f"(reasons: {reasons_str}; recommended_engine={gate['recommended_engine']}). "
                "Use Kraken / Sofer-Mahir instead, or pass `--force-review-strips` after manual inspection.",
                file=sys.stderr,
            )
            sys.exit(2)
        recommended = resolve_recommended_model(args.tradition, args.language)
        model_spec = recommended if args.model == "auto" else args.model
        mp = Path(model_spec)
        if not mp.exists():
            mp = fetch_model(model_spec, Path(args.models_dir))
        cw = Path(args.catchword) if args.catchword else None
        um = Path(args.uncovered_manifest) if args.uncovered_manifest else None
        payload = recognize_presegmented_strips(
            Path(args.lines_dir),
            mp,
            Path(args.out_dir),
            device=args.device,
            catchword_path=cw,
            include_uncovered=bool(args.include_uncovered),
            uncovered_manifest=um,
            prep_meta=pm_arg,
            force_review_strips=bool(getattr(args, "force_review_strips", False)),
        )
        print(
            json.dumps(
                {
                    "total_lines": payload["total_lines"],
                    "uncovered_lines": payload.get("uncovered_lines", 0),
                    "out_dir": args.out_dir,
                },
                ensure_ascii=False,
            )
        )
        return

    if args.cmd == "export-vision-crops":
        img_p = Path(args.image)
        if not img_p.exists():
            print(f"ERROR: Image not found: {img_p}", file=sys.stderr)
            sys.exit(1)
        out_p = Path(args.out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        report: Dict[str, Any] = {"image": str(img_p), "out_dir": str(out_p)}
        if args.alto:
            alto_p = Path(args.alto)
            if not alto_p.exists():
                print(f"ERROR: ALTO-XML not found: {alto_p}", file=sys.stderr)
                sys.exit(1)
            report["polygon_groups"] = export_focused_polygon_groups(
                img_p, alto_p, out_p, group_size=args.vision_group_size
            )
        if args.word_targets:
            wt_p = Path(args.word_targets)
            if not wt_p.exists():
                print(f"ERROR: Word targets JSON not found: {wt_p}", file=sys.stderr)
                sys.exit(1)
            raw_wt = json.loads(wt_p.read_text(encoding="utf-8-sig"))
            w_list = raw_wt.get("targets", raw_wt) if isinstance(raw_wt, dict) else raw_wt
            report["isolated_words"] = export_isolated_word_crops(
                img_p, w_list, out_p, pad_px=args.pad_px, render_confusion_sheet=True
            )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if args.cmd == "augment-gt":
        summary = augment_gt_dataset(
            Path(args.gt_dir),
            Path(args.out_dir),
            max_auto_lines=args.max_auto_lines,
            variants=args.variants,
            force=args.force,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    if args.cmd == "tta-rover":
        if args.htr_views:
            payloads = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.htr_views]
            merged = merge_htr_views_rover(payloads, confidence_gate=args.confidence_gate)
            out_json = json.dumps(merged, ensure_ascii=False, indent=2)
            if args.out:
                Path(args.out).write_text(out_json, encoding="utf-8")
                print(f"Wrote ROVER merged HTR to {args.out}")
            else:
                sys.stdout.buffer.write((out_json + "\n").encode("utf-8"))
            return
        if not args.input or not args.primary_htr or not args.out_dir:
            print("ERROR: Live tta-rover requires --input, --primary-htr, and --out-dir (or pass --htr-views).", file=sys.stderr)
            sys.exit(2)
        recommended = resolve_recommended_model(args.tradition, args.language)
        model_spec = recommended if args.model == "auto" else args.model
        mp = Path(model_spec)
        if not mp.exists():
            mp = fetch_model(model_spec, Path(args.models_dir))
        smp_tta: Optional[Path] = None
        if args.seg_model:
            cand = Path(args.seg_model)
            smp_tta = cand if cand.exists() else fetch_seg_model(args.seg_model, Path(args.models_dir))
        res = run_adaptive_tta_rover(
            Path(args.input),
            Path(args.primary_htr),
            mp,
            Path(args.out_dir),
            confidence_gate=args.confidence_gate,
            device=args.device,
            seg_model_path=smp_tta,
        )
        print(json.dumps(res.get("tta_rover_summary", {}), ensure_ascii=False, indent=2))
        return

    if args.cmd == "finetune":
        model_spec = resolve_recommended_model(args.tradition, args.language) if args.base_model == "auto" else args.base_model
        mp = Path(model_spec)
        if not mp.exists():
            mp = fetch_model(model_spec, Path(args.models_dir))
        run_ketos_finetune(Path(args.gt_dir), mp, Path(args.out_prefix), args.epochs, args.device)
        return

    recommended = resolve_recommended_model(args.tradition, args.language)
    model_spec = recommended if args.model == "auto" else args.model
    if model_spec in ("ashkenazi", "italian", "sephardi"):
        print(
            f"WARNING [LEGACY-MODEL]: Legacy 2021 single-tradition model '{model_spec}' was requested. "
            "Stage 2 clean benchmarks proved `--model geniza` (MiDRASH_Gen_01) outperforms legacy BiblIA "
            "tradition models across ALL 4 traditions (6.10% vs 9.75%-14.60% CER).",
            file=sys.stderr,
        )
    mp = Path(model_spec)
    if not mp.exists():
        mp = fetch_model(model_spec, Path(args.models_dir))
    smp: Optional[Path] = None
    seg_spec = (args.seg_model or "").strip()
    if seg_spec == "auto":
        plan = resolve_v5_routing_plan(args.tradition, args.language, has_margins=bool(getattr(args, "has_margins", False)))
        seg_spec = plan["recommended_seg_model"]
    if seg_spec and seg_spec != "default":
        cand = Path(seg_spec)
        smp = cand if cand.exists() else fetch_seg_model(seg_spec, Path(args.models_dir))

    if args.cmd == "batch-transcribe":
        in_dir = Path(args.input_dir)
        if not in_dir.is_dir():
            print(f"ERROR: Directory not found: {in_dir}", file=sys.stderr)
            sys.exit(1)
        run_kraken_batch_transcribe(in_dir, mp, Path(args.out_dir), args.device, seg_model_path=smp)
        return

    img = Path(args.input) if args.input else None
    pdir = Path(args.prep_dir) if getattr(args, "prep_dir", "") else None
    if img is None and pdir is None:
        print("ERROR: transcribe requires --input and/or --prep-dir.", file=sys.stderr)
        sys.exit(2)
    if img is not None and not img.exists() and pdir is None:
        print(f"ERROR: Image not found: {img}", file=sys.stderr)
        sys.exit(1)
    run_kraken_transcribe(img, mp, Path(args.out_dir), args.device, seg_model_path=smp, prep_dir=pdir)


if __name__ == "__main__":
    main()
