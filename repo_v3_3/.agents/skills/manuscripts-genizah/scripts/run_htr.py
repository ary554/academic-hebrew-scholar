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
import json
import shutil
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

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
        "scope": "Cairo Genizah (Hebrew / Aramaic / Judeo-Arabic, NFKD)",
        "description": "MiDRASH Geniza 01 HTR model (ERC MiDRASH / Princeton HTR4PGP; 86.78% acc)",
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


def resolve_recommended_model(tradition: str = "", language: str = "") -> str:
    """
    Routes Oriental / Karaite / Yemenite / Persian / Genizah / Judeo-Arabic manuscripts
    directly to `geniza` (MiDRASH_Gen_01.mlmodel, Zenodo 17931017), and European bookhands
    to their matching BiblIA model.
    """
    t = (tradition or "").strip().lower()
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


def run_kraken_transcribe(
    image_path: Path,
    model_path: Path,
    out_dir: Path,
    device: str,
    seg_model_path: Optional[Path] = None,
) -> None:
    kraken_bin = _find_tool("kraken")
    if not kraken_bin:
        print(
            "ERROR: 'kraken' CLI is not installed.\n"
            "  Linux / Remote Agents: bash .agents/skills/manuscripts-genizah/scripts/setup_htr_linux.sh\n"
            "  Fast install (uv): uv pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && uv pip install kraken",
            file=sys.stderr,
        )
        sys.exit(2)
    out_dir.mkdir(parents=True, exist_ok=True)
    alto_path = out_dir / f"{image_path.stem}_htr.alto.xml"
    cmd = [kraken_bin, "-d", device, "-i", str(image_path), str(alto_path), "-a", "segment", "-bl"]
    if seg_model_path:
        cmd.extend(["-i", str(seg_model_path)])
    cmd.extend(["ocr", "-m", str(model_path)])

    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not alto_path.exists():
        raise RuntimeError(f"Kraken failed (exit {res.returncode}):\n{res.stderr[-800:]}")
    _write_htr_outputs(image_path, alto_path, model_path, out_dir, seg_model_path)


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
        "-i",
        str(base_model),
        "--resize",
        "add",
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


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Kraken Hebrew & Judeo-Arabic HTR & Sofer Mahir Zone Segmentation wrapper (v3.5)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list-models", help="List verified open-access Hebrew HTR & zone segmentation models.")

    p_rt = sub.add_parser("route-model", help="Show recommended HTR model for a script tradition & language.")
    p_rt.add_argument("--tradition", default="", help="e.g. oriental, karaite, yemenite, ashkenazi, italian, sephardi")
    p_rt.add_argument("--language", default="", help="e.g. hebrew, aramaic, judeo-arabic, yiddish, ladino")

    p_f = sub.add_parser("fetch-model", help="Download a verified Hebrew Kraken HTR .mlmodel from Zenodo.")
    p_f.add_argument("--model", required=True, help="Model key (general|ashkenazi|italian|sephardi|geniza) or Zenodo DOI.")
    p_f.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))

    p_fs = sub.add_parser("fetch-seg-model", help="Download a verified Sofer Mahir Kraken layout/zone segmentation model.")
    p_fs.add_argument("--model", required=True, choices=list(VERIFIED_SEG_MODELS.keys()))
    p_fs.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))

    p_t = sub.add_parser("transcribe", help="Run zone/baseline segmentation + HTR with per-word confidence & bbox output.")
    p_t.add_argument("--input", required=True, help="Path to manuscript image.")
    p_t.add_argument("--model", default="auto", help="Model key (auto|general|ashkenazi|italian|sephardi|geniza), DOI, or local .mlmodel.")
    p_t.add_argument("--tradition", default="", help="Script tradition for `--model auto` routing (e.g. karaite, oriental, yemenite, ashkenazi).")
    p_t.add_argument("--language", default="", help="Manuscript language for `--model auto` routing (e.g. judeo-arabic, hebrew, aramaic).")
    p_t.add_argument("--seg-model", default="", help="Optional zone segmentation model (sofer-mahir|biblia-main|path/to/.mlmodel).")
    p_t.add_argument("--out-dir", required=True, help="Output directory for HTR draft & confidence JSON.")
    p_t.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    p_t.add_argument("--device", default="cpu", help="Kraken device (cpu, cuda:0, mps).")

    p_bt = sub.add_parser("batch-transcribe", help="Run single-load batch HTR across an entire folder of folios (4-5x faster).")
    p_bt.add_argument("--input-dir", required=True, help="Directory of manuscript folio images.")
    p_bt.add_argument("--model", default="auto", help="Model key (auto|general|ashkenazi|italian|sephardi|geniza), Zenodo DOI, or local .mlmodel.")
    p_bt.add_argument("--tradition", default="", help="Script tradition for `--model auto` routing.")
    p_bt.add_argument("--language", default="", help="Manuscript language for `--model auto` routing.")
    p_bt.add_argument("--seg-model", default="", help="Optional zone segmentation model (sofer-mahir|biblia-main|path/to/.mlmodel).")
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
        rec = resolve_recommended_model(args.tradition, args.language)
        info = VERIFIED_MODELS[rec]
        print(json.dumps({"recommended_model": rec, **info}, ensure_ascii=False, indent=2))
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

    if args.cmd == "finetune":
        model_spec = resolve_recommended_model(args.tradition, args.language) if args.base_model == "auto" else args.base_model
        mp = Path(model_spec)
        if not mp.exists():
            mp = fetch_model(model_spec, Path(args.models_dir))
        run_ketos_finetune(Path(args.gt_dir), mp, Path(args.out_prefix), args.epochs, args.device)
        return

    recommended = resolve_recommended_model(args.tradition, args.language)
    model_spec = recommended if args.model == "auto" else args.model
    if recommended == "geniza" and model_spec in ("general", "ashkenazi", "italian", "sephardi"):
        print(
            f"WARNING [MODEL-MISMATCH]: Tradition='{args.tradition}' / Language='{args.language}' detected, "
            f"but European bookhand model '{model_spec}' was selected. Strongly recommended: `--model geniza` (MiDRASH_Gen_01)!",
            file=sys.stderr,
        )
    mp = Path(model_spec)
    if not mp.exists():
        mp = fetch_model(model_spec, Path(args.models_dir))
    smp: Optional[Path] = None
    if args.seg_model:
        cand = Path(args.seg_model)
        smp = cand if cand.exists() else fetch_seg_model(args.seg_model, Path(args.models_dir))

    if args.cmd == "batch-transcribe":
        in_dir = Path(args.input_dir)
        if not in_dir.is_dir():
            print(f"ERROR: Directory not found: {in_dir}", file=sys.stderr)
            sys.exit(1)
        run_kraken_batch_transcribe(in_dir, mp, Path(args.out_dir), args.device, seg_model_path=smp)
        return

    img = Path(args.input)
    if not img.exists():
        print(f"ERROR: Image not found: {img}", file=sys.stderr)
        sys.exit(1)
    run_kraken_transcribe(img, mp, Path(args.out_dir), args.device, seg_model_path=smp)


if __name__ == "__main__":
    main()
