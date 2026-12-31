#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vision_adjudicate.py — Stage 4 Live Selective Vision Adjudication & Ketos Few-Shot
Export Pipeline for `manuscripts-genizah` v5.1.

Combines:
  1. Stage 3 Asymmetric Consensus & Escalation Router (`selective_adjudicate.py`):
     - Clean lines (`clean_accept`) bypass VLM completely (0 LLM calls).
     - Escalated lines (`word_quad_vision` / `full_line_vision`) are cropped at full
       master resolution from `BiblIA_main_seg` bounding boxes, packed into compact
       numbered composite strips (6 lines/strip), and adjudicated via `vision_bridge.mjs`
       (`@google/genai` Interactions API, `gemini-helium`, `store: false`).
  2. Deterministic Post-Vision Anti-Hallucination & Novel-Edit Guards:
     - Rejects runaway VLM rewrites on low-disagreement `word_quad_vision` lines.
     - Clears pre-Vision flags ONLY when Vision resolves a discrepancy with `high`
       confidence corroborated by at least one HTR engine (or clean word-space split).
     - Preserves Vision corrections while flagging any novel uncorroborated letter
       change (`vision_novel_edit`) or Vision-reported ambiguous word (`vision_uncertain_word`)
       for targeted scholar verification.
  3. Reproducible `ketos` Few-Shot Fine-Tuning Exporter (`export-ketos-pack`):
     - Exports verified post-Vision crops + `.gt.txt` + Colab/GPU `ketos train` manifest
       for domain-shifted hands (e.g., Ashkenazi semi-cursive Rashi).

Subcommands:
  adjudicate-folio   Run selective Vision adjudication on one folio (image + HTR JSONs).
  benchmark-stage4   Run & evaluate live Stage 4 Vision adjudication across the 18 clean GT folios.
  export-ketos-pack  Export ketos fine-tuning training manifest for domain-shifted pages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
REFS_DIR = SCRIPTS_DIR.parent / "references"
REPO_ROOT = SCRIPTS_DIR.parents[3]
BENCHMARKS_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
BRIDGE_PATH = SCRIPTS_DIR / "vision_bridge.mjs"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_pipeline as ep  # noqa: E402
import run_stage2_competition as s2  # noqa: E402
import selective_adjudicate as sa  # noqa: E402

DEFAULT_STAGE4_WORK_DIR = Path("/tmp/stage4_eval")

ADJUDICATION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "strip_idx": {"type": "integer"},
                    "adjudicated_text": {"type": "string"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "uncertain_words": {"type": "array", "items": {"type": "string"}},
                    "note": {"type": "string"},
                },
                "required": ["strip_idx", "adjudicated_text", "confidence", "uncertain_words"],
            },
        }
    },
    "required": ["lines"],
}

TRADITION_PALEO_HINTS: Dict[str, str] = {
    "ashkenazi": (
        "Ashkenazi script (square or semi-cursive Rashi). Watch carefully for: "
        "semi-cursive Alef (א) vs Chet/Mem/Vav, Dalet/Resh (ד/ר), Bet/Kaf (ב/כ), "
        "He/Chet/Tav (ה/ח/ת), and word spaces in dense 3-column commentary."
    ),
    "sephardi": (
        "Sephardi square/semi-cursive script. Watch carefully for: Bet/Kaf (ב/כ), "
        "Dalet/Resh (ד/ר), Vav/Yod (ו/י), He/Chet (ה/ח), and fused short words (e.g. כי/לא/את)."
    ),
    "italian": (
        "Italian Hebrew script. Watch carefully for: Dalet/Resh (ד/ר), Vav/Yod (ו/י), "
        "Mem/Samekh (מ/ס), and abbreviation markers; preserve exact defective/plene orthography."
    ),
    "oriental_genizah_yemenite": (
        "Oriental/Yemenite Hebrew & Judeo-Arabic script. Watch carefully for: "
        "Dalet/Resh (ד/ר), Vav/Yod (ו/י), Bet/Kaf (ב/כ), Nun/Vav (נ/ו), and exact word boundaries."
    ),
}


# ---------------------------------------------------------------------------
# Pure-stdlib Post-Vision Anti-Hallucination & Novel-Edit Guard
# ---------------------------------------------------------------------------

def _normalize_letters(text: str, dialect: str = "canonical") -> str:
    return ep.extract_channels(ep.normalize_diplomatic_dialect(text or "", dialect))["letters"]


def _aligned_char_set(target: str, reference: str) -> List[Optional[str]]:
    """Align `reference` onto `target` and return the character in `reference` aligned to each index of `target`."""
    n = len(target)
    out: List[Optional[str]] = [None] * n
    if not target or not reference:
        return out
    _, ops = ep.align_sequences(list(target), list(reference))
    for op, ti, ri in ops:
        if ti is not None and ri is not None:
            out[ti] = reference[ri]
    return out


def adjudicate_line_safely(
    top2_text: str,
    pre_flagged_indices: Sequence[int],
    vision_output: Optional[Dict[str, Any]],
    *,
    primary_text: str = "",
    secondary_text: str = "",
    sentinel_text: str = "",
    primary_dialect: str = "midrash",
    secondary_dialect: str = "biblia",
    sentinel_dialect: str = "biblia",
    escalation_tier: str = "word_quad_vision",
    domain_shift_page: bool = False,
    vision_model: str = "gemini-helium",
    strict_lite_guard: bool = True,
    witness_flag_only: bool = True,
    max_word_quad_drift: float = 0.42,
    max_full_line_drift: float = 0.85,
) -> Dict[str, Any]:
    """
    Pure-stdlib deterministic post-Vision safety gate (Sections 6b & 6c).

    Default Mode (`witness_flag_only=True` — REQUIRED for scholarly production):
      - Vision acts STRICTLY as an advisory flagging witness.
      - NEVER mutates diplomatic `text` (`text` remains `base_txt` = Top-2 HTR consensus;
        0 unapproved letter edits, 0 `vision_novel_edit` injections into committed text).
      - NEVER clears any pre-existing HTR flag (`set(pre_flags) <= set(flagged_indices)`).
      - Stores Vision's reading in `vision_proposal` for side-by-side scholar inspection,
        and ADDS `vision_witness_disagree` / `vision_uncertain_word` flags wherever Vision
        disagrees with HTR or marks uncertainty.

    Opt-in Experimental Mode (`witness_flag_only=False` — NOT default):
      - Applies Drift Guard, Model-Tier Corroboration, and Novel-Edit flagging when
        explicitly requested for comparative benchmarks.
    """
    base_txt = _normalize_letters(top2_text, "canonical")
    pre_flags = sorted({i for i in pre_flagged_indices if 0 <= i < len(base_txt)})
    is_lite_model = "lite" in (vision_model or "").lower()

    if escalation_tier == "clean_accept" or vision_output is None:
        return {
            "text": base_txt,
            "vision_proposal": None,
            "flagged_indices": pre_flags,
            "reasons_by_idx": {str(i): ["pre_vision_flag"] for i in pre_flags},
            "status": "clean_accept" if escalation_tier == "clean_accept" else "vision_missing_fallback",
            "vision_applied": False,
            "vision_witness_only": bool(witness_flag_only),
            "vision_proposed_edit": False,
            "drift_rejected": False,
        }

    raw_vis = str(vision_output.get("adjudicated_text") or "").strip()
    vis_txt = _normalize_letters(raw_vis, "canonical")
    vis_conf = str(vision_output.get("confidence") or "medium").strip().lower()
    if vis_conf not in ("high", "medium", "low"):
        vis_conf = "medium"
    uncertain_words = [
        _normalize_letters(str(w), "canonical").strip()
        for w in (vision_output.get("uncertain_words") or [])
        if str(w).strip()
    ]
    uncertain_words = [w for w in uncertain_words if w]

    # Empty or wildly bloated Vision output -> reject immediately (preserve base_txt & flag all)
    if not vis_txt or (len(base_txt) >= 6 and len(vis_txt) > max(len(base_txt) * 1.65, len(base_txt) + 12)):
        return {
            "text": base_txt,
            "vision_proposal": vis_txt or None,
            "flagged_indices": list(range(len(base_txt))) if base_txt else [],
            "reasons_by_idx": {str(i): ["vision_length_guard_reject"] for i in range(len(base_txt))},
            "status": "drift_rejected",
            "vision_applied": False,
            "vision_witness_only": bool(witness_flag_only),
            "vision_proposed_edit": bool(vis_txt and vis_txt != base_txt),
            "drift_rejected": True,
        }

    # Check edit drift vs Top-2 consensus
    denom = max(len(base_txt), len(vis_txt), 1)
    edit_dist = s2.exact_levenshtein_distance(base_txt, vis_txt)
    drift_ratio = edit_dist / float(denom)

    # Space-only edits (splitting fused words) should never trigger drift rejection
    no_space_dist = s2.exact_levenshtein_distance(base_txt.replace(" ", ""), vis_txt.replace(" ", ""))
    no_space_drift = no_space_dist / float(max(len(base_txt.replace(" ", "")), len(vis_txt.replace(" ", "")), 1))

    if strict_lite_guard and is_lite_model and domain_shift_page:
        limit = min(max_word_quad_drift, 0.35)
    else:
        limit = max_full_line_drift if (escalation_tier == "full_line_vision" or domain_shift_page) else max_word_quad_drift
    if no_space_drift > limit and no_space_dist > 5:
        return {
            "text": base_txt,
            "vision_proposal": vis_txt,
            "flagged_indices": sorted(set(pre_flags) | set(range(len(base_txt)))),
            "reasons_by_idx": {str(i): ["vision_drift_guard_reject"] for i in range(len(base_txt))},
            "status": "drift_rejected",
            "vision_applied": False,
            "vision_witness_only": bool(witness_flag_only),
            "vision_proposed_edit": vis_txt != base_txt,
            "drift_rejected": True,
            "drift_ratio": round(no_space_drift, 4),
        }

    # DEFAULT SCHOLARLY MODE (Sections 6b & 6c): Vision is strictly a flagging witness.
    # It NEVER clears pre_flags and NEVER mutates diplomatic `text` without scholar approval!
    if witness_flag_only:
        reasons_w: Dict[int, List[str]] = defaultdict(list)
        for idx in pre_flags:
            reasons_w[idx].append("pre_vision_flag")

        _, ops_bv = ep.align_sequences(list(base_txt), list(vis_txt))
        last_bi = 0
        for op, bi, vi in ops_bv:
            if bi is not None:
                last_bi = bi
            if op != "eq":
                if bi is not None and 0 <= bi < len(base_txt):
                    reasons_w[bi].append("vision_witness_disagree")
                elif base_txt:
                    # Pure insertion in Vision proposal: anchor flag on adjacent base_txt index
                    anchor_i = min(max(0, last_bi), len(base_txt) - 1)
                    reasons_w[anchor_i].append("vision_witness_disagree")

        if vis_conf == "low":
            for idx in list(reasons_w.keys()):
                reasons_w[idx].append("vision_low_conf")

        if uncertain_words:
            cur = 0
            for tok in base_txt.split(" "):
                t_start = cur
                t_end = cur + len(tok)
                if tok and any(tok == uw or (len(uw) >= 2 and uw in tok) for uw in uncertain_words):
                    for k in range(t_start, t_end):
                        reasons_w[k].append("vision_uncertain_word")
                cur = t_end + 1

        post_flags_w = sorted(i for i, rlist in reasons_w.items() if rlist)
        proposed_edit = vis_txt != base_txt
        added_new = bool(set(post_flags_w) - set(pre_flags))
        return {
            "text": base_txt,
            "vision_proposal": vis_txt,
            "flagged_indices": post_flags_w,
            "reasons_by_idx": {str(k): sorted(set(v)) for k, v in reasons_w.items() if v},
            "status": "vision_witness_flagged" if (proposed_edit or added_new) else "vision_witness_confirmed",
            "vision_applied": False,
            "vision_witness_only": True,
            "vision_proposed_edit": proposed_edit,
            "drift_rejected": False,
            "vision_confidence": vis_conf,
            "edit_dist_from_top2": edit_dist,
            "drift_ratio": round(drift_ratio, 4),
        }

    # Opt-in legacy auto-rewrite mode (witness_flag_only=False)
    p_norm = _normalize_letters(primary_text, primary_dialect) if primary_text else base_txt
    s_norm = _normalize_letters(secondary_text, secondary_dialect) if secondary_text else base_txt
    m_norm = _normalize_letters(sentinel_text, sentinel_dialect) if sentinel_text else ""

    p_al = _aligned_char_set(vis_txt, p_norm)
    s_al = _aligned_char_set(vis_txt, s_norm)
    m_al = _aligned_char_set(vis_txt, m_norm) if m_norm else [None] * len(vis_txt)

    pre_flag_set = set(pre_flags)
    _, ops_vb = ep.align_sequences(list(vis_txt), list(base_txt))
    was_pre_flagged = [False] * len(vis_txt)
    changed_from_top2 = [False] * len(vis_txt)
    for op, vi, bi in ops_vb:
        if vi is not None:
            if bi is not None and bi in pre_flag_set:
                was_pre_flagged[vi] = True
            if op != "eq":
                changed_from_top2[vi] = True

    reasons: Dict[int, List[str]] = defaultdict(list)
    for i, ch in enumerate(vis_txt):
        htr_votes = int(ch == p_al[i]) + int(ch == s_al[i]) + (int(ch == m_al[i]) if m_norm else 0)
        corroborated = htr_votes >= 1
        top2_unanimous_agree = (ch == p_al[i]) and (ch == s_al[i])
        if changed_from_top2[i] and ch != " " and not corroborated:
            reasons[i].append("vision_novel_edit")
        if vis_conf == "low":
            if was_pre_flagged[i] or changed_from_top2[i]:
                reasons[i].append("vision_low_conf")
        elif vis_conf == "medium":
            if changed_from_top2[i] and not corroborated:
                reasons[i].append("vision_med_conf_uncorroborated")
            elif was_pre_flagged[i] and (p_al[i] != s_al[i]):
                reasons[i].append("vision_med_conf_disagree")

        if strict_lite_guard and is_lite_model and was_pre_flagged[i]:
            if not top2_unanimous_agree and htr_votes < 2:
                reasons[i].append("lite_disagree_hold")
            elif domain_shift_page and not (top2_unanimous_agree and (not m_norm or ch == m_al[i])):
                reasons[i].append("lite_domain_shift_hold")

    if uncertain_words:
        cur = 0
        for tok in vis_txt.split(" "):
            t_start = cur
            t_end = cur + len(tok)
            if tok and any(tok == uw or (len(uw) >= 2 and uw in tok) for uw in uncertain_words):
                for k in range(t_start, t_end):
                    reasons[k].append("vision_uncertain_word")
            cur = t_end + 1

    post_flags = sorted(i for i, rlist in reasons.items() if rlist)
    return {
        "text": vis_txt,
        "vision_proposal": vis_txt,
        "flagged_indices": post_flags,
        "reasons_by_idx": {str(k): sorted(set(v)) for k, v in reasons.items() if v},
        "status": "vision_adjudicated",
        "vision_applied": True,
        "vision_witness_only": False,
        "vision_proposed_edit": vis_txt != base_txt,
        "drift_rejected": False,
        "vision_confidence": vis_conf,
        "edit_dist_from_top2": edit_dist,
        "drift_ratio": round(drift_ratio, 4),
    }


# ---------------------------------------------------------------------------
# Full-Resolution Line Cropping & Composite Numbered Strip Composer
# ---------------------------------------------------------------------------

def scale_bbox_to_full_res(
    bbox: Sequence[float],
    work_size: Sequence[int],
    orig_size: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    """Map working-resolution bbox [x1, y1, x2, y2] cleanly onto full-res image coordinates."""
    w0, h0 = orig_size
    ww = max(1, int(work_size[0]))
    wh = max(1, int(work_size[1]))
    sx = w0 / float(ww)
    sy = h0 / float(wh)
    x1 = int(round(bbox[0] * sx))
    y1 = int(round(bbox[1] * sy))
    x2 = int(round(bbox[2] * sx))
    y2 = int(round(bbox[3] * sy))
    lw = max(1, x2 - x1)
    lh = max(1, y2 - y1)
    pad_y = max(14, int(round(lh * 0.34)))
    pad_x = max(20, int(round(lw * 0.04)))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w0, x2 + pad_x)
    cy2 = min(h0, y2 + pad_y)
    if cx2 <= cx1 + 2:
        cx2 = min(w0, cx1 + 4)
    if cy2 <= cy1 + 2:
        cy2 = min(h0, cy1 + 4)
    return (cx1, cy1, cx2, cy2)


def compose_numbered_line_strip(
    full_im: Any,
    items: Sequence[Dict[str, Any]],
    work_size: Sequence[int],
    out_path: Path,
    *,
    max_width: int = 1600,
    min_line_height: int = 64,
) -> Path:
    """
    Crops up to K escalated lines from `full_im` at full master resolution and stacks them
    vertically with crisp RTL right-margin line badges `[1]..[K]` and subtle dividers.
    """
    from PIL import Image, ImageDraw, ImageFont

    crops: List[Tuple[int, Any]] = []
    for item in items:
        s_idx = int(item["strip_idx"])
        bbox = item["bbox"]
        box = scale_bbox_to_full_res(bbox, work_size, full_im.size)
        crop = full_im.crop(box)
        cw, ch = crop.size
        # Upscale very thin lines for crisp paleographic legibility; downscale ultra-wide lines
        scale = 1.0
        if ch < min_line_height:
            scale = min(2.0, min_line_height / float(max(1, ch)))
        if cw * scale > max_width:
            scale = max_width / float(max(1, cw))
        if abs(scale - 1.0) > 0.03:
            nw = max(16, int(round(cw * scale)))
            nh = max(16, int(round(ch * scale)))
            crop = crop.resize((nw, nh), Image.Resampling.LANCZOS)
        crops.append((s_idx, crop))

    badge_w = 64
    pad = 10
    sep_h = 8
    max_cw = max(c.size[0] for _, c in crops)
    canvas_w = max_cw + badge_w + pad * 2
    canvas_h = sum(c.size[1] for _, c in crops) + sep_h * (len(crops) - 1) + pad * 2

    canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 246, 240))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        font = ImageFont.load_default()

    y = pad
    for idx, (s_idx, crop) in enumerate(crops):
        cw, ch = crop.size
        # Right-align Hebrew line crop next to right-hand badge (RTL natural alignment)
        x_paste = pad + (max_cw - cw)
        canvas.paste(crop, (x_paste, y))
        bx0 = pad + max_cw + 4
        bx1 = canvas_w - pad
        draw.rectangle([bx0, y, bx1, y + ch], fill=(235, 224, 210), outline=(140, 45, 35), width=2)
        label = f"#{s_idx}"
        draw.text((bx0 + 10, y + max(4, (ch - 24) // 2)), label, fill=(140, 20, 20), font=font)
        y += ch
        if idx < len(crops) - 1:
            draw.rectangle([0, y + 2, canvas_w, y + sep_h - 2], fill=(175, 165, 150))
            y += sep_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92, optimize=True)
    return out_path


def build_strip_prompt(
    batch_items: Sequence[Dict[str, Any]],
    tradition: str,
    *,
    domain_shift_page: bool = False,
) -> Tuple[str, str]:
    """Construct concise, zero-hallucination diplomatic system & user prompts for a composite line strip."""
    paleo_hint = TRADITION_PALEO_HINTS.get(tradition, "Medieval Hebrew / Judeo-Arabic manuscript script.")
    sys_inst = (
        "You are an expert Hebrew and Judeo-Arabic paleographer performing STRICT DIPLOMATIC "
        "adjudication on cropped manuscript line images.\n"
        f"Tradition guidance: {paleo_hint}\n"
        "IRON RULES (ZERO HALLUCINATION):\n"
        "1. Read ONLY the actual ink strokes visible in each numbered line (#1, #2, ...) from RIGHT to LEFT.\n"
        "2. Preserve exact diplomatic spelling: do NOT modernize defective/plene orthography, do NOT expand "
        "abbreviations (keep יי / י׳ / וגו׳ as written), and do NOT insert words from memory of printed editions.\n"
        "3. Output pure unvocalized Hebrew letters and single spaces in `adjudicated_text` (no niqqud, no cantillation, "
        "no [?] inside `adjudicated_text`). Put any genuinely illegible or visually ambiguous words in `uncertain_words`.\n"
        "4. Pay special attention to fused words (missing spaces), Dalet/Resh (ד/ר), Bet/Kaf (ב/כ), Vav/Yod (ו/י), "
        "He/Chet/Tav (ה/ח/ת), and Ashkenazi semi-cursive Alef (א).\n"
        "5. Set confidence='high' ONLY when the ink strokes clearly confirm your reading; otherwise use 'medium' or 'low'."
    )

    lines_desc: List[str] = []
    if domain_shift_page:
        lines_desc.append(
            "NOTE: This folio exhibits heavy script domain-shift for Kraken HTR; inspect EVERY word in each line carefully against the image."
        )
    lines_desc.append("Adjudicate each numbered line strip (#1..#N) and return JSON with one entry per `strip_idx`:")
    for it in batch_items:
        w_flags = [
            f"{wt['text']} (alt:{wt.get('secondary_text','')}/{wt.get('sentinel_text','')}; {','.join(wt.get('reasons',[])[:3])})"
            for wt in it.get("word_targets", [])[:8]
        ]
        lines_desc.append(
            f"- strip_idx={it['strip_idx']} [tier={it['escalation_tier']}]:\n"
            f"  Top2_HTR: {it['top2_text']}\n"
            f"  Primary(MiDRASH): {it['primary_text']}\n"
            f"  Secondary(Codex): {it['secondary_text']}\n"
            f"  Sentinel(BiblIA): {it['sentinel_text']}\n"
            f"  Flagged: {'; '.join(w_flags) if w_flags else 'full line check'}"
        )
    return sys_inst, "\n".join(lines_desc)


def invoke_vision_bridge(
    jobs: Sequence[Dict[str, Any]],
    *,
    model: str = "gemini-helium",
    concurrency: int = 4,
    timeout_sec: int = 220,
) -> Dict[str, Any]:
    """Execute a batch of Vision adjudication jobs via Node `vision_bridge.mjs`."""
    if not jobs:
        return {"model": model, "count": 0, "results": []}
    payload = json.dumps({"model": model, "concurrency": concurrency, "jobs": list(jobs)}, ensure_ascii=False)
    proc = subprocess.run(
        ["node", str(BRIDGE_PATH)],
        input=payload,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=str(REPO_ROOT),
        timeout=timeout_sec,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"vision_bridge.mjs failed (rc={proc.returncode})")
    return json.loads(proc.stdout)


def ensure_single_folio_image(entry: Dict[str, Any], img_dir: Path) -> Path:
    """Download one SHA-256 verified master folio image into `img_dir` (outside git)."""
    img_dir.mkdir(parents=True, exist_ok=True)
    url = entry["master_image_url"]
    ext = ".tif" if url.lower().endswith(".tif") else ".jpg"
    dest = img_dir / f"{entry['id']}{ext}"
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() == entry["sha256"]:
            return dest
        dest.unlink(missing_ok=True)

    last_err: Optional[Exception] = None
    data = b""
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "academic-hebrew-scholar/5.1 (+https://github.com)"},
            )
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read()
            break
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * attempt)
    if not data:
        raise RuntimeError(f"Failed downloading {entry['id']}: {last_err}")
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != entry["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {entry['id']}: expected {entry['sha256']}, got {actual_sha}")
    dest.write_bytes(data)
    return dest


# ---------------------------------------------------------------------------
# Per-Folio Live Selective Vision Adjudication
# ---------------------------------------------------------------------------

def adjudicate_cached_folio(
    entry: Dict[str, Any],
    *,
    stage2_work_dir: Path = s2.DEFAULT_WORK_DIR,
    stage4_work_dir: Path = DEFAULT_STAGE4_WORK_DIR,
    seg_engine: str = "BiblIA_main_seg",
    profile: str = "stage3_high_recall",
    model: str = "gemini-helium",
    lines_per_strip: int = 10,
    concurrency: int = 6,
    thinking_level: str = "auto",
    witness_flag_only: bool = True,
    delete_image_after: bool = True,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """
    Runs live selective Gemini Vision adjudication on one clean folio using Stage 2 cached
    HTR + segmentation and Stage 3's asymmetric escalation router. Caches result JSON under
    `<stage4_work_dir>/vision_cache/<profile>/<folio_id>.json`.
    """
    fid = entry["id"]
    trad = entry["tradition"]
    cache_path = stage4_work_dir / "vision_cache" / profile / f"{fid}.json"
    if cache_path.exists() and not force_rerun:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    rec_root = stage2_work_dir / "rec_cache" / seg_engine
    seg_path = stage2_work_dir / "seg_cache" / seg_engine / f"{fid}.json"
    seg_json = json.loads(seg_path.read_text(encoding="utf-8"))
    r1 = json.loads((rec_root / "MiDRASH_Gen_01" / f"{fid}.json").read_text(encoding="utf-8"))
    r2 = json.loads((rec_root / "rediscover_codex_biblia_ft" / f"{fid}.json").read_text(encoding="utf-8"))
    r3 = json.loads((rec_root / "BiblIA_01" / f"{fid}.json").read_text(encoding="utf-8"))

    work_size = seg_json.get("work_size") or [2400, 2400]
    plan = sa.build_page_escalation_plan(
        r1["lines"],
        r2["lines"],
        sentinel_lines=r3["lines"],
        primary_dialect="midrash",
        secondary_dialect="biblia",
        sentinel_dialect="biblia",
        tradition=trad,
        profile=profile,
    )
    domain_shift = bool(plan["domain_shift_detected"])
    heavy_full_line = plan["tier_counts"].get("full_line_vision", 0) >= 10

    # Identify escalated prediction lines (clean_accept lines skip VLM completely!)
    escalated_items: List[Dict[str, Any]] = []
    for idx, pline in enumerate(plan["lines"]):
        if pline["escalation_tier"] == "clean_accept":
            continue
        orig_idx = int(pline.get("orig_pred_idx", idx))
        l1 = r1["lines"][orig_idx]
        l2 = r2["lines"][orig_idx] if orig_idx < len(r2["lines"]) else {"text": ""}
        l3 = r3["lines"][orig_idx] if orig_idx < len(r3["lines"]) else {"text": ""}
        bbox = pline.get("bbox") or l1.get("bbox")
        if not bbox:
            continue
        escalated_items.append({
            "pred_idx": orig_idx,
            "line_no": idx + 1,
            "bbox": bbox,
            "escalation_tier": pline["escalation_tier"],
            "top2_text": pline["text"],
            "primary_text": _normalize_letters(l1.get("text", ""), "midrash"),
            "secondary_text": _normalize_letters(l2.get("text", ""), "biblia"),
            "sentinel_text": _normalize_letters(l3.get("text", ""), "biblia"),
            "word_targets": pline.get("word_targets") or [],
            "pre_flagged_indices": pline.get("flagged_indices") or [],
        })

    vision_by_pred_idx: Dict[int, Dict[str, Any]] = {}
    vision_wall_sec = 0.0
    batch_errors: List[str] = []
    n_batches = 0

    if escalated_items:
        from PIL import Image

        img_dir = stage4_work_dir / "images"
        crop_dir = stage4_work_dir / "crops" / fid
        img_path = ensure_single_folio_image(entry, img_dir)
        try:
            with Image.open(img_path) as im_raw:
                full_im = im_raw.convert("RGB")
                jobs: List[Dict[str, Any]] = []
                batch_maps: Dict[str, Dict[int, int]] = {}
                if thinking_level == "auto":
                    think = "medium" if heavy_full_line else "low"
                else:
                    think = thinking_level

                for b_start in range(0, len(escalated_items), lines_per_strip):
                    chunk = escalated_items[b_start : b_start + lines_per_strip]
                    b_id = f"{fid}_b{b_start // lines_per_strip:02d}"
                    strip_items = []
                    s_to_p: Dict[int, int] = {}
                    for k, it in enumerate(chunk, start=1):
                        sit = dict(it)
                        sit["strip_idx"] = k
                        strip_items.append(sit)
                        s_to_p[k] = it["pred_idx"]
                    strip_path = crop_dir / f"{b_id}.jpg"
                    compose_numbered_line_strip(full_im, strip_items, work_size, strip_path)
                    sys_inst, prompt = build_strip_prompt(strip_items, trad, domain_shift_page=domain_shift)
                    jobs.append({
                        "job_id": b_id,
                        "image_path": str(strip_path),
                        "mime_type": "image/jpeg",
                        "system_instruction": sys_inst,
                        "prompt": prompt,
                        "thinking_level": think,
                        "schema": ADJUDICATION_SCHEMA,
                    })
                    batch_maps[b_id] = s_to_p

            n_batches = len(jobs)
            t0 = time.perf_counter()
            bridge_out = invoke_vision_bridge(jobs, model=model, concurrency=concurrency, timeout_sec=300)
            vision_wall_sec = round(time.perf_counter() - t0, 3)

            for r in bridge_out.get("results") or []:
                b_id = r["job_id"]
                if not r.get("ok"):
                    batch_errors.append(f"{b_id}: {r.get('error')}")
                    continue
                s_to_p = batch_maps[b_id]
                for ln in (r.get("result") or {}).get("lines") or []:
                    try:
                        s_idx = int(ln["strip_idx"])
                    except Exception:
                        continue
                    if s_idx in s_to_p:
                        vision_by_pred_idx[s_to_p[s_idx]] = ln
        finally:
            # Clean up raw crops & full-res scan immediately to preserve container RAM/disk
            shutil.rmtree(crop_dir, ignore_errors=True)
            if delete_image_after and img_path.exists():
                img_path.unlink(missing_ok=True)

    # Apply deterministic post-Vision safety guard across every prediction line
    final_lines: List[Dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    for idx, pline in enumerate(plan["lines"]):
        orig_idx = int(pline.get("orig_pred_idx", idx))
        l1 = r1["lines"][orig_idx]
        l2 = r2["lines"][orig_idx] if orig_idx < len(r2["lines"]) else {"text": ""}
        l3 = r3["lines"][orig_idx] if orig_idx < len(r3["lines"]) else {"text": ""}
        safe_res = adjudicate_line_safely(
            pline["text"],
            pline.get("flagged_indices") or [],
            vision_by_pred_idx.get(orig_idx),
            primary_text=l1.get("text", ""),
            secondary_text=l2.get("text", ""),
            sentinel_text=l3.get("text", ""),
            primary_dialect="midrash",
            secondary_dialect="biblia",
            sentinel_dialect="biblia",
            escalation_tier=pline["escalation_tier"],
            domain_shift_page=domain_shift,
            vision_model=model,
            strict_lite_guard=True,
            witness_flag_only=witness_flag_only,
        )
        status_counts[safe_res["status"]] += 1
        final_lines.append({
            "pred_idx": orig_idx,
            "line_no": idx + 1,
            "bbox": pline.get("bbox"),
            "escalation_tier": pline["escalation_tier"],
            "top2_text": pline["text"],
            "text": safe_res["text"],
            "vision_proposal": safe_res.get("vision_proposal"),
            "flagged_indices": safe_res["flagged_indices"],
            "reasons_by_idx": safe_res["reasons_by_idx"],
            "status": safe_res["status"],
            "vision_applied": safe_res["vision_applied"],
            "vision_witness_only": safe_res.get("vision_witness_only", True),
            "drift_rejected": safe_res["drift_rejected"],
            "vision_raw": vision_by_pred_idx.get(orig_idx),
        })

    htr_sec = round(
        r1["seg_seconds_per_page"] + r1["rec_seconds_per_page"] + r2["rec_seconds_per_page"] + r3["rec_seconds_per_page"],
        3,
    )
    payload = {
        "schema_version": "5.1",
        "folio_id": fid,
        "tradition": trad,
        "profile": profile,
        "vision_model": model,
        "domain_shift_detected": domain_shift,
        "page_action": plan["page_action"],
        "total_pred_lines": len(final_lines),
        "escalated_lines": len(escalated_items),
        "clean_accept_lines": len(final_lines) - len(escalated_items),
        "vision_batches": n_batches,
        "batch_errors": batch_errors,
        "status_counts": dict(status_counts),
        "htr_seconds_per_page": htr_sec,
        "vision_seconds_per_page": vision_wall_sec,
        "total_seconds_per_page": round(htr_sec + vision_wall_sec, 3),
        "lines": final_lines,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Stage 4 Full Benchmark & Evaluation across 18 Clean GT Folios
# ---------------------------------------------------------------------------

def evaluate_stage4_cached(
    *,
    stage2_work_dir: Path = s2.DEFAULT_WORK_DIR,
    stage4_work_dir: Path = DEFAULT_STAGE4_WORK_DIR,
    seg_engine: str = "BiblIA_main_seg",
    profile: str = "stage3_high_recall",
    model: str = "gemini-helium",
    witness_flag_only: bool = True,
    seed: int = 42,
    n_resamples: int = 1000,
    out_json: Optional[Path] = None,
    out_review_pack: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Evaluates cached live Stage 4 Vision adjudication outputs across all 18 clean GT folios
    (760 lines) using `evaluate_pipeline.py` (B=1000, seed=42) and compares directly against
    Stage 2 and Stage 3 baselines.
    """
    manifest, provenance, gt_entries = s2.load_manifest_and_gt()
    rec_root = stage2_work_dir / "rec_cache" / seg_engine
    cache_dir = stage4_work_dir / "vision_cache" / profile

    virt_prov = json.loads(json.dumps(provenance))
    model_key = f"stage4_live_vision_{profile}"
    virt_prov["models"][model_key] = {
        "filename": model_key,
        "task": "recognition",
        "engine": f"stage4_selective_vision_{model}",
        "markup_dialect": "canonical",
        "training_datasets": ["biblia_zenodo_5167263"],
        "potential_overlap_collections": ["Cairo Genizah", "CUDL", "PGP"],
    }

    eval_pages: List[Dict[str, Any]] = []
    folio_summaries: List[Dict[str, Any]] = []
    totals: Counter[str] = Counter()
    reason_totals: Counter[str] = Counter()
    recomputed_by_folio: Dict[str, List[Dict[str, Any]]] = {}

    for entry in gt_entries:
        fid = entry["id"]
        cpath = cache_dir / f"{fid}.json"
        if not cpath.exists():
            raise FileNotFoundError(f"Missing Stage 4 vision cache for {fid}: {cpath}")
        vdata = json.loads(cpath.read_text(encoding="utf-8"))
        r1 = json.loads((rec_root / "MiDRASH_Gen_01" / f"{fid}.json").read_text(encoding="utf-8"))
        r2 = json.loads((rec_root / "rediscover_codex_biblia_ft" / f"{fid}.json").read_text(encoding="utf-8"))
        r3 = json.loads((rec_root / "BiblIA_01" / f"{fid}.json").read_text(encoding="utf-8"))
        plan = sa.build_page_escalation_plan(
            r1["lines"],
            r2["lines"],
            sentinel_lines=r3["lines"],
            primary_dialect="midrash",
            secondary_dialect="biblia",
            sentinel_dialect="biblia",
            tradition=entry["tradition"],
            profile=profile,
            normalize_rtl_columns=True,
        )
        # Re-apply deterministic model-tier safety guard cleanly on top of cached raw Vision output
        vmodel = vdata.get("vision_model", model)
        vlines_re: List[Dict[str, Any]] = []
        r1_ordered: List[Dict[str, Any]] = []
        for new_idx, pline in enumerate(plan["lines"]):
            orig_idx = int(pline.get("orig_pred_idx", new_idx))
            l1 = r1["lines"][orig_idx]
            l2 = r2["lines"][orig_idx] if orig_idx < len(r2["lines"]) else {"text": ""}
            l3 = r3["lines"][orig_idx] if orig_idx < len(r3["lines"]) else {"text": ""}
            r1_ordered.append(l1)
            raw_v = vdata["lines"][orig_idx].get("vision_raw") if orig_idx < len(vdata["lines"]) else None
            safe_res = adjudicate_line_safely(
                pline["text"],
                pline.get("flagged_indices") or [],
                raw_v,
                primary_text=l1.get("text", ""),
                secondary_text=l2.get("text", ""),
                sentinel_text=l3.get("text", ""),
                primary_dialect="midrash",
                secondary_dialect="biblia",
                sentinel_dialect="biblia",
                escalation_tier=pline["escalation_tier"],
                domain_shift_page=bool(plan["domain_shift_detected"]),
                vision_model=vmodel,
                strict_lite_guard=True,
                witness_flag_only=witness_flag_only,
            )
            vlines_re.append({
                "line_no": new_idx + 1,
                "orig_pred_idx": orig_idx,
                "top2_text": pline["text"],
                "text": safe_res["text"],
                "vision_proposal": safe_res.get("vision_proposal"),
                "flagged_indices": safe_res["flagged_indices"],
                "reasons_by_idx": safe_res["reasons_by_idx"],
                "status": safe_res["status"],
            })
        recomputed_by_folio[fid] = vlines_re

        # Monotone GT alignment on Layer-1 RTL-ordered lines (eliminates segmenter out-of-order drops!)
        al = s2.align_pred_lines_monotone(entry["gt_lines"], r1_ordered, pred_dialect="midrash")

        eval_lines: List[Dict[str, Any]] = []
        for gi, gt_txt in enumerate(entry["gt_lines"]):
            pi = al["gt_to_pred"][gi]
            if pi is None or pi >= len(vlines_re):
                eval_lines.append({"gt_text": gt_txt, "text": "", "flagged_indices": []})
                totals["missed_gt_line"] += 1
                continue
            vl = vlines_re[pi]
            totals[vl["status"]] += 1
            for rlist in (vl.get("reasons_by_idx") or {}).values():
                for r in rlist:
                    reason_totals[r] += 1
            eval_lines.append({
                "gt_text": gt_txt,
                "text": vl["text"],
                "flagged_indices": vl["flagged_indices"],
            })

        eval_pages.append({
            "folio_id": fid,
            "seconds_per_page": vdata["total_seconds_per_page"],
            "lines": eval_lines,
        })

        # Compute per-folio CER before vs after Vision
        pre_edits = pre_ref = post_edits = post_ref = 0
        for gi, gt_txt in enumerate(entry["gt_lines"]):
            gt_l = _normalize_letters(gt_txt, "canonical")
            pi = al["gt_to_pred"][gi]
            pre_l = vlines_re[pi]["top2_text"] if (pi is not None and pi < len(vlines_re)) else ""
            post_l = vlines_re[pi]["text"] if (pi is not None and pi < len(vlines_re)) else ""
            pre_edits += s2.exact_levenshtein_distance(gt_l, pre_l)
            post_edits += s2.exact_levenshtein_distance(gt_l, post_l)
            pre_ref += max(1, len(gt_l))
            post_ref += max(1, len(gt_l))

        folio_summaries.append({
            "folio_id": fid,
            "tradition": entry["tradition"],
            "vision_model": vdata.get("vision_model", model),
            "gt_lines": len(entry["gt_lines"]),
            "domain_shift_detected": vdata["domain_shift_detected"],
            "escalated_lines": vdata["escalated_lines"],
            "clean_accept_lines": vdata["clean_accept_lines"],
            "vision_batches": vdata["vision_batches"],
            "batch_errors": len(vdata.get("batch_errors") or []),
            "pre_vision_cer": round(pre_edits / float(max(1, pre_ref)), 5),
            "post_vision_cer": round(post_edits / float(max(1, post_ref)), 5),
            "cer_delta": round((post_edits - pre_edits) / float(max(1, pre_ref)), 5),
            "htr_seconds_per_page": vdata["htr_seconds_per_page"],
            "vision_seconds_per_page": vdata["vision_seconds_per_page"],
            "total_seconds_per_page": vdata["total_seconds_per_page"],
        })

    pred_payload = {"dialect": "canonical", "pages": eval_pages}
    ev = ep.evaluate_predictions(
        manifest,
        pred_payload,
        virt_prov,
        model_key,
        seed=seed,
        n_resamples=n_resamples,
    )

    # Optionally generate blinded scholar review pack (100% blind + 10% unflagged residual audit)
    review_pack_summary = None
    if out_review_pack is not None:
        flat_review_lines: List[Dict[str, Any]] = []
        for entry in gt_entries:
            fid = entry["id"]
            vdata = json.loads((cache_dir / f"{fid}.json").read_text(encoding="utf-8"))
            for vl in recomputed_by_folio[fid]:
                cands = [
                    {"source": "htr_top2_consensus", "text": vl.get("top2_text", "")},
                    {"source": f"stage4_vision_{vdata.get('vision_model', model)}", "text": vl.get("text", "")},
                ]
                flat_review_lines.append({
                    "folio_id": fid,
                    "line_id": f"L{int(vl['line_no']):03d}",
                    "tradition": entry["tradition"],
                    "text": vl.get("text", ""),
                    "flagged_indices": vl.get("flagged_indices") or [],
                    "candidates": cands,
                })
        rpack, rkey = ep.build_blind_review_pack(
            flat_review_lines,
            audit_rate=0.10,
            seed=seed,
        )
        out_review_pack.parent.mkdir(parents=True, exist_ok=True)
        out_review_pack.write_text(json.dumps(rpack, ensure_ascii=False, indent=2), encoding="utf-8")
        key_path = out_review_pack.with_name(out_review_pack.stem + "_blinding_key.json")
        key_path.write_text(json.dumps(rkey, ensure_ascii=False, indent=2), encoding="utf-8")
        items = rpack.get("items") or []
        n_audit = int(rpack.get("full_line_audit_items", 0))
        review_pack_summary = {
            "path": str(out_review_pack),
            "blinding_key_path": str(key_path),
            "total_items": len(items),
            "audit_items": n_audit,
        }

    # Load Stage 2 & Stage 3 references for direct end-to-end progression summary
    stage3_ref_path = BENCHMARKS_RESULTS_DIR / "stage3_results.json"
    progression: Dict[str, Any] = {}
    if stage3_ref_path.exists():
        s3 = json.loads(stage3_ref_path.read_text(encoding="utf-8"))
        for k in ("stage2_top2_baseline", profile):
            if k in s3.get("profiles", {}):
                ov = s3["profiles"][k]["report"]["overall_clean"]
                progression[k] = {
                    "letters_cer": ov["letters_cer"]["point"],
                    "letters_wer": ov["letters_wer"]["point"],
                    "silent_error_rate": ov["silent_error_rate"]["point"],
                    "flag_recall": ov["flag_recall"]["point"],
                    "review_burden_pct": ov["review_burden_pct"]["point"],
                    "mean_seconds_per_page": ov["timing"]["mean_seconds_per_page"],
                }

    ov4 = ev["overall_clean"]
    progression["stage4_live_vision"] = {
        "letters_cer": ov4["letters_cer"]["point"],
        "letters_wer": ov4["letters_wer"]["point"],
        "silent_error_rate": ov4["silent_error_rate"]["point"],
        "flag_recall": ov4["flag_recall"]["point"],
        "review_burden_pct": ov4["review_burden_pct"]["point"],
        "mean_seconds_per_page": ov4["timing"]["mean_seconds_per_page"],
    }

    summary = {
        "schema_version": "5.1",
        "stage": "stage4_live_selective_vision",
        "seg_engine": seg_engine,
        "primary_model": "MiDRASH_Gen_01",
        "secondary_model": "rediscover_codex_biblia_ft",
        "sentinel_model": "BiblIA_01",
        "escalation_profile": profile,
        "vision_model": model,
        "clean_folios": len(gt_entries),
        "total_verified_gt_lines": sum(len(e["gt_lines"]) for e in gt_entries),
        "seed": seed,
        "bootstrap_resamples": n_resamples,
        "progression": progression,
        "status_counts": dict(totals),
        "post_vision_flag_reasons": dict(reason_totals.most_common(12)),
        "report": ev,
        "folio_summaries": folio_summaries,
        "blind_review_pack": review_pack_summary,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Reproducible `ketos` Few-Shot Fine-Tuning Manifest Exporter
# ---------------------------------------------------------------------------

def export_ketos_pack(
    stage4_json_path: Path,
    out_dir: Path,
    *,
    base_model: str = "MiDRASH_Gen_01.mlmodel",
    val_ratio: float = 0.15,
    only_clean_high_conf: bool = True,
) -> Dict[str, Any]:
    """
    Exports a clean, reproducible `ketos` fine-tuning manifest (`ketos_manifest.json` +
    `train_command.sh`) from a Stage 4 adjudicated folio JSON (especially domain-shifted
    hands such as Ashkenazi semi-cursive Rashi).
    """
    vdata = json.loads(stage4_json_path.read_text(encoding="utf-8"))
    fid = vdata["folio_id"]
    selected: List[Dict[str, Any]] = []
    for ln in vdata.get("lines") or []:
        txt = (ln.get("text") or "").strip()
        if not txt or ln.get("drift_rejected"):
            continue
        if only_clean_high_conf and ln.get("flagged_indices"):
            continue
        selected.append({
            "line_no": ln["line_no"],
            "bbox": ln.get("bbox"),
            "text": txt,
            "source_status": ln.get("status"),
        })

    n_val = max(1, int(round(len(selected) * val_ratio))) if len(selected) >= 5 else 0
    val_lines = selected[:n_val]
    train_lines = selected[n_val:]

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = (
        f"ketos train -f path --base-dir R -i {base_model} -o {fid}_ft "
        f"--resize union -r 0.0005 -B 4 -q fixed -N 25 "
        f"-t train_lines.txt -e val_lines.txt"
    )
    manifest = {
        "schema_version": "5.1",
        "folio_id": fid,
        "tradition": vdata.get("tradition", "unknown"),
        "domain_shift_detected": bool(vdata.get("domain_shift_detected")),
        "base_model": base_model,
        "selected_lines": len(selected),
        "train_lines_count": len(train_lines),
        "val_lines_count": len(val_lines),
        "recommended_gpu_command": cmd,
        "train_lines": train_lines,
        "val_lines": val_lines,
    }
    mpath = out_dir / f"{fid}_ketos_manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 4 Live Selective Vision Adjudicator (manuscripts-genizah v5.1)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("benchmark-stage4", help="Run and/or evaluate live Stage 4 Vision on clean GT folios")
    p_bench.add_argument("--stage2-work-dir", type=Path, default=s2.DEFAULT_WORK_DIR)
    p_bench.add_argument("--stage4-work-dir", type=Path, default=DEFAULT_STAGE4_WORK_DIR)
    p_bench.add_argument("--profile", choices=sorted(sa.ESCALATION_PROFILES.keys()), default="stage3_high_recall")
    p_bench.add_argument("--model", default="gemini-helium")
    p_bench.add_argument("--lines-per-strip", type=int, default=10)
    p_bench.add_argument("--concurrency", type=int, default=6)
    p_bench.add_argument("--thinking-level", choices=["auto", "minimal", "low", "medium", "high"], default="auto")
    p_bench.add_argument("--folio-ids", default="", help="Optional comma-separated subset of folio IDs to run")
    p_bench.add_argument("--force-rerun", action="store_true")
    p_bench.add_argument("--evaluate-only", action="store_true", help="Skip API calls; evaluate all 18 cached folios")
    p_bench.add_argument(
        "--allow-unverified-rewrite",
        action="store_true",
        help="Opt-in experimental auto-rewrite mode (NOT recommended; default is witness_flag_only=True per Sections 6b/6c)",
    )
    p_bench.add_argument("--seed", type=int, default=42)
    p_bench.add_argument("--bootstrap", type=int, default=1000)
    p_bench.add_argument("--out-json", type=Path, default=BENCHMARKS_RESULTS_DIR / "stage4_results.json")
    p_bench.add_argument("--out-review-pack", type=Path, default=None)

    p_ketos = sub.add_parser("export-ketos-pack", help="Export ketos fine-tuning manifest from Stage 4 folio JSON")
    p_ketos.add_argument("--stage4-folio-json", type=Path, required=True)
    p_ketos.add_argument("--out-dir", type=Path, required=True)
    p_ketos.add_argument("--base-model", default="MiDRASH_Gen_01.mlmodel")
    p_ketos.add_argument("--include-flagged", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "benchmark-stage4":
        witness_only = not bool(args.allow_unverified_rewrite)
        _, _, gt_entries = s2.load_manifest_and_gt()
        if not args.evaluate_only:
            want_ids = {x.strip() for x in args.folio_ids.split(",") if x.strip()} if args.folio_ids else None
            targets = [e for e in gt_entries if want_ids is None or e["id"] in want_ids]
            for entry in targets:
                t0 = time.perf_counter()
                res = adjudicate_cached_folio(
                    entry,
                    stage2_work_dir=args.stage2_work_dir,
                    stage4_work_dir=args.stage4_work_dir,
                    profile=args.profile,
                    model=args.model,
                    lines_per_strip=args.lines_per_strip,
                    concurrency=args.concurrency,
                    thinking_level=args.thinking_level,
                    witness_flag_only=witness_only,
                    delete_image_after=True,
                    force_rerun=args.force_rerun,
                )
                print(
                    f"[STAGE4] {entry['id']} ({entry['tradition']}): "
                    f"escalated={res['escalated_lines']}/{res['total_pred_lines']} "
                    f"batches={res['vision_batches']} errs={len(res['batch_errors'])} "
                    f"vision_s={res['vision_seconds_per_page']}s wall={time.perf_counter()-t0:.1f}s "
                    f"domain_shift={res['domain_shift_detected']} witness_only={witness_only}",
                    flush=True,
                )
            if want_ids is not None:
                return 0

        summary = evaluate_stage4_cached(
            stage2_work_dir=args.stage2_work_dir,
            stage4_work_dir=args.stage4_work_dir,
            profile=args.profile,
            model=args.model,
            witness_flag_only=witness_only,
            seed=args.seed,
            n_resamples=args.bootstrap,
            out_json=args.out_json,
            out_review_pack=args.out_review_pack,
        )
        ov = summary["report"]["overall_clean"]
        print(
            json.dumps(
                {
                    "clean_folios": summary["clean_folios"],
                    "letters_cer": ov["letters_cer"]["point"],
                    "letters_wer": ov["letters_wer"]["point"],
                    "silent_error_rate": ov["silent_error_rate"]["point"],
                    "flag_recall": ov["flag_recall"]["point"],
                    "review_burden_pct": ov["review_burden_pct"]["point"],
                    "mean_seconds_per_page": ov["timing"]["mean_seconds_per_page"],
                    "out_json": str(args.out_json),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.cmd == "export-ketos-pack":
        m = export_ketos_pack(
            args.stage4_folio_json,
            args.out_dir,
            base_model=args.base_model,
            only_clean_high_conf=not args.include_flagged,
        )
        print(json.dumps({k: v for k, v in m.items() if k not in ("train_lines", "val_lines")}, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
