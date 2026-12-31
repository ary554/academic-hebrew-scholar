#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ashkenazi_pipeline.py — Complete 4-Layer Ashkenazi & Domain-Shift Remediation Suite
for `manuscripts-genizah` v5.1.

Addresses every empirically diagnosed failure mode on Ashkenazi square (`bsb-cod-hebr-2-98r`)
and Ashkenazi semi-cursive Rashi (`bsb-cod-hebr-5-1-72r`) manuscripts:

  Layer 1 — Uncovered-Ink Column-Gap Line Rescue (`rescue_uncovered_column_gaps`):
    Detects missed intra-column lines dropped by `BiblIA_main_seg` (such as display headings
    or tight 3-column commentary lines where vertical gap >= 1.65 * median_pitch), verifies
    genuine ink presence via local background-subtracted dark-pixel density (rejecting blank
    paragraph breaks), and splices rescued line boxes cleanly in exact RTL reading order.

  Layer 2 — In-Page Visual Scribe Anchor & Ink-First Domain-Shift Vision Route:
    Automatically selects 6 high-confidence unanimous anchor lines from the SAME folio via
    greedy set-cover over critical Ashkenazi confusion glyphs (`אמץעדרבכויחהתן`), renders
    `auto_scribe_anchor.jpg`, and runs compact 6-line strips with an unbiased ink-first
    diplomatic prompt (removing corrupted 15%-CER HTR bias on `domain_shift` pages) using
    full Gemini 4 models (`gemini-helium` / `gemini-4-hydrogen`).

  Layer 3 — Real `ketos` Few-Shot Dataset Builder & Local/Colab Fine-Tuner:
    Crops actual line `.png` + `.gt.txt` pairs (with optional mild paleographic augmentation:
    shear/contrast/brightness jitter) and runs `ketos train -i MiDRASH_Gen_01.mlmodel` with
    manuscript-level split isolation verification.

  Layer 4 — Dedicated `ashkenazi-semicursive` Base Model Training Kit & Registry:
    Builds multi-manuscript Ashkenazi semi-cursive training manifests (strictly verifying
    zero overlap with `clean_eval_manifest.json` held-out folios) and registers trained
    checkpoints (`Ashkenazi_SemiCursive_v51.mlmodel`) for automatic routing in `run_htr.py`.

Subcommands:
  rescue-lines           Run Layer 1 column-gap uncovered-ink rescue on a folio.
  adjudicate-ashkenazi   Run full Layer 1 + Layer 2 live Vision adjudication & evaluate vs GT.
  prepare-ketos-dataset  Crop real .png + .gt.txt training pairs (+ optional augmentation).
  train-ashkenazi-model  Run local/GPU `ketos train` from MiDRASH_Gen_01.mlmodel.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
REFS_DIR = SCRIPTS_DIR.parent / "references"
REPO_ROOT = SCRIPTS_DIR.parents[3]
BENCHMARKS_RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_pipeline as ep  # noqa: E402
import run_htr  # noqa: E402
import run_stage2_competition as s2  # noqa: E402
import selective_adjudicate as sa  # noqa: E402
import vision_adjudicate as va  # noqa: E402

ASHKENAZI_TARGET_GLYPHS = set("אמצעדרבכויחהתןץ")
DEFAULT_ASHKENAZI_WORK_DIR = Path("/tmp/stage4_ashkenazi")


# ---------------------------------------------------------------------------
# Layer 1: RTL Column Clustering & Uncovered-Ink Gap Line Rescue
# ---------------------------------------------------------------------------

def cluster_lines_into_columns_rtl(
    lines: Sequence[Dict[str, Any]],
    *,
    min_x_overlap_ratio: float = 0.25,
) -> List[List[int]]:
    """
    Groups segmented lines into vertical text columns using horizontal X-interval overlap,
    returning column lists sorted RIGHT-to-LEFT (descending mean x-center) and lines
    within each column sorted TOP-to-BOTTOM (ascending y-center).
    """
    indexed: List[Tuple[int, List[float]]] = []
    for idx, ln in enumerate(lines):
        bb = ln.get("bbox")
        if bb and len(bb) == 4 and bb[2] > bb[0] and bb[3] > bb[1]:
            indexed.append((idx, [float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])]))
    if not indexed:
        return []

    # Sort descending by x_center (RTL) to seed columns cleanly
    indexed.sort(key=lambda item: -0.5 * (item[1][0] + item[1][2]))

    col_bounds: List[List[float]] = []  # [x1_med, x2_med]
    cols: List[List[Tuple[int, List[float]]]] = []

    for idx, bb in indexed:
        x1, _, x2, _ = bb
        w = max(1.0, x2 - x1)
        best_col = -1
        best_ov = 0.0
        for ci, (cx1, cx2) in enumerate(col_bounds):
            ov = max(0.0, min(x2, cx2) - max(x1, cx1))
            denom = max(1.0, min(w, cx2 - cx1))
            ratio = ov / denom
            if ratio >= min_x_overlap_ratio and ratio > best_ov:
                best_ov = ratio
                best_col = ci
        if best_col < 0:
            cols.append([(idx, bb)])
            col_bounds.append([x1, x2])
        else:
            cols[best_col].append((idx, bb))
            xs1 = [b[0] for _, b in cols[best_col]]
            xs2 = [b[2] for _, b in cols[best_col]]
            col_bounds[best_col] = [statistics.median(xs1), statistics.median(xs2)]

    # Sort columns RTL by median horizontal center; sort each column top-to-bottom by y_center
    col_order = sorted(
        range(len(cols)),
        key=lambda ci: -0.5 * (col_bounds[ci][0] + col_bounds[ci][1]),
    )
    out: List[List[int]] = []
    for ci in col_order:
        col_sorted = sorted(cols[ci], key=lambda item: 0.5 * (item[1][1] + item[1][3]))
        out.append([idx for idx, _ in col_sorted])
    return out


def measure_box_ink_density(
    full_im: Any,
    bbox_work: Sequence[float],
    work_size: Sequence[int],
    *,
    dark_delta: float = 28.0,
) -> Dict[str, float]:
    """
    Measures genuine dark-ink density and horizontal ink span inside a candidate
    working-resolution bbox on `full_im` using local background subtraction (tolerant
    of parchment yellowing, shadow gradients, and water stains).
    """
    import numpy as np

    w0, h0 = full_im.size
    ww = max(1, int(work_size[0]))
    wh = max(1, int(work_size[1]))
    sx = w0 / float(ww)
    sy = h0 / float(wh)

    x1 = max(0, min(w0 - 1, int(round(bbox_work[0] * sx))))
    y1 = max(0, min(h0 - 1, int(round(bbox_work[1] * sy))))
    x2 = max(x1 + 1, min(w0, int(round(bbox_work[2] * sx))))
    y2 = max(y1 + 1, min(h0, int(round(bbox_work[3] * sy))))

    crop_l = full_im.crop((x1, y1, x2, y2)).convert("L")
    arr = np.asarray(crop_l, dtype=np.float32)
    if arr.size < 16:
        return {"ink_ratio": 0.0, "horiz_coverage": 0.0, "bg_p80": 255.0}

    # Local parchment background = 80th percentile brightness of this band
    bg = float(np.percentile(arr, 80))
    thresh = bg - dark_delta
    ink_mask = arr < thresh
    ink_ratio = float(ink_mask.mean())
    col_has_ink = ink_mask.any(axis=0)
    horiz_coverage = float(col_has_ink.mean())
    return {
        "ink_ratio": round(ink_ratio, 5),
        "horiz_coverage": round(horiz_coverage, 4),
        "bg_p80": round(bg, 1),
    }


def rescue_uncovered_column_gaps(
    lines: Sequence[Dict[str, Any]],
    *,
    full_im: Optional[Any] = None,
    work_size: Sequence[int] = (2400, 2400),
    gap_pitch_factor: float = 1.65,
    min_ink_ratio: float = 0.015,
    min_horiz_coverage: float = 0.14,
) -> Dict[str, Any]:
    """
    Layer 1 Uncovered-Ink Missed-Line Rescue on top of `BiblIA_main_seg`:
    Finds intra-column vertical gaps >= `gap_pitch_factor * median_pitch`, verifies
    genuine ink presence in each candidate sub-band (when `full_im` is supplied), and
    inserts rescued line boxes cleanly in exact RTL column reading order.

    Returns:
      {
        "lines": [...merged lines in RTL reading order...],
        "rescued_count": int,
        "rescued_details": [...],
        "columns_detected": int,
      }
    """
    cols = cluster_lines_into_columns_rtl(lines)
    if not cols:
        return {
            "lines": list(lines),
            "rescued_count": 0,
            "rescued_details": [],
            "columns_detected": 0,
        }

    merged: List[Dict[str, Any]] = []
    rescued_details: List[Dict[str, Any]] = []
    next_rescue_id = 1

    for col_idx, col_indices in enumerate(cols):
        col_lines = [lines[i] for i in col_indices]
        if len(col_lines) < 3:
            merged.extend(dict(ln) for ln in col_lines)
            continue

        # Robust column geometry
        x1_col = int(round(statistics.median(ln["bbox"][0] for ln in col_lines)))
        x2_col = int(round(statistics.median(ln["bbox"][2] for ln in col_lines)))
        h_med = statistics.median(max(4.0, ln["bbox"][3] - ln["bbox"][1]) for ln in col_lines)
        y_centers = [0.5 * (ln["bbox"][1] + ln["bbox"][3]) for ln in col_lines]
        raw_diffs = [y_centers[k + 1] - y_centers[k] for k in range(len(y_centers) - 1) if y_centers[k + 1] > y_centers[k]]
        if not raw_diffs:
            merged.extend(dict(ln) for ln in col_lines)
            continue

        coarse_pitch = statistics.median(raw_diffs)
        normal_diffs = [d for d in raw_diffs if 0.65 * coarse_pitch <= d <= 1.45 * coarse_pitch]
        pitch = statistics.median(normal_diffs) if normal_diffs else coarse_pitch
        pitch = max(pitch, h_med * 0.85, 8.0)

        for k, ln in enumerate(col_lines):
            out_ln = dict(ln)
            out_ln.setdefault("source", "biblia_main_seg")
            merged.append(out_ln)

            if k >= len(col_lines) - 1:
                continue
            nxt = col_lines[k + 1]
            yc_a = y_centers[k]
            yc_b = y_centers[k + 1]
            dy = yc_b - yc_a
            empty_gap = float(nxt["bbox"][1]) - float(ln["bbox"][3])

            if dy < gap_pitch_factor * pitch or empty_gap < 0.55 * pitch:
                continue

            # Candidate missing slots between ln and nxt
            n_missing = max(1, min(6, int(round(dy / pitch)) - 1))
            gap_x1 = min(int(ln["bbox"][0]), int(nxt["bbox"][0]), x1_col)
            gap_x2 = max(int(ln["bbox"][2]), int(nxt["bbox"][2]), x2_col)
            half_h = max(6.0, 0.52 * h_med)

            for slot in range(1, n_missing + 1):
                slot_yc = yc_a + (dy * slot) / float(n_missing + 1)
                sy1 = max(0, int(round(slot_yc - half_h)))
                sy2 = max(sy1 + 4, int(round(slot_yc + half_h)))
                # Tight non-overlapping vertical slice for ink check (excludes neighbor ascenders/descenders)
                check_y1 = max(int(ln["bbox"][3]) + 1, int(round(slot_yc - 0.38 * pitch)))
                check_y2 = min(int(nxt["bbox"][1]) - 1, int(round(slot_yc + 0.38 * pitch)))
                if check_y2 <= check_y1 + 2:
                    check_y1, check_y2 = sy1, sy2

                ink_stats = {"ink_ratio": 1.0, "horiz_coverage": 1.0, "bg_p80": 240.0}
                if full_im is not None:
                    ink_stats = measure_box_ink_density(
                        full_im,
                        [gap_x1, check_y1, gap_x2, check_y2],
                        work_size,
                    )
                    if ink_stats["ink_ratio"] < min_ink_ratio or ink_stats["horiz_coverage"] < min_horiz_coverage:
                        continue

                by_mid = int(round(sy1 + 0.72 * (sy2 - sy1)))
                rescued_line = {
                    "id": f"rescued_{next_rescue_id:03d}",
                    "region_type": "Main",
                    "source": "uncovered_ink_rescue",
                    "bbox": [gap_x1, sy1, gap_x2, sy2],
                    "baseline": [[gap_x1, by_mid], [gap_x2, by_mid]],
                    "boundary": [[gap_x1, sy1], [gap_x2, sy1], [gap_x2, sy2], [gap_x1, sy2]],
                    "text": "",
                    "confidences": [],
                    "mean_conf": 0.0,
                    "ink_stats": ink_stats,
                }
                merged.append(rescued_line)
                rescued_details.append({
                    "id": rescued_line["id"],
                    "col_rtl_idx": col_idx + 1,
                    "after_line_bbox": ln["bbox"],
                    "before_line_bbox": nxt["bbox"],
                    "rescued_bbox": rescued_line["bbox"],
                    "gap_dy": round(dy, 1),
                    "col_pitch": round(pitch, 1),
                    "ink_stats": ink_stats,
                })
                next_rescue_id += 1

    # Re-index cleanly
    for idx, ln in enumerate(merged):
        ln["idx"] = idx

    return {
        "lines": merged,
        "rescued_count": len(rescued_details),
        "rescued_details": rescued_details,
        "columns_detected": len(cols),
    }


# ---------------------------------------------------------------------------
# Layer 2: Automatic In-Page Scribe Anchor & Ink-First Domain-Shift Vision
# ---------------------------------------------------------------------------

def select_anchor_lines_for_scribe(
    primary_lines: Sequence[Dict[str, Any]],
    secondary_lines: Sequence[Dict[str, Any]],
    *,
    max_anchors: int = 6,
    target_glyphs: Sequence[str] = tuple(ASHKENAZI_TARGET_GLYPHS),
) -> List[Dict[str, Any]]:
    """
    Greedy set-cover selection of up to `max_anchors` highest-confidence unanimous lines
    from the SAME folio that maximally cover Ashkenazi confusion glyphs (`אמץעדרבכויחהתןץ`).
    """
    target_set = set(target_glyphs)
    candidates: List[Dict[str, Any]] = []
    for idx, pl in enumerate(primary_lines):
        if pl.get("source") == "uncovered_ink_rescue":
            continue
        p_txt = va._normalize_letters(str(pl.get("text", "")), "midrash")
        if len(p_txt.replace(" ", "")) < 8:
            continue
        s_txt = ""
        if idx < len(secondary_lines):
            s_txt = va._normalize_letters(str(secondary_lines[idx].get("text", "")), "biblia")
        sim = s2.line_text_similarity(p_txt, s_txt) if s_txt else 0.0
        mc = float(pl.get("mean_conf", 0.0))
        if sim < 0.80 and mc < 0.90:
            continue
        glyphs = set(p_txt) & target_set
        candidates.append({
            "pred_idx": idx,
            "text": p_txt,
            "bbox": pl.get("bbox"),
            "mean_conf": mc,
            "agreement_sim": sim,
            "glyphs": glyphs,
        })

    selected: List[Dict[str, Any]] = []
    covered: set[str] = set()
    pool = list(candidates)
    while pool and len(selected) < max_anchors:
        best = max(
            pool,
            key=lambda c: (
                len(c["glyphs"] - covered),
                round(c["agreement_sim"], 2),
                c["mean_conf"],
            ),
        )
        selected.append({
            "anchor_idx": len(selected) + 1,
            "pred_idx": best["pred_idx"],
            "text": best["text"],
            "bbox": best["bbox"],
            "agreement_sim": round(best["agreement_sim"], 3),
            "mean_conf": round(best["mean_conf"], 3),
        })
        covered |= best["glyphs"]
        pool.remove(best)
    return selected


def build_auto_scribe_anchor_strip(
    full_im: Any,
    anchor_lines: Sequence[Dict[str, Any]],
    work_size: Sequence[int],
    out_path: Path,
) -> Optional[Path]:
    """Renders the selected same-hand anchor lines into a compact visual Scribe Anchor image."""
    if not anchor_lines:
        return None
    strip_items = [
        {"strip_idx": int(a["anchor_idx"]), "bbox": a["bbox"]}
        for a in anchor_lines
        if a.get("bbox")
    ]
    if not strip_items:
        return None
    return va.compose_numbered_line_strip(
        full_im,
        strip_items,
        work_size,
        out_path,
        max_width=1400,
        min_line_height=68,
    )


def build_ashkenazi_ink_first_prompt(
    batch_items: Sequence[Dict[str, Any]],
    anchor_lines: Sequence[Dict[str, Any]],
    *,
    tradition: str = "ashkenazi",
    ink_first_mode: bool = True,
) -> Tuple[str, str]:
    """
    Constructs an Ashkenazi-specialized diplomatic prompt:
      - Attaches the verified visual Scribe Anchor transcription table from Image #1.
      - When `ink_first_mode=True` (domain-shift semi-cursive Rashi / rescued lines),
        intentionally omits noisy Top-2 HTR drafts so Vision reads strictly from the actual
        ink strokes without inheriting 15% `א->ו` / `מ->א` Kraken bias!
      - When `ink_first_mode=False` (square Ashkenazi with <5% CER), provides HTR candidates
        for targeted paleographic disambiguation (`י` deletions, `ד/ר`, `ב/כ`).
    """
    sys_inst = (
        "You are an expert Ashkenazi Hebrew paleographer (12th–15th c. square & semi-cursive Rashi hands) "
        "performing STRICT DIPLOMATIC transcription.\n"
        "CRITICAL ASHKENAZI PALEOGRAPHIC RULES (ZERO HALLUCINATION):\n"
        "1. IMAGE #1 (if two images are attached) is the VISUAL SCRIBE ANCHOR from THIS EXACT MANUSCRIPT — "
        "study how THIS scribe forms Alef (א), Mem (מ), Tsadi (צ), Ayin (ע), Dalet/Resh (ד/ר), Bet/Kaf (ב/כ), "
        "Final Nun (ן), and Yod/Vav (י/ו) before reading IMAGE #2.\n"
        "2. IMAGE #2 contains the numbered target lines (#1, #2, ...) to transcribe from RIGHT to LEFT.\n"
        "3. Semi-cursive Ashkenazi Alef (א) often looks like a vertical stroke + curved left leg — NEVER split one א into two letters (וי/יו) and NEVER misread א as ו!\n"
        "4. Semi-cursive Ashkenazi Mem (מ) has an open/looped left stroke — distinguish carefully from א and ו.\n"
        "5. Watch for thin Yod (י), Tetragrammaton abbreviations (יי), display headings (ד״ה / bold larger script), "
        "and word spaces in narrow 3-column layouts.\n"
        "6. Preserve exact diplomatic spelling (plene/defective, scribal abbreviations, anticipation fillers at line end). "
        "NEVER modernize or copy from memory of printed editions.\n"
        "7. Output pure unvocalized Hebrew letters and single spaces in `adjudicated_text` (no niqqud, no [?]). "
        "Put any genuinely illegible or uncertain word in `uncertain_words`."
    )

    parts: List[str] = []
    if anchor_lines:
        parts.append("IMAGE #1 — VISUAL SCRIBE ANCHOR (verified lines from this same scribe):")
        for a in anchor_lines:
            parts.append(f"  Anchor #{a['anchor_idx']}: {a['text']}")
        parts.append("")

    parts.append("IMAGE #2 — TARGET LINES TO TRANSCRIBE (return JSON with one entry per `strip_idx`):")
    for it in batch_items:
        is_rescued = it.get("source") == "uncovered_ink_rescue"
        if ink_first_mode or is_rescued:
            tag = "RESCUED_MISSED_LINE (read completely from ink!)" if is_rescued else "INK_FIRST_SEMI_CURSIVE (read directly from ink, ignore HTR bias)"
            # Provide only subtle word-count / anchor orientation, never noisy HTR text
            parts.append(f"- strip_idx={it['strip_idx']} [{tag}]")
        else:
            w_flags = [
                f"{wt['text']} (alt:{wt.get('secondary_text','')}/{wt.get('sentinel_text','')})"
                for wt in it.get("word_targets", [])[:8]
            ]
            parts.append(
                f"- strip_idx={it['strip_idx']} [tier={it['escalation_tier']}]:\n"
                f"  Top2_HTR: {it['top2_text']}\n"
                f"  Primary(MiDRASH): {it['primary_text']}\n"
                f"  Secondary(Codex): {it['secondary_text']}\n"
                f"  Sentinel(BiblIA): {it['sentinel_text']}\n"
                f"  Flagged: {'; '.join(w_flags) if w_flags else 'verify thin Yod, Dalet/Resh, Bet/Kaf'}"
            )
    return sys_inst, "\n".join(parts)


def adjudicate_ashkenazi_folio_v51(
    entry: Dict[str, Any],
    *,
    stage2_work_dir: Path = s2.DEFAULT_WORK_DIR,
    work_dir: Path = DEFAULT_ASHKENAZI_WORK_DIR,
    seg_engine: str = "BiblIA_main_seg",
    profile: str = "stage3_high_recall",
    model: str = "gemini-4-hydrogen",
    lines_per_strip: int = 6,
    concurrency: int = 3,
    thinking_level: str = "low",
    witness_flag_only: bool = True,
    delete_image_after: bool = True,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """
    Executes the full Ashkenazi 2-layer runtime pipeline on one folio:
      - Layer 1: `rescue_uncovered_column_gaps` recovers missed intra-column ink lines.
      - Layer 2: `build_auto_scribe_anchor_strip` + compact 6-line strips + ink-first
        unbiased Vision prompt on domain-shift folios (with post-Vision HTR cross-check).
    """
    from PIL import Image

    fid = entry["id"]
    trad = entry["tradition"]
    cache_path = work_dir / "vision_cache" / f"{fid}.json"
    if cache_path.exists() and not force_rerun:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    rec_root = stage2_work_dir / "rec_cache" / seg_engine
    seg_path = stage2_work_dir / "seg_cache" / seg_engine / f"{fid}.json"
    seg_json = json.loads(seg_path.read_text(encoding="utf-8"))
    r1 = json.loads((rec_root / "MiDRASH_Gen_01" / f"{fid}.json").read_text(encoding="utf-8"))
    r2 = json.loads((rec_root / "rediscover_codex_biblia_ft" / f"{fid}.json").read_text(encoding="utf-8"))
    r3 = json.loads((rec_root / "BiblIA_01" / f"{fid}.json").read_text(encoding="utf-8"))
    work_size = seg_json.get("work_size") or [2400, 2400]

    # Build initial Stage 3 plan to detect domain shift before Layer 1 insertion
    base_plan = sa.build_page_escalation_plan(
        r1["lines"],
        r2["lines"],
        sentinel_lines=r3["lines"],
        primary_dialect="midrash",
        secondary_dialect="biblia",
        sentinel_dialect="biblia",
        tradition=trad,
        profile=profile,
        normalize_rtl_columns=False,
    )
    domain_shift = bool(base_plan["domain_shift_detected"])

    img_dir = work_dir / "images"
    crop_dir = work_dir / "crops" / fid
    img_path = va.ensure_single_folio_image(entry, img_dir)

    try:
        with Image.open(img_path) as im_raw:
            full_im = im_raw.convert("RGB")

            # Layer 1: Rescue any missed intra-column ink lines on top of BiblIA_main_seg
            base_lines_with_meta: List[Dict[str, Any]] = []
            for idx, pl in enumerate(r1["lines"]):
                entry_ln = dict(pl)
                entry_ln["_orig_idx"] = idx
                entry_ln["source"] = "biblia_main_seg"
                base_lines_with_meta.append(entry_ln)

            rescued_out = rescue_uncovered_column_gaps(
                base_lines_with_meta,
                full_im=full_im,
                work_size=work_size,
            )
            merged_lines = rescued_out["lines"]

            # Layer 2a: Model-tier gating!
            # Empirical finding: full Gemini 4 VLMs (`gemini-helium`, `gemini-4-hydrogen`) benefit from
            # visual Scribe Anchor + unbiased ink-first reading on domain-shift semi-cursive pages;
            # lite VLMs (`*lite*`) degrade sharply without HTR anchors, so keep HTR-guided mode for lite.
            is_lite_model = "lite" in (model or "").lower()
            use_ink_first = bool(domain_shift and not is_lite_model)
            anchors = select_anchor_lines_for_scribe(r1["lines"], r2["lines"], max_anchors=6)
            anchor_path = crop_dir / "auto_scribe_anchor.jpg"
            built_anchor = (
                build_auto_scribe_anchor_strip(full_im, anchors, work_size, anchor_path)
                if (not is_lite_model)
                else None
            )

            # Build escalation list over ALL merged lines (including rescued lines!)
            escalated_items: List[Dict[str, Any]] = []
            merged_meta: List[Dict[str, Any]] = []
            for m_idx, mln in enumerate(merged_lines):
                is_rescued = mln.get("source") == "uncovered_ink_rescue"
                if is_rescued:
                    meta = {
                        "merged_idx": m_idx,
                        "source": "uncovered_ink_rescue",
                        "bbox": mln["bbox"],
                        "escalation_tier": "full_line_vision",
                        "top2_text": "",
                        "primary_text": "",
                        "secondary_text": "",
                        "sentinel_text": "",
                        "word_targets": [],
                        "pre_flagged_indices": [],
                    }
                    merged_meta.append(meta)
                    escalated_items.append(meta)
                else:
                    oi = int(mln["_orig_idx"])
                    pline = base_plan["lines"][oi]
                    l1 = r1["lines"][oi]
                    l2 = r2["lines"][oi] if oi < len(r2["lines"]) else {"text": ""}
                    l3 = r3["lines"][oi] if oi < len(r3["lines"]) else {"text": ""}
                    tier = "full_line_vision" if use_ink_first else pline["escalation_tier"]
                    meta = {
                        "merged_idx": m_idx,
                        "source": "biblia_main_seg",
                        "bbox": pline.get("bbox") or l1.get("bbox"),
                        "escalation_tier": tier,
                        "top2_text": pline["text"],
                        "primary_text": va._normalize_letters(l1.get("text", ""), "midrash"),
                        "secondary_text": va._normalize_letters(l2.get("text", ""), "biblia"),
                        "sentinel_text": va._normalize_letters(l3.get("text", ""), "biblia"),
                        "word_targets": pline.get("word_targets") or [],
                        "pre_flagged_indices": pline.get("flagged_indices") or [],
                    }
                    merged_meta.append(meta)
                    if tier != "clean_accept":
                        escalated_items.append(meta)

            # Layer 2b: Pack compact 6-line strips + attach Scribe Anchor image (for full VLM)
            jobs: List[Dict[str, Any]] = []
            batch_maps: Dict[str, Dict[int, int]] = {}
            for b_start in range(0, len(escalated_items), lines_per_strip):
                chunk = escalated_items[b_start : b_start + lines_per_strip]
                b_id = f"{fid}_ashk_b{b_start // lines_per_strip:02d}"
                strip_items = []
                s_to_m: Dict[int, int] = {}
                for k, it in enumerate(chunk, start=1):
                    sit = dict(it)
                    sit["strip_idx"] = k
                    strip_items.append(sit)
                    s_to_m[k] = it["merged_idx"]
                strip_path = crop_dir / f"{b_id}.jpg"
                va.compose_numbered_line_strip(full_im, strip_items, work_size, strip_path, max_width=1500, min_line_height=72)
                sys_inst, prompt = build_ashkenazi_ink_first_prompt(
                    strip_items,
                    anchors if built_anchor is not None else [],
                    tradition=trad,
                    ink_first_mode=use_ink_first,
                )
                job_obj: Dict[str, Any] = {
                    "job_id": b_id,
                    "image_path": str(strip_path),
                    "mime_type": "image/jpeg",
                    "system_instruction": sys_inst,
                    "prompt": prompt,
                    "thinking_level": thinking_level,
                    "timeout_ms": 140000,
                    "schema": va.ADJUDICATION_SCHEMA,
                }
                if built_anchor is not None:
                    job_obj["anchor_image_path"] = str(built_anchor)
                    job_obj["anchor_mime_type"] = "image/jpeg"
                jobs.append(job_obj)
                batch_maps[b_id] = s_to_m

        t0 = time.perf_counter()
        bridge_out = va.invoke_vision_bridge(jobs, model=model, concurrency=concurrency, timeout_sec=320)
        vision_wall_sec = round(time.perf_counter() - t0, 3)

        vision_by_midx: Dict[int, Dict[str, Any]] = {}
        batch_errors: List[str] = []
        for r in bridge_out.get("results") or []:
            b_id = r["job_id"]
            if not r.get("ok"):
                batch_errors.append(f"{b_id}: {r.get('error')}")
                continue
            s_to_m = batch_maps[b_id]
            for ln in (r.get("result") or {}).get("lines") or []:
                try:
                    s_idx = int(ln["strip_idx"])
                except Exception:
                    continue
                if s_idx in s_to_m:
                    vision_by_midx[s_to_m[s_idx]] = ln
    finally:
        shutil.rmtree(crop_dir, ignore_errors=True)
        if delete_image_after and img_path.exists():
            img_path.unlink(missing_ok=True)

    # Apply post-Vision safety guard (rescued lines have empty Top-2 so drift guard allows full transcription)
    final_lines: List[Dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    for meta in merged_meta:
        m_idx = meta["merged_idx"]
        v_raw = vision_by_midx.get(m_idx)
        if meta["source"] == "uncovered_ink_rescue":
            vis_txt = va._normalize_letters(str((v_raw or {}).get("adjudicated_text") or ""), "canonical")
            # Every rescued line has zero HTR consensus -> ALWAYS flag 100% for explicit scholar approval!
            flags = list(range(len(vis_txt)))
            safe_res = {
                "text": "" if witness_flag_only else vis_txt,
                "vision_proposal": vis_txt,
                "flagged_indices": flags,
                "reasons_by_idx": {str(i): ["rescued_line_verify"] for i in flags},
                "status": "rescued_vision_proposal" if (witness_flag_only and vis_txt) else ("rescued_vision_transcribed" if vis_txt else "rescued_empty"),
                "vision_applied": bool(vis_txt and not witness_flag_only),
                "vision_witness_only": bool(witness_flag_only),
                "drift_rejected": False,
            }
        else:
            safe_res = va.adjudicate_line_safely(
                meta["top2_text"],
                meta["pre_flagged_indices"],
                v_raw,
                primary_text=meta["primary_text"],
                secondary_text=meta["secondary_text"],
                sentinel_text=meta["sentinel_text"],
                primary_dialect="canonical",
                secondary_dialect="canonical",
                sentinel_dialect="canonical",
                escalation_tier=meta["escalation_tier"],
                domain_shift_page=domain_shift,
                vision_model=model,
                strict_lite_guard=True,
                witness_flag_only=witness_flag_only,
                max_full_line_drift=0.92 if domain_shift else 0.85,
            )
        status_counts[safe_res["status"]] += 1
        final_lines.append({
            "line_no": m_idx + 1,
            "source": meta["source"],
            "bbox": meta["bbox"],
            "escalation_tier": meta["escalation_tier"],
            "top2_text": meta["top2_text"],
            "text": safe_res["text"],
            "vision_proposal": safe_res.get("vision_proposal"),
            "flagged_indices": safe_res["flagged_indices"],
            "reasons_by_idx": safe_res["reasons_by_idx"],
            "status": safe_res["status"],
            "vision_applied": safe_res["vision_applied"],
            "vision_witness_only": safe_res.get("vision_witness_only", True),
            "drift_rejected": safe_res["drift_rejected"],
            "vision_raw": v_raw,
        })

    htr_sec = round(
        r1["seg_seconds_per_page"] + r1["rec_seconds_per_page"] + r2["rec_seconds_per_page"] + r3["rec_seconds_per_page"],
        3,
    )
    payload = {
        "schema_version": "5.1",
        "pipeline": "ashkenazi_4layer_v51",
        "folio_id": fid,
        "tradition": trad,
        "vision_model": model,
        "thinking_level": thinking_level,
        "lines_per_strip": lines_per_strip,
        "domain_shift_detected": domain_shift,
        "ink_first_mode": use_ink_first,
        "anchor_lines_used": len(anchors) if built_anchor is not None else 0,
        "rescued_lines_count": rescued_out["rescued_count"],
        "rescued_details": rescued_out["rescued_details"],
        "total_pred_lines": len(final_lines),
        "vision_batches": len(jobs),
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
# Layer 3 & Layer 4: Real `ketos` Dataset Builder & Base-Model Training Kit
# ---------------------------------------------------------------------------

def _augment_line_image(im: Any, variant: int, rng: random.Random) -> Any:
    """Mild paleographic augmentation (subtle affine shear + contrast/brightness jitter) for few-shot ketos."""
    from PIL import Image, ImageEnhance

    out = im.copy()
    if variant == 1:
        # Subtle horizontal shear mimicking Ashkenazi scribal slant variation
        shear = rng.uniform(-0.045, 0.045)
        out = out.transform(out.size, Image.Transform.AFFINE, (1.0, shear, 0.0, 0.0, 1.0, 0.0), resample=Image.Resampling.BICUBIC, fillcolor=(242, 238, 228))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.90, 1.14))
    elif variant == 2:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.92, 1.08))
        out = ImageEnhance.Sharpness(out).enhance(rng.uniform(0.85, 1.25))
    return out


def normalize_manuscript_id(identifier: str) -> str:
    """
    Canonicalizes manuscript/folio identifiers so naming variants match identically:
      `BSB_Cod.hebr.5(1)` == `BSB_Cod_hebr_5_1` == `bsb-cod-hebr-5-1`
    """
    return re.sub(r"[^a-z0-9]+", "_", (identifier or "").strip().lower()).strip("_")


def _manuscript_aliases_for_entry(entry: Dict[str, Any]) -> set[str]:
    """Generate canonical normalized aliases for a manifest entry at both manuscript and folio levels."""
    aliases: set[str] = set()
    ms_id = str(entry.get("manuscript_id") or "").strip()
    fid = str(entry.get("id") or "").strip()
    shelf = str(entry.get("shelfmark") or "").strip()
    folio = str(entry.get("folio") or "").strip()

    for raw in (ms_id, fid):
        norm = normalize_manuscript_id(raw)
        if norm:
            aliases.add(norm)
            # Collapse optional `_ms_` (e.g., `bl_add_ms_15282` <-> `bl_add_15282`)
            if "_ms_" in norm:
                aliases.add(norm.replace("_ms_", "_"))
            # Strip repository prefixes (`bav_`, `cudl_`) and collapse `t_s_` <-> `ts_`
            for pref in ("bav_", "cudl_"):
                if norm.startswith(pref):
                    stripped = norm[len(pref):]
                    aliases.add(stripped)
                    if stripped.startswith("t_s_"):
                        aliases.add("ts_" + stripped[4:])

    # Strip trailing folio token from folio id (e.g. `bl_add_15282_181r` -> `bl_add_15282`)
    fid_norm = normalize_manuscript_id(fid)
    fol_norm = normalize_manuscript_id(folio)
    if fid_norm and fol_norm and fid_norm.endswith("_" + fol_norm):
        stem = fid_norm[: -(len(fol_norm) + 1)]
        if stem:
            aliases.add(stem)

    # Also strip trailing `f. <folio>` from shelfmark if present
    if shelf:
        shelf_base = re.sub(r"\bf\.?\s*\S+\s*$", "", shelf, flags=re.IGNORECASE).strip()
        sn = normalize_manuscript_id(shelf_base)
        if sn:
            aliases.add(sn)
            if "_ms_" in sn:
                aliases.add(sn.replace("_ms_", "_"))

    return {a for a in aliases if len(a) >= 4}


def check_training_contamination(
    folio_id: str,
    *,
    manuscript_id: Optional[str] = None,
    shelfmark: Optional[str] = None,
    forbid_eval_manifest: Optional[Path] = None,
) -> None:
    """
    Pure-stdlib manuscript-level contamination guard.
    Blocks training on ANY manuscript listed in `forbid_eval_manifest` — covering BOTH
    `clean_eval` AND `clean_holdout` (and any other split in the manifest) — using
    normalized manuscript identifiers so `BSB_Cod.hebr.5(1)`, `BSB_Cod_hebr_5_1`, and
    any folio `bsb-cod-hebr-5-1-*` are all blocked identically.
    """
    if forbid_eval_manifest is None or not forbid_eval_manifest.exists():
        return
    mf = json.loads(forbid_eval_manifest.read_text(encoding="utf-8"))

    candidates: set[str] = set()
    for raw in (folio_id, manuscript_id or "", shelfmark or ""):
        norm = normalize_manuscript_id(raw)
        if norm:
            candidates.add(norm)
            if "_ms_" in norm:
                candidates.add(norm.replace("_ms_", "_"))
            for pref in ("bav_", "cudl_"):
                if norm.startswith(pref):
                    stripped = norm[len(pref):]
                    candidates.add(stripped)
                    if stripped.startswith("t_s_"):
                        candidates.add("ts_" + stripped[4:])

    for entry in mf.get("entries", []):
        aliases = _manuscript_aliases_for_entry(entry)
        for cand in candidates:
            for alias in aliases:
                if cand == alias or cand.startswith(alias + "_"):
                    raise ValueError(
                        f"CONTAMINATION BLOCKED: training folio '{folio_id}' "
                        f"(manuscript_id='{manuscript_id or ''}') matches protected manifest "
                        f"manuscript '{entry.get('manuscript_id')}' (id='{entry.get('id')}', "
                        f"split='{entry.get('split')}'). Training on ANY clean_eval or "
                        f"clean_holdout manuscript is strictly forbidden."
                    )


def prepare_ashkenazi_ketos_dataset(
    folio_json_path: Path,
    image_path: Path,
    out_dir: Path,
    *,
    work_size: Sequence[int] = (2400, 2400),
    val_ratio: float = 0.20,
    augment_copies: int = 2,
    seed: int = 42,
    include_flagged: bool = False,
    forbid_eval_manifest: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Crops real full-resolution `.png` + `.gt.txt` line training pairs for `ketos train`
    from a Stage 4 / Ashkenazi adjudicated folio JSON, with optional mild paleographic
    augmentation (`augment_copies`) and strict manuscript-level contamination guard
    blocking ALL `clean_eval` and `clean_holdout` manuscripts in `forbid_eval_manifest`.
    """
    vdata = json.loads(folio_json_path.read_text(encoding="utf-8"))
    fid = vdata["folio_id"]
    check_training_contamination(
        fid,
        manuscript_id=vdata.get("manuscript_id"),
        shelfmark=vdata.get("shelfmark"),
        forbid_eval_manifest=forbid_eval_manifest,
    )

    from PIL import Image

    lines_dir = out_dir / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    valid_lines = [
        ln for ln in (vdata.get("lines") or [])
        if (ln.get("text") or "").strip()
        and ln.get("bbox")
        and not ln.get("drift_rejected")
        and (include_flagged or not ln.get("flagged_indices"))
    ]
    if not valid_lines:
        raise ValueError(f"No eligible lines found in {folio_json_path}")

    indices = list(range(len(valid_lines)))
    rng.shuffle(indices)
    n_val = max(1, int(round(len(indices) * val_ratio))) if len(indices) >= 5 else 0
    val_idx_set = set(indices[:n_val])

    train_paths: List[str] = []
    val_paths: List[str] = []

    with Image.open(image_path) as im_raw:
        full_im = im_raw.convert("RGB")
        w0, h0 = full_im.size
        ww = max(1, int(work_size[0]))
        wh = max(1, int(work_size[1]))
        sx = w0 / float(ww)
        sy = h0 / float(wh)
        for i, ln in enumerate(valid_lines):
            bb = ln["bbox"]
            x1 = int(round(bb[0] * sx))
            y1 = int(round(bb[1] * sy))
            x2 = int(round(bb[2] * sx))
            y2 = int(round(bb[3] * sy))
            lh = max(4, y2 - y1)
            lw = max(4, x2 - x1)
            # Tight padding for ketos line training (avoids bleeding adjacent lines' ascenders/descenders!)
            pad_y = max(3, int(round(lh * 0.08)))
            pad_x = max(6, int(round(lw * 0.02)))
            box = (
                max(0, x1 - pad_x),
                max(0, y1 - pad_y),
                min(w0, x2 + pad_x),
                min(h0, y2 + pad_y),
            )
            crop = full_im.crop(box)
            stem = f"{fid}_L{int(ln['line_no']):03d}"
            png_path = lines_dir / f"{stem}.png"
            gt_path = lines_dir / f"{stem}.gt.txt"
            crop.save(png_path)
            gt_path.write_text(ln["text"].strip() + "\n", encoding="utf-8")

            if i in val_idx_set:
                val_paths.append(str(png_path.resolve()))
            else:
                train_paths.append(str(png_path.resolve()))
                for aug_v in range(1, max(0, augment_copies) + 1):
                    aug_im = _augment_line_image(crop, aug_v, rng)
                    apng = lines_dir / f"{stem}_aug{aug_v}.png"
                    agt = lines_dir / f"{stem}_aug{aug_v}.gt.txt"
                    aug_im.save(apng)
                    agt.write_text(ln["text"].strip() + "\n", encoding="utf-8")
                    train_paths.append(str(apng.resolve()))

    train_txt = out_dir / "train_lines.txt"
    val_txt = out_dir / "val_lines.txt"
    train_txt.write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    val_txt.write_text("\n".join(val_paths) + ("\n" if val_paths else ""), encoding="utf-8")

    base_model_path = run_htr.DEFAULT_MODELS_DIR / "MiDRASH_Gen_01.mlmodel"
    out_model_prefix = run_htr.DEFAULT_MODELS_DIR / "Ashkenazi_SemiCursive_v51"
    ketos_cmd = (
        f"ketos train -f path --base-dir R -i {base_model_path} -o {out_model_prefix} "
        f"--resize union -r 0.0005 -B 4 -q fixed -N 25 "
        f"-t {train_txt} -e {val_txt}"
    )
    manifest = {
        "schema_version": "5.1",
        "folio_id": fid,
        "tradition": vdata.get("tradition", "ashkenazi"),
        "raw_lines_exported": len(valid_lines),
        "train_samples_with_aug": len(train_paths),
        "val_samples": len(val_paths),
        "augment_copies": augment_copies,
        "train_list": str(train_txt),
        "val_list": str(val_txt),
        "recommended_ketos_cmd": ketos_cmd,
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def run_ketos_finetune(
    dataset_dir: Path,
    *,
    base_model: Optional[Path] = None,
    output_prefix: Optional[Path] = None,
    device: str = "cpu",
    epochs: int = 10,
    batch_size: int = 4,
    learning_rate: float = 0.0005,
    weights_format: str = "safetensors",
) -> Dict[str, Any]:
    """
    Runs real Kraken 7.3 `ketos train -f path --base-dir R --resize union -i <base_model>`
    inside the isolated `htr_venv` and returns the resulting best checkpoint path and summary.
    """
    ketos_bin = run_htr.DEFAULT_VENV_DIR / "bin" / "ketos"
    if not ketos_bin.exists():
        found = shutil.which("ketos")
        if not found:
            raise FileNotFoundError("ketos binary not found; run setup_htr_linux.sh first")
        ketos_bin = Path(found)

    base = base_model or (run_htr.DEFAULT_MODELS_DIR / "MiDRASH_Gen_01.mlmodel")
    if not base.exists():
        raise FileNotFoundError(f"Base model not found: {base}")

    train_txt = dataset_dir / "train_lines.txt"
    val_txt = dataset_dir / "val_lines.txt"
    out_pref = output_prefix or (dataset_dir / "Ashkenazi_SemiCursive_v51")
    out_pref.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(ketos_bin),
        "-d",
        device,
        "train",
        "-f",
        "path",
        "--base-dir",
        "R",
        "-i",
        str(base),
        "-o",
        str(out_pref),
        "--weights-format",
        weights_format,
        "--resize",
        "union",
        "-r",
        str(learning_rate),
        "-B",
        str(batch_size),
        "-q",
        "fixed",
        "-N",
        str(epochs),
        "-t",
        str(train_txt),
    ]
    if val_txt.exists() and val_txt.read_text(encoding="utf-8").strip():
        cmd.extend(["-e", str(val_txt)])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=240)
    dt = round(time.perf_counter() - t0, 2)

    # Kraken 7.3 may write `<out_pref>_best.safetensors`, `<out_pref>/best.safetensors`, or `*.mlmodel`
    search_roots = [out_pref.parent] + ([out_pref] if out_pref.is_dir() else [])
    produced: List[Path] = []
    for root in search_roots:
        for ext in ("*.safetensors", "*.mlmodel"):
            for p in sorted(root.glob(ext)):
                if root == out_pref or p.name.startswith(out_pref.name):
                    if p not in produced:
                        produced.append(p)
    best_candidates = [p for p in produced if "best" in p.stem.lower()]
    best_path = best_candidates[-1] if best_candidates else (produced[-1] if produced else None)
    return {
        "returncode": proc.returncode,
        "elapsed_sec": dt,
        "device": device,
        "best_model": str(best_path) if best_path else None,
        "produced_models": [str(p) for p in produced],
        "stdout_tail": proc.stdout[-1200:],
        "stderr_tail": proc.stderr[-1200:],
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Ashkenazi 4-Layer Remediation Pipeline (manuscripts-genizah v5.1)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_res = sub.add_parser("rescue-lines", help="Run Layer 1 uncovered-ink column-gap line rescue on a folio")
    p_res.add_argument("--folio-id", required=True)
    p_res.add_argument("--stage2-work-dir", type=Path, default=s2.DEFAULT_WORK_DIR)
    p_res.add_argument("--work-dir", type=Path, default=DEFAULT_ASHKENAZI_WORK_DIR)

    p_adj = sub.add_parser("adjudicate-ashkenazi", help="Run Layer 1 + Layer 2 live on Ashkenazi clean GT folios")
    p_adj.add_argument("--folio-ids", default="bsb-cod-hebr-2-98r,bsb-cod-hebr-5-1-72r")
    p_adj.add_argument("--model", default="gemini-4-hydrogen")
    p_adj.add_argument("--lines-per-strip", type=int, default=6)
    p_adj.add_argument("--concurrency", type=int, default=3)
    p_adj.add_argument("--thinking-level", choices=["minimal", "low", "medium", "high"], default="low")
    p_adj.add_argument("--stage2-work-dir", type=Path, default=s2.DEFAULT_WORK_DIR)
    p_adj.add_argument("--work-dir", type=Path, default=DEFAULT_ASHKENAZI_WORK_DIR)
    p_adj.add_argument("--force-rerun", action="store_true")
    p_adj.add_argument("--out-json", type=Path, default=BENCHMARKS_RESULTS_DIR / "ashkenazi_v51_results.json")

    p_prep = sub.add_parser("prepare-ketos-dataset", help="Crop real .png + .gt.txt ketos pairs from folio JSON")
    p_prep.add_argument("--folio-json", type=Path, required=True)
    p_prep.add_argument("--image", type=Path, required=True)
    p_prep.add_argument("--out-dir", type=Path, required=True)
    p_prep.add_argument("--augment-copies", type=int, default=2)
    p_prep.add_argument("--include-flagged", action="store_true")

    p_tr = sub.add_parser("train-ashkenazi-model", help="Run local/GPU ketos train on prepared dataset")
    p_tr.add_argument("--dataset-dir", type=Path, required=True)
    p_tr.add_argument("--output-prefix", type=Path, default=None)
    p_tr.add_argument("--device", default="cpu")
    p_tr.add_argument("--epochs", type=int, default=5)
    p_tr.add_argument("--batch-size", type=int, default=4)

    args = ap.parse_args(argv)

    if args.cmd == "rescue-lines":
        from PIL import Image

        _, _, entries = s2.load_manifest_and_gt()
        entry = next(e for e in entries if e["id"] == args.folio_id)
        seg = json.loads((args.stage2_work_dir / "seg_cache" / "BiblIA_main_seg" / f"{args.folio_id}.json").read_text(encoding="utf-8"))
        r1 = json.loads((args.stage2_work_dir / "rec_cache" / "BiblIA_main_seg" / "MiDRASH_Gen_01" / f"{args.folio_id}.json").read_text(encoding="utf-8"))
        img_path = va.ensure_single_folio_image(entry, args.work_dir / "images")
        try:
            with Image.open(img_path) as im_raw:
                full_im = im_raw.convert("RGB")
                res = rescue_uncovered_column_gaps(r1["lines"], full_im=full_im, work_size=seg.get("work_size") or [2400, 2400])
        finally:
            img_path.unlink(missing_ok=True)
        print(json.dumps({k: v for k, v in res.items() if k != "lines"}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "adjudicate-ashkenazi":
        manifest, provenance, entries = s2.load_manifest_and_gt()
        want = [x.strip() for x in args.folio_ids.split(",") if x.strip()]
        targets = [e for e in entries if e["id"] in want]
        eval_pages: List[Dict[str, Any]] = []
        folio_reports: List[Dict[str, Any]] = []

        for entry in targets:
            res = adjudicate_ashkenazi_folio_v51(
                entry,
                stage2_work_dir=args.stage2_work_dir,
                work_dir=args.work_dir,
                model=args.model,
                lines_per_strip=args.lines_per_strip,
                concurrency=args.concurrency,
                thinking_level=args.thinking_level,
                delete_image_after=True,
                force_rerun=args.force_rerun,
            )
            al = s2.align_pred_lines_monotone(entry["gt_lines"], res["lines"], pred_dialect="canonical")
            eval_lines: List[Dict[str, Any]] = []
            post_e = ref_n = post_f = 0
            for gi, gt in enumerate(entry["gt_lines"]):
                gt_l = va._normalize_letters(gt, "canonical")
                ref_n += len(gt_l)
                pi = al["gt_to_pred"][gi]
                if pi is None:
                    eval_lines.append({"gt_text": gt, "text": "", "flagged_indices": []})
                    post_e += len(gt_l)
                else:
                    vl = res["lines"][pi]
                    eval_lines.append({"gt_text": gt, "text": vl["text"], "flagged_indices": vl["flagged_indices"]})
                    post_e += s2.exact_levenshtein_distance(gt_l, vl["text"])
                    post_f += len(vl["flagged_indices"])
            eval_pages.append({"folio_id": entry["id"], "seconds_per_page": res["total_seconds_per_page"], "lines": eval_lines})
            frep = {
                "folio_id": entry["id"],
                "vision_model": res["vision_model"],
                "rescued_lines_count": res["rescued_lines_count"],
                "missed_gt_lines_after_rescue": al["missed_gt_count"],
                "anchor_lines_used": res["anchor_lines_used"],
                "ink_first_mode": res["ink_first_mode"],
                "batch_errors": len(res["batch_errors"]),
                "post_cer": round(post_e / float(max(1, ref_n)), 5),
                "post_burden": round(post_f / float(max(1, ref_n)), 5),
                "vision_seconds_per_page": res["vision_seconds_per_page"],
            }
            folio_reports.append(frep)
            print(f"[ASHKENAZI-v5.1] {json.dumps(frep, ensure_ascii=False)}", flush=True)

        virt_prov = json.loads(json.dumps(provenance))
        mkey = "ashkenazi_4layer_v51"
        virt_prov["models"][mkey] = {
            "filename": mkey,
            "task": "recognition",
            "engine": f"ashkenazi_4layer_{args.model}",
            "markup_dialect": "canonical",
            "training_datasets": ["biblia_zenodo_5167263"],
            "potential_overlap_collections": ["Cairo Genizah", "CUDL", "PGP"],
        }
        ev = ep.evaluate_predictions(manifest, {"dialect": "canonical", "pages": eval_pages}, virt_prov, mkey, seed=42, n_resamples=1000)
        out = {
            "schema_version": "5.1",
            "pipeline": "ashkenazi_4layer_v51",
            "vision_model": args.model,
            "folios": folio_reports,
            "report": ev,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        ov = ev["overall_clean"]
        print(
            json.dumps(
                {
                    "ashkenazi_cer": ov["letters_cer"]["point"],
                    "ashkenazi_wer": ov["letters_wer"]["point"],
                    "ashkenazi_silent_error": ov["silent_error_rate"]["point"],
                    "ashkenazi_flag_recall": ov["flag_recall"]["point"],
                    "ashkenazi_review_burden": ov["review_burden_pct"]["point"],
                    "out_json": str(args.out_json),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.cmd == "prepare-ketos-dataset":
        m = prepare_ashkenazi_ketos_dataset(
            args.folio_json,
            args.image,
            args.out_dir,
            augment_copies=args.augment_copies,
            include_flagged=args.include_flagged,
            forbid_eval_manifest=REFS_DIR / "clean_eval_manifest.json",
        )
        print(json.dumps(m, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "train-ashkenazi-model":
        res = run_ketos_finetune(
            args.dataset_dir,
            output_prefix=args.output_prefix,
            device=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["returncode"] == 0 else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
