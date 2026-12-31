#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
selective_adjudicate.py — Stage 3 Asymmetric Multi-Engine Consensus & Selective Vision
Escalation Router for `manuscripts-genizah` v5.1.

Pure Python 3 stdlib — zero external ML dependencies required at routing time.

Architecture (empirically calibrated on Stage 2's 18 clean folios / 760 lines):
  1. Primary + Secondary Text Consensus (`MiDRASH_Gen_01` + `rediscover_codex_biblia_ft`):
     Produces the cleanest HTR text (`5.52%` clean CER) without letting weaker 3rd models
     degrade text accuracy.
  2. Asymmetric 3rd-Engine Sentinel (`BiblIA_01`) + Paleographic Structural Guards:
     Uses `BiblIA_01` ONLY as an error-detection sentinel (never overrides Top-2 text),
     combined with:
       - Confusion-pair / narrow-stroke stricter confidence gates (`ד/ר`, `ב/כ`, `ו/י`, `ה/ח/ת`,
         plus Ashkenazi semi-cursive `א/ו/ח/מ` guard);
       - Fused-word detector (unbroken tokens >= 10 Hebrew letters -> targets missing spaces);
       - Line-burst escalation (high disagreement ratio -> escalates full line strip to Vision).
  3. Compact Word-Level Vision Targets:
     Emits only the escalated tokens/lines for focused `word_quad_3x.png` + `Scribe Anchor` +
     `disambiguate_word.py` adjudication, leaving clean agreed text untouched.

Subcommands:
  select-targets     Build selective Vision escalation targets from primary + secondary [+ sentinel] HTR JSONs.
  benchmark-stage3   Evaluate Stage 3 escalation profiles against the 18 clean GT folios via `evaluate_pipeline.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
REFS_DIR = SCRIPTS_DIR.parent / "references"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_pipeline as ep  # noqa: E402
import run_stage2_competition as s2  # noqa: E402
import verify_htr_consensus as vhc  # noqa: E402

# High-risk paleographic characters observed in Stage 2 residual silent error analysis
CONFUSABLE_CHARS = set("דרבכויחההת")
ASHKENAZI_CONFUSABLE_CHARS = CONFUSABLE_CHARS | set("אמ")
NARROW_STROKE_CHARS = set("וי")

# Named Stage 3 escalation profiles (purely deterministic, calibrated on Stage 2 diagnostics)
ESCALATION_PROFILES: Dict[str, Dict[str, Any]] = {
    "stage2_top2_baseline": {
        "description": "Stage 2 baseline: Top-2 unanimity + flat tau=0.92 (no sentinel, no structural guards)",
        "tau_base": 0.92,
        "tau_confusable": 0.92,
        "tau_ashkenazi_extra": 0.92,
        "use_sentinel": False,
        "sentinel_min_conf": 1.01,
        "flag_fused_word_len": 999,
        "line_burst_ratio": 1.01,
        "expand_neighbor_on_disagree": False,
    },
    "stage3_balanced": {
        "description": "Balanced selective escalation: Top-2 text + high-conf BiblIA_01 sentinel + confusion-char & fused-word guards",
        "tau_base": 0.92,
        "tau_confusable": 0.96,
        "tau_ashkenazi_extra": 0.975,
        "use_sentinel": True,
        "sentinel_min_conf": 0.80,
        "flag_fused_word_len": 10,
        "line_burst_ratio": 0.35,
        "expand_neighbor_on_disagree": False,
    },
    "stage3_high_recall": {
        "description": "High-recall Vision gate: Top-2 text + BiblIA_01 sentinel (all disagreements) + strict confusion-char & burst guards",
        "tau_base": 0.94,
        "tau_confusable": 0.975,
        "tau_ashkenazi_extra": 0.99,
        "use_sentinel": True,
        "sentinel_min_conf": 0.0,
        "flag_fused_word_len": 9,
        "line_burst_ratio": 0.25,
        "expand_neighbor_on_disagree": True,
    },
    "stage3_zero_hallucination": {
        "description": "Strict zero-hallucination gate: aggressive sentinel + narrow-stroke/Ashkenazi guards + burst escalation targeting Silent Err <= 0.5%",
        "tau_base": 0.96,
        "tau_confusable": 0.988,
        "tau_ashkenazi_extra": 0.996,
        "use_sentinel": True,
        "sentinel_min_conf": 0.0,
        "flag_fused_word_len": 8,
        "line_burst_ratio": 0.18,
        "expand_neighbor_on_disagree": True,
    },
}


def asymmetric_consensus_gate(
    primary: Tuple[str, Sequence[float], str],
    secondary: Tuple[str, Sequence[float], str],
    *,
    sentinel: Optional[Tuple[str, Sequence[float], str]] = None,
    tradition: str = "",
    profile: str = "stage3_high_recall",
    custom_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Computes Top-2 consensus text (`primary` + `secondary`) and asymmetric multi-signal
    selective Vision escalation flags (`char_flags`, `word_targets`, `escalation_tier`).

    CRITICAL DESIGN INVARIANT:
      `sentinel` NEVER modifies the output `text` — it ONLY adds risk flags so weaker
      3rd models cannot degrade Top-2's 5.52% CER while dramatically boosting Flag Recall.
    """
    cfg = dict(ESCALATION_PROFILES[profile])
    if custom_cfg:
        cfg.update(custom_cfg)

    trad_l = (tradition or "").strip().lower()
    is_ashkenazi = trad_l.startswith("ashkenazi") or trad_l == "yiddish-mashait"

    p_letters, p_confs = s2.map_raw_confidences_to_letters(primary[0], primary[1], dialect=primary[2])
    s_letters, s_confs = s2.map_raw_confidences_to_letters(secondary[0], secondary[1], dialect=secondary[2])

    # 1. Text prediction strictly from Top-2 consensus (preserves Stage 2's best 5.52% CER)
    base_cons = s2.build_consensus_line(
        [primary, secondary],
        conf_threshold=float(cfg["tau_base"]),
        require_unanimity=True,
    )
    out_text = base_cons["text"]
    n = len(out_text)
    if n == 0:
        return {
            "text": "",
            "flagged_indices": [],
            "reasons_by_idx": {},
            "word_targets": [],
            "escalation_tier": "clean_accept",
            "disagreement_ratio": 0.0,
        }

    reasons_by_idx: Dict[int, List[str]] = defaultdict(list)

    # Align primary and secondary onto out_text to get per-position confidences and disagreement flags
    _, ops_p = ep.align_sequences(list(out_text), list(p_letters))
    c1_aligned = [0.5] * n
    p_match = [False] * n
    for op, oi, pi in ops_p:
        if oi is not None and pi is not None:
            c1_aligned[oi] = p_confs[pi]
            p_match[oi] = (op == "eq")
        elif oi is not None:
            c1_aligned[oi] = 0.0

    _, ops_s = ep.align_sequences(list(out_text), list(s_letters))
    c2_aligned = [0.5] * n
    s_match = [False] * n
    sec_ins_boundary = [False] * (n + 1)
    last_oi = -1
    for op, oi, si in ops_s:
        if oi is not None and si is not None:
            c2_aligned[oi] = s_confs[si]
            s_match[oi] = (op == "eq")
            last_oi = oi
        elif oi is not None:
            c2_aligned[oi] = 0.0
            last_oi = oi
        elif op == "ins":
            sec_ins_boundary[last_oi + 1] = True

    # Base Top-2 flags (disagreement + flat tau_base)
    top2_disagree_positions = 0
    for i in range(n):
        ch = out_text[i]
        c_min = min(c1_aligned[i], c2_aligned[i])
        disagreed = (not p_match[i]) or (not s_match[i]) or sec_ins_boundary[i] or sec_ins_boundary[i + 1]
        if disagreed:
            top2_disagree_positions += 1
            reasons_by_idx[i].append("top2_disagree")
        if c_min < float(cfg["tau_base"]):
            reasons_by_idx[i].append("low_conf")

        # Paleographic confusion-character stricter threshold
        if ch != " ":
            if is_ashkenazi and ch in ASHKENAZI_CONFUSABLE_CHARS:
                if c_min < float(cfg["tau_ashkenazi_extra"]):
                    reasons_by_idx[i].append("ashkenazi_confusable_conf")
            elif ch in CONFUSABLE_CHARS:
                if c_min < float(cfg["tau_confusable"]):
                    reasons_by_idx[i].append("confusable_char_conf")

    for fi in base_cons["flagged_indices"]:
        if 0 <= fi < n and not reasons_by_idx[fi]:
            reasons_by_idx[fi].append("top2_gate")

    # 2. Asymmetric 3rd-Engine Sentinel (`BiblIA_01`) — flagging ONLY!
    sentinel_text = ""
    if cfg.get("use_sentinel") and sentinel is not None:
        sent_letters, sent_confs = s2.map_raw_confidences_to_letters(sentinel[0], sentinel[1], dialect=sentinel[2])
        sentinel_text = sent_letters
        _, ops_m3 = ep.align_sequences(list(out_text), list(sent_letters))
        min_sc = float(cfg.get("sentinel_min_conf", 0.0))
        last_o3 = -1
        for op, oi, mi in ops_m3:
            if op == "eq":
                last_o3 = oi if oi is not None else last_o3
                continue
            if op == "sub" and oi is not None and mi is not None:
                sc = sent_confs[mi]
                if sc >= min_sc:
                    reasons_by_idx[oi].append("sentinel_sub")
                last_o3 = oi
            elif op == "del" and oi is not None:
                # Top-2 has a char that sentinel omitted (catches spurious `י`/`ו` insertions!)
                reasons_by_idx[oi].append("sentinel_del")
                last_o3 = oi
            elif op == "ins" and mi is not None:
                # Sentinel has an extra char (often a missing word-space `' '`!)
                sc = sent_confs[mi]
                is_space_split = (sent_letters[mi] == " ")
                if is_space_split or sc >= min_sc:
                    tag = "sentinel_space_split" if is_space_split else "sentinel_ins"
                    for nb in (last_o3, last_o3 + 1):
                        if 0 <= nb < n:
                            reasons_by_idx[nb].append(tag)

    # 3. Fused-word guard (catches missing spaces `' ' -> ∅`, Stage 2's #1 error!)
    max_word_len = int(cfg.get("flag_fused_word_len", 999))
    idx_cursor = 0
    for token in out_text.split(" "):
        t_start = idx_cursor
        t_end = t_start + len(token)
        if len(token) >= max_word_len:
            # Flag interior characters (where a missing word boundary can occur)
            for k in range(t_start + 2, max(t_start + 2, t_end - 1)):
                if 0 <= k < n:
                    reasons_by_idx[k].append("fused_word_guard")
        idx_cursor = t_end + 1

    # 4. Neighbor expansion around hard disagreements (captures adjacent deletions/insertions)
    if cfg.get("expand_neighbor_on_disagree"):
        hard_positions = [
            i for i, rlist in reasons_by_idx.items()
            if any(r in ("top2_disagree", "sentinel_sub", "sentinel_del", "sentinel_space_split") for r in rlist)
        ]
        for hp in hard_positions:
            for nb in (hp - 1, hp + 1):
                if 0 <= nb < n and not reasons_by_idx[nb]:
                    reasons_by_idx[nb].append("disagree_neighbor")

    # 5. Line-burst escalation (corrupted / hard semi-cursive lines escalate whole strip)
    disagreement_ratio = top2_disagree_positions / float(max(1, n))
    burst_triggered = disagreement_ratio >= float(cfg.get("line_burst_ratio", 1.01))
    if burst_triggered:
        for i in range(n):
            if not reasons_by_idx[i]:
                reasons_by_idx[i].append("line_burst_escalation")

    flagged_indices = sorted(i for i, rlist in reasons_by_idx.items() if rlist)

    # Build compact word-level Vision adjudication targets
    word_targets: List[Dict[str, Any]] = []
    sec_words = s_letters.split(" ") if s_letters else []
    sent_words = sentinel_text.split(" ") if sentinel_text else []
    fset = set(flagged_indices)
    cur = 0
    for w_idx, w_tok in enumerate(out_text.split(" ")):
        w_start = cur
        w_end = cur + len(w_tok)
        w_flagged = [k for k in range(w_start, w_end) if k in fset]
        if w_tok and w_flagged:
            w_reasons = sorted({r for k in w_flagged for r in reasons_by_idx[k]})
            sec_w = sec_words[w_idx] if w_idx < len(sec_words) else ""
            sent_w = sent_words[w_idx] if w_idx < len(sent_words) else ""
            paleo = vhc.detect_paleographic_confusion(w_tok, sec_w) if sec_w else None
            if not paleo and sent_w:
                paleo = vhc.detect_paleographic_confusion(w_tok, sent_w)
            word_targets.append({
                "word_idx": w_idx,
                "text": w_tok,
                "secondary_text": sec_w,
                "sentinel_text": sent_w,
                "char_span": [w_start, w_end],
                "flagged_char_count": len(w_flagged),
                "reasons": w_reasons,
                **({"paleographic_pair": paleo} if paleo else {}),
            })
        cur = w_end + 1

    if burst_triggered:
        tier = "full_line_vision"
    elif word_targets:
        tier = "word_quad_vision"
    else:
        tier = "clean_accept"

    return {
        "text": out_text,
        "flagged_indices": flagged_indices,
        "reasons_by_idx": {str(k): sorted(set(v)) for k, v in reasons_by_idx.items() if v},
        "word_targets": word_targets,
        "escalation_tier": tier,
        "disagreement_ratio": round(disagreement_ratio, 4),
    }


def rtl_column_reading_order_indices(
    lines: Sequence[Dict[str, Any]],
    *,
    min_x_overlap_ratio: float = 0.25,
) -> List[int]:
    """
    Pure-stdlib Layer 1 RTL column reading-order normalizer.
    Fixes segmenter out-of-order appends on multi-column Hebrew folios (e.g. Ashkenazi
    3-column Rashi commentary where `BiblIA_main_seg` appends 3 middle lines at the end).
    Preserves original order if fewer than 2 lines carry valid bounding boxes.
    """
    import statistics as _stats

    indexed: List[Tuple[int, List[float]]] = []
    no_bbox: List[int] = []
    for idx, ln in enumerate(lines):
        bb = ln.get("bbox")
        if bb and len(bb) == 4 and bb[2] > bb[0] and bb[3] > bb[1]:
            indexed.append((idx, [float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])]))
        else:
            no_bbox.append(idx)
    if len(indexed) < 2:
        return list(range(len(lines)))

    indexed.sort(key=lambda item: -0.5 * (item[1][0] + item[1][2]))
    col_bounds: List[List[float]] = []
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
            col_bounds[best_col] = [_stats.median(xs1), _stats.median(xs2)]

    col_order = sorted(
        range(len(cols)),
        key=lambda ci: -0.5 * (col_bounds[ci][0] + col_bounds[ci][1]),
    )
    perm: List[int] = []
    for ci in col_order:
        col_sorted = sorted(cols[ci], key=lambda item: 0.5 * (item[1][1] + item[1][3]))
        perm.extend(idx for idx, _ in col_sorted)
    perm.extend(no_bbox)
    return perm


def build_page_escalation_plan(
    primary_lines: Sequence[Dict[str, Any]],
    secondary_lines: Sequence[Dict[str, Any]],
    *,
    sentinel_lines: Optional[Sequence[Dict[str, Any]]] = None,
    primary_dialect: str = "midrash",
    secondary_dialect: str = "biblia",
    sentinel_dialect: str = "biblia",
    tradition: str = "",
    profile: str = "stage3_high_recall",
    normalize_rtl_columns: bool = True,
) -> Dict[str, Any]:
    """
    Applies `asymmetric_consensus_gate` line-by-line across a folio (in normalized RTL
    column reading order when bounding boxes are available) and produces a compact
    selective Vision escalation plan (`clean_accept` vs `word_quad_vision` vs `full_line_vision`).
    """
    perm = rtl_column_reading_order_indices(primary_lines) if normalize_rtl_columns else list(range(len(primary_lines)))
    out_lines: List[Dict[str, Any]] = []
    tier_counts: Counter[str] = Counter()
    total_words = 0
    escalated_words = 0
    total_chars = 0
    flagged_chars = 0

    for new_pos, idx in enumerate(perm):
        pl = primary_lines[idx]
        sl = secondary_lines[idx] if idx < len(secondary_lines) else {"text": "", "confidences": []}
        sent_tuple = None
        if sentinel_lines is not None and idx < len(sentinel_lines):
            ml = sentinel_lines[idx]
            sent_tuple = (str(ml.get("text", "")), ml.get("confidences") or [], sentinel_dialect)

        res = asymmetric_consensus_gate(
            (str(pl.get("text", "")), pl.get("confidences") or [], primary_dialect),
            (str(sl.get("text", "")), sl.get("confidences") or [], secondary_dialect),
            sentinel=sent_tuple,
            tradition=tradition,
            profile=profile,
        )
        tier_counts[res["escalation_tier"]] += 1
        line_words = [w for w in res["text"].split(" ") if w]
        total_words += len(line_words)
        escalated_words += len(res["word_targets"])
        total_chars += len(res["text"])
        flagged_chars += len(res["flagged_indices"])

        out_lines.append({
            "line_no": new_pos + 1,
            "orig_pred_idx": idx,
            "text": res["text"],
            "escalation_tier": res["escalation_tier"],
            "disagreement_ratio": res["disagreement_ratio"],
            "flagged_indices": res["flagged_indices"],
            "word_targets": res["word_targets"],
            "bbox": pl.get("bbox"),
        })

    word_esc_rate = round(escalated_words / float(max(1, total_words)), 4)
    full_line_ratio = tier_counts.get("full_line_vision", 0) / float(max(1, len(out_lines)))
    domain_shift = (word_esc_rate >= 0.60) or (full_line_ratio >= 0.30)
    page_action = (
        "escalate_full_page_vision_or_ketos_ft"
        if domain_shift
        else ("clean_accept" if escalated_words == 0 else "selective_word_quad_vision")
    )

    return {
        "profile": profile,
        "tradition": tradition or "auto",
        "rtl_reordered": perm != list(range(len(primary_lines))),
        "page_action": page_action,
        "domain_shift_detected": domain_shift,
        "full_line_escalation_ratio": round(full_line_ratio, 4),
        "total_lines": len(out_lines),
        "tier_counts": dict(tier_counts),
        "total_words": total_words,
        "escalated_words": escalated_words,
        "word_escalation_rate": word_esc_rate,
        "total_chars": total_chars,
        "flagged_chars": flagged_chars,
        "char_escalation_rate": round(flagged_chars / float(max(1, total_chars)), 4),
        "lines": out_lines,
    }


def benchmark_stage3_profiles(
    work_dir: Path = s2.DEFAULT_WORK_DIR,
    *,
    seg_engine: str = "BiblIA_main_seg",
    seed: int = 42,
    n_resamples: int = 1000,
    out_json: Optional[Path] = None,
    out_md: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Evaluates all Stage 3 selective escalation profiles against the 18 clean GT folios (760 lines)
    using `evaluate_pipeline.py` (95% bootstrap CI, B=1000, seed=42, zero contamination).
    """
    manifest, provenance, gt_entries = s2.load_manifest_and_gt()
    traditions = list(manifest["traditions"])
    rec_root = work_dir / "rec_cache" / seg_engine

    # Preload cached predictions in normalized RTL column reading order & monotone primary alignment
    folio_cache: List[Dict[str, Any]] = []
    for entry in gt_entries:
        fid = entry["id"]
        r1 = json.loads((rec_root / "MiDRASH_Gen_01" / f"{fid}.json").read_text(encoding="utf-8"))
        r2 = json.loads((rec_root / "rediscover_codex_biblia_ft" / f"{fid}.json").read_text(encoding="utf-8"))
        r3 = json.loads((rec_root / "BiblIA_01" / f"{fid}.json").read_text(encoding="utf-8"))
        perm = rtl_column_reading_order_indices(r1["lines"])
        r1_ord = dict(r1, lines=[r1["lines"][i] for i in perm])
        r2_ord = dict(r2, lines=[r2["lines"][i] if i < len(r2["lines"]) else {"text": "", "confidences": []} for i in perm])
        r3_ord = dict(r3, lines=[r3["lines"][i] if i < len(r3["lines"]) else {"text": "", "confidences": []} for i in perm])
        al = s2.align_pred_lines_monotone(entry["gt_lines"], r1_ord["lines"], pred_dialect="midrash")
        folio_cache.append({
            "entry": entry,
            "r1": r1_ord,
            "r2": r2_ord,
            "r3": r3_ord,
            "al": al,
        })

    virt_prov = json.loads(json.dumps(provenance))
    profile_results: Dict[str, Any] = {}

    for pname, pcfg in ESCALATION_PROFILES.items():
        virt_prov["models"][pname] = {
            "filename": pname,
            "task": "recognition",
            "engine": "stage3_asymmetric_consensus",
            "markup_dialect": "canonical",
            "training_datasets": ["biblia_zenodo_5167263"],
            "potential_overlap_collections": ["Cairo Genizah", "CUDL", "PGP"],
        }

        eval_pages: List[Dict[str, Any]] = []
        tier_totals: Counter[str] = Counter()
        total_words = 0
        esc_words = 0
        reason_totals: Counter[str] = Counter()

        for fc in folio_cache:
            entry = fc["entry"]
            fid = entry["id"]
            trad = entry["tradition"]
            r1, r2, r3, al = fc["r1"], fc["r2"], fc["r3"], fc["al"]
            seg_t = r1["seg_seconds_per_page"]
            rec_t = r1["rec_seconds_per_page"] + r2["rec_seconds_per_page"] + (
                r3["rec_seconds_per_page"] if pcfg["use_sentinel"] else 0.0
            )

            eval_lines: List[Dict[str, Any]] = []
            for gi, gt_txt in enumerate(entry["gt_lines"]):
                pi = al["gt_to_pred"][gi]
                if pi is None:
                    eval_lines.append({"gt_text": gt_txt, "text": "", "flagged_indices": []})
                    tier_totals["missed_gt_line"] += 1
                    continue
                l1 = r1["lines"][pi]
                l2 = r2["lines"][pi] if pi < len(r2["lines"]) else {"text": "", "confidences": []}
                l3 = r3["lines"][pi] if pi < len(r3["lines"]) else {"text": "", "confidences": []}
                res = asymmetric_consensus_gate(
                    (l1["text"], l1.get("confidences") or [], "midrash"),
                    (l2["text"], l2.get("confidences") or [], "biblia"),
                    sentinel=(l3["text"], l3.get("confidences") or [], "biblia") if pcfg["use_sentinel"] else None,
                    tradition=trad,
                    profile=pname,
                )
                tier_totals[res["escalation_tier"]] += 1
                total_words += len([w for w in res["text"].split(" ") if w])
                esc_words += len(res["word_targets"])
                for rlist in res["reasons_by_idx"].values():
                    for r in rlist:
                        reason_totals[r] += 1
                eval_lines.append({
                    "gt_text": gt_txt,
                    "text": res["text"],
                    "flagged_indices": res["flagged_indices"],
                })

            eval_pages.append({
                "folio_id": fid,
                "seconds_per_page": round(seg_t + rec_t, 3),
                "lines": eval_lines,
            })

        ev = ep.evaluate_predictions(
            manifest,
            {"dialect": "canonical", "pages": eval_pages},
            virt_prov,
            pname,
            seed=seed,
            n_resamples=n_resamples,
        )
        ov = ev["overall_clean"]
        # Analytical post-Vision sensitivity (clearly marked as analytical envelope, NOT empirical VLM run)
        pre_cer = ov["letters_cer"]["point"]
        pre_silent = ov["silent_error_rate"]["point"]
        pre_burden = ov["review_burden_pct"]["point"]
        caught_err = max(0.0, pre_cer - pre_silent)
        sensitivity = {}
        for v_acc in (0.85, 0.90, 0.95):
            # If Vision resolves `v_acc` of escalated tokens cleanly and leaves only uncertain/disagreeing
            # tokens (~25% of escalated tokens) for human review:
            est_post_cer = pre_silent + caught_err * (1.0 - v_acc)
            est_human_burden = pre_burden * (1.0 - v_acc * 0.75)
            sensitivity[f"vision_acc_{int(v_acc*100)}"] = {
                "projected_post_vision_cer": round(est_post_cer, 5),
                "projected_human_review_burden": round(est_human_burden, 4),
            }

        profile_results[pname] = {
            "config": pcfg,
            "report": ev,
            "escalation_stats": {
                "tier_counts": dict(tier_totals),
                "total_words": total_words,
                "escalated_words": esc_words,
                "word_escalation_rate": round(esc_words / float(max(1, total_words)), 4),
                "top_flag_reasons": dict(reason_totals.most_common(10)),
            },
            "analytical_post_vision_envelope": sensitivity,
        }

    summary = {
        "schema_version": "5.1",
        "stage": "stage3_selective_escalation_and_routing",
        "seg_engine": seg_engine,
        "primary_model": "MiDRASH_Gen_01",
        "secondary_model": "rediscover_codex_biblia_ft",
        "sentinel_model": "BiblIA_01",
        "clean_folios": len(gt_entries),
        "total_verified_gt_lines": sum(e["verified_gt_lines"] for e in gt_entries),
        "traditions": traditions,
        "seed": seed,
        "bootstrap_resamples": n_resamples,
        "profiles": profile_results,
    }

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_stage3_markdown(summary), encoding="utf-8")
    return summary


def _pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v * 100.0:.2f}%"


def _pct_ci(ci: Optional[Dict[str, Any]]) -> str:
    if not ci or ci.get("n_items", 0) == 0:
        return "—"
    return f"{ci['point']*100:.2f}% [{ci['ci_low']*100:.2f}–{ci['ci_high']*100:.2f}%]"


def render_stage3_markdown(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# דוח שלב ג׳: ניתוב אוטומטי v5.1 ושער הסלמה סלקטיבי משולב זקיף (`manuscripts-genizah` v5.1)")
    lines.append("")
    lines.append(
        f"- **מערך הערכה נקי:** {summary['clean_folios']} דפים נקיים ({summary['total_verified_gt_lines']} שורות ייחוס מאומתות, 0 זיהום)."
    )
    lines.append(
        f"- **ארכיטקטורה א-סימטרית:** טקסט מקונצנזוס Top-2 (`{summary['primary_model']}` + `{summary['secondary_model']}`) על סגמנטציית `{summary['seg_engine']}`; "
        f"זקיף שלישי (`{summary['sentinel_model']}`) + שומרי זוגות בלבול ומילים מחוברות משמשים **לדגלול והסלמה ל-Vision בלבד** (ללא פגיעה ב-CER של Top-2)."
    )
    lines.append(
        f"- **פרוטוקול מדידה:** `evaluate_pipeline.py` v5.1 (`B={summary['bootstrap_resamples']}`, `seed={summary['seed']}`)."
    )
    lines.append("")

    lines.append("## 1. השוואת פרופילי הסלמה (מדדים אמפיריים לפני קריאת Vision)")
    lines.append("")
    lines.append(
        "| פרופיל | Letters CER [95% CI] | Silent Error Rate [95% CI] | Flag Recall [95% CI] | "
        "Char Escalation (Burden) | Word Escalation | שורות נקיות (0 LLM) | זמן/עמוד |"
    )
    lines.append("| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |")
    for pname, pdata in summary["profiles"].items():
        ov = pdata["report"]["overall_clean"]
        est = pdata["escalation_stats"]
        clean_l = est["tier_counts"].get("clean_accept", 0)
        tim = ov["timing"]
        t_str = f"{tim['mean_seconds_per_page']:.2f}s" if tim.get("mean_seconds_per_page") is not None else "—"
        lines.append(
            f"| `{pname}` | {_pct_ci(ov['letters_cer'])} | {_pct_ci(ov['silent_error_rate'])} | "
            f"{_pct_ci(ov['flag_recall'])} | {_pct_ci(ov['review_burden_pct'])} | "
            f"{_pct(est['word_escalation_rate'])} | {clean_l}/{summary['total_verified_gt_lines']} | {t_str} |"
        )
    lines.append("")

    lines.append("## 2. שיעור שגיאות שקטות (Silent Error Rate) לפי מסורת כתב")
    lines.append("")
    trads = summary["traditions"]
    lines.append("| פרופיל | " + " | ".join(trads) + " | **OVERALL** |")
    lines.append("| :--- | " + " | ".join([":---"] * (len(trads) + 1)) + " |")
    for pname, pdata in summary["profiles"].items():
        by_t = pdata["report"]["by_tradition_clean"]
        cols = [_pct_ci(by_t[t]["silent_error_rate"]) for t in trads]
        ov_s = _pct_ci(pdata["report"]["overall_clean"]["silent_error_rate"])
        lines.append(f"| `{pname}` | " + " | ".join(cols) + f" | **{ov_s}** |")
    lines.append("")

    lines.append("## 3. Flag Recall לפי מסורת כתב")
    lines.append("")
    lines.append("| פרופיל | " + " | ".join(trads) + " | **OVERALL** |")
    lines.append("| :--- | " + " | ".join([":---"] * (len(trads) + 1)) + " |")
    for pname, pdata in summary["profiles"].items():
        by_t = pdata["report"]["by_tradition_clean"]
        cols = [_pct_ci(by_t[t]["flag_recall"]) for t in trads]
        ov_r = _pct_ci(pdata["report"]["overall_clean"]["flag_recall"])
        lines.append(f"| `{pname}` | " + " | ".join(cols) + f" | **{ov_r}** |")
    lines.append("")

    lines.append("## 4. מעטפת רגישות אנליטית לאחר הכרעת Vision סלקטיבית (הערכה חישובית בלבד — לא מדידת VLM)")
    lines.append("")
    lines.append(
        "> *הבהרת יושרה מחקרית:* טבלה זו מציגה ניתוח רגישות מתמטי על גבי ה-Silent Error וה-Flag Recall האמפיריים שנקבעו בסעיף 1, "
        "תחת הנחות דיוק הכרעת Vision ($p_V \\in \\{85\\%, 90\\%, 95\\%\\}$) על תווים מוסלמים בלבד."
    )
    lines.append("")
    lines.append("| פרופיל | Pre-Vision Silent Err | צפי CER אחרי Vision ($p_V=90\\%$) | צפי CER אחרי Vision ($p_V=95\\%$) | צפי עומס בדיקה אנושית ($p_V=90\\%$) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for pname, pdata in summary["profiles"].items():
        ov = pdata["report"]["overall_clean"]
        env = pdata["analytical_post_vision_envelope"]
        lines.append(
            f"| `{pname}` | {_pct(ov['silent_error_rate']['point'])} | "
            f"{_pct(env['vision_acc_90']['projected_post_vision_cer'])} | "
            f"{_pct(env['vision_acc_95']['projected_post_vision_cer'])} | "
            f"{_pct(env['vision_acc_90']['projected_human_review_burden'])} |"
        )
    lines.append("")

    return "\n".join(lines)


def _load_lines_list(path: Path) -> List[Dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict):
        if raw.get("lines") and isinstance(raw["lines"][0], dict):
            return raw["lines"]
        if raw.get("detailed_lines"):
            return raw["detailed_lines"]
        if raw.get("lines"):
            return [{"text": str(x), "confidences": []} for x in raw["lines"]]
    if isinstance(raw, list):
        return [x if isinstance(x, dict) else {"text": str(x), "confidences": []} for x in raw]
    return []


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Stage 3 Asymmetric Consensus & Selective Vision Escalation Router (manuscripts-genizah v5.1)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sel = sub.add_parser("select-targets", help="Build selective Vision escalation targets from primary + secondary [+ sentinel] HTR JSONs.")
    p_sel.add_argument("--primary", required=True, help="Primary HTR JSON (MiDRASH_Gen_01).")
    p_sel.add_argument("--secondary", required=True, help="Secondary HTR JSON (rediscover_codex_biblia_ft).")
    p_sel.add_argument("--sentinel", default="", help="Optional 3rd sentinel HTR JSON (BiblIA_01) for disagreement flagging only.")
    p_sel.add_argument("--tradition", default="", help="Script tradition (e.g. ashkenazi, sephardi, italian, oriental).")
    p_sel.add_argument("--profile", choices=list(ESCALATION_PROFILES.keys()), default="stage3_high_recall")
    p_sel.add_argument("--out", default="", help="Optional output JSON path.")

    p_bm = sub.add_parser("benchmark-stage3", help="Benchmark Stage 3 escalation profiles on all 18 clean GT folios.")
    p_bm.add_argument("--work-dir", type=Path, default=s2.DEFAULT_WORK_DIR)
    p_bm.add_argument("--seg-engine", default="BiblIA_main_seg")
    p_bm.add_argument("--seed", type=int, default=42)
    p_bm.add_argument("--bootstrap", type=int, default=1000)
    p_bm.add_argument("--out-json", type=Path, default=None)
    p_bm.add_argument("--out-md", type=Path, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "select-targets":
        prim = _load_lines_list(Path(args.primary))
        sec = _load_lines_list(Path(args.secondary))
        sent = _load_lines_list(Path(args.sentinel)) if args.sentinel else None
        plan = build_page_escalation_plan(
            prim,
            sec,
            sentinel_lines=sent,
            tradition=args.tradition,
            profile=args.profile,
        )
        out_s = json.dumps(plan, ensure_ascii=False, indent=2) + "\n"
        if args.out:
            Path(args.out).write_text(out_s, encoding="utf-8")
            print(f"Wrote Stage 3 escalation plan to {args.out}")
        else:
            sys.stdout.buffer.write(out_s.encode("utf-8"))
        return 0

    if args.cmd == "benchmark-stage3":
        summary = benchmark_stage3_profiles(
            args.work_dir,
            seg_engine=args.seg_engine,
            seed=args.seed,
            n_resamples=args.bootstrap,
            out_json=args.out_json,
            out_md=args.out_md,
        )
        print(render_stage3_markdown(summary))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
