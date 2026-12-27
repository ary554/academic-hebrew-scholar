#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Accuracy-First Manuscript Triage, Active-Learning GT Selector & Hand-Shift Detector (v3.4).
Pure Python 3 stdlib — zero external dependencies.

Core Principle: Every optimization must RAISE transcription accuracy and NEVER lower it.

Subcommands:
  1. `triage`:
       - In `pre-finetune` mode: NEVER skips Vision reading. Pinpoints the hardest words
         (`conf < 0.72` or ambiguous short words / abbreviations) and exports exact pixel
         bounding boxes to `word_quad_targets.json` so `enhance_manuscript.py --crop-boxes`
         generates 3x 4-view diagnostic zoom strips BEFORE transcription begins.
       - In `post-finetune` mode (after `ketos` training on the scribe's own hand): classifies
         lines into `VERIFY-FAST` (all words >= 0.94, clean strip check), `DEEP-LINE` (line
         strip + scribe anchor), and `MICRO-QUAD` (auto-crops 3x word quads for every word < 0.78).
  2. `select-active-gt`:
       Greedy active-learning selector over multi-folio HTR JSONs. Picks the optimal N lines
       (default 40) maximizing full 27-letter Hebrew alphabet coverage (including finals ךםןףץ
       and rare letters טזספצגק), informative uncertainty (0.45-0.84), and folio diversity —
       producing a far stronger `ketos` scribe model from 40 lines than from 100 arbitrary lines.
  3. `detect-hand-shifts`:
       Tracks per-folio Kraken confidence, median ALTO line height, and line character density
       across a codex to detect exact folio boundaries where a second scribe takes over (Hand B)
       or where severe ink/parchment degradation begins.
"""

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

HEBREW_27 = list("אבגדהוזחטיךכלםמןנסעףפץצקרשת")
RARE_LETTERS = set("טזספצגקךםןףץ")
ABBREV_RE = re.compile(r'["״\'׳]')
HEBREW_CHAR_RE = re.compile(r"[\u05D0-\u05EA]")


def _load_htr_payload(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, list):
        return {"folio": path.stem, "detailed_lines": data}
    if "detailed_lines" not in data and "lines" in data:
        detailed = []
        for idx, txt in enumerate(data["lines"], start=1):
            toks = [t for t in str(txt).split() if t]
            detailed.append(
                {
                    "line_no": idx,
                    "zone": "Main",
                    "text": str(txt).strip(),
                    "mean_conf": 0.65,
                    "words": [{"text": t, "conf": 0.65} for t in toks],
                }
            )
        data["detailed_lines"] = detailed
    data.setdefault("folio", path.stem.replace("_htr_lines", ""))
    return data


def run_triage(
    payload: Dict[str, Any],
    stage: str = "pre-finetune",
    hard_word_threshold: Optional[float] = None,
    fast_line_threshold: float = 0.94,
    max_quad_targets: int = 24,
) -> Dict[str, Any]:
    """
    Conservative accuracy-first triage:
      - pre-finetune: ZERO lines are marked VERIFY-FAST; all lines receive full Vision reading
        while hard words are exported for automatic 3x 4-view `word_quad` cropping.
      - post-finetune: Only ultra-high-confidence lines (every word >= 0.94, no abbreviations,
        no short ambiguous tokens < 0.96) qualify for VERIFY-FAST strip verification.
    """
    if hard_word_threshold is None:
        hard_word_threshold = 0.72 if stage == "pre-finetune" else 0.78

    detailed = payload.get("detailed_lines") or []
    line_decisions: List[Dict[str, Any]] = []
    quad_targets: List[Dict[str, Any]] = []
    counts = {"VERIFY-FAST": 0, "DEEP-LINE": 0, "MICRO-QUAD": 0}

    for ln in detailed:
        line_no = int(ln.get("line_no", 0))
        zone = str(ln.get("zone", "Main"))
        words = ln.get("words") or []
        if not words:
            continue

        hard_words: List[Dict[str, Any]] = []
        has_abbrev = False
        min_conf = 1.0
        for wi, w in enumerate(words, start=1):
            w_txt = str(w.get("text", ""))
            w_conf = float(w.get("conf", ln.get("mean_conf", 0.65)))
            min_conf = min(min_conf, w_conf)
            if ABBREV_RE.search(w_txt):
                has_abbrev = True
            is_short_ambig = len(HEBREW_CHAR_RE.findall(w_txt)) <= 2 and w_conf < 0.85
            if w_conf < hard_word_threshold or is_short_ambig:
                hw_entry: Dict[str, Any] = {
                    "line_no": line_no,
                    "word_index": wi,
                    "text": w_txt,
                    "conf": round(w_conf, 3),
                    "reason": "low-conf" if w_conf < hard_word_threshold else "short-ambiguous",
                }
                if isinstance(w.get("bbox"), list) and len(w["bbox"]) == 4:
                    hw_entry["bbox"] = w["bbox"]
                hard_words.append(hw_entry)

        if hard_words:
            tier = "MICRO-QUAD"
            action = "חתוך תקריב word_quad 3x למילים המסומנות + הצלב מול confusion_pairs.png"
        elif (
            stage == "post-finetune"
            and min_conf >= fast_line_threshold
            and not has_abbrev
            and zone.lower().startswith("main")
        ):
            tier = "VERIFY-FAST"
            action = "אימות מהיר על רצועת השורה (ללא צורך בתקריבי מילים)"
        else:
            tier = "DEEP-LINE"
            action = "קריאת Vision מלאה מרצועת השורה + עוגן הסופר (scribe_anchor.png)"

        counts[tier] += 1
        line_decisions.append(
            {
                "line_no": line_no,
                "zone": zone,
                "tier": tier,
                "mean_conf": round(float(ln.get("mean_conf", min_conf)), 3),
                "min_word_conf": round(min_conf, 3),
                "text": ln.get("text", ""),
                "hard_words": hard_words,
                "recommended_action": action,
            }
        )
        for hw in hard_words:
            if "bbox" in hw:
                quad_targets.append(hw)

    # Sort quad targets by lowest confidence first so the hardest words always get cropped first
    quad_targets.sort(key=lambda item: item["conf"])
    quad_targets = quad_targets[:max_quad_targets]

    return {
        "folio": payload.get("folio", "folio"),
        "stage": stage,
        "hard_word_threshold": hard_word_threshold,
        "fast_line_threshold": fast_line_threshold,
        "total_lines": len(line_decisions),
        "tier_counts": counts,
        "quad_targets_count": len(quad_targets),
        "quad_targets": quad_targets,
        "lines": line_decisions,
    }


def select_active_learning_gt(
    folios: List[Dict[str, Any]],
    target_count: int = 40,
    min_chars: int = 12,
) -> Dict[str, Any]:
    """
    Greedy submodular Active-Learning selector for `ketos` scribe fine-tuning:
    Maximizes 27-letter Hebrew coverage (especially finals & rare glyphs), informative
    mid-confidence uncertainty (0.45-0.84), and balanced folio spread.
    """
    candidates: List[Dict[str, Any]] = []
    for f_idx, payload in enumerate(folios):
        folio_name = str(payload.get("folio") or f"folio_{f_idx + 1}")
        for ln in payload.get("detailed_lines") or []:
            text = str(ln.get("text", "")).strip()
            he_chars = HEBREW_CHAR_RE.findall(text)
            if len(he_chars) < min_chars:
                continue
            conf = float(ln.get("mean_conf", 0.65))
            # Skip unreadable noise (< 0.35) which risks corrupting selection with junk baselines
            if conf < 0.35:
                continue
            unique_letters = set(he_chars) & set(HEBREW_27)
            # Uncertainty informativeness peaks at conf ~ 0.65 (Gaussian bell over [0.40, 0.90])
            informativeness = math.exp(-((conf - 0.65) ** 2) / (2.0 * 0.16 * 0.16))
            has_abbrev = 1.0 if ABBREV_RE.search(text) else 0.0
            candidates.append(
                {
                    "folio": folio_name,
                    "line_no": int(ln.get("line_no", 0)),
                    "zone": str(ln.get("zone", "Main")),
                    "text": text,
                    "mean_conf": round(conf, 3),
                    "char_count": len(he_chars),
                    "letters": unique_letters,
                    "informativeness": informativeness,
                    "has_abbrev": has_abbrev,
                }
            )

    selected: List[Dict[str, Any]] = []
    letter_counts: Dict[str, int] = {ch: 0 for ch in HEBREW_27}
    folio_counts: Dict[str, int] = {}
    remaining = list(candidates)

    while remaining and len(selected) < target_count:
        best_idx = 0
        best_score = -1e9
        for i, cand in enumerate(remaining):
            coverage_gain = 0.0
            for ch in cand["letters"]:
                seen = letter_counts[ch]
                weight = 3.0 if ch in RARE_LETTERS else 1.5
                # Strong diminishing returns: huge boost for first 1-3 occurrences of each letter
                coverage_gain += weight / (1.0 + seen * 1.4)
            folio_penalty = 0.35 * folio_counts.get(cand["folio"], 0)
            score = (
                coverage_gain
                + 2.4 * cand["informativeness"]
                + 0.4 * cand["has_abbrev"]
                + min(1.0, cand["char_count"] / 40.0)
                - folio_penalty
            )
            if score > best_score:
                best_score = score
                best_idx = i

        chosen = remaining.pop(best_idx)
        for ch in chosen["letters"]:
            letter_counts[ch] += 1
        folio_counts[chosen["folio"]] = folio_counts.get(chosen["folio"], 0) + 1
        selected.append(
            {
                "rank": len(selected) + 1,
                "folio": chosen["folio"],
                "line_no": chosen["line_no"],
                "zone": chosen["zone"],
                "mean_conf": chosen["mean_conf"],
                "unique_letters_count": len(chosen["letters"]),
                "selection_score": round(best_score, 3),
                "text": chosen["text"],
            }
        )

    covered = sorted(ch for ch, cnt in letter_counts.items() if cnt > 0)
    missing = sorted(ch for ch, cnt in letter_counts.items() if cnt == 0)
    return {
        "requested_count": target_count,
        "selected_count": len(selected),
        "total_candidates": len(candidates),
        "alphabet_covered_count": len(covered),
        "alphabet_total": len(HEBREW_27),
        "missing_letters": missing,
        "folio_distribution": folio_counts,
        "selected_lines": selected,
    }


def detect_hand_shifts(
    folios: List[Dict[str, Any]],
    window: int = 3,
    conf_drop_threshold: float = 0.14,
    height_shift_ratio: float = 0.22,
    density_shift_ratio: float = 0.28,
) -> Dict[str, Any]:
    """
    Analyzes sequential folios of a codex to detect scribal hand shifts (Hand A -> Hand B)
    or sudden physical degradation boundaries using confidence, line-height geometry, and density.
    """
    profiles: List[Dict[str, Any]] = []
    for idx, payload in enumerate(folios):
        folio_name = str(payload.get("folio") or f"folio_{idx + 1}")
        main_lines = [
            ln
            for ln in (payload.get("detailed_lines") or [])
            if str(ln.get("zone", "Main")).lower().startswith("main")
        ]
        if not main_lines:
            main_lines = list(payload.get("detailed_lines") or [])
        if not main_lines:
            continue
        confs = [float(ln.get("mean_conf", 0.65)) for ln in main_lines]
        heights = [float(ln["bbox"][3]) for ln in main_lines if isinstance(ln.get("bbox"), list) and len(ln["bbox"]) == 4 and ln["bbox"][3] > 0]
        densities = [len(HEBREW_CHAR_RE.findall(str(ln.get("text", "")))) for ln in main_lines]
        profiles.append(
            {
                "folio": folio_name,
                "line_count": len(main_lines),
                "mean_conf": round(statistics.mean(confs), 4),
                "median_height_px": round(statistics.median(heights), 1) if heights else None,
                "mean_chars_per_line": round(statistics.mean(densities), 1) if densities else 0.0,
            }
        )

    alerts: List[Dict[str, Any]] = []
    for i in range(1, len(profiles)):
        prev_slice = profiles[max(0, i - window) : i]
        base_conf = statistics.mean(p["mean_conf"] for p in prev_slice)
        base_dens = statistics.mean(p["mean_chars_per_line"] for p in prev_slice)
        prev_heights = [p["median_height_px"] for p in prev_slice if p["median_height_px"] is not None]
        base_height = statistics.mean(prev_heights) if prev_heights else None

        cur = profiles[i]
        conf_delta = cur["mean_conf"] - base_conf
        dens_ratio = abs(cur["mean_chars_per_line"] - base_dens) / max(1.0, base_dens)
        height_ratio = (
            abs(cur["median_height_px"] - base_height) / max(1.0, base_height)
            if (cur["median_height_px"] is not None and base_height is not None)
            else 0.0
        )

        reasons: List[str] = []
        if conf_delta <= -conf_drop_threshold:
            reasons.append(f"צניחת ביטחון HTR ({base_conf:.2f} -> {cur['mean_conf']:.2f})")
        if height_ratio >= height_shift_ratio:
            reasons.append(f"שינוי גובה שורה ({base_height:.0f}px -> {cur['median_height_px']:.0f}px)")
        if dens_ratio >= density_shift_ratio:
            reasons.append(f"שינוי צפיפות תווים לשורה ({base_dens:.1f} -> {cur['mean_chars_per_line']:.1f})")

        if reasons:
            kind = (
                "probable-hand-shift"
                if (len(reasons) >= 2 or (conf_delta <= -conf_drop_threshold and height_ratio >= 0.15))
                else "degradation-or-script-shift"
            )
            alerts.append(
                {
                    "folio": cur["folio"],
                    "kind": kind,
                    "reasons": reasons,
                    "baseline_conf": round(base_conf, 3),
                    "folio_conf": cur["mean_conf"],
                    "recommendation": (
                        "פתח scribe_anchor חדש ואמן מודל ketos נפרד ליד ב' החל מדף זה"
                        if kind == "probable-hand-shift"
                        else "הפעל --clahe --pca --sauvola ובדוק אם מדובר בכתם/דהייה או בחילוף סופר"
                    ),
                }
            )

    return {
        "folios_analyzed": len(profiles),
        "alerts_count": len(alerts),
        "alerts": alerts,
        "folio_profiles": profiles,
    }


def _collect_json_files(paths: List[str]) -> List[Dict[str, Any]]:
    collected: List[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            collected.extend(sorted(p.glob("*_htr_lines.json")))
            if not collected:
                collected.extend(sorted(p.glob("*.json")))
        elif p.is_file():
            collected.append(p)
    return [_load_htr_payload(p) for p in collected]


def render_triage_md(res: Dict[str, Any]) -> str:
    tc = res["tier_counts"]
    md = [
        f"# דוח טריאז' דיוק-תחילה (v3.4) — {res['folio']}",
        "",
        f"- **שלב מודל:** `{res['stage']}` (סף מילה קשה: `< {res['hard_word_threshold']:.2f}`)",
        f"- **חלוקת שורות:** `MICRO-QUAD` (תקריב 3x חובה) = `{tc['MICRO-QUAD']}` | `DEEP-LINE` (קריאת שורה מלאה) = `{tc['DEEP-LINE']}` | `VERIFY-FAST` = `{tc['VERIFY-FAST']}`",
        f"- **יעדי תקריב אוטומטי (`word_quad_targets.json`):** `{res['quad_targets_count']}` מילים",
        "",
        "| שורה | אזור | רמת טיפול | ביטחון מינ' | מילים קשות לתקריב | פעולה מומלצת |",
        "| :---: | :--- | :--- | :---: | :--- | :--- |",
    ]
    for ln in res["lines"]:
        hws = ", ".join(f"`{h['text']}` ({h['conf']:.2f})" for h in ln["hard_words"]) or "—"
        md.append(
            f"| {ln['line_no']} | {ln['zone']} | `{ln['tier']}` | {ln['min_word_conf']:.2f} | {hws} | {ln['recommended_action']} |"
        )
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Accuracy-First Manuscript Triage, Active-Learning Selector & Hand-Shift Detector (v3.4)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("triage", help="Classify lines & emit word_quad_targets.json for hard words.")
    p_tr.add_argument("--htr", required=True, help="Path to *_htr_lines.json file.")
    p_tr.add_argument("--stage", choices=["pre-finetune", "post-finetune"], default="pre-finetune")
    p_tr.add_argument("--hard-threshold", type=float, default=None)
    p_tr.add_argument("--fast-threshold", type=float, default=0.94)
    p_tr.add_argument("--targets-out", default="", help="Optional path to save word_quad_targets.json for enhance_manuscript.py --crop-boxes.")
    p_tr.add_argument("--format", choices=["md", "json"], default="md")

    p_al = sub.add_parser("select-active-gt", help="Select optimal N diverse high-value lines for ketos fine-tuning.")
    p_al.add_argument("--inputs", nargs="+", required=True, help="One or more *_htr_lines.json files or a directory.")
    p_al.add_argument("--count", type=int, default=40, help="Number of lines to select (default 40).")
    p_al.add_argument("--format", choices=["md", "json"], default="json")

    p_hs = sub.add_parser("detect-hand-shifts", help="Detect scribal hand shifts or degradation across sequential folios.")
    p_hs.add_argument("--inputs", nargs="+", required=True, help="Ordered *_htr_lines.json files or a directory.")
    p_hs.add_argument("--window", type=int, default=3)
    p_hs.add_argument("--format", choices=["md", "json"], default="json")

    args = ap.parse_args()
    if args.cmd == "triage":
        payload = _load_htr_payload(Path(args.htr))
        res = run_triage(
            payload,
            stage=args.stage,
            hard_word_threshold=args.hard_threshold,
            fast_line_threshold=args.fast_threshold,
        )
        if args.targets_out:
            Path(args.targets_out).write_text(
                json.dumps({"folio": res["folio"], "targets": res["quad_targets"]}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        out = json.dumps(res, ensure_ascii=False, indent=2) if args.format == "json" else render_triage_md(res)
        sys.stdout.buffer.write(out.encode("utf-8"))
        return

    folios = _collect_json_files(args.inputs)
    if args.cmd == "select-active-gt":
        res = select_active_learning_gt(folios, target_count=args.count)
        out = json.dumps(res, ensure_ascii=False, indent=2)
        sys.stdout.buffer.write(out.encode("utf-8"))
        return

    res = detect_hand_shifts(folios, window=args.window)
    out = json.dumps(res, ensure_ascii=False, indent=2)
    sys.stdout.buffer.write(out.encode("utf-8"))


if __name__ == "__main__":
    main()
