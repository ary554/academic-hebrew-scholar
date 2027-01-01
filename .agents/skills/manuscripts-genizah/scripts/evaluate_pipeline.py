#!/usr/bin/env python3
"""
evaluate_pipeline.py — v5.1 Diplomatic Transcription & Layout Evaluation Suite
for `manuscripts-genizah`.

Implements the normative specification in `references/TRANSCRIPTION_CONVENTIONS.md`:
1. Lossless diplomatic dialect normalization (canonical, BiblIA, MiDRASH, plain)
   with Unicode NFC enforcement.
2. Three-channel automatic scoring (before scholar review):
   - `letters`: visible Hebrew/Judeo-Arabic base letters (CER, WER)
   - `abbreviations`: geresh/gershayim/overdot/Judeo-Arabic dots/rafe (CER, F1)
   - `diplomatic_marks`: lacuna, addition, deletion, uncertain, linefiller (CER, F1)
3. Character-level verification state metrics (with 95% bootstrap CI per tradition):
   - `silent_error_rate` (target <= 0.3%)
   - `flag_recall` (target >= 95.0%)
   - `review_burden_pct` (target < 10.0%) & `minutes_per_page` (< 10 min/page)
   - `residual_error_rate` from 10% full-line post-review audit (target <= 0.2%)
   - Page approval gate (`approved` iff 0 unresolved flags)
4. Layout & geometric metrics:
   - `line_f1` (1-to-1 matching at IoU >= 0.5)
   - `reading_order` (pairwise concordance & Kendall's tau)
   - `region_type` (accuracy & macro-F1 across Main/Margin/Paratext/Correction/etc.)
   - `seconds_per_page` (mean, median, p95)
5. Anti-contamination guard (`model_provenance.json`) & manuscript-split isolation
   validator (`clean_eval_manifest.json`).
6. Blind disagreement review pack generator for `review_disagreements.html`
   (disagreements only + deterministic 10% full-line audit, randomized without source labels).

Zero external dependencies (Python 3.11+ standard library only).
Deterministic output: identical inputs + seed produce byte-identical JSON & Markdown.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import quote as url_quote
from urllib.parse import urlparse
from urllib.request import Request as UrlRequest
from urllib.request import urlopen as url_open

SCHEMA_VERSION = "5.1"

# Target thresholds from v5.1 specification
TARGETS = {
    "silent_error_rate_max": 0.003,      # <= 0.3%
    "flag_recall_min": 0.95,             # >= 95.0%
    "review_burden_max": 0.10,           # < 10.0%
    "minutes_per_page_max": 10.0,        # < 10 min/page (clear square script)
    "residual_error_rate_max": 0.002,    # <= 0.2%
}

# Unicode character sets
BIDI_CONTROL_RE = re.compile(r"[\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
HEBREW_BASE_RE = re.compile(r"[\u05D0-\u05EA]")
OVERLINE_MARKS = frozenset({"\u0305", "\u0304"})
ABBREV_MARKS = frozenset({"\u05F3", "\u05F4", "\u02D9", "\u0307", "\u05BF", "\u0305", "\u0304"})
# Vocalization & cantillation (excluding rafe U+05BF which is tracked in abbreviations)
NIQQUD_CANTILLATION_SET = frozenset(
    chr(cp) for cp in range(0x0591, 0x05C8) if cp != 0x05BF
)

# Regexes for diplomatic bracketed tokens (v5.1.1 expanded diplomatic layer)
LACUNA_RE = re.compile(r"\[\.\.\.(?:\d+\.\.\.)?\]")
UNCERTAIN_RE = re.compile(r"\[\?\]")
ANTICIPATION_RE = re.compile(r"⟦[^⟦⟧]*⟧|\[ראשית:[^\[\]]*\]")
DIVINE_NAME_TAG_RE = re.compile(r"\[שם:([^\[\]]+)\]")
SUPRALINEAR_CORR_TAG_RE = re.compile(r"\[תיקון:([^\[\]]+)\]")
OVERLINE_TAG_RE = re.compile(r"\[קו\]")
EDITORIAL_RESTORATION_RE = re.compile(r"\[([^\[\]\.\?:]+)\]")

# Dialect conversion helpers
MIDRASH_DEL_RE = re.compile(r"\[\[([^\[\]]*)\]\]")
BIBLIA_SUPRA_RE = re.compile(r"\^([^\^]+)\^")
PAREN_ADD_RE = re.compile(r"\(([^\(\)]+)\)")
ASCII_GERESH_RE = re.compile(r"(?<=[\u05D0-\u05EA])['’ʼʹ]")
ASCII_GERSHAYIM_RE = re.compile(r'(?<=[\u05D0-\u05EA])["”″](?=[\u05D0-\u05EA\s\.,;:\]\}\>]|$)')
TRAILING_QMARK_RE = re.compile(r"(?<=[\u05D0-\u05EA\u05F3\u05F4])\?(?!\])")


# ---------------------------------------------------------------------------
# 1. Diplomatic Normalization & Three-Channel Extraction
# ---------------------------------------------------------------------------

def normalize_diplomatic_dialect(text: str, dialect: str = "canonical") -> str:
    """
    Normalize a transcription line from a source dialect into canonical v5.1
    diplomatic markup (NFC, bidi controls stripped, lossless structural tags).

    Supported dialects: `canonical`, `biblia`, `midrash`, `plain`.
    """
    if not text:
        return ""
    s = BIDI_CONTROL_RE.sub("", text)
    s = unicodedata.normalize("NFC", s)
    d = (dialect or "canonical").strip().lower()

    if d == "midrash":
        # MiDRASH conventions (Zenodo 17931017):
        # [[...]] -> deletion {...}, (...) -> addition <...>, [] -> linefiller ~
        s = MIDRASH_DEL_RE.sub(r"{\1}", s)
        s = s.replace("[]", "~")
        s = PAREN_ADD_RE.sub(r"<\1>", s)
        s = TRAILING_QMARK_RE.sub("[?]", s)
    elif d == "biblia":
        # BiblIA / Sofer Mahir conventions (Zenodo 5167263):
        # [[...]] -> {...}, ^...^ or (...) -> <...>, /// or [filler] -> ~
        s = MIDRASH_DEL_RE.sub(r"{\1}", s)
        s = BIBLIA_SUPRA_RE.sub(r"<\1>", s)
        s = PAREN_ADD_RE.sub(r"<\1>", s)
        s = s.replace("///", "~").replace("[filler]", "~")
        s = re.sub(r"(?:^|\s)x(?=\s*$)", " ~", s)
        s = TRAILING_QMARK_RE.sub("[?]", s)
    elif d == "plain":
        # Plain text: only quote normalization + whitespace collapse
        pass
    elif d != "canonical":
        raise ValueError(f"Unsupported diplomatic dialect: {dialect!r}")

    # Normalize ASCII/curly abbreviation marks adjacent to Hebrew letters
    s = ASCII_GERSHAYIM_RE.sub("\u05F4", s)
    s = ASCII_GERESH_RE.sub("\u05F3", s)

    # Collapse whitespace to single ASCII spaces
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_channels(
    canonical_text: str,
    *,
    vocalized: bool = False,
    fold_ligatures: bool = True,
) -> Dict[str, Any]:
    """
    Decompose a canonical v5.1.1 diplomatic line into its three independent
    evaluation channels (see TRANSCRIPTION_CONVENTIONS.md §4):

    - `letters`: str of visible base Hebrew letters (+ niqqud if `vocalized=True`)
      and single spaces. Next-line anticipation `⟦אב⟧`/`[ראשית:אב]`, linefillers `~`,
      Divine Name tags `[שם:...]`/`⸫`/`⟁`, fused-word joiner `‿`, overline marks `̅`/`̄`/`[קו]`,
      editorial restorations `[אבג]`, lacunae `[...]`, and uncertain `[?]` are excluded
      from `letters` CER; inner visible letters of interlinear additions `<אבג>`,
      supralinear corrections `⟨אבג⟩`/`[תיקון:אבג]`, and deletions `{אבג}` are retained.
    - `abbreviations`: list[str] of host-anchored marks (`"<host>:<mark>"`) for
      `׳`, `״`, `U+0305` (overline), `U+0304` (macron), `U+02D9`, `U+0307`, `U+05BF`.
    - `diplomatic_marks`: list[str] of canonical structural markup tokens:
      `ANTICIPATION`, `LINEFILLER`, `DIVINE_NAME:*`, `FUSED_WORD`, `ADD_OPEN`,
      `ADD_CLOSE`, `SUPRALINEAR_CORR_OPEN`, `SUPRALINEAR_CORR_CLOSE`, `ABBREV_OVERLINE`,
      `DEL_OPEN`, `DEL_CLOSE`, `LACUNA`, `UNCERTAIN`.
    - `uncertain_letter_indices`: set[int] of 0-based indices in `letters` that were
      immediately followed by `[?]` (auto-flagged per §3).
    """
    s = normalize_diplomatic_dialect(canonical_text, dialect="canonical")

    # 1) Scan structural diplomatic marks in reading order
    diplomatic_marks: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        m_ant = ANTICIPATION_RE.match(s, i)
        if m_ant:
            diplomatic_marks.append("ANTICIPATION")
            i = m_ant.end()
            continue
        m_div = DIVINE_NAME_TAG_RE.match(s, i)
        if m_div:
            kind = m_div.group(1).strip()
            diplomatic_marks.append(f"DIVINE_NAME:{kind}" if kind else "DIVINE_NAME")
            i = m_div.end()
            continue
        m_sup = SUPRALINEAR_CORR_TAG_RE.match(s, i)
        if m_sup:
            diplomatic_marks.append("SUPRALINEAR_CORR_OPEN")
            diplomatic_marks.append("SUPRALINEAR_CORR_CLOSE")
            i = m_sup.end()
            continue
        if s.startswith("[קו]", i):
            diplomatic_marks.append("ABBREV_OVERLINE")
            i += 4
            continue
        m_lac = LACUNA_RE.match(s, i)
        if m_lac:
            diplomatic_marks.append("LACUNA")
            i = m_lac.end()
            continue
        if s.startswith("[?]", i):
            diplomatic_marks.append("UNCERTAIN")
            i += 3
            continue
        ch = s[i]
        if ch == "<":
            diplomatic_marks.append("ADD_OPEN")
        elif ch == ">":
            diplomatic_marks.append("ADD_CLOSE")
        elif ch == "⟨":
            diplomatic_marks.append("SUPRALINEAR_CORR_OPEN")
        elif ch == "⟩":
            diplomatic_marks.append("SUPRALINEAR_CORR_CLOSE")
        elif ch == "{":
            diplomatic_marks.append("DEL_OPEN")
        elif ch == "}":
            diplomatic_marks.append("DEL_CLOSE")
        elif ch == "~":
            diplomatic_marks.append("LINEFILLER")
        elif ch == "‿":
            diplomatic_marks.append("FUSED_WORD")
        elif ch in ("⸫", "⟁"):
            diplomatic_marks.append("DIVINE_NAME:משולש")
        elif ch in OVERLINE_MARKS:
            diplomatic_marks.append("ABBREV_OVERLINE")
        i += 1

    # 2) Build visible base-letter stream (exclude anticipation, divine-name tags, linefillers,
    #    lacunae, editorial restorations; unwrap supralinear corrections; keep sentinel for [?])
    UNCERTAIN_SENTINEL = "\uE000"
    visible = ANTICIPATION_RE.sub(" ", s)
    visible = DIVINE_NAME_TAG_RE.sub(" ", visible)
    visible = SUPRALINEAR_CORR_TAG_RE.sub(r"\1", visible)
    visible = OVERLINE_TAG_RE.sub("\u0305", visible)
    visible = LACUNA_RE.sub(" ", visible)
    visible = visible.replace("[?]", UNCERTAIN_SENTINEL)
    visible = EDITORIAL_RESTORATION_RE.sub(" ", visible)
    visible = visible.replace("~", " ").replace("⸫", " ").replace("⟁", " ")
    # Fused-word joiner ‿ is measured in diplomatic_marks and stripped without adding space
    visible = re.sub(r"\s*‿\s*", "", visible)

    # Optional ligature folding for cross-model comparison
    if fold_ligatures:
        visible = visible.replace("\uFB4F", "אל").replace("\u05F2", "יי")

    # 3) Extract host-anchored abbreviations & clean letters + uncertain positions
    abbreviations: List[str] = []
    letters_chars: List[str] = []
    uncertain_letter_indices: set[int] = set()
    last_host_letter = "_"

    for ch in visible:
        if ch == UNCERTAIN_SENTINEL:
            if letters_chars:
                # Attach uncertainty to the last emitted non-space letter
                idx = len(letters_chars) - 1
                while idx >= 0 and letters_chars[idx] == " ":
                    idx -= 1
                if idx >= 0:
                    uncertain_letter_indices.add(idx)
            continue

        if ch in ABBREV_MARKS:
            abbreviations.append(f"{last_host_letter}:{ch}")
            continue

        if ch in ("<", ">", "⟨", "⟩", "{", "}", "[", "]"):
            continue

        if "\u05D0" <= ch <= "\u05EA":
            letters_chars.append(ch)
            last_host_letter = ch
        elif not fold_ligatures and ch in ("\uFB4F", "\u05F2"):
            letters_chars.append(ch)
            last_host_letter = ch
        elif vocalized and ch in NIQQUD_CANTILLATION_SET:
            letters_chars.append(ch)
        elif ch.isspace():
            if letters_chars and letters_chars[-1] != " ":
                letters_chars.append(" ")
            last_host_letter = "_"

    # Trim trailing space and adjust uncertain indices safely
    while letters_chars and letters_chars[-1] == " ":
        letters_chars.pop()
    letters_str = "".join(letters_chars)
    uncertain_letter_indices = {idx for idx in uncertain_letter_indices if 0 <= idx < len(letters_str)}

    return {
        "canonical": s,
        "letters": letters_str,
        "abbreviations": abbreviations,
        "diplomatic_marks": diplomatic_marks,
        "uncertain_letter_indices": sorted(uncertain_letter_indices),
    }


# ---------------------------------------------------------------------------
# 2. Exact Sequence Alignment, CER/WER, and F1
# ---------------------------------------------------------------------------

def align_sequences(
    ref: Sequence[Any], hyp: Sequence[Any]
) -> Tuple[int, List[Tuple[str, Optional[int], Optional[int]]]]:
    """
    Exact Levenshtein alignment between `ref` and `hyp`.
    Returns `(edit_distance, ops)` where each op is:
      ("eq",  ref_idx, hyp_idx)
      ("sub", ref_idx, hyp_idx)
      ("del", ref_idx, None)
      ("ins", None,    hyp_idx)
    Tie-breaking order is deterministic: eq/sub > del > ins.
    """
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i
    for j in range(1, n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        ri = ref[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            sub_c = prev[j - 1] + cost
            del_c = prev[j] + 1
            ins_c = row[j - 1] + 1
            best = sub_c
            if del_c < best:
                best = del_c
            if ins_c < best:
                best = ins_c
            row[j] = best

    # Backtrack deterministically
    ops: List[Tuple[str, Optional[int], Optional[int]]] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                ops.append(("eq" if cost == 0 else "sub", i - 1, j - 1))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1

    ops.reverse()
    return dp[m][n], ops


def compute_sequence_metrics(ref: Sequence[Any], hyp: Sequence[Any]) -> Dict[str, Any]:
    """Compute edit distance, error rate, and alignment-based precision/recall/F1."""
    dist, ops = align_sequences(ref, hyp)
    ref_len = len(ref)
    hyp_len = len(hyp)
    tp = sum(1 for op, _, _ in ops if op == "eq")
    fp = hyp_len - tp
    fn = ref_len - tp
    if ref_len == 0 and hyp_len == 0:
        err_rate = 0.0
        prec = rec = f1 = 1.0
    else:
        err_rate = dist / ref_len if ref_len > 0 else float(dist)
        prec = tp / hyp_len if hyp_len > 0 else 0.0
        rec = tp / ref_len if ref_len > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "distance": dist,
        "ref_len": ref_len,
        "hyp_len": hyp_len,
        "error_rate": err_rate,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "ops": ops,
    }


def compute_cer_wer(gt_letters: str, pred_letters: str) -> Dict[str, Any]:
    """Compute exact character and word edit counts & rates on the letters channel."""
    char_m = compute_sequence_metrics(list(gt_letters), list(pred_letters))
    gt_words = gt_letters.split()
    pred_words = pred_letters.split()
    word_m = compute_sequence_metrics(gt_words, pred_words)
    return {
        "char_errors": char_m["distance"],
        "char_ref_len": char_m["ref_len"],
        "cer": char_m["error_rate"],
        "word_errors": word_m["distance"],
        "word_ref_len": word_m["ref_len"],
        "wer": word_m["error_rate"],
        "char_ops": char_m["ops"],
    }


# ---------------------------------------------------------------------------
# 3. Character-Level Verification States (Silent Error Rate / Flag Recall / Burden)
# ---------------------------------------------------------------------------

def _resolve_flagged_mask(
    pred_line: Dict[str, Any],
    pred_letters: str,
    uncertain_indices: Sequence[int],
) -> Tuple[List[bool], int]:
    """
    Build a boolean mask `flagged[i]` for every character in `pred_letters`.
    Supports:
      1) `chars`: [{"ch": ..., "state": "verified"|"flagged"}, ...] aligned to `pred_letters`
      2) `flagged_indices`: list of 0-based indices into `pred_letters`
      3) `flagged_spans`: list of [start, end) spans in `pred_letters`
    Characters marked with `[?]` in canonical text are ALWAYS flagged.
    Returns `(flagged_mask, unresolved_flags_count)`.
    """
    n = len(pred_letters)
    flagged = [False] * n

    # 1) Explicit per-character states
    chars_spec = pred_line.get("chars")
    if isinstance(chars_spec, list) and chars_spec:
        # Filter down to characters corresponding to pred_letters
        filtered_flags: List[bool] = []
        for item in chars_spec:
            ch = str(item.get("ch", ""))
            state = str(item.get("state", "verified")).lower()
            is_flag = state == "flagged"
            if ch and (("\u05D0" <= ch <= "\u05EA") or ch == " "):
                filtered_flags.append(is_flag)
        if len(filtered_flags) == n:
            flagged = filtered_flags
        else:
            # Best-effort positional transfer up to min length
            for idx in range(min(len(filtered_flags), n)):
                flagged[idx] = filtered_flags[idx]

    # 2) Explicit index list
    for idx in pred_line.get("flagged_indices") or []:
        if isinstance(idx, int) and 0 <= idx < n:
            flagged[idx] = True

    # 3) Explicit half-open spans
    for span in pred_line.get("flagged_spans") or []:
        if isinstance(span, (list, tuple)) and len(span) == 2:
            s0, s1 = int(span[0]), int(span[1])
            for idx in range(max(0, s0), min(n, s1)):
                flagged[idx] = True

    # 4) Diplomatic [?] auto-flags
    for idx in uncertain_indices:
        if 0 <= idx < n:
            flagged[idx] = True

    total_flagged = sum(1 for x in flagged if x)
    resolved = int(pred_line.get("resolved_flags", 0) or 0)
    unresolved = max(0, total_flagged - resolved)
    return flagged, unresolved


def score_line(
    gt_text: str,
    pred_line: Dict[str, Any],
    *,
    gt_dialect: str = "canonical",
    pred_dialect: str = "canonical",
    vocalized: bool = False,
    fold_ligatures: bool = True,
) -> Dict[str, Any]:
    """
    Score a single line across all 3 diplomatic channels plus verification metrics:
    silent errors, flag recall, review burden, and approval readiness.
    """
    gt_norm = normalize_diplomatic_dialect(gt_text, dialect=gt_dialect)
    pred_raw = str(pred_line.get("text", ""))
    if not pred_raw and isinstance(pred_line.get("chars"), list):
        pred_raw = "".join(str(c.get("ch", "")) for c in pred_line["chars"])
    pred_norm = normalize_diplomatic_dialect(pred_raw, dialect=pred_dialect)

    gt_ch = extract_channels(gt_norm, vocalized=vocalized, fold_ligatures=fold_ligatures)
    pred_ch = extract_channels(pred_norm, vocalized=vocalized, fold_ligatures=fold_ligatures)

    # Channel 1: Letters (CER & WER)
    letters_m = compute_cer_wer(gt_ch["letters"], pred_ch["letters"])
    # Channel 2: Abbreviations
    abbrev_m = compute_sequence_metrics(gt_ch["abbreviations"], pred_ch["abbreviations"])
    # Channel 3: Diplomatic marks
    diplo_m = compute_sequence_metrics(gt_ch["diplomatic_marks"], pred_ch["diplomatic_marks"])

    # Verification state scoring on letters alignment
    pred_letters = pred_ch["letters"]
    flagged_mask, unresolved_flags = _resolve_flagged_mask(
        pred_line, pred_letters, pred_ch["uncertain_letter_indices"]
    )

    total_pred_chars = len(pred_letters)
    flagged_chars = sum(1 for x in flagged_mask if x)
    verified_chars = total_pred_chars - flagged_chars

    ops = letters_m["char_ops"]
    # Precompute nearest predicted index before/after each op to evaluate deletions fairly
    last_pred_idx: Optional[int] = None
    next_pred_indices: List[Optional[int]] = [None] * len(ops)
    nxt: Optional[int] = None
    for k in range(len(ops) - 1, -1, -1):
        if ops[k][2] is not None:
            nxt = ops[k][2]
        next_pred_indices[k] = nxt

    total_errors = 0
    flagged_errors = 0
    silent_errors = 0
    line_flagged = bool(pred_line.get("line_flagged")) or (
        total_pred_chars > 0 and flagged_chars == total_pred_chars
    )

    for k, (op, _gi, pi) in enumerate(ops):
        if op == "eq":
            last_pred_idx = pi
            continue
        total_errors += 1
        if op in ("sub", "ins"):
            assert pi is not None
            if flagged_mask[pi]:
                flagged_errors += 1
            else:
                silent_errors += 1
            last_pred_idx = pi
        elif op == "del":
            # A deletion is caught if an immediately neighboring predicted char is flagged
            # OR the entire line was explicitly escalated (`line_flagged=True`, e.g. empty primary output)
            left_flag = (last_pred_idx is not None and flagged_mask[last_pred_idx])
            right_flag = (next_pred_indices[k] is not None and flagged_mask[next_pred_indices[k]])
            if left_flag or right_flag or line_flagged:
                flagged_errors += 1
            else:
                silent_errors += 1

    silent_error_rate = (
        silent_errors / verified_chars if verified_chars > 0 else (0.0 if silent_errors == 0 else 1.0)
    )
    flag_recall = (flagged_errors / total_errors) if total_errors > 0 else 1.0
    review_burden = (flagged_chars / total_pred_chars) if total_pred_chars > 0 else 0.0

    return {
        "letters": {
            "errors": letters_m["char_errors"],
            "ref_len": letters_m["char_ref_len"],
            "cer": letters_m["cer"],
            "word_errors": letters_m["word_errors"],
            "word_ref_len": letters_m["word_ref_len"],
            "wer": letters_m["wer"],
        },
        "abbreviations": {
            "errors": abbrev_m["distance"],
            "ref_len": abbrev_m["ref_len"],
            "hyp_len": abbrev_m["hyp_len"],
            "tp": abbrev_m["tp"],
            "cer": abbrev_m["error_rate"],
            "f1": abbrev_m["f1"],
        },
        "diplomatic_marks": {
            "errors": diplo_m["distance"],
            "ref_len": diplo_m["ref_len"],
            "hyp_len": diplo_m["hyp_len"],
            "tp": diplo_m["tp"],
            "cer": diplo_m["error_rate"],
            "f1": diplo_m["f1"],
        },
        "verification": {
            "total_pred_chars": total_pred_chars,
            "verified_chars": verified_chars,
            "flagged_chars": flagged_chars,
            "unresolved_flags": unresolved_flags,
            "total_errors": total_errors,
            "flagged_errors": flagged_errors,
            "silent_errors": silent_errors,
            "silent_error_rate": silent_error_rate,
            "flag_recall": flag_recall,
            "review_burden_pct": review_burden,
        },
    }


# ---------------------------------------------------------------------------
# 4. Layout Metrics: Line F1 (IoU 0.5), Reading Order, Region Type, Timing
# ---------------------------------------------------------------------------

def bbox_from_geom(geom: Any) -> Tuple[float, float, float, float]:
    """Convert `[x1, y1, x2, y2]` or polygon `[[x, y], ...]` to `(x1, y1, x2, y2)`."""
    if isinstance(geom, dict):
        if "bbox" in geom:
            return bbox_from_geom(geom["bbox"])
        if "polygon" in geom:
            return bbox_from_geom(geom["polygon"])
    if isinstance(geom, (list, tuple)) and len(geom) == 4 and all(
        isinstance(v, (int, float)) for v in geom
    ):
        x1, y1, x2, y2 = (float(v) for v in geom)
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
    if isinstance(geom, (list, tuple)) and geom and isinstance(geom[0], (list, tuple)):
        xs = [float(pt[0]) for pt in geom]
        ys = [float(pt[1]) for pt in geom]
        return (min(xs), min(ys), max(xs), max(ys))
    raise ValueError(f"Invalid line geometry: {geom!r}")


def compute_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """Axis-aligned bounding box IoU in [0.0, 1.0]."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_line_f1(
    gt_geoms: Sequence[Any],
    pred_geoms: Sequence[Any],
    *,
    iou_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Deterministic greedy 1-to-1 matching of predicted vs GT line boxes at IoU >= 0.5.
    """
    gt_boxes = [bbox_from_geom(g) for g in gt_geoms]
    pred_boxes = [bbox_from_geom(p) for p in pred_geoms]

    candidates: List[Tuple[float, int, int]] = []
    for gi, gb in enumerate(gt_boxes):
        for pi, pb in enumerate(pred_boxes):
            iou = compute_iou(gb, pb)
            if iou >= iou_threshold:
                candidates.append((iou, gi, pi))

    # Deterministic tie-break: highest IoU, then lowest gt_idx, then lowest pred_idx
    candidates.sort(key=lambda t: (-t[0], t[1], t[2]))

    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matched_pairs: List[Tuple[int, int, float]] = []

    for iou, gi, pi in candidates:
        if gi not in used_gt and pi not in used_pred:
            used_gt.add(gi)
            used_pred.add(pi)
            matched_pairs.append((gi, pi, iou))

    matched_pairs.sort(key=lambda t: t[0])
    tp = len(matched_pairs)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    if len(gt_boxes) == 0 and len(pred_boxes) == 0:
        prec = rec = f1 = 1.0
    else:
        prec = tp / len(pred_boxes) if pred_boxes else 0.0
        rec = tp / len(gt_boxes) if gt_boxes else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "iou_threshold": iou_threshold,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "matched_pairs": matched_pairs,
    }


def compute_reading_order_metrics(
    matched_pairs: Sequence[Tuple[int, int, float]],
) -> Dict[str, Any]:
    """
    Evaluate reading order over matched `(gt_order_idx, pred_order_idx, iou)` pairs.
    Returns pairwise concordance accuracy and Kendall's tau.
    """
    k = len(matched_pairs)
    if k < 2:
        return {
            "matched_lines": k,
            "total_pairs": 0,
            "concordant_pairs": 0,
            "inversions": 0,
            "concordance_accuracy": 1.0 if k >= 0 else 0.0,
            "kendall_tau": 1.0 if k >= 0 else 0.0,
        }
    concordant = 0
    inversions = 0
    for a in range(k):
        g1, p1, _ = matched_pairs[a]
        for b in range(a + 1, k):
            g2, p2, _ = matched_pairs[b]
            if (g1 < g2) == (p1 < p2):
                concordant += 1
            else:
                inversions += 1
    total = concordant + inversions
    return {
        "matched_lines": k,
        "total_pairs": total,
        "concordant_pairs": concordant,
        "inversions": inversions,
        "concordance_accuracy": concordant / total if total > 0 else 1.0,
        "kendall_tau": (concordant - inversions) / total if total > 0 else 1.0,
    }


def compute_region_type_metrics(
    gt_types: Sequence[str],
    pred_types: Sequence[str],
    matched_pairs: Sequence[Tuple[int, int, float]],
) -> Dict[str, Any]:
    """Compute exact accuracy and macro-F1 of region labels over matched lines."""
    if not matched_pairs:
        return {"matched_lines": 0, "accuracy": 0.0, "macro_f1": 0.0, "per_class": {}}

    labels: set[str] = set()
    correct = 0
    tp_c: Counter[str] = Counter()
    fp_c: Counter[str] = Counter()
    fn_c: Counter[str] = Counter()

    for gi, pi, _ in matched_pairs:
        g = str(gt_types[gi] if gi < len(gt_types) else "Main")
        p = str(pred_types[pi] if pi < len(pred_types) else "Main")
        labels.add(g)
        labels.add(p)
        if g == p:
            correct += 1
            tp_c[g] += 1
        else:
            fp_c[p] += 1
            fn_c[g] += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    f1s: List[float] = []
    for lbl in sorted(labels):
        tp = tp_c[lbl]
        fp = fp_c[lbl]
        fn = fn_c[lbl]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[lbl] = {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}

    return {
        "matched_lines": len(matched_pairs),
        "accuracy": correct / len(matched_pairs),
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "per_class": per_class,
    }


def compute_timing_stats(seconds_list: Sequence[float]) -> Dict[str, Any]:
    """Summarize per-page processing times (seconds)."""
    vals = sorted(float(x) for x in seconds_list if x is not None and x >= 0.0)
    if not vals:
        return {
            "pages_timed": 0,
            "mean_seconds_per_page": None,
            "median_seconds_per_page": None,
            "p95_seconds_per_page": None,
        }
    p95_idx = min(len(vals) - 1, int(math.ceil(0.95 * len(vals))) - 1)
    return {
        "pages_timed": len(vals),
        "mean_seconds_per_page": sum(vals) / len(vals),
        "median_seconds_per_page": statistics.median(vals),
        "p95_seconds_per_page": vals[p95_idx],
    }


# ---------------------------------------------------------------------------
# 5. Bootstrap 95% Confidence Intervals
# ---------------------------------------------------------------------------

def bootstrap_ratio_ci(
    pairs: Sequence[Tuple[float, float]],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    empty_value: float = 0.0,
) -> Dict[str, Any]:
    """
    Deterministic percentile 95% bootstrap CI for a micro-averaged ratio
    `sum(num_i) / sum(den_i)` across line-level `(numerator, denominator)` pairs.
    """
    n = len(pairs)
    total_num = sum(p[0] for p in pairs)
    total_den = sum(p[1] for p in pairs)
    point = (total_num / total_den) if total_den > 0 else empty_value

    if n == 0 or n_resamples <= 0:
        return {
            "point": point,
            "ci_low": point,
            "ci_high": point,
            "n_items": n,
            "n_resamples": 0,
        }

    rng = random.Random(seed)
    samples: List[float] = []
    for _ in range(n_resamples):
        s_num = 0.0
        s_den = 0.0
        for _k in range(n):
            num, den = pairs[rng.randrange(n)]
            s_num += num
            s_den += den
        samples.append((s_num / s_den) if s_den > 0 else empty_value)

    samples.sort()
    lo_idx = max(0, int(math.floor(0.025 * (n_resamples - 1))))
    hi_idx = min(n_resamples - 1, int(math.ceil(0.975 * (n_resamples - 1))))
    return {
        "point": point,
        "ci_low": samples[lo_idx],
        "ci_high": samples[hi_idx],
        "n_items": n,
        "n_resamples": n_resamples,
    }


def bootstrap_f1_ci(
    triples: Sequence[Tuple[float, float, float]],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Deterministic 95% bootstrap CI for micro-F1 over `(tp, ref_len, hyp_len)` triples.
    """
    def _f1(tp_s: float, ref_s: float, hyp_s: float) -> float:
        if ref_s == 0 and hyp_s == 0:
            return 1.0
        denom = ref_s + hyp_s
        return (2.0 * tp_s / denom) if denom > 0 else 0.0

    n = len(triples)
    point = _f1(
        sum(t[0] for t in triples),
        sum(t[1] for t in triples),
        sum(t[2] for t in triples),
    )
    if n == 0 or n_resamples <= 0:
        return {"point": point, "ci_low": point, "ci_high": point, "n_items": n, "n_resamples": 0}

    rng = random.Random(seed)
    samples: List[float] = []
    for _ in range(n_resamples):
        tp_s = ref_s = hyp_s = 0.0
        for _k in range(n):
            tp, r_l, h_l = triples[rng.randrange(n)]
            tp_s += tp
            ref_s += r_l
            hyp_s += h_l
        samples.append(_f1(tp_s, ref_s, hyp_s))
    samples.sort()
    lo_idx = max(0, int(math.floor(0.025 * (n_resamples - 1))))
    hi_idx = min(n_resamples - 1, int(math.ceil(0.975 * (n_resamples - 1))))
    return {
        "point": point,
        "ci_low": samples[lo_idx],
        "ci_high": samples[hi_idx],
        "n_items": n,
        "n_resamples": n_resamples,
    }


def compute_pairwise_ci_significance(
    model_cis: Dict[str, Dict[str, Any]],
    *,
    lower_is_better: bool = True,
) -> List[Dict[str, Any]]:
    """
    Item 11 pairwise statistical significance check across models using 95% bootstrap CIs.
    For every pair (model_a, model_b):
      - If CI_95(A) and CI_95(B) are strictly disjoint (gap exceeds CI overlap):
        declares the strictly better model as `winner` with `statistically_significant=True`
        and `verdict="הכרעה מובהקת (95% CI)"`.
      - If CI_95(A) and CI_95(B) overlap (difference is within confidence intervals):
        sets `winner=None`, `statistically_significant=False`, and `verdict="אין הכרעה"`.
    """
    names = sorted(model_cis.keys())
    comparisons: List[Dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name = names[i]
            b_name = names[j]
            a = model_cis[a_name]
            b = model_cis[b_name]
            a_pt = float(a.get("point", 0.0))
            a_lo = float(a.get("ci_low", a_pt))
            a_hi = float(a.get("ci_high", a_pt))
            b_pt = float(b.get("point", 0.0))
            b_lo = float(b.get("ci_low", b_pt))
            b_hi = float(b.get("ci_high", b_pt))

            if lower_is_better:
                if a_hi < b_lo:
                    winner = a_name
                    sig = True
                    ci_gap = b_lo - a_hi
                elif b_hi < a_lo:
                    winner = b_name
                    sig = True
                    ci_gap = a_lo - b_hi
                else:
                    winner = None
                    sig = False
                    ci_gap = 0.0
            else:
                if a_lo > b_hi:
                    winner = a_name
                    sig = True
                    ci_gap = a_lo - b_hi
                elif b_lo > a_hi:
                    winner = b_name
                    sig = True
                    ci_gap = b_lo - a_hi
                else:
                    winner = None
                    sig = False
                    ci_gap = 0.0

            comparisons.append({
                "model_a": a_name,
                "model_b": b_name,
                "point_a": round(a_pt, 6),
                "ci_a": [round(a_lo, 6), round(a_hi, 6)],
                "point_b": round(b_pt, 6),
                "ci_b": [round(b_lo, 6), round(b_hi, 6)],
                "delta_abs": round(abs(a_pt - b_pt), 6),
                "ci_gap": round(ci_gap, 6),
                "statistically_significant": sig,
                "winner": winner,
                "verdict": f"מובהק: {winner}" if sig else "אין הכרעה",
            })
    return comparisons


# ---------------------------------------------------------------------------
# 6. Anti-Contamination Guard & Manuscript-Split Isolation Validator
# ---------------------------------------------------------------------------

def _whole_id_in_text(ms_id: str, haystack: str) -> bool:
    """
    Match `ms_id` as a whole identifier so `Vat.ebr.3` NEVER matches `Vat.ebr.30`,
    while `Vat.ebr.31` matches `BAV_Vat.ebr.31` or `MSS_Vat.ebr.31` or `Vat.ebr.31 f.5r`.
    """
    if not ms_id or not haystack:
        return False
    pattern = r"(?<![A-Za-z0-9])" + re.escape(ms_id) + r"(?![A-Za-z0-9])"
    return re.search(pattern, haystack, flags=re.IGNORECASE) is not None


def check_folio_contamination(
    entry: Dict[str, Any],
    model_id: str,
    provenance: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Determine whether `(entry, model_id)` is `clean`, `seen`, or `potential_overlap`
    based on `model_provenance.json`.
    """
    models = provenance.get("models", {})
    if model_id not in models:
        return {
            "status": "unknown_model",
            "seen": False,
            "exclude_from_clean_avg": True,
            "reason": f"Model '{model_id}' not registered in model_provenance.json",
        }

    model_info = models[model_id]
    datasets = provenance.get("datasets", {})
    haystack = " | ".join(
        str(entry.get(k, "") or "")
        for k in ("id", "manuscript_id", "shelfmark", "source_url")
    )
    entry_tags = {str(t).lower() for t in (entry.get("dataset_tags") or [])}
    entry_collection = str(entry.get("collection", "") or "").lower()

    # 0) Explicit two-track Clean Genizah tag: `seen_for_midrash_only`
    if "seen_for_midrash_only" in entry_tags and model_id == "MiDRASH_Gen_01":
        return {
            "status": "seen",
            "seen": True,
            "exclude_from_clean_avg": True,
            "reason": (
                "Tagged 'seen_for_midrash_only' under two-track Clean Genizah policy "
                "(excluded from MiDRASH_Gen_01; clean for non-Genizah engines)"
            ),
        }

    # 1) Exact training dataset & manuscript ID match -> seen=True
    for ds_id in model_info.get("training_datasets") or []:
        if ds_id.lower() in entry_tags:
            return {
                "status": "seen",
                "seen": True,
                "exclude_from_clean_avg": True,
                "reason": f"Entry tagged with training dataset '{ds_id}'",
            }
        ds_info = datasets.get(ds_id, {})
        ms_by_trad = ds_info.get("manuscripts_by_tradition") or {}
        for trad, ms_list in ms_by_trad.items():
            for ms_id in ms_list:
                if _whole_id_in_text(ms_id, haystack):
                    return {
                        "status": "seen",
                        "seen": True,
                        "exclude_from_clean_avg": True,
                        "reason": f"Matched training manuscript '{ms_id}' in {ds_id} ({trad})",
                    }

    # 2) Potential overlap collections (e.g., Cairo Genizah / CUDL / PGP)
    overlap_cols = [
        str(c).lower() for c in (model_info.get("potential_overlap_collections") or [])
    ]
    for col in overlap_cols:
        col_slug = col.replace(" ", "_")
        if (
            (col and col in entry_collection)
            or (col in entry_tags)
            or (col_slug in entry_tags)
        ):
            return {
                "status": "potential_overlap",
                "seen": False,
                "exclude_from_clean_avg": True,
                "reason": (
                    f"Collection/tag '{entry.get('collection')}' overlaps unindexed "
                    f"training pool '{col}' for {model_id}"
                ),
            }

    return {
        "status": "clean",
        "seen": False,
        "exclude_from_clean_avg": False,
        "reason": "Verified absent from model training datasets and overlap collections",
    }


def validate_manifest(
    manifest: Dict[str, Any],
    provenance: Dict[str, Any],
    *,
    references_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Audit `clean_eval_manifest.json` for:
      - Zero manuscript-level split leakage (`manuscript_id` in >1 split)
      - Zero BiblIA `seen` overlap on clean_eval / clean_holdout entries
      - Per-tradition line-pool and verified-GT-line coverage vs 150-200 budget
      - Zero raw image binaries in `references_dir` (if provided)
    """
    entries = manifest.get("entries") or []
    target_min = int((manifest.get("target_lines_per_tradition") or {}).get("min", 150))
    target_rec = int((manifest.get("target_lines_per_tradition") or {}).get("recommended", 200))

    ms_splits: Dict[str, set[str]] = defaultdict(set)
    duplicate_ids: List[str] = []
    seen_entry_ids: set[str] = set()
    biblia_leaks: List[Dict[str, Any]] = []

    tradition_stats: Dict[str, Dict[str, Any]] = {}
    for trad in manifest.get("traditions") or []:
        tradition_stats[trad] = {
            "clean_eval_folios": 0,
            "clean_holdout_folios": 0,
            "clean_eval_expected_lines": 0,
            "clean_holdout_expected_lines": 0,
            "clean_eval_verified_gt_lines": 0,
            "clean_holdout_verified_gt_lines": 0,
            "non_genizah_clean_eval_expected_lines": 0,
            "pool_meets_min_target": False,
            "gt_meets_min_target": False,
        }

    for entry in entries:
        eid = str(entry.get("id", ""))
        if eid in seen_entry_ids:
            duplicate_ids.append(eid)
        seen_entry_ids.add(eid)

        ms_id = str(entry.get("manuscript_id", "")).strip()
        split = str(entry.get("split", "")).strip()
        if ms_id and split:
            ms_splits[ms_id].add(split)

        trad = str(entry.get("tradition", "unknown"))
        if trad not in tradition_stats:
            tradition_stats[trad] = {
                "clean_eval_folios": 0,
                "clean_holdout_folios": 0,
                "clean_eval_expected_lines": 0,
                "clean_holdout_expected_lines": 0,
                "clean_eval_verified_gt_lines": 0,
                "clean_holdout_verified_gt_lines": 0,
                "non_genizah_clean_eval_expected_lines": 0,
                "pool_meets_min_target": False,
                "gt_meets_min_target": False,
            }

        exp_lines = int(entry.get("expected_lines", 0) or 0)
        gt_lines = int(entry.get("verified_gt_lines", 0) or 0)
        tags = {str(t).lower() for t in (entry.get("dataset_tags") or [])}
        if split == "clean_eval":
            tradition_stats[trad]["clean_eval_folios"] += 1
            tradition_stats[trad]["clean_eval_expected_lines"] += exp_lines
            tradition_stats[trad]["clean_eval_verified_gt_lines"] += gt_lines
            if "cairo_genizah" not in tags:
                tradition_stats[trad]["non_genizah_clean_eval_expected_lines"] += exp_lines
        elif split == "clean_holdout":
            tradition_stats[trad]["clean_holdout_folios"] += 1
            tradition_stats[trad]["clean_holdout_expected_lines"] += exp_lines
            tradition_stats[trad]["clean_holdout_verified_gt_lines"] += gt_lines

        # Verify against BiblIA_01
        if "BiblIA_01" in (provenance.get("models") or {}):
            chk = check_folio_contamination(entry, "BiblIA_01", provenance)
            if chk["seen"]:
                biblia_leaks.append({"id": eid, "manuscript_id": ms_id, "reason": chk["reason"]})

    for trad, st in tradition_stats.items():
        st["pool_meets_min_target"] = st["clean_eval_expected_lines"] >= target_min
        st["gt_meets_min_target"] = st["clean_eval_verified_gt_lines"] >= target_min
        st["pool_deficit_to_min"] = max(0, target_min - st["clean_eval_expected_lines"])
        st["gt_deficit_to_min"] = max(0, target_min - st["clean_eval_verified_gt_lines"])
        st["target_min"] = target_min
        st["target_recommended"] = target_rec

    split_leaks = {ms: sorted(s) for ms, s in ms_splits.items() if len(s) > 1}

    stray_images: List[str] = []
    img_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}
    if references_dir and references_dir.exists():
        for p in sorted(references_dir.rglob("*")):
            if "visual_charts" in p.parts:
                continue
            if p.is_file() and p.suffix.lower() in img_exts:
                stray_images.append(str(p))
    for entry in entries:
        src = str(entry.get("source_url") or "")
        if src and not src.startswith(("http://", "https://")):
            if Path(src).suffix.lower() in img_exts:
                stray_images.append(src)

    gt_status_counts: Counter[str] = Counter()
    human_verified_lines = 0
    draft_agent_lines = 0
    genre_counts: Dict[str, Dict[str, int]] = {
        "biblical": {"clean_eval_folios": 0, "clean_eval_gt_lines": 0, "clean_eval_expected_lines": 0},
        "non_biblical": {"clean_eval_folios": 0, "clean_eval_gt_lines": 0, "clean_eval_expected_lines": 0},
    }
    subgenre_gt_lines: Counter[str] = Counter()
    holdout_pending_folios: List[str] = []

    for entry in entries:
        gst = str(entry.get("gt_status") or "pending_scholar_diplomatic_gt")
        gt_status_counts[gst] += 1
        gl = int(entry.get("verified_gt_lines", 0) or 0)
        el = int(entry.get("expected_lines", 0) or 0)
        if gst == "verified_diplomatic_gt" and entry.get("verified_by"):
            human_verified_lines += gl
        elif gst == "draft_agent_gt":
            draft_agent_lines += gl

        split = str(entry.get("split", "")).strip()
        genre = str(entry.get("genre") or "unspecified").strip()
        subgenre = str(entry.get("subgenre") or "unspecified").strip()
        if split == "clean_eval":
            if genre not in genre_counts:
                genre_counts[genre] = {"clean_eval_folios": 0, "clean_eval_gt_lines": 0, "clean_eval_expected_lines": 0}
            genre_counts[genre]["clean_eval_folios"] += 1
            genre_counts[genre]["clean_eval_gt_lines"] += gl
            genre_counts[genre]["clean_eval_expected_lines"] += el
            subgenre_gt_lines[subgenre] += gl
        elif split == "clean_holdout" and gl == 0:
            holdout_pending_folios.append(str(entry.get("id", "")))

    # Item 6: explicit frozen clean_holdout readiness check per tradition
    holdout_ready_per_tradition = {
        trad: (st["clean_holdout_verified_gt_lines"] > 0)
        for trad, st in tradition_stats.items()
    }
    holdout_all_ready = bool(holdout_ready_per_tradition) and all(holdout_ready_per_tradition.values())
    holdout_warning = (
        None
        if holdout_all_ready
        else (
            "FROZEN HOLDOUT INCOMPLETE: 0 transcribed lines in clean_holdout for traditions "
            + ", ".join(sorted(t for t, ok in holdout_ready_per_tradition.items() if not ok))
            + f" (queued folios: {', '.join(holdout_pending_folios)})."
        )
    )

    # Item 10 & Hark audit #5: layout line bbox/polygon audit across eval_gt files
    # Strictly exclude `layout_status == "estimated"` bboxes from measured layout counts!
    gt_folios_scanned = 0
    gt_folios_with_polygons = 0
    gt_folios_with_estimated_bboxes = 0
    gt_lines_scanned = 0
    gt_lines_with_polygons = 0
    gt_lines_with_estimated_bboxes = 0
    cod95_status = "not_in_manifest"
    for entry in entries:
        if entry.get("id") == "bsb-cod-hebr-95-151r":
            cod95_status = str(entry.get("gt_status") or "pending_scholar_diplomatic_gt")
        gt_rel = entry.get("gt_path")
        if references_dir and gt_rel:
            gt_fp = references_dir / gt_rel
            if gt_fp.is_file():
                gt_folios_scanned += 1
                try:
                    gdoc = _load_json(gt_fp)
                    folio_layout_status = str(
                        gdoc.get("layout_status") or entry.get("layout_status") or ""
                    ).strip().lower()
                    glines = gdoc.get("lines") or []
                    folio_has_measured_poly = False
                    folio_has_estimated_bbox = False
                    for gln in glines:
                        gt_lines_scanned += 1
                        has_geom = bool(gln.get("bbox") or gln.get("polygon"))
                        line_layout_status = str(
                            gln.get("layout_status") or folio_layout_status
                        ).strip().lower()
                        if has_geom:
                            if line_layout_status == "estimated":
                                gt_lines_with_estimated_bboxes += 1
                                folio_has_estimated_bbox = True
                            else:
                                gt_lines_with_polygons += 1
                                folio_has_measured_poly = True
                    if folio_has_measured_poly:
                        gt_folios_with_polygons += 1
                    elif folio_has_estimated_bbox:
                        gt_folios_with_estimated_bboxes += 1
                except Exception:
                    pass

    layout_polygons_audit = {
        "total_gt_folios": gt_folios_scanned,
        "folios_with_line_polygons": gt_folios_with_polygons,
        "folios_with_measured_line_polygons": gt_folios_with_polygons,
        "folios_with_estimated_bboxes": gt_folios_with_estimated_bboxes,
        "total_gt_lines": gt_lines_scanned,
        "lines_with_bbox_or_polygon": gt_lines_with_polygons,
        "lines_with_measured_polygons": gt_lines_with_polygons,
        "lines_with_estimated_bboxes": gt_lines_with_estimated_bboxes,
        "cod_hebr_95_status": cod95_status,
        "warning": (
            None
            if (gt_folios_scanned > 0 and gt_folios_with_polygons == gt_folios_scanned)
            else (
                f"LAYOUT POLYGONS MISSING: {gt_folios_with_polygons}/{gt_folios_scanned} GT folios "
                f"({gt_lines_with_polygons}/{gt_lines_scanned} lines) contain measured bbox/polygon geometry "
                f"({gt_folios_with_estimated_bboxes} folios / {gt_lines_with_estimated_bboxes} lines carry "
                f"layout_status='estimated' for review crops only and are excluded from Line F1 / Kendall tau); "
                f"Line F1 & reading-order Kendall tau remain unmeasured on GT until image-measured polygons are annotated "
                f"(BSB Cod.hebr.95 Talmud status: {cod95_status})."
            )
        ),
    }

    # Per-(tradition, genre) GT coverage & genre-label sync audit
    by_tg_stats: Dict[str, Dict[str, Any]] = {}
    gt_genre_mismatches: List[Dict[str, Any]] = []
    for entry in entries:
        fid = str(entry.get("id") or "")
        trad = str(entry.get("tradition") or "unknown").strip()
        genre = str(entry.get("genre") or "unspecified").strip()
        split = str(entry.get("split") or "").strip()
        gl = int(entry.get("verified_gt_lines", 0) or 0)
        el = int(entry.get("expected_lines", 0) or 0)
        tg_key = f"{trad}::{genre}"
        if tg_key not in by_tg_stats:
            by_tg_stats[tg_key] = {
                "tradition": trad,
                "genre": genre,
                "total_folios": 0,
                "gt_folios": 0,
                "total_expected_lines": 0,
                "total_gt_lines": 0,
                "clean_eval_gt_lines": 0,
                "clean_holdout_gt_lines": 0,
                "total_gt_chars": 0,
            }
        by_tg_stats[tg_key]["total_folios"] += 1
        by_tg_stats[tg_key]["total_expected_lines"] += el
        if gl > 0:
            by_tg_stats[tg_key]["gt_folios"] += 1
            by_tg_stats[tg_key]["total_gt_lines"] += gl
            if split == "clean_eval":
                by_tg_stats[tg_key]["clean_eval_gt_lines"] += gl
            elif split == "clean_holdout":
                by_tg_stats[tg_key]["clean_holdout_gt_lines"] += gl
        gt_rel = entry.get("gt_path")
        if references_dir and gt_rel:
            gt_fp = references_dir / gt_rel
            if gt_fp.is_file():
                try:
                    gdoc = _load_json(gt_fp)
                    g_genre = str(gdoc.get("genre") or "").strip()
                    if g_genre != genre or genre not in ("biblical", "non_biblical"):
                        gt_genre_mismatches.append({
                            "folio_id": fid,
                            "manifest_genre": genre,
                            "gt_file_genre": gdoc.get("genre"),
                        })
                    g_chars = sum(
                        len(extract_channels(str(ln.get("gt_text") or ""))["letters"])
                        for ln in (gdoc.get("lines") or [])
                    )
                    by_tg_stats[tg_key]["total_gt_chars"] += g_chars
                except Exception:
                    pass

    empty_tg_groups = sorted(
        tg
        for tg, st in by_tg_stats.items()
        if st["total_gt_lines"] == 0 or (references_dir is not None and st["gt_folios"] > 0 and st["total_gt_chars"] == 0)
    )

    passed = (
        len(split_leaks) == 0
        and len(duplicate_ids) == 0
        and len(biblia_leaks) == 0
        and len(stray_images) == 0
        and len(gt_genre_mismatches) == 0
        and len(empty_tg_groups) == 0
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "valid": passed,
        "total_entries": len(entries),
        "unique_manuscripts": len(ms_splits),
        "duplicate_entry_ids": duplicate_ids,
        "manuscript_split_leaks": split_leaks,
        "biblia_contamination_leaks": biblia_leaks,
        "stray_image_binaries": stray_images,
        "gt_genre_mismatches": gt_genre_mismatches,
        "empty_tradition_genre_groups": empty_tg_groups,
        "gt_status_counts": dict(gt_status_counts),
        "human_verified_gt_lines": human_verified_lines,
        "draft_agent_gt_lines": draft_agent_lines,
        "evaluation_basis_label": (
            "מול אמת מידה מאומתת (verified_diplomatic_gt)"
            if (human_verified_lines > 0 and draft_agent_lines == 0)
            else "מול טיוטה (draft_agent_gt — טרם אומתה בידי חוקר)"
        ),
        "by_genre": genre_counts,
        "by_tradition_genre": dict(sorted(by_tg_stats.items())),
        "subgenre_gt_lines": dict(subgenre_gt_lines),
        "non_biblical_expansion_targets": manifest.get("non_biblical_expansion_targets"),
        "holdout_readiness": {
            "ready_per_tradition": holdout_ready_per_tradition,
            "all_traditions_ready": holdout_all_ready,
            "pending_holdout_folios": holdout_pending_folios,
            "warning": holdout_warning,
        },
        "layout_polygons_audit": layout_polygons_audit,
        "traditions": tradition_stats,
    }


def build_contamination_matrix(
    manifest: Dict[str, Any],
    provenance: Dict[str, Any],
    model_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute exact (entry, model) contamination status matrix."""
    all_models = list(model_ids) if model_ids else sorted((provenance.get("models") or {}).keys())
    entries = manifest.get("entries") or []
    matrix: Dict[str, Dict[str, Dict[str, Any]]] = {}
    summary_by_model: Dict[str, Dict[str, int]] = {}

    for m in all_models:
        summary_by_model[m] = {"clean": 0, "seen": 0, "potential_overlap": 0, "unknown_model": 0}

    for entry in entries:
        eid = str(entry["id"])
        matrix[eid] = {}
        for m in all_models:
            res = check_folio_contamination(entry, m, provenance)
            matrix[eid][m] = res
            st = res["status"]
            summary_by_model[m][st] = summary_by_model[m].get(st, 0) + 1

    return {
        "schema_version": SCHEMA_VERSION,
        "models": all_models,
        "summary_by_model": summary_by_model,
        "matrix": matrix,
    }


# ---------------------------------------------------------------------------
# 7. 10% Residual-Error Audit Sampler & Scorer
# ---------------------------------------------------------------------------

def sample_residual_audit(
    approved_lines: Sequence[Dict[str, Any]],
    *,
    rate: float = 0.10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """
    Deterministically select `rate` (default 10%) of approved lines for full
    paleographic re-audit, stratified by `tradition` when present.
    """
    if not approved_lines or rate <= 0.0:
        return []
    rng = random.Random(seed)
    by_trad: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for line in approved_lines:
        by_trad[str(line.get("tradition", "unspecified"))].append(dict(line))

    selected: List[Dict[str, Any]] = []
    for trad in sorted(by_trad.keys()):
        bucket = by_trad[trad]
        # Sort deterministically before shuffling
        bucket.sort(key=lambda x: (str(x.get("folio_id", "")), str(x.get("line_id", ""))))
        k = max(1, int(math.ceil(len(bucket) * rate)))
        k = min(k, len(bucket))
        indices = list(range(len(bucket)))
        rng.shuffle(indices)
        chosen = sorted(indices[:k])
        for idx in chosen:
            item = dict(bucket[idx])
            item["audit_sampled"] = True
            selected.append(item)
    return selected


def compute_residual_error_rate(
    audited_lines: Sequence[Dict[str, Any]],
    *,
    seed: int = 42,
    n_resamples: int = 1000,
) -> Dict[str, Any]:
    """
    Compute post-review residual error rate on audited lines against the v5.1
    gate (`<= 0.2%`). Each item expects `approved_text` and `audit_gt_text`
    (canonical diplomatic).
    """
    pairs: List[Tuple[float, float]] = []
    total_err = 0
    total_ref = 0
    for item in audited_lines:
        gt_l = extract_channels(str(item.get("audit_gt_text", "")))["letters"]
        app_l = extract_channels(str(item.get("approved_text", "")))["letters"]
        m = compute_cer_wer(gt_l, app_l)
        total_err += m["char_errors"]
        total_ref += m["char_ref_len"]
        pairs.append((float(m["char_errors"]), float(m["char_ref_len"])))

    ci = bootstrap_ratio_ci(pairs, n_resamples=n_resamples, seed=seed, empty_value=0.0)
    return {
        "audited_lines": len(audited_lines),
        "residual_errors": total_err,
        "audited_ref_chars": total_ref,
        "residual_error_rate": ci["point"],
        "ci_95": [ci["ci_low"], ci["ci_high"]],
        "passes_gate": ci["point"] <= TARGETS["residual_error_rate_max"],
        "target_max": TARGETS["residual_error_rate_max"],
    }


# ---------------------------------------------------------------------------
# 8. Blind Disagreement Review Pack Generator (Stage 1c)
# ---------------------------------------------------------------------------

_FINAL_LETTERS_MAP = str.maketrans("ךםןףץ", "כמנפצ")
_HEBREW_BASE_LETTERS_RE = re.compile(r"[א-ת]+")
_BLIND_BRACKETED_PLACEHOLDER_RE = re.compile(
    r"\[\.\.\.(?:\d+\.\.\.)?\]|\[…\]|\[\?\]|\[קו\]|\[שם:([^\[\]]+)\]|\[ראשית:([^\[\]]+)\]|\[תיקון:([^\[\]]+)\]"
)
# Delimiters/marks that may wrap or attach inside a word without splitting it
_BLIND_INLINE_STRIP_CHARS = frozenset(
    "⟦⟧⟨⟩<>{}[]()׳״'\"’ʼʹ”″˙\u0307\u0305\u0304\u05BF‿"
)
# Characters permitted in source-agnostic blind display (Hebrew base letters, ASCII alnum, space)
_BLIND_ALLOWED_RE = re.compile(r"[^\u05D0-\u05EA0-9A-Za-z\s]")
_MATRES_RE = re.compile(r"[וי]")


def _unwrap_diplomatic_tags_for_letters(text: str) -> str:
    """
    Unwrap diplomatic tag containers (`[שם:יי]` -> `יי`, `[ראשית:בז]` -> `בז`,
    `[תיקון:אב]` -> `אב`) WITHOUT inserting word breaks (so `ד[שם:יוי]` -> `דיוי`),
    and replace non-letter placeholders (`[...]`, `[?]`, `[קו]`) with spaces.
    """
    def _repl(m: re.Match[str]) -> str:
        inner = m.group(1) or m.group(2) or m.group(3)
        if inner is not None:
            return inner
        return " "

    return _BLIND_BRACKETED_PLACEHOLDER_RE.sub(_repl, str(text or ""))


def normalize_for_disagreement(text: str) -> str:
    """
    Normalize a reading for letter-level disagreement detection per v5.1 review spec:
      1. Canonicalize diplomatic dialect and unwrap `[שם:X]`/`[ראשית:X]`/`[תיקון:X]`
         (dropping tag labels `שם`/`ראשית`/`תיקון`/`קו`) so markup labels never leak
         as Hebrew letters.
      2. NFKD decomposition + strip Hebrew niqqud & cantillation (U+0591-U+05C7).
      3. Fold final Hebrew letters (ך->כ, ם->מ, ן->נ, ף->פ, ץ->צ).
      4. Keep ALL Hebrew base letters ([א-ת]) — including matres lectionis (ו/י) —
         so EVERY plene/defective (כתיב מלא/חסר) or consonant difference between
         any engine and the draft triggers a mandatory review item.
    """
    s = normalize_diplomatic_dialect(str(text or ""), dialect="canonical")
    s = _unwrap_diplomatic_tags_for_letters(s)
    s = s.replace("\uFB4F", "אל").replace("\u05F2", "יי")
    norm = unicodedata.normalize("NFKD", s)
    norm = "".join(ch for ch in norm if not ("\u0591" <= ch <= "\u05C7"))
    norm = norm.translate(_FINAL_LETTERS_MAP)
    return "".join(_HEBREW_BASE_LETTERS_RE.findall(norm))


def is_plene_defective_diff(text_a: str, text_b: str) -> bool:
    """
    Return True when two readings differ in base Hebrew letters (e.g. אחותם vs אחתם,
    שלוחה vs שלחה, דיי vs דיוי) ONLY by matres lectionis (ו/י).
    Used to audit anti-normalization compliance: every such difference MUST become a
    review item and must NEVER be silently harmonized to a known printed text.
    """
    na = normalize_for_disagreement(text_a)
    nb = normalize_for_disagreement(text_b)
    if not na or not nb or na == nb:
        return False
    return _MATRES_RE.sub("", na) == _MATRES_RE.sub("", nb)


def has_word_level_plene_defective_diff(text_a: str, text_b: str) -> bool:
    """
    Return True when two lines have ANY line-level OR word-level plene/defective
    (`ו`/`י`) orthography difference (even if another word in the line also differs).
    """
    if is_plene_defective_diff(text_a, text_b):
        return True
    wa = [normalize_for_disagreement(w) for w in normalize_for_blind_display(text_a).split()]
    wb = [normalize_for_disagreement(w) for w in normalize_for_blind_display(text_b).split()]
    wa = [w for w in wa if w]
    wb = [w for w in wb if w]
    if not wa or not wb:
        return False
    skeleton_b: Dict[str, set[str]] = defaultdict(set)
    for w in wb:
        sk = _MATRES_RE.sub("", w)
        if len(sk) >= 2:
            skeleton_b[sk].add(w)
    for w in wa:
        sk = _MATRES_RE.sub("", w)
        if len(sk) >= 2 and sk in skeleton_b and w not in skeleton_b[sk]:
            return True
    return False


def normalize_for_blind_display(text: str) -> str:
    """
    Normalize ANY candidate reading (draft_agent_gt, MiDRASH_Gen_01, BiblIA_01,
    rediscover_codex_biblia_ft, etc.) into a uniform, source-agnostic display
    string with ZERO diplomatic or engine-specific markup so the scholar cannot
    infer which option came from the draft or from a specific HTR model:
      - Strips diplomatic layer markers (`⟦⟧`, `~`, `<>`, `⟨⟩`, `{}`, `[...]`, `[?]`,
        `[שם:...]`, `[ראשית:...]`, `[תיקון:...]`, `[קו]`, `‿`, `⸫`, `⟁`, `[]`, `()`).
      - Strips engine-specific punctuation/diacritics (`:`, `.`, `/`, `˙`, `↑`, `׳`, `״`, `̅`, `̄`, niqqud).
      - Preserves inner visible letters WITHOUT splitting prefixed words
        (e.g. `ו<ל>כל` -> `ולכל`, `⟦בז⟧` -> `בז`, `ד[שם:יוי]` -> `דיוי`).
      - Original diplomatic markup is retained privately inside `blinding_key`.
    """
    s = normalize_diplomatic_dialect(str(text or ""), dialect="canonical")
    # Unwrap tagged content inline ([שם:יי] -> יי, ד[שם:יוי] -> דיוי) and drop [...] / [?] / [קו]
    s = _unwrap_diplomatic_tags_for_letters(s)
    # Fold Hebrew ligatures uniformly
    s = s.replace("\uFB4F", "אל").replace("\u05F2", "יי")
    # Strip vocalization, cantillation, and combining marks
    s = unicodedata.normalize("NFKD", s)
    s = "".join(
        ch for ch in s
        if not ("\u0591" <= ch <= "\u05C7") and ch not in ("\u0307", "\u0305", "\u0304")
    )
    s = unicodedata.normalize("NFC", s)
    # Remove inline diplomatic/abbreviation brackets without splitting host words
    s = "".join("" if ch in _BLIND_INLINE_STRIP_CHARS else ch for ch in s)
    # Replace remaining separators (~, :, ., /, ↑, ⸫, ⟁, etc.) with spaces
    s = _BLIND_ALLOWED_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def build_blind_review_pack(
    lines: Sequence[Dict[str, Any]],
    *,
    audit_rate: float = 0.10,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Build a blind review pack for `review_disagreements.html` per v5.1 Stage 1c:
    - A line is flagged as a disagreement whenever at least one engine reading differs
      from the draft/another reading in ANY base letter (after stripping niqqud/cantillation
      and normalizing final letters via `normalize_for_disagreement`), OR when explicit
      `flagged_indices` / `flagged_spans` are supplied.
    - Includes all disagreement lines PLUS a deterministic `audit_rate` (default 10%)
      full-line audit sample of ALL lines.
    - Presents ALL candidate options in uniform, source-agnostic plain Hebrew via
      `normalize_for_blind_display` (zero `⟦⟧`, `~`, `<>`, `{}`, or engine punctuation
      in public options) so diplomatic markup never leaks source identity.
    - Stores original canonical diplomatic readings privately inside `blinding_key`.
    - Strips ALL model/source names from public options, shuffles option order and item
      order deterministically with `seed`.
    - Returns `(public_review_pack, private_blinding_key)`.
    """
    rng = random.Random(seed)
    sorted_lines = sorted(
        lines,
        key=lambda x: (str(x.get("folio_id", "")), str(x.get("line_id", ""))),
    )

    n = len(sorted_lines)
    audit_k = max(1, int(math.ceil(n * audit_rate))) if n > 0 and audit_rate > 0 else 0
    all_indices = list(range(n))
    rng.shuffle(all_indices)
    audit_set = set(all_indices[:audit_k])

    review_items: List[Dict[str, Any]] = []
    blinding_key: Dict[str, Any] = {"seed": seed, "items": {}}

    for idx, line in enumerate(sorted_lines):
        raw_cands: Dict[str, str] = {
            str(src): str(txt)
            for src, txt in sorted((line.get("candidates") or {}).items())
            if str(txt or "").strip()
        }
        diplomatic_by_source = {
            src: normalize_diplomatic_dialect(txt)
            for src, txt in sorted(raw_cands.items())
        }
        blind_by_source = {
            src: normalize_for_blind_display(txt)
            for src, txt in sorted(diplomatic_by_source.items())
            if normalize_for_blind_display(txt)
        }
        # Deduplicate identical blind-normalized readings into distinct blind options
        clusters: Dict[str, List[str]] = defaultdict(list)
        for src, btxt in blind_by_source.items():
            clusters[btxt].append(src)

        # Item 3: Letter-level disagreement after niqqud stripping & final-letter folding
        letter_forms = {
            normalize_for_disagreement(txt)
            for txt in diplomatic_by_source.values()
        }
        letter_forms_nonempty = {f for f in letter_forms if f}
        has_letter_disagreement = (
            len(letter_forms) > 1
            if len(diplomatic_by_source) > 1 and (letter_forms_nonempty or len(clusters) > 1)
            else False
        )
        has_disagreement = (
            has_letter_disagreement
            or bool(line.get("flagged_indices"))
            or bool(line.get("flagged_spans"))
        )
        is_full_audit = idx in audit_set

        if not has_disagreement and not is_full_audit:
            continue

        distinct_readings = sorted(clusters.keys())
        rng.shuffle(distinct_readings)

        item_id = f"rev_{idx:05d}"
        blind_options: List[Dict[str, Any]] = []
        opt_map: Dict[str, List[str]] = {}
        opt_diplomatic_map: Dict[str, Dict[str, str]] = {}
        for opt_idx, reading in enumerate(distinct_readings):
            opt_id = f"opt_{chr(ord('a') + opt_idx)}"
            blind_options.append({"option_id": opt_id, "text": reading})
            srcs = clusters[reading]
            opt_map[opt_id] = srcs
            opt_diplomatic_map[opt_id] = {
                s: diplomatic_by_source[s] for s in srcs if s in diplomatic_by_source
            }

        review_mode = (
            "full_line_audit_with_disagreement"
            if (is_full_audit and has_disagreement)
            else ("full_line_audit" if is_full_audit else "disagreement_only")
        )

        item_obj: Dict[str, Any] = {
            "review_id": item_id,
            "folio_id": line.get("folio_id", ""),
            "line_id": line.get("line_id", ""),
            "tradition": line.get("tradition", ""),
            "crop_url": line.get("crop_url", ""),
            "review_mode": review_mode,
            "options": blind_options,
        }
        if line.get("column") is not None:
            item_obj["column"] = line["column"]
        if line.get("line_in_column") is not None:
            item_obj["line_in_column"] = line["line_in_column"]
        if line.get("master_image_url"):
            item_obj["master_image_url"] = line["master_image_url"]
        if line.get("crop_region"):
            item_obj["crop_region"] = line["crop_region"]
        if line.get("target_rel"):
            item_obj["target_rel"] = line["target_rel"]
        # Blind image-only crop of next line start (NEVER expose draft text `next_line_start`!)
        if line.get("next_line_start_crop_url"):
            item_obj["next_line_start_crop_url"] = line["next_line_start_crop_url"]
        if line.get("next_line_start_crop_region"):
            item_obj["next_line_start_crop_region"] = line["next_line_start_crop_region"]
        if line.get("next_line_id"):
            item_obj["next_line_id"] = line["next_line_id"]

        plene_defective_disagreement = False
        if has_letter_disagreement and len(distinct_readings) >= 2:
            for r_i in range(len(distinct_readings)):
                for r_j in range(r_i + 1, len(distinct_readings)):
                    if has_word_level_plene_defective_diff(distinct_readings[r_i], distinct_readings[r_j]):
                        plene_defective_disagreement = True
                        break
                if plene_defective_disagreement:
                    break

        review_items.append(item_obj)
        blinding_key["items"][item_id] = {
            "folio_id": line.get("folio_id", ""),
            "line_id": line.get("line_id", ""),
            "review_mode": review_mode,
            "has_letter_disagreement": has_letter_disagreement,
            "plene_defective_disagreement": plene_defective_disagreement,
            "option_sources": opt_map,
            "option_diplomatic_readings": opt_diplomatic_map,
            "raw_diplomatic_by_source": diplomatic_by_source,
        }

    # Randomize presentation order so scholar never sees sequential source patterns
    rng.shuffle(review_items)

    disagree_only_n = sum(1 for it in review_items if it["review_mode"] == "disagreement_only")
    audit_disagree_n = sum(1 for it in review_items if it["review_mode"] == "full_line_audit_with_disagreement")
    audit_only_n = sum(1 for it in review_items if it["review_mode"] == "full_line_audit")

    public_pack = {
        "schema_version": SCHEMA_VERSION,
        "blinded": True,
        "source_labels_exposed": False,
        "diplomatic_markup_stripped": True,
        "seed": seed,
        "audit_rate": audit_rate,
        "total_input_lines": n,
        "total_review_items": len(review_items),
        "disagreement_only_items": disagree_only_n,
        "full_line_audit_with_disagreement_items": audit_disagree_n,
        "full_line_audit_only_items": audit_only_n,
        "disagreement_items_total": disagree_only_n + audit_disagree_n,
        "full_line_audit_items": audit_disagree_n + audit_only_n,
        "items": review_items,
    }
    return public_pack, blinding_key


_AGENT_REVIEWER_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])(?:hark|agent|adjudicator|claude|gemini|gpt|openai|anthropic|llm|bot|auto|ai)(?:$|[^A-Za-z0-9])|סוכן",
    re.IGNORECASE,
)
_HIGH_CONFIDENCE_STRINGS = frozenset({
    "high", "certain", "very_high", "sure", "confident", "ודאי", "גבוה", "גבוהה",
})

# Canonical per-manuscript Divine Name sign tags (v5.1.1)
_FOLIO_CANONICAL_DIVINE_NAME_TAG: Dict[str, str] = {
    "bl-or-2211-148r": "[שם:ייי]",
    "bl-or-2211-149r": "[שם:ייי]",
    "vat-ebr-30-50v": "[שם:יי]",
    "bl-or-1467-58r": "[שם:יוי]",
}
_FOLIO_LINE_CANONICAL_DIVINE_NAME_TAG: Dict[Tuple[str, str], str] = {
    ("bsb-cod-hebr-2-98r", "L055"): "[שם:משולש]",
}
_BARE_DIVINE_YY_RE = re.compile(r"(?<![א-ת])(ייי?)(?![א-ת])")


def normalize_divine_name_for_folio(folio_id: str, line_id: str, text: str) -> str:
    """
    Unify Divine Name sign tags according to each manuscript's paleographic form:
      - Or 2211 (148r, 149r) -> `[שם:ייי]`
      - Vat.ebr.30 (50v) -> `[שם:יי]`
      - Or 1467 (58r) -> `[שם:יוי]`
      - BSB Cod.hebr.2 98r L055 -> `[שם:משולש]`
    Leaves full Tetragrammaton (`יהוה`) untouched.
    """
    s = unicodedata.normalize("NFC", text or "")
    target_tag = _FOLIO_LINE_CANONICAL_DIVINE_NAME_TAG.get((folio_id, line_id)) or _FOLIO_CANONICAL_DIVINE_NAME_TAG.get(folio_id)
    if not target_tag:
        return s
    # Replace any existing [שם:...] tag with the manuscript's canonical tag
    s = DIVINE_NAME_TAG_RE.sub(target_tag, s)
    # Also wrap any stray bare יי / ייי outside tags
    if "[שם:" not in s:
        s = _BARE_DIVINE_YY_RE.sub(target_tag, s)
    else:
        parts = re.split(r"(\[שם:[^\[\]]+\])", s)
        for idx in range(0, len(parts), 2):
            parts[idx] = _BARE_DIVINE_YY_RE.sub(target_tag, parts[idx])
        s = "".join(parts)
    return s


def _preserve_diplomatic_marks_from_draft(old_txt: str, new_txt: str) -> str:
    """
    When applying an R1+R2 update (without R3 v5.1.1 marks) onto an existing draft,
    never silently strip existing diplomatic marks (`~`, `⟦...⟧`, `[שם:...]`, etc.).
    """
    old_s = unicodedata.normalize("NFC", (old_txt or "").strip())
    new_s = unicodedata.normalize("NFC", (new_txt or "").strip())
    if not old_s or not new_s:
        return new_s or old_s

    # Preserve [שם:...] tags if old had one and new replaced it with bare יי/ייי/יוי
    old_tags = DIVINE_NAME_TAG_RE.findall(old_s)
    if old_tags and "[שם:" not in new_s:
        canon_tag = f"[שם:{old_tags[0]}]"
        new_s = re.sub(r"(?<![א-ת])(ייי?|יוי)(?![א-ת])", canon_tag, new_s)

    # Preserve trailing anticipation ⟦...⟧ if present in old and absent in new
    m_ant = re.search(r"(⟦[^⟦⟧]+⟧)\s*(?:~)?\s*$", old_s)
    if m_ant and "⟦" not in new_s:
        ant_inner = m_ant.group(1)[1:-1]
        # Replace bare trailing anticipation letters or append if stripped
        if re.search(rf"(?:^|\s){re.escape(ant_inner)}\s*$", new_s):
            new_s = re.sub(rf"({re.escape(ant_inner)})\s*$", m_ant.group(1), new_s)
        elif re.search(rf"\{{{re.escape(ant_inner)}\}}\s*$", new_s):
            new_s = re.sub(rf"\{{{re.escape(ant_inner)}\}}\s*$", m_ant.group(1), new_s)

    # Preserve trailing line-filler `~` if present in old and absent in new
    if old_s.endswith("~") and not new_s.endswith("~"):
        new_s = f"{new_s} ~"

    return new_s


def classify_reviewer_role(verified_by: Optional[str], reviewer_type: Optional[str] = None) -> str:
    """
    Distinguish a human scholar from an automated AI agent based on explicit
    `reviewer_type` or `verified_by` identity. Only human scholars can promote
    `gt_status` to `verified_diplomatic_gt` or be credited with `scholar_custom_edits`.
    """
    rt = str(reviewer_type or "").strip().lower()
    if rt in ("agent", "ai", "ai_agent", "automated", "bot", "double_read_agent"):
        return "agent"
    if rt in ("scholar", "human", "human_scholar"):
        return "scholar" if str(verified_by or "").strip() else "agent"
    vb = str(verified_by or "").strip()
    if not vb:
        return "agent"
    if _AGENT_REVIEWER_RE.search(vb):
        return "agent"
    return "scholar"


def _is_high_confidence(conf: Any, min_numeric: float = 0.90) -> bool:
    if isinstance(conf, bool):
        return conf
    if isinstance(conf, (int, float)):
        return float(conf) >= min_numeric
    s = str(conf or "").strip().lower()
    if s in _HIGH_CONFIDENCE_STRINGS:
        return True
    try:
        return float(s) >= min_numeric
    except ValueError:
        return False


def _extract_decision_text(dec: Dict[str, Any]) -> str:
    for k in ("diplomatic_gt_text", "final_text", "chosen_text", "text", "reading"):
        val = dec.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def merge_review_decisions(
    gt_doc: Dict[str, Any],
    decisions_doc: Dict[str, Any],
    blinding_key: Dict[str, Any],
    *,
    mode: str = "standard",
    second_decisions_doc: Optional[Dict[str, Any]] = None,
    min_numeric_confidence: float = 0.90,
) -> Dict[str, Any]:
    """
    Merge exported review decisions JSON with its private `<folio_id>_blinding_key.json`
    from `benchmarks/review_keys/`:
      - Attributes custom edits strictly by `verified_by` / reviewer role
        (`scholar_custom_edits` ONLY for human scholars; `agent_custom_edits` +
        `custom_edits_by_reviewer` for AI agents — never mislabeled as scholar).
      - Supports `mode="agent_double_read"`: accepts a line update ONLY when TWO
        independent blind reads agree with high confidence; escalates all remaining
        lines to the human scholar and ALWAYS keeps `gt_status = "draft_agent_gt"`.
      - Promotes `gt_status` to `"verified_diplomatic_gt"` ONLY on human scholar
        sign-off (`reviewer_role == "scholar"` and `approved == True`).
    """
    if mode == "agent_double_read":
        return merge_agent_double_read(
            gt_doc,
            decisions_doc,
            second_decisions_doc=second_decisions_doc,
            blinding_key=blinding_key,
            min_numeric_confidence=min_numeric_confidence,
        )

    updated = json.loads(json.dumps(gt_doc))
    key_items = (blinding_key or {}).get("items") or {}
    lines_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, ln in enumerate(updated.get("lines") or [], start=1):
        lid = f"L{int(ln.get('reading_order', idx)):03d}"
        lines_by_id[lid] = ln

    verified_by = decisions_doc.get("verified_by")
    verified_date = decisions_doc.get("verified_date")
    reviewer_role = classify_reviewer_role(verified_by, decisions_doc.get("reviewer_type"))
    reviewer_label = str(verified_by or ("unknown_agent" if reviewer_role == "agent" else "unknown_scholar")).strip()

    source_selection_counts: Counter[str] = Counter()
    custom_edits_by_reviewer: Counter[str] = Counter()
    scholar_edited_count = 0
    agent_edited_count = 0
    resolved_count = 0
    audit_checked = 0
    audit_changed = 0

    for dec in decisions_doc.get("decisions") or []:
        if not dec.get("resolved", True):
            continue
        lid = str(dec.get("line_id") or "")
        rid = str(dec.get("review_id") or "")
        new_txt = _extract_decision_text(dec)
        if not new_txt or lid not in lines_by_id:
            continue
        resolved_count += 1

        old_txt = str(lines_by_id[lid].get("gt_text") or "")
        is_audit = "full_line_audit" in str(dec.get("review_mode") or "")
        if is_audit:
            audit_checked += 1
            if normalize_for_disagreement(old_txt) != normalize_for_disagreement(new_txt):
                audit_changed += 1

        final_gt_txt = unicodedata.normalize("NFC", new_txt)
        dec_reviewer = str(dec.get("verified_by") or reviewer_label).strip()
        dec_role = classify_reviewer_role(dec_reviewer, dec.get("reviewer_type") or decisions_doc.get("reviewer_type"))

        if dec.get("edited"):
            custom_edits_by_reviewer[dec_reviewer] += 1
            if dec_role == "scholar":
                scholar_edited_count += 1
                source_selection_counts["scholar_custom_edit"] += 1
            else:
                agent_edited_count += 1
                source_selection_counts[f"agent_custom_edit:{dec_reviewer}"] += 1
        else:
            opt_id = str(dec.get("chosen_option_id") or "")
            kinfo = key_items.get(rid) or {}
            srcs = (kinfo.get("option_sources") or {}).get(opt_id) or []
            for s in srcs:
                source_selection_counts[str(s)] += 1
            # Restore canonical diplomatic markup if reviewer confirmed draft_agent_gt unedited
            opt_diplo = (kinfo.get("option_diplomatic_readings") or {}).get(opt_id) or {}
            if "draft_agent_gt" in opt_diplo and str(opt_diplo["draft_agent_gt"]).strip():
                final_gt_txt = unicodedata.normalize("NFC", str(opt_diplo["draft_agent_gt"]).strip())

        lines_by_id[lid]["gt_text"] = final_gt_txt
        if dec.get("diplomatic_flags"):
            lines_by_id[lid]["diplomatic_flags"] = list(dec["diplomatic_flags"])

    # Only a human scholar can promote gt_status to verified_diplomatic_gt!
    human_approved = bool(decisions_doc.get("approved")) and reviewer_role == "scholar" and bool(verified_by)
    if human_approved:
        updated["gt_status"] = "verified_diplomatic_gt"
        updated["verified_by"] = verified_by
        if verified_date:
            updated["verified_date"] = verified_date
    else:
        updated["gt_status"] = "draft_agent_gt"
        if reviewer_role == "scholar" and verified_by:
            updated["verified_by"] = verified_by
            if verified_date:
                updated["verified_date"] = verified_date

    if decisions_doc.get("review_minutes_per_page") is not None and reviewer_role == "scholar":
        updated["review_minutes"] = decisions_doc["review_minutes_per_page"]

    summary_payload = {
        "mode": "standard",
        "reviewer_role": reviewer_role,
        "reviewer_id": reviewer_label,
        "resolved_items": resolved_count,
        "total_review_items": int(decisions_doc.get("total_items") or len(decisions_doc.get("decisions") or [])),
        "scholar_custom_edits": scholar_edited_count,
        "agent_custom_edits": agent_edited_count,
        "custom_edits_by_reviewer": dict(custom_edits_by_reviewer),
        "full_line_audit_checked": audit_checked,
        "full_line_audit_changed": audit_changed,
        "unblinded_source_selections": dict(source_selection_counts),
        "gt_status_after": updated["gt_status"],
    }
    if reviewer_role == "scholar":
        updated["scholar_merge_summary"] = summary_payload
    else:
        updated["agent_merge_summary"] = summary_payload
    return updated


def _normalize_review_id_for_key(rid: str, folio_id: str) -> str:
    prefix = f"{folio_id}__"
    if rid.startswith(prefix):
        return rid[len(prefix):]
    if "__" in rid:
        return rid.split("__", 1)[1]
    return rid


def merge_agent_double_read(
    gt_doc: Dict[str, Any],
    decisions_a: Dict[str, Any],
    *,
    second_decisions_doc: Optional[Dict[str, Any]] = None,
    third_decisions_doc: Optional[Dict[str, Any]] = None,
    blinding_key: Optional[Dict[str, Any]] = None,
    min_numeric_confidence: float = 0.90,
) -> Dict[str, Any]:
    """
    `agent_double_read` / 3-agent adjudication merge gate (v5.1.1):
    - Cross-references decisions strictly by `(folio_id, line_id)` (never depending on
      renumbered `review_id` prefixes like `<folio>__rev_000NN`).
    - When a 3rd adjudicator (`third_decisions_doc`, e.g. `hark_agent_r3_adjudicator`)
      covers a line:
        * If `agrees_with` is `both` / `reading_1` / `reading_2` AND `confidence != "low"`:
          line `gt_status = "agent_majority"`, `double_read_approved = True` (included in
          Stage 3 silent-error scoring).
        * If `agrees_with == "neither"` OR `confidence == "low"`:
          draft text is STILL updated to R3's reading, line `gt_status = "agent_uncertain"`,
          `double_read_approved = False` (EXCLUDED from Stage 3 silent-error numerator &
          denominator).
        * Diplomatic marks (`⟦⟧`, `~`, `[שם:]`, `⟨⟩`, `{}`, `<>`, `‿`) are taken directly
          from R3 (the only reader trained on v5.1.1 conventions), followed by per-manuscript
          Divine Name unification.
    - When only 2 readers (R1+R2) cover a line:
        * Accepts ONLY when both independent blind reads agree with high confidence
          (setting line `gt_status = "agent_majority"` while preserving existing draft
          diplomatic marks).
        * Otherwise escalates to scholar without mutating text.
    - File-level `gt_status` ALWAYS remains `"draft_agent_gt"` (NEVER human scholar!).
    - Custom edits are attributed strictly to `agent_custom_edits` (`scholar_custom_edits = 0`).
    """
    updated = json.loads(json.dumps(gt_doc))
    fid = str(updated.get("folio_id") or "")
    key_items = (blinding_key or {}).get("items") or {}
    key_by_lid: Dict[str, Dict[str, Any]] = {}
    for k_rid, k_info in key_items.items():
        klid = str((k_info or {}).get("line_id") or "")
        if klid:
            key_by_lid[klid] = k_info

    lines_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, ln in enumerate(updated.get("lines") or [], start=1):
        lid = f"L{int(ln.get('reading_order', idx)):03d}"
        # Snapshot true pre-review original draft ONCE (backfilling from blinding_key if already mutated)
        if not ln.get("original_draft_gt_text"):
            key_orig = ((key_by_lid.get(lid) or {}).get("raw_diplomatic_by_source") or {}).get("draft_agent_gt")
            ln["original_draft_gt_text"] = str(key_orig) if key_orig else str(ln.get("gt_text") or "")
        # Normalize Divine Name tag on every line (including unreviewed lines)
        ln["gt_text"] = normalize_divine_name_for_folio(fid, lid, str(ln.get("gt_text") or ""))
        if not ln.get("gt_status"):
            ln["gt_status"] = "unreviewed_draft"
        lines_by_id[lid] = ln

    rev_a = str(decisions_a.get("verified_by") or decisions_a.get("agent_id") or "agent_reader_a").strip()
    rev_b = (
        str(second_decisions_doc.get("verified_by") or second_decisions_doc.get("agent_id") or "agent_reader_b").strip()
        if second_decisions_doc
        else str(decisions_a.get("second_verified_by") or "agent_reader_b").strip()
    )
    rev_c = (
        str(third_decisions_doc.get("verified_by") or third_decisions_doc.get("agent_id") or "hark_agent_r3_adjudicator").strip()
        if third_decisions_doc
        else ""
    )

    # Index R1, R2, R3 strictly by `line_id` (and fallback normalized review_id)
    dec_a_by_lid: Dict[str, Dict[str, Any]] = {}
    for d in decisions_a.get("decisions") or []:
        lid_a = str(d.get("line_id") or "")
        if lid_a:
            dec_a_by_lid[lid_a] = d

    dec_b_by_lid: Dict[str, Dict[str, Any]] = {}
    dec_b_by_rid: Dict[str, Dict[str, Any]] = {}
    if second_decisions_doc:
        for d in second_decisions_doc.get("decisions") or []:
            lid_b = str(d.get("line_id") or "")
            rid_b = _normalize_review_id_for_key(str(d.get("review_id") or ""), fid)
            if lid_b:
                dec_b_by_lid[lid_b] = d
            if rid_b:
                dec_b_by_rid[rid_b] = d

    dec_c_by_lid: Dict[str, Dict[str, Any]] = {}
    if third_decisions_doc:
        for d in third_decisions_doc.get("decisions") or []:
            lid_c = str(d.get("line_id") or "")
            if lid_c:
                dec_c_by_lid[lid_c] = d

    accepted_count = 0
    r3_majority_count = 0
    r3_uncertain_count = 0
    r1_r2_double_read_only_count = 0
    changed_lines = 0
    changed_chars = 0
    agent_custom_edits = 0
    custom_edits_by_reviewer: Counter[str] = Counter()
    source_selection_counts: Counter[str] = Counter()
    escalated_to_scholar: List[Dict[str, Any]] = []
    handled_lids: set[str] = set()

    # Phase 1: Apply 3rd adjudicator (R3) decisions by (folio_id, line_id)
    if third_decisions_doc is not None:
        for dec3 in third_decisions_doc.get("decisions") or []:
            lid = str(dec3.get("line_id") or "")
            rid_raw = str(dec3.get("review_id") or "")
            if not lid or lid not in lines_by_id:
                continue
            handled_lids.add(lid)
            raw_r3 = _extract_decision_text(dec3)
            if not raw_r3:
                continue
            final_gt_txt = normalize_divine_name_for_folio(fid, lid, unicodedata.normalize("NFC", raw_r3))
            agrees_with = str(dec3.get("agrees_with") or "").strip().lower()
            conf3 = str(dec3.get("confidence") or "").strip().lower()

            is_majority = agrees_with in ("both", "reading_1", "reading_2") and conf3 != "low"
            orig_txt = str(lines_by_id[lid].get("original_draft_gt_text") or lines_by_id[lid].get("gt_text") or "")

            lines_by_id[lid]["gt_text"] = final_gt_txt
            lines_by_id[lid]["adjudication_agrees_with"] = agrees_with
            lines_by_id[lid]["adjudication_confidence"] = conf3
            lines_by_id[lid]["adjudication_reviewers"] = sorted({r for r in (rev_a, rev_b, rev_c) if r})
            if dec3.get("letters_in_doubt"):
                lines_by_id[lid]["letters_in_doubt"] = str(dec3["letters_in_doubt"])

            if is_majority:
                r3_majority_count += 1
                accepted_count += 1
                lines_by_id[lid]["gt_status"] = "agent_majority"
                lines_by_id[lid]["double_read_approved"] = True
                lines_by_id[lid]["double_read_reviewers"] = sorted({r for r in (rev_a, rev_b, rev_c) if r})
                lines_by_id[lid]["adjudication_source"] = "three_agent_majority"
                source_selection_counts[f"three_agent_majority:{agrees_with}"] += 1
            else:
                r3_uncertain_count += 1
                lines_by_id[lid]["gt_status"] = "agent_uncertain"
                lines_by_id[lid]["double_read_approved"] = False
                lines_by_id[lid]["adjudication_source"] = "three_agent_uncertain"
                source_selection_counts[f"three_agent_uncertain:{agrees_with}:{conf3}"] += 1
                escalated_to_scholar.append({
                    "review_id": _normalize_review_id_for_key(rid_raw, fid),
                    "folio_id": fid,
                    "line_id": lid,
                    "reason": "agent_uncertain_r3_low_or_neither",
                    "agrees_with": agrees_with,
                    "confidence_r3": conf3,
                    "read_r3": final_gt_txt,
                })

            if unicodedata.normalize("NFC", orig_txt) != final_gt_txt:
                agent_custom_edits += 1
                custom_edits_by_reviewer[rev_c] += 1

    # Phase 2: Apply R1+R2 double-read gate to all remaining lines NOT covered by R3
    for dec in decisions_a.get("decisions") or []:
        rid = _normalize_review_id_for_key(str(dec.get("review_id") or ""), fid)
        lid = str(dec.get("line_id") or "")
        key_id = lid or rid
        if not key_id or lid not in lines_by_id or lid in handled_lids:
            continue
        handled_lids.add(lid)

        embedded_reads = dec.get("reads") or dec.get("independent_reads")
        if isinstance(embedded_reads, list) and len(embedded_reads) >= 2:
            r1 = embedded_reads[0] if isinstance(embedded_reads[0], dict) else {}
            r2 = embedded_reads[1] if isinstance(embedded_reads[1], dict) else {}
            txt1 = _extract_decision_text(r1)
            txt2 = _extract_decision_text(r2)
            conf1 = r1.get("confidence", dec.get("confidence"))
            conf2 = r2.get("confidence", dec.get("confidence"))
            agent1 = str(r1.get("verified_by") or r1.get("agent") or rev_a)
            agent2 = str(r2.get("verified_by") or r2.get("agent") or rev_b)
        elif second_decisions_doc is not None:
            # Cross-reference strictly by `line_id` first, then normalized review_id
            d2 = dec_b_by_lid.get(lid) or dec_b_by_rid.get(rid)
            txt1 = _extract_decision_text(dec)
            txt2 = _extract_decision_text(d2) if d2 else ""
            conf1 = dec.get("confidence")
            conf2 = d2.get("confidence") if d2 else None
            agent1 = str(dec.get("verified_by") or rev_a)
            agent2 = str((d2 or {}).get("verified_by") or rev_b)
        elif dec.get("double_read_agreement") is True:
            txt1 = _extract_decision_text(dec)
            txt2 = txt1
            conf1 = dec.get("confidence")
            conf2 = dec.get("second_confidence", conf1)
            agent1 = str(dec.get("verified_by") or rev_a)
            agent2 = str(dec.get("second_verified_by") or rev_b)
        else:
            escalated_to_scholar.append({
                "review_id": rid,
                "folio_id": dec.get("folio_id") or fid,
                "line_id": lid,
                "reason": "single_read_only",
                "read_a": _extract_decision_text(dec),
                "read_b": None,
                "confidence_a": dec.get("confidence"),
                "confidence_b": None,
            })
            continue

        norm1 = normalize_for_blind_display(txt1)
        norm2 = normalize_for_blind_display(txt2)
        hi1 = _is_high_confidence(conf1, min_numeric=min_numeric_confidence)
        hi2 = _is_high_confidence(conf2, min_numeric=min_numeric_confidence)

        if not txt1 or not txt2:
            escalated_to_scholar.append({
                "review_id": rid,
                "folio_id": dec.get("folio_id") or fid,
                "line_id": lid,
                "reason": "missing_second_read",
                "read_a": txt1,
                "read_b": txt2,
                "confidence_a": conf1,
                "confidence_b": conf2,
            })
            continue

        if norm1 != norm2:
            escalated_to_scholar.append({
                "review_id": rid,
                "folio_id": dec.get("folio_id") or fid,
                "line_id": lid,
                "reason": "double_read_disagreement",
                "read_a": txt1,
                "read_b": txt2,
                "confidence_a": conf1,
                "confidence_b": conf2,
            })
            continue

        if not (hi1 and hi2):
            escalated_to_scholar.append({
                "review_id": rid,
                "folio_id": dec.get("folio_id") or fid,
                "line_id": lid,
                "reason": "low_or_uncertain_confidence",
                "read_a": txt1,
                "read_b": txt2,
                "confidence_a": conf1,
                "confidence_b": conf2,
            })
            continue

        # Accepted by R1+R2 double-read with high confidence -> agent_majority!
        accepted_count += 1
        r1_r2_double_read_only_count += 1
        orig_txt = str(lines_by_id[lid].get("original_draft_gt_text") or lines_by_id[lid].get("gt_text") or "")
        final_gt_txt = unicodedata.normalize("NFC", txt1)

        opt_id = str(dec.get("chosen_option_id") or "")
        kinfo = key_by_lid.get(lid) or key_items.get(rid) or {}
        if dec.get("edited") or opt_id == "custom_edit":
            agent_custom_edits += 1
            pair_label = f"{agent1}+{agent2}" if agent1 != agent2 else agent1
            custom_edits_by_reviewer[pair_label] += 1
            source_selection_counts[f"agent_double_read_edit:{pair_label}"] += 1
        else:
            srcs = (kinfo.get("option_sources") or {}).get(opt_id) or []
            for s in srcs:
                source_selection_counts[str(s)] += 1
            opt_diplo = (kinfo.get("option_diplomatic_readings") or {}).get(opt_id) or {}
            if "draft_agent_gt" in opt_diplo and str(opt_diplo["draft_agent_gt"]).strip():
                final_gt_txt = unicodedata.normalize("NFC", str(opt_diplo["draft_agent_gt"]).strip())

        # Never delete existing diplomatic marks when applying R1+R2 without R3!
        final_gt_txt = _preserve_diplomatic_marks_from_draft(orig_txt, final_gt_txt)
        final_gt_txt = normalize_divine_name_for_folio(fid, lid, final_gt_txt)

        lines_by_id[lid]["gt_text"] = final_gt_txt
        lines_by_id[lid]["gt_status"] = "agent_majority"
        lines_by_id[lid]["double_read_approved"] = True
        lines_by_id[lid]["double_read_reviewers"] = sorted({agent1, agent2})
        lines_by_id[lid]["adjudication_source"] = "double_read_high_confidence"
        if dec.get("diplomatic_flags"):
            lines_by_id[lid]["diplomatic_flags"] = list(dec["diplomatic_flags"])

    # Compute cumulative changed lines/chars against original_draft_gt_text across ALL lines in folio
    status_counts: Counter[str] = Counter()
    for lid, ln in lines_by_id.items():
        st = str(ln.get("gt_status") or "unreviewed_draft")
        status_counts[st] += 1
        orig_txt = str(ln.get("original_draft_gt_text") or ln.get("gt_text") or "")
        cur_txt = str(ln.get("gt_text") or "")
        old_letters = extract_channels(orig_txt)["letters"]
        new_letters = extract_channels(cur_txt)["letters"]
        if old_letters != new_letters:
            ed_dist, _ = align_sequences(list(old_letters), list(new_letters))
            changed_lines += 1
            changed_chars += ed_dist

    # Iron governance rule: agent reviews NEVER promote file-level gt_status to verified_diplomatic_gt
    updated["gt_status"] = "draft_agent_gt"
    reviewers_list = sorted({r for r in (rev_a, rev_b, rev_c) if r})
    mode_label = "three_agent_adjudication" if third_decisions_doc is not None else "agent_double_read"
    updated["agent_double_read_summary"] = {
        "mode": mode_label,
        "reviewers": reviewers_list,
        "accepted_high_confidence_agreements": accepted_count,
        "r1_r2_double_read_majority_count": r1_r2_double_read_only_count,
        "r3_adjudicated_majority_count": r3_majority_count,
        "r3_adjudicated_uncertain_count": r3_uncertain_count,
        "line_status_counts": {
            "agent_majority": int(status_counts.get("agent_majority", 0)),
            "agent_uncertain": int(status_counts.get("agent_uncertain", 0)),
            "unreviewed_draft": int(status_counts.get("unreviewed_draft", 0)),
        },
        "escalated_to_scholar_count": len(escalated_to_scholar),
        "escalated_to_scholar": escalated_to_scholar,
        "changed_lines_count": changed_lines,
        "changed_chars_count": changed_chars,
        "scholar_custom_edits": 0,
        "agent_custom_edits": agent_custom_edits,
        "custom_edits_by_reviewer": dict(custom_edits_by_reviewer),
        "unblinded_source_selections": dict(source_selection_counts),
        "gt_status_after": "draft_agent_gt",
    }
    return updated


# ---------------------------------------------------------------------------
# 9. Full Multi-Tradition Pipeline Evaluation & Report Generation
# ---------------------------------------------------------------------------

def _aggregate_tradition_bucket(
    scored_lines: Sequence[Dict[str, Any]],
    layout_records: Sequence[Dict[str, Any]],
    page_timings: Sequence[float],
    page_review_minutes: Sequence[float],
    residual_audit_lines: Sequence[Dict[str, Any]],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate line-level and page-level scores with 95% bootstrap CIs."""
    n_lines = len(scored_lines)

    letters_cer_pairs = [(float(x["letters"]["errors"]), float(x["letters"]["ref_len"])) for x in scored_lines]
    letters_wer_pairs = [(float(x["letters"]["word_errors"]), float(x["letters"]["word_ref_len"])) for x in scored_lines]
    abbrev_cer_pairs = [(float(x["abbreviations"]["errors"]), float(x["abbreviations"]["ref_len"])) for x in scored_lines]
    abbrev_f1_triples = [
        (float(x["abbreviations"]["tp"]), float(x["abbreviations"]["ref_len"]), float(x["abbreviations"]["hyp_len"]))
        for x in scored_lines
    ]
    diplo_cer_pairs = [(float(x["diplomatic_marks"]["errors"]), float(x["diplomatic_marks"]["ref_len"])) for x in scored_lines]
    diplo_f1_triples = [
        (float(x["diplomatic_marks"]["tp"]), float(x["diplomatic_marks"]["ref_len"]), float(x["diplomatic_marks"]["hyp_len"]))
        for x in scored_lines
    ]

    silent_pairs = [
        (float(x["verification"]["silent_errors"]), float(x["verification"]["verified_chars"]))
        for x in scored_lines
    ]
    flag_recall_pairs = [
        (float(x["verification"]["flagged_errors"]), float(x["verification"]["total_errors"]))
        for x in scored_lines
    ]
    burden_pairs = [
        (float(x["verification"]["flagged_chars"]), float(x["verification"]["total_pred_chars"]))
        for x in scored_lines
    ]

    # Deterministic per-metric seed offsets so every metric has independent reproducible draws
    silent_ci = bootstrap_ratio_ci(silent_pairs, n_resamples=n_resamples, seed=seed + 1, empty_value=0.0)
    flag_recall_ci = bootstrap_ratio_ci(flag_recall_pairs, n_resamples=n_resamples, seed=seed + 2, empty_value=1.0)
    burden_ci = bootstrap_ratio_ci(burden_pairs, n_resamples=n_resamples, seed=seed + 3, empty_value=0.0)
    letters_cer_ci = bootstrap_ratio_ci(letters_cer_pairs, n_resamples=n_resamples, seed=seed + 4, empty_value=0.0)
    letters_wer_ci = bootstrap_ratio_ci(letters_wer_pairs, n_resamples=n_resamples, seed=seed + 5, empty_value=0.0)
    abbrev_cer_ci = bootstrap_ratio_ci(abbrev_cer_pairs, n_resamples=n_resamples, seed=seed + 6, empty_value=0.0)
    abbrev_f1_ci = bootstrap_f1_ci(abbrev_f1_triples, n_resamples=n_resamples, seed=seed + 7)
    diplo_cer_ci = bootstrap_ratio_ci(diplo_cer_pairs, n_resamples=n_resamples, seed=seed + 8, empty_value=0.0)
    diplo_f1_ci = bootstrap_f1_ci(diplo_f1_triples, n_resamples=n_resamples, seed=seed + 9)

    # Layout aggregation across pages
    if layout_records:
        tp_sum = sum(r["line_f1"]["tp"] for r in layout_records)
        fp_sum = sum(r["line_f1"]["fp"] for r in layout_records)
        fn_sum = sum(r["line_f1"]["fn"] for r in layout_records)
        l_prec = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
        l_rec = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
        l_f1 = (2.0 * l_prec * l_rec / (l_prec + l_rec)) if (l_prec + l_rec) > 0 else 0.0

        ro_vals = [r["reading_order"]["concordance_accuracy"] for r in layout_records]
        tau_vals = [r["reading_order"]["kendall_tau"] for r in layout_records]
        rt_acc_vals = [r["region_type"]["accuracy"] for r in layout_records if r["region_type"]["matched_lines"] > 0]
        rt_f1_vals = [r["region_type"]["macro_f1"] for r in layout_records if r["region_type"]["matched_lines"] > 0]

        layout_summary = {
            "pages_with_layout": len(layout_records),
            "line_f1_iou05": l_f1,
            "line_precision_iou05": l_prec,
            "line_recall_iou05": l_rec,
            "reading_order_concordance": sum(ro_vals) / len(ro_vals) if ro_vals else None,
            "reading_order_kendall_tau": sum(tau_vals) / len(tau_vals) if tau_vals else None,
            "region_type_accuracy": sum(rt_acc_vals) / len(rt_acc_vals) if rt_acc_vals else None,
            "region_type_macro_f1": sum(rt_f1_vals) / len(rt_f1_vals) if rt_f1_vals else None,
        }
    else:
        layout_summary = {
            "pages_with_layout": 0,
            "line_f1_iou05": None,
            "line_precision_iou05": None,
            "line_recall_iou05": None,
            "reading_order_concordance": None,
            "reading_order_kendall_tau": None,
            "region_type_accuracy": None,
            "region_type_macro_f1": None,
        }

    residual_summary = (
        compute_residual_error_rate(residual_audit_lines, seed=seed + 10, n_resamples=n_resamples)
        if residual_audit_lines
        else None
    )

    mean_review_min = (
        sum(page_review_minutes) / len(page_review_minutes)
        if page_review_minutes
        else None
    )

    return {
        "lines_evaluated": n_lines,
        "silent_error_rate": silent_ci,
        "flag_recall": flag_recall_ci,
        "review_burden_pct": burden_ci,
        "mean_review_minutes_per_page": mean_review_min,
        "letters_cer": letters_cer_ci,
        "letters_wer": letters_wer_ci,
        "abbreviations_cer": abbrev_cer_ci,
        "abbreviations_f1": abbrev_f1_ci,
        "diplomatic_marks_cer": diplo_cer_ci,
        "diplomatic_marks_f1": diplo_f1_ci,
        "residual_audit": residual_summary,
        "layout": layout_summary,
        "timing": compute_timing_stats(page_timings),
        "gates": {
            "silent_error_ok": silent_ci["point"] <= TARGETS["silent_error_rate_max"] if n_lines > 0 else None,
            "flag_recall_ok": flag_recall_ci["point"] >= TARGETS["flag_recall_min"] if n_lines > 0 else None,
            "review_burden_ok": burden_ci["point"] < TARGETS["review_burden_max"] if n_lines > 0 else None,
            "review_minutes_ok": (
                mean_review_min < TARGETS["minutes_per_page_max"]
                if mean_review_min is not None
                else None
            ),
            "residual_error_ok": (
                residual_summary["passes_gate"] if residual_summary is not None else None
            ),
        },
    }


def evaluate_predictions(
    manifest: Dict[str, Any],
    predictions: Dict[str, Any],
    provenance: Dict[str, Any],
    model_id: str,
    *,
    seed: int = 42,
    n_resamples: int = 1000,
) -> Dict[str, Any]:
    """
    Evaluate a model's page/line predictions against manifest GT records while
    strictly enforcing anti-contamination exclusion (`seen` / `potential_overlap`
    pages are reported separately and NEVER included in clean averages).
    """
    entries_by_id = {str(e["id"]): e for e in (manifest.get("entries") or [])}
    model_meta = (provenance.get("models") or {}).get(model_id, {})
    pred_dialect = str(
        predictions.get("dialect") or model_meta.get("markup_dialect") or "canonical"
    )

    clean_lines_by_trad: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    clean_layout_by_trad: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    clean_timing_by_trad: Dict[str, List[float]] = defaultdict(list)
    clean_revmin_by_trad: Dict[str, List[float]] = defaultdict(list)
    clean_residual_by_trad: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    clean_lines_by_genre: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    clean_layout_by_genre: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    clean_timing_by_genre: Dict[str, List[float]] = defaultdict(list)
    clean_revmin_by_genre: Dict[str, List[float]] = defaultdict(list)
    clean_residual_by_genre: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    all_clean_lines: List[Dict[str, Any]] = []
    all_clean_layout: List[Dict[str, Any]] = []
    all_clean_timings: List[float] = []
    all_clean_revmins: List[float] = []
    all_clean_residuals: List[Dict[str, Any]] = []

    folio_reports: List[Dict[str, Any]] = []
    excluded_folios: List[Dict[str, Any]] = []

    pages = predictions.get("pages") or []
    # Sort pages deterministically by folio_id
    for page in sorted(pages, key=lambda p: str(p.get("folio_id", ""))):
        fid = str(page.get("folio_id", ""))
        entry = entries_by_id.get(fid)
        if entry is None:
            entry = {
                "id": fid,
                "manuscript_id": page.get("manuscript_id", fid),
                "shelfmark": page.get("shelfmark", fid),
                "collection": page.get("collection", ""),
                "tradition": page.get("tradition", "unknown"),
                "genre": page.get("genre", "unspecified"),
                "subgenre": page.get("subgenre", "unspecified"),
                "dataset_tags": page.get("dataset_tags") or [],
            }

        trad = str(entry.get("tradition", "unknown"))
        genre = str(page.get("genre") or entry.get("genre") or "unspecified")
        subgenre = str(page.get("subgenre") or entry.get("subgenre") or "unspecified")
        contam = check_folio_contamination(entry, model_id, provenance)
        vocalized = bool(page.get("vocalized", entry.get("vocalized", False)))

        page_lines = page.get("lines") or []
        scored_page_lines: List[Dict[str, Any]] = []
        unresolved_total = 0

        for line in page_lines:
            gt_txt = line.get("gt_text")
            if gt_txt is None:
                continue
            gt_dialect = str(line.get("gt_dialect", "canonical"))
            s_line = score_line(
                str(gt_txt),
                line,
                gt_dialect=gt_dialect,
                pred_dialect=pred_dialect,
                vocalized=vocalized,
            )
            unresolved_total += s_line["verification"]["unresolved_flags"]
            scored_page_lines.append(s_line)

        # Layout metrics if measured geometries are provided (strictly SKIP when layout_status == "estimated"!)
        layout_status = str(
            page.get("layout_status") or entry.get("layout_status") or ""
        ).strip().lower()
        if not layout_status and page_lines:
            if any(str(ln.get("layout_status") or "").strip().lower() == "estimated" for ln in page_lines):
                layout_status = "estimated"
        layout_res: Optional[Dict[str, Any]] = None
        layout_eval_skipped_reason: Optional[str] = None
        if layout_status == "estimated":
            layout_eval_skipped_reason = "layout_status_estimated"
        else:
            gt_geoms = page.get("gt_line_geoms")
            pred_geoms = page.get("pred_line_geoms")
            if not (isinstance(gt_geoms, list) and isinstance(pred_geoms, list)):
                line_gt_geoms = [ln.get("gt_polygon") or ln.get("gt_bbox") for ln in page_lines if (ln.get("gt_polygon") or ln.get("gt_bbox"))]
                line_pred_geoms = [ln.get("pred_polygon") or ln.get("pred_bbox") for ln in page_lines if (ln.get("pred_polygon") or ln.get("pred_bbox"))]
                if line_gt_geoms and line_pred_geoms:
                    gt_geoms = line_gt_geoms
                    pred_geoms = line_pred_geoms
            if isinstance(gt_geoms, list) and isinstance(pred_geoms, list):
                lf1 = compute_line_f1(gt_geoms, pred_geoms, iou_threshold=0.5)
                ro = compute_reading_order_metrics(lf1["matched_pairs"])
                gt_rtypes = page.get("gt_region_types") or ["Main"] * len(gt_geoms)
                pred_rtypes = page.get("pred_region_types") or ["Main"] * len(pred_geoms)
                rt = compute_region_type_metrics(gt_rtypes, pred_rtypes, lf1["matched_pairs"])
                layout_res = {"line_f1": lf1, "reading_order": ro, "region_type": rt}

        sec_per_page = page.get("seconds_per_page")
        rev_min = page.get("review_minutes")
        res_audit = page.get("residual_audit_lines") or []

        folio_gt_status = str(entry.get("gt_status") or "draft_agent_gt")
        folio_summary = {
            "folio_id": fid,
            "manuscript_id": entry.get("manuscript_id", ""),
            "tradition": trad,
            "genre": genre,
            "subgenre": subgenre,
            "gt_status": folio_gt_status,
            "layout_status": layout_status or "measured",
            "layout_eval_skipped_reason": layout_eval_skipped_reason,
            "verified_by": entry.get("verified_by"),
            "verified_date": entry.get("verified_date"),
            "contamination": contam,
            "excluded_from_clean_avg": contam["exclude_from_clean_avg"],
            "lines_scored": len(scored_page_lines),
            "unresolved_flags": unresolved_total,
            "approved": (len(scored_page_lines) > 0 and unresolved_total == 0),
            "seconds_per_page": sec_per_page,
            "review_minutes": rev_min,
            "line_f1_iou05": layout_res["line_f1"]["f1"] if layout_res else None,
        }
        folio_reports.append(folio_summary)

        if contam["exclude_from_clean_avg"]:
            excluded_folios.append(folio_summary)
            continue

        clean_lines_by_trad[trad].extend(scored_page_lines)
        clean_lines_by_genre[genre].extend(scored_page_lines)
        all_clean_lines.extend(scored_page_lines)
        if layout_res is not None:
            clean_layout_by_trad[trad].append(layout_res)
            clean_layout_by_genre[genre].append(layout_res)
            all_clean_layout.append(layout_res)
        if sec_per_page is not None:
            clean_timing_by_trad[trad].append(float(sec_per_page))
            clean_timing_by_genre[genre].append(float(sec_per_page))
            all_clean_timings.append(float(sec_per_page))
        if rev_min is not None:
            clean_revmin_by_trad[trad].append(float(rev_min))
            clean_revmin_by_genre[genre].append(float(rev_min))
            all_clean_revmins.append(float(rev_min))
        if res_audit:
            clean_residual_by_trad[trad].extend(res_audit)
            clean_residual_by_genre[genre].extend(res_audit)
            all_clean_residuals.extend(res_audit)

    traditions_ordered = list(manifest.get("traditions") or [])
    for t in sorted(clean_lines_by_trad.keys()):
        if t not in traditions_ordered:
            traditions_ordered.append(t)

    by_tradition: Dict[str, Any] = {}
    for idx, trad in enumerate(traditions_ordered):
        by_tradition[trad] = _aggregate_tradition_bucket(
            clean_lines_by_trad.get(trad, []),
            clean_layout_by_trad.get(trad, []),
            clean_timing_by_trad.get(trad, []),
            clean_revmin_by_trad.get(trad, []),
            clean_residual_by_trad.get(trad, []),
            n_resamples=n_resamples,
            seed=seed + 100 * (idx + 1),
        )

    genres_ordered = ["biblical", "non_biblical"]
    for g in sorted(clean_lines_by_genre.keys()):
        if g not in genres_ordered:
            genres_ordered.append(g)

    by_genre: Dict[str, Any] = {}
    for idx, g in enumerate(genres_ordered):
        if g in ("biblical", "non_biblical") or clean_lines_by_genre.get(g):
            by_genre[g] = _aggregate_tradition_bucket(
                clean_lines_by_genre.get(g, []),
                clean_layout_by_genre.get(g, []),
                clean_timing_by_genre.get(g, []),
                clean_revmin_by_genre.get(g, []),
                clean_residual_by_genre.get(g, []),
                n_resamples=n_resamples,
                seed=seed + 500 + 100 * (idx + 1),
            )

    overall = _aggregate_tradition_bucket(
        all_clean_lines,
        all_clean_layout,
        all_clean_timings,
        all_clean_revmins,
        all_clean_residuals,
        n_resamples=n_resamples,
        seed=seed,
    )

    clean_folios_list = [f for f in folio_reports if not f["excluded_from_clean_avg"]]
    all_human_verified = bool(clean_folios_list) and all(
        f.get("gt_status") == "verified_diplomatic_gt" and bool(f.get("verified_by"))
        for f in clean_folios_list
    )
    gt_verif_status = "verified_diplomatic_gt" if all_human_verified else "draft_agent_gt"
    eval_basis_label = (
        "מול אמת מידה מאומתת (verified_diplomatic_gt)"
        if all_human_verified
        else "מול טיוטה (draft_agent_gt — טרם אומתה בידי חוקר)"
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "model_id": model_id,
        "dialect": pred_dialect,
        "gt_verification_status": gt_verif_status,
        "evaluation_basis_label": eval_basis_label,
        "seed": seed,
        "bootstrap_resamples": n_resamples,
        "targets": TARGETS,
        "clean_folios_included": len(folio_reports) - len(excluded_folios),
        "excluded_folios_count": len(excluded_folios),
        "excluded_folios": excluded_folios,
        "overall_clean": overall,
        "by_tradition_clean": by_tradition,
        "by_genre_clean": by_genre,
        "folios": folio_reports,
    }


def _fmt_pct_ci(ci_obj: Optional[Dict[str, Any]]) -> str:
    if not ci_obj or ci_obj.get("n_items", 0) == 0:
        return "—"
    p = ci_obj["point"] * 100.0
    lo = ci_obj["ci_low"] * 100.0
    hi = ci_obj["ci_high"] * 100.0
    return f"{p:.2f}% [{lo:.2f}–{hi:.2f}%]"


def _fmt_opt_float(val: Optional[float], suffix: str = "", scale: float = 1.0) -> str:
    if val is None:
        return "—"
    return f"{val * scale:.2f}{suffix}"


def render_markdown_report(report: Dict[str, Any]) -> str:
    """Render deterministic Markdown summary table per tradition and overall."""
    lines: List[str] = []
    basis_label = report.get("evaluation_basis_label") or "מול טיוטה (draft_agent_gt — טרם אומתה בידי חוקר)"
    is_draft = report.get("gt_verification_status") != "verified_diplomatic_gt"
    cer_hdr = "Letters CER (מול טיוטה)" if is_draft else "Letters CER"
    wer_hdr = "Letters WER (מול טיוטה)" if is_draft else "Letters WER"
    lines.append(f"# v5.1 Diplomatic Evaluation Report — `{report['model_id']}`")
    lines.append("")
    lines.append(f"- **סטטוס אמת מידה (Evaluation Basis):** {basis_label}")
    lines.append(
        f"- **Clean folios included:** {report['clean_folios_included']} | "
        f"**Excluded (`seen`/`potential_overlap`):** {report['excluded_folios_count']} | "
        f"**Bootstrap:** B={report['bootstrap_resamples']}, seed={report['seed']}"
    )
    lines.append("")
    lines.append(
        f"| Tradition | Lines | Silent Err (≤0.3%) | Flag Recall (≥95%) | Burden (<10%) | "
        f"{cer_hdr} | {wer_hdr} | Abbrev F1 | Diplo F1 | Line F1 (0.5) | Order τ | Region F1 | Sec/Page |"
    )
    lines.append(
        "| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |"
    )

    def _row(label: str, bucket: Dict[str, Any]) -> str:
        lay = bucket["layout"]
        tim = bucket["timing"]
        return (
            f"| {label} | {bucket['lines_evaluated']} | "
            f"{_fmt_pct_ci(bucket['silent_error_rate'])} | "
            f"{_fmt_pct_ci(bucket['flag_recall'])} | "
            f"{_fmt_pct_ci(bucket['review_burden_pct'])} | "
            f"{_fmt_pct_ci(bucket['letters_cer'])} | "
            f"{_fmt_pct_ci(bucket['letters_wer'])} | "
            f"{_fmt_pct_ci(bucket['abbreviations_f1'])} | "
            f"{_fmt_pct_ci(bucket['diplomatic_marks_f1'])} | "
            f"{_fmt_opt_float(lay['line_f1_iou05'], '', 1.0)} | "
            f"{_fmt_opt_float(lay['reading_order_kendall_tau'], '', 1.0)} | "
            f"{_fmt_opt_float(lay['region_type_macro_f1'], '', 1.0)} | "
            f"{_fmt_opt_float(tim['mean_seconds_per_page'], 's', 1.0)} |"
        )

    for trad, bucket in report["by_tradition_clean"].items():
        lines.append(_row(trad, bucket))
    lines.append(_row("**OVERALL (clean)**", report["overall_clean"]))

    by_genre = report.get("by_genre_clean") or {}
    if by_genre:
        lines.append("")
        lines.append("## Results by Genre (Biblical vs. Non-Biblical)")
        lines.append("")
        lines.append(
            f"| Genre | Lines | Silent Err (≤0.3%) | Flag Recall (≥95%) | Burden (<10%) | "
            f"{cer_hdr} | {wer_hdr} | Abbrev F1 | Diplo F1 | Line F1 (0.5) | Order τ | Region F1 | Sec/Page |"
        )
        lines.append(
            "| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |"
        )
        for g_name, g_bucket in by_genre.items():
            lines.append(_row(g_name, g_bucket))

    if report["excluded_folios"]:
        lines.append("")
        lines.append("## Excluded Folios (Anti-Contamination Guard)")
        for ex in report["excluded_folios"]:
            lines.append(
                f"- `{ex['folio_id']}` ({ex['manuscript_id']}): "
                f"`{ex['contamination']['status']}` — {ex['contamination']['reason']}"
            )
    lines.append("")
    return "\n".join(lines)


def generate_folio_review_html_packs(
    manifest: Dict[str, Any],
    *,
    references_dir: Path,
    out_dir: Path,
    keys_dir: Optional[Path] = None,
    template_html_path: Optional[Path] = None,
    engine_predictions_dir: Optional[Path] = None,
    audit_rate: float = 0.10,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Generate a self-contained RTL `review_disagreements.html` + `review_pack.json`
    for EVERY folio with a GT file in `manifest`, while storing private blinding
    keys SEPARATELY in `keys_dir` (default: `<out_dir>/../review_keys/`):
      - Loads real Stage 2 engine readings + 3-line context crop boxes from
        `engine_predictions_dir/<folio_id>.json`.
      - Flags EVERY line where at least one engine differs from `draft_agent_gt`
        in ANY base letter (after stripping niqqud and normalizing final letters),
        PLUS a deterministic 10% random full-line audit sample.
      - Populates `crop_url` (IIIF region URL for IIIF folios, or allowlisted
        `/api/v5/image-proxy?url=...#xywh=...` + `crop_region` for OPenn folios).
      - NEVER writes `blinding_key.json` inside `out_dir` (removes any stale one).
    """
    tpl_path = template_html_path or (Path(__file__).resolve().parent / "review_disagreements.html")
    tpl_html = tpl_path.read_text(encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_keys_dir = keys_dir or (out_dir.parent / "review_keys")
    resolved_keys_dir.mkdir(parents=True, exist_ok=True)

    # Auto-detect benchmarks/engine_predictions if caller didn't override
    preds_dir = engine_predictions_dir
    if preds_dir is None:
        candidate_preds = out_dir.parent / "engine_predictions"
        if candidate_preds.is_dir():
            preds_dir = candidate_preds

    folio_summaries: List[Dict[str, Any]] = []
    for entry in manifest.get("entries") or []:
        gt_rel = entry.get("gt_path")
        if not gt_rel:
            continue
        gt_file = references_dir / gt_rel
        if not gt_file.is_file():
            continue
        gt_doc = _load_json(gt_file)
        fid = str(entry["id"])
        trad = str(entry.get("tradition", ""))
        master_url = str(entry.get("master_image_url") or gt_doc.get("source_master_url") or "")
        img_dims = gt_doc.get("image_dimensions") or [0, 0]

        eng_by_line: Dict[str, Dict[str, Any]] = {}
        ep_models: List[str] = []
        crop_delivery_mode = "none"
        if preds_dir is not None:
            ep_path = preds_dir / f"{fid}.json"
            if ep_path.is_file():
                ep_data = _load_json(ep_path)
                ep_models = [str(m) for m in (ep_data.get("recognition_models") or [])]
                crop_delivery_mode = str(ep_data.get("crop_delivery_mode") or "none")
                if ep_data.get("image_dimensions"):
                    img_dims = ep_data["image_dimensions"]
                if ep_data.get("master_image_url"):
                    master_url = str(ep_data["master_image_url"])
                for ln in ep_data.get("lines") or []:
                    lid = str(ln.get("line_id") or f"L{int(ln.get('reading_order', ln.get('line_no', 0))):03d}")
                    eng_by_line[lid] = ln

        gt_lines_list = gt_doc.get("lines") or []
        cand_lines: List[Dict[str, Any]] = []
        crops_ready = 0
        for idx, gln in enumerate(gt_lines_list, start=1):
            lid = f"L{int(gln.get('reading_order', idx)):03d}"
            gt_txt = str(gln.get("gt_text") or "")
            cands: Dict[str, str] = {"draft_agent_gt": gt_txt}
            ep_line = eng_by_line.get(lid) or {}
            ep_cands = ep_line.get("candidates") or {}
            if isinstance(ep_cands, dict):
                for k, v in ep_cands.items():
                    if str(v or "").strip():
                        cands[str(k)] = str(v)

            crop_url = str(ep_line.get("crop_url") or "")
            # Upgrade ANY numeric-width BSB/Vatican IIIF size segment (e.g. /968,/ or /1200,/) to /full/
            # so BSB never responds with HTTP 301 -> proxy 502 AND strokes (ד/ר, ב/כ) stay full-resolution!
            if crop_url.startswith("https://"):
                if "api.digitale-sammlungen.de" in crop_url or "digi.vatlib.it" in crop_url:
                    crop_url = re.sub(r"/\d+,/0/default\.jpg$", "/full/0/default.jpg", crop_url)
                elif "/1200,/0/" in crop_url:
                    crop_url = crop_url.replace("/1200,/0/", "/full/0/")
            ctx_box = ep_line.get("context_bbox")
            target_rel = ep_line.get("target_rel")
            # Fallback to GT line bbox (with +/- 1 line context in same column) for newly drafted Step 3 folios
            if not (isinstance(ctx_box, list) and len(ctx_box) == 4) and isinstance(gln.get("bbox"), list) and len(gln["bbox"]) == 4:
                cur_b = [int(v) for v in gln["bbox"]]
                col_val = gln.get("column")
                ctx_boxes = [cur_b]
                if idx >= 2:
                    prev_ln = gt_lines_list[idx - 2]
                    if prev_ln.get("column") == col_val and isinstance(prev_ln.get("bbox"), list) and len(prev_ln["bbox"]) == 4:
                        ctx_boxes.append([int(v) for v in prev_ln["bbox"]])
                if idx < len(gt_lines_list):
                    next_ln = gt_lines_list[idx]
                    if next_ln.get("column") == col_val and isinstance(next_ln.get("bbox"), list) and len(next_ln["bbox"]) == 4:
                        ctx_boxes.append([int(v) for v in next_ln["bbox"]])
                pad_x = max(20, int((cur_b[2] - cur_b[0]) * 0.04))
                pad_y = max(12, int((cur_b[3] - cur_b[1]) * 0.20))
                iw_lim = int(img_dims[0] or 0) or (max(b[2] for b in ctx_boxes) + pad_x)
                ih_lim = int(img_dims[1] or 0) or (max(b[3] for b in ctx_boxes) + pad_y)
                cx1 = max(0, min(b[0] for b in ctx_boxes) - pad_x)
                cy1 = max(0, min(b[1] for b in ctx_boxes) - pad_y)
                cx2 = min(iw_lim, max(b[2] for b in ctx_boxes) + pad_x)
                cy2 = min(ih_lim, max(b[3] for b in ctx_boxes) + pad_y)
                ctx_box = [cx1, cy1, cx2, cy2]
                ch_tot = max(1, cy2 - cy1)
                target_rel = {
                    "y": round((cur_b[1] - cy1) / float(ch_tot), 4),
                    "h": round(max(1, cur_b[3] - cur_b[1]) / float(ch_tot), 4),
                }
                if crop_delivery_mode == "none":
                    if "/full/full/0/default.jpg" in master_url:
                        crop_delivery_mode = "iiif_region"
                    elif master_url.startswith("https://"):
                        crop_delivery_mode = "openn_master_crop"

            def _make_region_crop_url(rx1: int, ry1: int, rw: int, rh: int) -> str:
                if not master_url.startswith("https://"):
                    return ""
                if "/full/full/0/default.jpg" in master_url:
                    iiif_base = master_url.split("/full/full/0/default.jpg")[0]
                    size_seg = "2000," if ("images.lib.cam.ac.uk" in iiif_base and rw > 2000) else "full"
                    return f"{iiif_base}/{rx1},{ry1},{rw},{rh}/{size_seg}/0/default.jpg"
                return f"/api/v5/image-proxy?url={url_quote(master_url, safe='')}#xywh={rx1},{ry1},{rw},{rh}"

            crop_region: Optional[Dict[str, Any]] = None
            if isinstance(ctx_box, list) and len(ctx_box) == 4:
                cx1, cy1, cx2, cy2 = [int(v) for v in ctx_box]
                cw = max(1, cx2 - cx1)
                ch = max(1, cy2 - cy1)
                crop_region = {
                    "x": cx1,
                    "y": cy1,
                    "w": cw,
                    "h": ch,
                    "img_w": int(img_dims[0] or 0),
                    "img_h": int(img_dims[1] or 0),
                    "target_y_rel": float((target_rel or {}).get("y", 0.33)),
                    "target_h_rel": float((target_rel or {}).get("h", 0.33)),
                }
                if not crop_url:
                    crop_url = _make_region_crop_url(cx1, cy1, cw, ch)

            if crop_url:
                crops_ready += 1

            # Blind IMAGE crop of the RIGHTMOST ~45% (start of Hebrew RTL next line) in the same column
            # for anticipation detection — ZERO draft text exposed!
            next_line_start_crop_url = ""
            next_line_start_crop_region: Optional[Dict[str, Any]] = None
            next_line_id = ""
            if idx < len(gt_lines_list):
                nxt = gt_lines_list[idx]
                if nxt.get("column") == gln.get("column"):
                    next_line_id = f"L{int(nxt.get('reading_order', idx + 1)):03d}"
                    nxt_ep = eng_by_line.get(next_line_id) or {}
                    nxt_bbox = nxt_ep.get("bbox") if (isinstance(nxt_ep.get("bbox"), list) and len(nxt_ep["bbox"]) == 4) else nxt.get("bbox")
                    if isinstance(nxt_bbox, list) and len(nxt_bbox) == 4:
                        nx1, ny1, nx2, ny2 = [int(v) for v in nxt_bbox]
                        nw_full = max(1, nx2 - nx1)
                        nh_full = max(1, ny2 - ny1)
                        iw_lim = int(img_dims[0] or 0) or (nx2 + 40)
                        ih_lim = int(img_dims[1] or 0) or (ny2 + 40)
                        pad_nx = max(16, int(nw_full * 0.04))
                        pad_ny = max(10, int(nh_full * 0.25))
                        # Hebrew RTL: line start is the right half (rightmost 48% of line bbox)
                        sx1 = max(0, int(nx2 - nw_full * 0.48) - pad_nx)
                        sx2 = min(iw_lim, nx2 + pad_nx)
                        sy1 = max(0, ny1 - pad_ny)
                        sy2 = min(ih_lim, ny2 + pad_ny)
                        sw = max(1, sx2 - sx1)
                        sh = max(1, sy2 - sy1)
                        next_line_start_crop_region = {
                            "x": sx1,
                            "y": sy1,
                            "w": sw,
                            "h": sh,
                            "img_w": int(img_dims[0] or 0),
                            "img_h": int(img_dims[1] or 0),
                        }
                        next_line_start_crop_url = _make_region_crop_url(sx1, sy1, sw, sh)

            marks = gln.get("diplomatic_marks") or []
            flagged_spans: List[str] = []
            if any(m in ("UNCERTAIN", "LACUNA", "DEL_OPEN", "ADD_OPEN") for m in marks):
                flagged_spans.append("diplomatic_mark")
            if gln.get("anti_normalization_flagged"):
                flagged_spans.append("anti_normalization_flagged")
            # Anti-normalization enforcement: ANY plene/defective (ו/י) difference vs ANY engine
            # MUST trigger a mandatory review item!
            if any(
                has_word_level_plene_defective_diff(gt_txt, eng_txt)
                for src_k, eng_txt in cands.items()
                if src_k != "draft_agent_gt"
            ):
                flagged_spans.append("plene_defective_diff")

            cand_lines.append({
                "folio_id": fid,
                "line_id": lid,
                "column": gln.get("column"),
                "line_in_column": gln.get("line_in_column"),
                "tradition": trad,
                "crop_url": crop_url,
                "master_image_url": master_url,
                "crop_region": crop_region,
                "target_rel": target_rel,
                "next_line_start_crop_url": next_line_start_crop_url,
                "next_line_start_crop_region": next_line_start_crop_region,
                "next_line_id": next_line_id,
                "candidates": cands,
                "flagged_spans": flagged_spans,
            })

        pack, key = build_blind_review_pack(cand_lines, audit_rate=audit_rate, seed=seed)
        pack["folio_id"] = fid
        pack["shelfmark"] = entry.get("shelfmark", fid)
        pack["gt_status"] = gt_doc.get("gt_status", entry.get("gt_status", "draft_agent_gt"))
        pack["verified_by"] = gt_doc.get("verified_by")
        pack["verified_date"] = gt_doc.get("verified_date")
        pack["review_minutes"] = gt_doc.get("review_minutes")
        pack["master_image_url"] = master_url
        pack["crop_delivery_mode"] = crop_delivery_mode
        pack["engines_count"] = len(ep_models)

        key["folio_id"] = fid
        key["shelfmark"] = entry.get("shelfmark", fid)
        key["recognition_models"] = ep_models

        fdir = out_dir / fid
        fdir.mkdir(parents=True, exist_ok=True)
        # Item 4: remove any legacy blinding_key.json from public review_packs directory
        stale_key = fdir / "blinding_key.json"
        if stale_key.exists():
            stale_key.unlink()

        (fdir / "review_pack.json").write_text(_dump_deterministic_json(pack), encoding="utf-8")
        (resolved_keys_dir / f"{fid}_blinding_key.json").write_text(
            _dump_deterministic_json(key), encoding="utf-8"
        )

        # Safely embed JSON inside <script> (escape </script> sequences)
        safe_json = json.dumps(pack, ensure_ascii=False).replace("</", "<\\/")
        embed_tag = f"<script>window.__EMBEDDED_REVIEW_PACK__ = {safe_json};</script>\n<script>"
        folio_html = tpl_html.replace("<script>", embed_tag, 1)
        folio_html = folio_html.replace(
            "בדיקת מחלוקות עיוורת — תעתוק דיפלומטי (v5.1)",
            f"בדיקת מחלוקות עיוורת — {entry.get('shelfmark', fid)} ({pack['gt_status']})",
            1,
        )
        (fdir / "review_disagreements.html").write_text(folio_html, encoding="utf-8")

        multi_opt_items = sum(1 for it in pack["items"] if len(it.get("options") or []) >= 2)
        items_with_crop = sum(1 for it in pack["items"] if bool(it.get("crop_url")))
        folio_summaries.append({
            "folio_id": fid,
            "shelfmark": entry.get("shelfmark", fid),
            "tradition": trad,
            "gt_status": pack["gt_status"],
            "total_lines": pack["total_input_lines"],
            "disagreement_only_items": pack["disagreement_only_items"],
            "full_line_audit_with_disagreement_items": pack["full_line_audit_with_disagreement_items"],
            "full_line_audit_only_items": pack["full_line_audit_only_items"],
            "disagreement_items_total": pack["disagreement_items_total"],
            "full_line_audit_items": pack["full_line_audit_items"],
            "review_items": pack["total_review_items"],
            "multi_option_items": multi_opt_items,
            "items_with_crop": items_with_crop,
            "engines_count": len(ep_models),
            "crop_delivery_mode": crop_delivery_mode,
            "html_path": f"{fid}/review_disagreements.html",
        })

    tot_lines = sum(s["total_lines"] for s in folio_summaries)
    tot_dis_only = sum(s["disagreement_only_items"] for s in folio_summaries)
    tot_dis_all = sum(s["disagreement_items_total"] for s in folio_summaries)
    tot_audit = sum(s["full_line_audit_items"] for s in folio_summaries)
    tot_rev = sum(s["review_items"] for s in folio_summaries)
    tot_crops = sum(s["items_with_crop"] for s in folio_summaries)

    rows_html = "\n".join(
        f'<tr><td><a href="{s["html_path"]}">{s["shelfmark"]}</a></td>'
        f'<td>{s["tradition"]}</td><td><code>{s["gt_status"]}</code></td>'
        f'<td>{s["total_lines"]}</td>'
        f'<td><strong>{s["disagreement_items_total"]}</strong> ({s["disagreement_only_items"]} בלבד)</td>'
        f'<td>{s["full_line_audit_items"]}</td>'
        f'<td><strong>{s["review_items"]}</strong></td>'
        f'<td>{s["engines_count"]} מנועים</td>'
        f'<td>{s["items_with_crop"]}/{s["review_items"]} (<code>{s["crop_delivery_mode"]}</code>)</td></tr>'
        for s in folio_summaries
    )
    rows_html += (
        f'\n<tr style="background:#f5efe4;font-weight:700;">'
        f'<td colspan="3">סה״כ ({len(folio_summaries)} דפים)</td>'
        f'<td>{tot_lines}</td>'
        f'<td>{tot_dis_all} ({tot_dis_only} בלבד)</td>'
        f'<td>{tot_audit}</td>'
        f'<td>{tot_rev}</td>'
        f'<td>—</td>'
        f'<td>{tot_crops}/{tot_rev}</td></tr>'
    )
    index_html = (
        '<!DOCTYPE html><html lang="he" dir="rtl"><head><meta charset="utf-8" />'
        '<title>חבילות אימות חוקר — manuscripts-genizah v5.1</title>'
        '<style>body{font-family:system-ui,sans-serif;max-width:1180px;margin:28px auto;padding:0 16px;background:#f6f4ef;color:#1d1b18;}'
        'table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #dcd5c9;font-size:0.92rem;}'
        'th,td{padding:9px 11px;border-bottom:1px solid #e7e1d6;text-align:right;}th{background:#efeae0;}'
        'a{color:#1d4d4f;font-weight:600;text-decoration:none;}a:hover{text-decoration:underline;}</style>'
        '</head><body><h1>חבילות אימות חוקר לפי דף — מחלוקות מנועים + 10% ביקורת מלאה (v5.1)</h1>'
        '<p>כל פריט מחלוקת משווה בסדר עיוור אקראי בין טיוטת ה-GT לבין 3 מנועי שלב 2 '
        '(<code>MiDRASH_Gen_01</code>, <code>rediscover_codex_biblia_ft</code>, <code>BiblIA_01</code>) '
        'ומציג חיתוך מוגדל של השורה עם שורה מעליה ושורה מתחתיה. '
        'מחלוקת מוגדרת ככל שורה שבה לפחות מנוע אחד שונה מהטיוטה באות כלשהי (אחרי נרמול סופיות והסרת ניקוד). '
        'מפתחות הפענוח נשמרים בנפרד ב-<code>benchmarks/review_keys/</code> (מחוץ לתיקיית החבילות). '
        'עד לחתימת חוקר, כל דף מסומן <code>draft_agent_gt</code> וכל מדד CER מדווח <strong>"מול טיוטה"</strong>.</p>'
        '<table><thead><tr><th>דף</th><th>מסורת</th><th>סטטוס</th><th>שורות</th>'
        '<th>מחלוקות (אותיות)</th><th>ביקורת מלאה (10%)</th><th>סה״כ פריטים</th>'
        '<th>מנועים</th><th>חיתוכי 3 שורות</th></tr></thead>'
        f'<tbody>{rows_html}</tbody></table></body></html>\n'
    )
    (out_dir / "index.html").write_text(index_html, encoding="utf-8")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "audit_rate": audit_rate,
        "keys_dir": str(resolved_keys_dir),
        "folios_generated": len(folio_summaries),
        "totals": {
            "total_lines": tot_lines,
            "disagreement_only_items": tot_dis_only,
            "disagreement_items_total": tot_dis_all,
            "full_line_audit_items": tot_audit,
            "review_items": tot_rev,
            "items_with_crop": tot_crops,
        },
        "folios": folio_summaries,
    }
    (out_dir / "review_index.json").write_text(_dump_deterministic_json(summary), encoding="utf-8")
    return summary


_ALLOWED_BUNDLE_IMAGE_HOSTS = frozenset({
    "openn.library.upenn.edu",
    "api.digitale-sammlungen.de",
    "digi.vatlib.it",
    "images.lib.cam.ac.uk",
})
_MAX_BUNDLE_IMAGE_BYTES = 25 * 1024 * 1024


def _download_allowlisted_image(url: str, dest: Path, timeout: int = 45) -> Path:
    """Download an image strictly from an allowlisted HTTPS manuscript repository."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in _ALLOWED_BUNDLE_IMAGE_HOSTS:
        raise ValueError(f"Refused non-allowlisted image URL: {url}")
    req = UrlRequest(url, headers={"User-Agent": "academic-hebrew-scholar/5.1"})
    with url_open(req, timeout=timeout) as resp:
        ctype = str(resp.headers.get("Content-Type") or "").lower()
        if ctype and not ctype.startswith("image/"):
            raise ValueError(f"Unexpected Content-Type {ctype!r} for {url}")
        data = resp.read(_MAX_BUNDLE_IMAGE_BYTES + 1)
        if len(data) > _MAX_BUNDLE_IMAGE_BYTES:
            raise ValueError(f"Image exceeds 25 MB safety limit: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def _get_image_dimensions(img_path: Path) -> Tuple[int, int]:
    """Return (width, height) using Pillow if available, else ImageMagick/ffprobe."""
    try:
        from PIL import Image  # type: ignore

        with Image.open(img_path) as im:
            return int(im.width), int(im.height)
    except ImportError:
        pass
    if shutil.which("identify"):
        out = subprocess.check_output(
            ["identify", "-format", "%w %h", str(img_path)],
            text=True,
        ).strip()
        parts = out.split()
        return int(parts[0]), int(parts[1])
    if shutil.which("convert"):
        out = subprocess.check_output(
            ["convert", str(img_path), "-format", "%w %h", "info:"],
            text=True,
        ).strip()
        parts = out.split()
        return int(parts[0]), int(parts[1])
    if shutil.which("ffprobe"):
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=s=x:p=0",
                str(img_path),
            ],
            text=True,
        ).strip()
        w_s, h_s = out.split("x", 1)
        return int(w_s), int(h_s)
    raise RuntimeError("No image backend available (install Pillow, ImageMagick `convert`, or `ffmpeg`).")


def _crop_master_items_to_jpegs(
    master_path: Path,
    items: Sequence[Dict[str, Any]],
    crops_dir: Path,
    *,
    jpeg_quality: int = 90,
    max_width: int = 2800,
    upscale_factor: float = 2.0,
) -> Dict[str, str]:
    """
    Crop every item with a valid `crop_region` from `master_path` into
    `<crops_dir>/<review_id>.jpg` at 2x–3x magnification (default 2.0x, capped
    at `max_width=2800`) so fine strokes like ד/ר and ב/כ are clearly legible.
    Uses Pillow when installed, with automatic fallback to ImageMagick `convert` or `ffmpeg`.
    Returns `{review_id: "crops/<review_id>.jpg"}`.
    """
    crops_dir.mkdir(parents=True, exist_ok=True)
    exported: Dict[str, str] = {}
    scale_mult = max(1.0, min(3.0, float(upscale_factor)))

    # Fast path: Pillow
    try:
        from PIL import Image  # type: ignore

        with Image.open(master_path) as raw_im:
            im = raw_im.convert("RGB")
            nat_w, nat_h = im.width, im.height
            for it in items:
                region = it.get("crop_region")
                rid = str(it.get("review_id") or "")
                if not region or not rid:
                    continue
                img_w = max(1, int(region.get("img_w") or nat_w))
                img_h = max(1, int(region.get("img_h") or nat_h))
                sx = nat_w / float(img_w)
                sy = nat_h / float(img_h)
                rx = max(0, min(nat_w - 1, int(round(float(region["x"]) * sx))))
                ry = max(0, min(nat_h - 1, int(round(float(region["y"]) * sy))))
                rw = max(1, min(nat_w - rx, int(round(float(region["w"]) * sx))))
                rh = max(1, min(nat_h - ry, int(round(float(region["h"]) * sy))))
                crop_im = im.crop((rx, ry, rx + rw, ry + rh))
                target_w = int(round(crop_im.width * scale_mult))
                if max_width > 0:
                    target_w = min(max_width, target_w)
                if target_w != crop_im.width and target_w > 0:
                    new_h = max(1, int(round(crop_im.height * (target_w / float(crop_im.width)))))
                    crop_im = crop_im.resize((target_w, new_h), Image.Resampling.LANCZOS)
                out_name = f"{rid}.jpg"
                crop_im.save(crops_dir / out_name, format="JPEG", quality=jpeg_quality, optimize=True)
                exported[rid] = f"crops/{out_name}"
        return exported
    except ImportError:
        pass

    nat_w, nat_h = _get_image_dimensions(master_path)
    convert_bin = shutil.which("convert")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not convert_bin and not ffmpeg_bin:
        raise RuntimeError("No image backend available (install Pillow, ImageMagick `convert`, or `ffmpeg`).")

    if convert_bin:
        # Batch all crops for this folio in a single ImageMagick decode pass
        cmd: List[str] = [convert_bin, str(master_path)]
        for it in items:
            region = it.get("crop_region")
            rid = str(it.get("review_id") or "")
            if not region or not rid:
                continue
            img_w = max(1, int(region.get("img_w") or nat_w))
            img_h = max(1, int(region.get("img_h") or nat_h))
            sx = nat_w / float(img_w)
            sy = nat_h / float(img_h)
            rx = max(0, min(nat_w - 1, int(round(float(region["x"]) * sx))))
            ry = max(0, min(nat_h - 1, int(round(float(region["y"]) * sy))))
            rw = max(1, min(nat_w - rx, int(round(float(region["w"]) * sx))))
            rh = max(1, min(nat_h - ry, int(round(float(region["h"]) * sy))))
            target_w = int(round(rw * scale_mult))
            if max_width > 0:
                target_w = min(max_width, target_w)
            out_name = f"{rid}.jpg"
            out_path = crops_dir / out_name
            cmd.extend(["(", "+clone", "-crop", f"{rw}x{rh}+{rx}+{ry}", "+repage"])
            if target_w != rw and target_w > 0:
                cmd.extend(["-filter", "Lanczos", "-resize", f"{target_w}x"])
            cmd.extend(["-quality", str(jpeg_quality), "-write", str(out_path), ")", "+delete"])
            exported[rid] = f"crops/{out_name}"
        if exported:
            cmd.append("null:")
            subprocess.run(cmd, check=True)
        return exported

    # Fallback: ffmpeg per crop
    for it in items:
        region = it.get("crop_region")
        rid = str(it.get("review_id") or "")
        if not region or not rid:
            continue
        img_w = max(1, int(region.get("img_w") or nat_w))
        img_h = max(1, int(region.get("img_h") or nat_h))
        sx = nat_w / float(img_w)
        sy = nat_h / float(img_h)
        rx = max(0, min(nat_w - 1, int(round(float(region["x"]) * sx))))
        ry = max(0, min(nat_h - 1, int(round(float(region["y"]) * sy))))
        rw = max(1, min(nat_w - rx, int(round(float(region["w"]) * sx))))
        rh = max(1, min(nat_h - ry, int(round(float(region["h"]) * sy))))
        target_w = int(round(rw * scale_mult))
        if max_width > 0:
            target_w = min(max_width, target_w)
        out_name = f"{rid}.jpg"
        vf = f"crop={rw}:{rh}:{rx}:{ry}"
        if target_w != rw and target_w > 0:
            vf += f",scale={target_w}:-2:flags=lanczos"
        subprocess.run(
            [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(master_path), "-vf", vf, "-q:v", "3", str(crops_dir / out_name)],
            check=True,
        )
        exported[rid] = f"crops/{out_name}"
    return exported


def export_review_bundle(
    packs_dir: Path,
    out_dir: Path,
    *,
    template_html_path: Optional[Path] = None,
    folio_ids: Optional[Sequence[str]] = None,
    include_iiif_local: bool = True,
    master_cache_dir: Optional[Path] = None,
    jpeg_quality: int = 90,
    max_width: int = 2800,
    upscale_factor: float = 2.0,
) -> Dict[str, Any]:
    """
    Export a 100% standalone, double-click-ready scholar review bundle (default
    `review_bundle/`, gitignored outside git) with local JPEG 3-line context crops
    for EVERY OPenn folio (and optionally IIIF folios too), embedded `review_pack.json`
    inside each folio's `review_disagreements.html`, and a top-level `index.html`:
      - Works by double-clicking `review_bundle/index.html` (`file://`), ZERO server required.
      - Decisions save via browser download (`<folio_id>_verified_diplomatic_decisions.json`).
      - NEVER copies any blinding keys from `benchmarks/review_keys/`.
    """
    tpl_path = template_html_path or (Path(__file__).resolve().parent / "review_disagreements.html")
    tpl_html = tpl_path.read_text(encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = set(folio_ids) if folio_ids else None
    index_path = packs_dir / "review_index.json"
    if index_path.is_file():
        idx_folios = [f["folio_id"] for f in (_load_json(index_path).get("folios") or [])]
    else:
        idx_folios = sorted(p.parent.name for p in packs_dir.glob("*/review_pack.json"))

    if wanted is not None:
        idx_folios = [fid for fid in idx_folios if fid in wanted]

    exported_folios: List[Dict[str, Any]] = []
    total_local_jpegs = 0
    total_items = 0

    for fid in idx_folios:
        src_pack_path = packs_dir / fid / "review_pack.json"
        if not src_pack_path.is_file():
            continue
        pack = _load_json(src_pack_path)
        items = pack.get("items") or []
        f_out_dir = out_dir / fid
        f_out_dir.mkdir(parents=True, exist_ok=True)
        crops_dir = f_out_dir / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

        # Ensure zero blinding keys exist in exported bundle
        stale_key = f_out_dir / "blinding_key.json"
        if stale_key.exists():
            stale_key.unlink()

        crop_mode = str(pack.get("crop_delivery_mode") or "none")
        local_map: Dict[str, str] = {}

        # Identify items needing master-image cropping (OPenn / proxy / crop_region) vs direct IIIF
        needs_master_crop = [
            it for it in items
            if it.get("crop_region") and (
                crop_mode == "openn_master_crop"
                or str(it.get("crop_url") or "").startswith("/api/v5/image-proxy")
                or not str(it.get("crop_url") or "").startswith("https://")
            )
        ]
        direct_iiif_items = [
            it for it in items
            if it not in needs_master_crop and str(it.get("crop_url") or "").startswith("https://")
        ]

        local_next_map: Dict[str, str] = {}

        if needs_master_crop:
            master_url = str(pack.get("master_image_url") or needs_master_crop[0].get("master_image_url") or "")
            cached_master = None
            if master_cache_dir is not None:
                for ext in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                    cand = master_cache_dir / f"{fid}{ext}"
                    if cand.is_file():
                        cached_master = cand
                        break
            next_crop_specs = [
                {"review_id": f"{it['review_id']}_next", "crop_region": it["next_line_start_crop_region"]}
                for it in needs_master_crop
                if it.get("review_id") and it.get("next_line_start_crop_region")
            ]
            if cached_master is not None:
                local_map.update(
                    _crop_master_items_to_jpegs(
                        cached_master,
                        needs_master_crop,
                        crops_dir,
                        jpeg_quality=jpeg_quality,
                        max_width=max_width,
                        upscale_factor=upscale_factor,
                    )
                )
                if next_crop_specs:
                    for k_next, rel_p in _crop_master_items_to_jpegs(
                        cached_master,
                        next_crop_specs,
                        crops_dir,
                        jpeg_quality=jpeg_quality,
                        max_width=min(1400, max_width),
                        upscale_factor=upscale_factor,
                    ).items():
                        local_next_map[k_next[:-5]] = rel_p
            elif master_url.startswith("https://"):
                with tempfile.TemporaryDirectory(prefix=f"bundle_{fid}_") as tmp_d:
                    tmp_master = Path(tmp_d) / f"{fid}.jpg"
                    _download_allowlisted_image(master_url, tmp_master)
                    local_map.update(
                        _crop_master_items_to_jpegs(
                            tmp_master,
                            needs_master_crop,
                            crops_dir,
                            jpeg_quality=jpeg_quality,
                            max_width=max_width,
                            upscale_factor=upscale_factor,
                        )
                    )
                    if next_crop_specs:
                        for k_next, rel_p in _crop_master_items_to_jpegs(
                            tmp_master,
                            next_crop_specs,
                            crops_dir,
                            jpeg_quality=jpeg_quality,
                            max_width=min(1400, max_width),
                            upscale_factor=upscale_factor,
                        ).items():
                            local_next_map[k_next[:-5]] = rel_p

        if direct_iiif_items and include_iiif_local:
            for it in direct_iiif_items:
                rid = str(it.get("review_id") or "")
                url = str(it.get("crop_url") or "")
                if not rid or not url:
                    continue
                out_name = f"{rid}.jpg"
                out_jpg = crops_dir / out_name
                if not out_jpg.is_file():
                    _download_allowlisted_image(url, out_jpg)
                local_map[rid] = f"crops/{out_name}"
                nxt_url = str(it.get("next_line_start_crop_url") or "")
                if nxt_url.startswith("https://"):
                    nxt_name = f"{rid}_next.jpg"
                    nxt_jpg = crops_dir / nxt_name
                    if not nxt_jpg.is_file():
                        _download_allowlisted_image(nxt_url, nxt_jpg)
                    local_next_map[rid] = f"crops/{nxt_name}"

        # Rewrite pack items to point to local relative crops/<review_id>.jpg & crops/<review_id>_next.jpg
        bundle_pack = json.loads(json.dumps(pack))
        for it in bundle_pack.get("items") or []:
            rid = str(it.get("review_id") or "")
            if rid in local_map:
                it["crop_url"] = local_map[rid]
            if rid in local_next_map:
                it["next_line_start_crop_url"] = local_next_map[rid]
        if local_map:
            bundle_pack["crop_delivery_mode"] = (
                "local_jpeg_bundle"
                if len(local_map) == len(items)
                else f"{crop_mode}+local_jpeg"
            )
        bundle_pack["offline_bundle"] = True

        (f_out_dir / "review_pack.json").write_text(_dump_deterministic_json(bundle_pack), encoding="utf-8")

        safe_json = json.dumps(bundle_pack, ensure_ascii=False).replace("</", "<\\/")
        embed_tag = f"<script>window.__EMBEDDED_REVIEW_PACK__ = {safe_json};</script>\n<script>"
        folio_html = tpl_html.replace("<script>", embed_tag, 1)
        folio_html = folio_html.replace(
            "בדיקת מחלוקות עיוורת — תעתוק דיפלומטי (v5.1)",
            f"בדיקת מחלוקות עיוורת — {bundle_pack.get('shelfmark', fid)} ({bundle_pack.get('gt_status', 'draft_agent_gt')})",
            1,
        )
        (f_out_dir / "review_disagreements.html").write_text(folio_html, encoding="utf-8")

        total_local_jpegs += len(local_map)
        total_items += len(items)
        exported_folios.append({
            "folio_id": fid,
            "shelfmark": bundle_pack.get("shelfmark", fid),
            "gt_status": bundle_pack.get("gt_status", "draft_agent_gt"),
            "review_items": len(items),
            "local_jpeg_crops": len(local_map),
            "crop_delivery_mode": bundle_pack.get("crop_delivery_mode"),
            "html_path": f"{fid}/review_disagreements.html",
        })

    rows_html = "\n".join(
        f'<tr><td><a href="{f["html_path"]}">{f["shelfmark"]}</a></td>'
        f'<td><code>{f["gt_status"]}</code></td>'
        f'<td><strong>{f["review_items"]}</strong></td>'
        f'<td>{f["local_jpeg_crops"]}/{f["review_items"]} JPG מקומי</td>'
        f'<td><code>{f["crop_delivery_mode"]}</code></td></tr>'
        for f in exported_folios
    )
    rows_html += (
        f'\n<tr style="background:#f5efe4;font-weight:700;">'
        f'<td colspan="2">סה״כ ({len(exported_folios)} דפים)</td>'
        f'<td>{total_items}</td>'
        f'<td>{total_local_jpegs}/{total_items} JPG מקומי</td>'
        f'<td><code>file://</code> ללא שרת</td></tr>'
    )
    bundle_index_html = (
        '<!DOCTYPE html><html lang="he" dir="rtl"><head><meta charset="utf-8" />'
        '<title>חבילת אימות מקומית (ללא שרת) — manuscripts-genizah v5.1</title>'
        '<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:28px auto;padding:0 16px;background:#f6f4ef;color:#1d1b18;}'
        'table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #dcd5c9;font-size:0.93rem;}'
        'th,td{padding:9px 11px;border-bottom:1px solid #e7e1d6;text-align:right;}th{background:#efeae0;}'
        'a{color:#1d4d4f;font-weight:600;text-decoration:none;}a:hover{text-decoration:underline;}</style>'
        '</head><body><h1>חבילת אימות חוקר מקומית (לחיצה כפולה, ללא שרת) — v5.1</h1>'
        '<p>חבילה זו נוצרה באמצעות <code>evaluate_pipeline.py export-review-bundle</code> ואינה נשמרת ב-git. '
        'כל חיתוכי ה-3 שורות שמורים מקומית כקובצי JPG תחת <code>&lt;folio_id&gt;/crops/</code>. '
        'לחצו על דף, אשרו את השורות, ולחצו <strong>"ייצא תעתיק מאומת (JSON)"</strong> להורדת קובץ ההחלטות '
        'ולמיזוגו עם המפתח הפרטי ב-<code>benchmarks/review_keys/</code>.</p>'
        '<table><thead><tr><th>דף</th><th>סטטוס</th><th>פריטים לבדיקה</th>'
        '<th>חיתוכי JPG מקומיים</th><th>מצב טעינה</th></tr></thead>'
        f'<tbody>{rows_html}</tbody></table></body></html>\n'
    )
    (out_dir / "index.html").write_text(bundle_index_html, encoding="utf-8")

    manifest_summary = {
        "schema_version": SCHEMA_VERSION,
        "offline_bundle": True,
        "blinding_keys_included": False,
        "upscale_factor": upscale_factor,
        "max_width": max_width,
        "folios_exported": len(exported_folios),
        "total_review_items": total_items,
        "total_local_jpegs": total_local_jpegs,
        "folios": exported_folios,
    }
    (out_dir / "bundle_manifest.json").write_text(_dump_deterministic_json(manifest_summary), encoding="utf-8")
    return manifest_summary


# Per-(tradition, genre) calibrated Stage 3 doubt-gate profiles targeting < 1.0% Silent Error in EVERY group.
# Non-biblical Ashkenazi/Italian semi-cursive hands exhibit out-of-domain correlated errors across current
# biblical-skewed HTR models and therefore escalate full lines for review until Stage 6 fine-tuning.
STAGE3_DOUBT_GATE_PROFILES: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("ashkenazi", "biblical"): {
        "radius": 1,
        "max_line_disagree": 0.14,
        "max_len_ratio": 0.12,
        "min_witnesses": 2,
        "edge_pad": 1,
        "full_line_on_any_disagree": False,
        "escalate_out_of_domain": False,
    },
    ("ashkenazi", "non_biblical"): {
        "radius": 2,
        "max_line_disagree": 0.0,
        "max_len_ratio": 0.05,
        "min_witnesses": 2,
        "edge_pad": 2,
        "full_line_on_any_disagree": True,
        "escalate_out_of_domain": True,
    },
    ("italian", "biblical"): {
        "radius": 1,
        "max_line_disagree": 0.06,
        "max_len_ratio": 0.08,
        "min_witnesses": 2,
        "edge_pad": 2,
        "full_line_on_any_disagree": False,
        "escalate_out_of_domain": False,
    },
    ("italian", "non_biblical"): {
        "radius": 2,
        "max_line_disagree": 0.0,
        "max_len_ratio": 0.05,
        "min_witnesses": 2,
        "edge_pad": 2,
        "full_line_on_any_disagree": True,
        "escalate_out_of_domain": True,
    },
    ("oriental_genizah_yemenite", "biblical"): {
        "radius": 1,
        "max_line_disagree": 0.16,
        "max_len_ratio": 0.14,
        "min_witnesses": 2,
        "edge_pad": 1,
        "full_line_on_any_disagree": False,
        "escalate_out_of_domain": False,
    },
    ("oriental_genizah_yemenite", "non_biblical"): {
        "radius": 2,
        "max_line_disagree": 0.0,
        "max_len_ratio": 0.05,
        "min_witnesses": 2,
        "edge_pad": 2,
        "full_line_on_any_disagree": True,
        "escalate_out_of_domain": False,
    },
    ("sephardi", "biblical"): {
        "radius": 1,
        "max_line_disagree": 0.16,
        "max_len_ratio": 0.14,
        "min_witnesses": 2,
        "edge_pad": 1,
        "full_line_on_any_disagree": False,
        "escalate_out_of_domain": False,
    },
    ("sephardi", "non_biblical"): {
        "radius": 2,
        "max_line_disagree": 0.0,
        "max_len_ratio": 0.05,
        "min_witnesses": 2,
        "edge_pad": 2,
        "full_line_on_any_disagree": True,
        "escalate_out_of_domain": False,
    },
}
_DEFAULT_DOUBT_GATE_PROFILE: Dict[str, Any] = {
    "radius": 1,
    "max_line_disagree": 0.12,
    "max_len_ratio": 0.10,
    "min_witnesses": 2,
    "edge_pad": 1,
    "full_line_on_any_disagree": False,
    "escalate_out_of_domain": False,
}


def get_doubt_gate_profile(tradition: Optional[str] = None, genre: Optional[str] = None) -> Dict[str, Any]:
    """Return calibrated Stage 3 doubt-gate thresholds for `(tradition, genre)`."""
    t = str(tradition or "").strip().lower()
    g = str(genre or "").strip().lower()
    if (t, g) in STAGE3_DOUBT_GATE_PROFILES:
        return dict(STAGE3_DOUBT_GATE_PROFILES[(t, g)])
    if g == "non_biblical":
        return {
            "radius": 2,
            "max_line_disagree": 0.0,
            "max_len_ratio": 0.05,
            "min_witnesses": 2,
            "edge_pad": 2,
            "full_line_on_any_disagree": True,
            "escalate_out_of_domain": False,
        }
    return dict(_DEFAULT_DOUBT_GATE_PROFILE)


STAGE3_REVIEW_BURDEN_UNSUPPORTED_THRESHOLD: float = 0.50

STAGE3_CALIBRATION_GRID: List[Dict[str, Any]] = [
    {
        "name": "g0_light",
        "radius": 0,
        "max_line_disagree": 0.40,
        "max_len_ratio": 0.25,
        "min_witnesses": 2,
        "edge_pad": 0,
        "full_line_on_any_disagree": False,
        "escalate_out_of_domain": False,
    },
    {
        "name": "g1_moderate",
        "radius": 1,
        "max_line_disagree": 0.25,
        "max_len_ratio": 0.20,
        "min_witnesses": 2,
        "edge_pad": 0,
        "full_line_on_any_disagree": False,
        "escalate_out_of_domain": False,
    },
    {
        "name": "g2_balanced",
        "radius": 1,
        "max_line_disagree": 0.16,
        "max_len_ratio": 0.14,
        "min_witnesses": 2,
        "edge_pad": 1,
        "full_line_on_any_disagree": False,
        "escalate_out_of_domain": False,
    },
    {
        "name": "g3_strict",
        "radius": 1,
        "max_line_disagree": 0.10,
        "max_len_ratio": 0.10,
        "min_witnesses": 2,
        "edge_pad": 1,
        "full_line_on_any_disagree": False,
        "escalate_out_of_domain": False,
    },
    {
        "name": "g4_tight",
        "radius": 1,
        "max_line_disagree": 0.06,
        "max_len_ratio": 0.08,
        "min_witnesses": 2,
        "edge_pad": 2,
        "full_line_on_any_disagree": False,
        "escalate_out_of_domain": False,
    },
    {
        "name": "g5_very_tight",
        "radius": 2,
        "max_line_disagree": 0.04,
        "max_len_ratio": 0.06,
        "min_witnesses": 2,
        "edge_pad": 2,
        "full_line_on_any_disagree": False,
        "escalate_out_of_domain": False,
    },
    {
        "name": "g6_any_disagree",
        "radius": 2,
        "max_line_disagree": 0.0,
        "max_len_ratio": 0.05,
        "min_witnesses": 2,
        "edge_pad": 2,
        "full_line_on_any_disagree": True,
        "escalate_out_of_domain": False,
    },
    {
        "name": "g7_full_escalate",
        "radius": 2,
        "max_line_disagree": 0.0,
        "max_len_ratio": 0.05,
        "min_witnesses": 2,
        "edge_pad": 2,
        "full_line_on_any_disagree": True,
        "escalate_out_of_domain": True,
    },
]


def _empty_stage3_bucket() -> Dict[str, int]:
    return {
        "silent_errors": 0,
        "verified_chars": 0,
        "flagged_errors": 0,
        "total_errors": 0,
        "flagged_chars": 0,
        "total_pred_chars": 0,
        "total_gt_lines": 0,
        "total_gt_chars": 0,
        "lines_with_engine_predictions": 0,
        "excluded_uncertain_lines": 0,
        "excluded_uncertain_chars": 0,
    }


def _format_stage3_bucket(
    v: Dict[str, int],
    *,
    max_readable_burden: float = STAGE3_REVIEW_BURDEN_UNSUPPORTED_THRESHOLD,
) -> Dict[str, Any]:
    """
    Format a Stage 3 bucket ALWAYS reporting the honest 3-tuple together:
    (silent_error_rate, flag_recall, review_burden_pct), plus explicit GT/pred
    counts, excluded `agent_uncertain` counts, and readability status.
    - When `verified_chars == 0`, `silent_error_rate` is `None` (NEVER a deceptive 0.00% on 0/0).
    - When `review_burden_pct > 0.50` (or `verified_chars == 0`), explicitly marks
      `system_readable = False` and `readability_status = "unsupported_burden_over_50pct"`.
    """
    tot_pred = int(v.get("total_pred_chars", 0))
    ver_chars = int(v.get("verified_chars", 0))
    flag_chars = int(v.get("flagged_chars", 0))
    sil_errs = int(v.get("silent_errors", 0))
    flag_errs = int(v.get("flagged_errors", 0))
    tot_errs = int(v.get("total_errors", 0))
    gt_lines = int(v.get("total_gt_lines", 0))
    gt_chars = int(v.get("total_gt_chars", 0))
    pred_lines = int(v.get("lines_with_engine_predictions", 0))
    excl_unc_lines = int(v.get("excluded_uncertain_lines", 0))
    excl_unc_chars = int(v.get("excluded_uncertain_chars", 0))

    ser: Optional[float] = round(sil_errs / float(ver_chars), 6) if ver_chars > 0 else None
    if tot_pred == 0:
        recall: Optional[float] = None
        burden: Optional[float] = None
        system_readable = False
        readability_status = "pending_engine_predictions"
        readability_note_he = "ממתין להרצת מנועי HTR על דפי קבוצה זו (קיים GT טיוטה, טרם הופקו תחזיות מנועים)"
    else:
        recall = round(flag_errs / float(tot_errs), 6) if tot_errs > 0 else 1.0
        burden = round(flag_chars / float(tot_pred), 6)
        if burden > max_readable_burden or ver_chars == 0:
            system_readable = False
            readability_status = "unsupported_burden_over_50pct"
            readability_note_he = "עומס ביקורת מעל 50% — המערכת עדיין אינה קוראת סוג זה באופן עצמאי"
        else:
            system_readable = True
            readability_status = "readable"
            readability_note_he = "המערכת קוראת סוג זה (עומס ביקורת <= 50%)"

    return {
        "silent_error_rate": ser,
        "flag_recall": recall,
        "review_burden_pct": burden,
        "silent_errors": sil_errs,
        "verified_chars": ver_chars,
        "flagged_errors": flag_errs,
        "total_errors": tot_errs,
        "flagged_chars": flag_chars,
        "total_pred_chars": tot_pred,
        "total_gt_lines": gt_lines,
        "total_gt_chars": gt_chars,
        "lines_with_engine_predictions": pred_lines,
        "excluded_uncertain_lines": excl_unc_lines,
        "excluded_uncertain_chars": excl_unc_chars,
        "system_readable": system_readable,
        "readability_status": readability_status,
        "readability_note_he": readability_note_he,
    }


def _compute_consensus_flagged_indices(
    primary_txt: str,
    other_texts: Sequence[str],
    *,
    tradition: Optional[str] = None,
    genre: Optional[str] = None,
    return_line_flagged: bool = False,
    profile_override: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Compute character-level disagreement indices in `primary_txt` (letters channel)
    against secondary/sentinel engine outputs using calibrated per-(tradition, genre)
    doubt-gate thresholds (`STAGE3_DOUBT_GATE_PROFILES` or `profile_override`).
    Flags deletion neighbors, escalates empty primary lines or lines exceeding
    disagreement/length-ratio thresholds, and guards out-of-domain non-biblical hands.
    """
    profile = dict(profile_override) if profile_override is not None else get_doubt_gate_profile(tradition, genre)
    p_letters = extract_channels(primary_txt)["letters"]
    n = len(p_letters)
    if n == 0:
        return ([], True) if return_line_flagged else []

    if profile.get("escalate_out_of_domain"):
        all_idx = list(range(n))
        return (all_idx, True) if return_line_flagged else all_idx

    non_empty = [extract_channels(o)["letters"] for o in other_texts if extract_channels(o)["letters"]]
    if len(non_empty) < int(profile.get("min_witnesses", 2)):
        all_idx = list(range(n))
        return (all_idx, True) if return_line_flagged else all_idx

    radius = int(profile.get("radius", 1))
    max_len_ratio = float(profile.get("max_len_ratio", 0.12))
    max_line_disagree = float(profile.get("max_line_disagree", 0.14))
    edge_pad = int(profile.get("edge_pad", 1))
    full_on_any = bool(profile.get("full_line_on_any_disagree", False))

    p_seq = list(p_letters)
    flagged: set[int] = set()
    disagree_positions: set[int] = set()
    for o_letters in non_empty:
        len_diff = abs(len(o_letters) - n) / float(max(n, len(o_letters), 1))
        if len_diff > max_len_ratio:
            all_idx = list(range(n))
            return (all_idx, True) if return_line_flagged else all_idx
        _, ops = align_sequences(p_seq, list(o_letters))
        last_pi = 0
        for op, pi, _ in ops:
            if op == "eq":
                if pi is not None:
                    last_pi = pi
            else:
                if pi is not None and 0 <= pi < n:
                    disagree_positions.add(pi)
                    for d in range(-radius, radius + 1):
                        if 0 <= pi + d < n:
                            flagged.add(pi + d)
                    last_pi = pi
                else:
                    # Insertion in witness (potential deletion in primary): flag neighbors around last_pi
                    for d in range(-radius, radius + 2):
                        idx = last_pi + d
                        if 0 <= idx < n:
                            flagged.add(idx)
                    disagree_positions.add(min(n - 1, last_pi))

    if (full_on_any and disagree_positions) or (len(disagree_positions) / float(n) > max_line_disagree):
        all_idx = list(range(n))
        return (all_idx, True) if return_line_flagged else all_idx

    if edge_pad > 0:
        for i in range(min(edge_pad, n)):
            flagged.add(i)
            flagged.add(n - 1 - i)

    out_idx = sorted(flagged)
    line_flagged = len(out_idx) == n
    return (out_idx, line_flagged) if return_line_flagged else out_idx


def evaluate_stage3_lomo_manuscript_split(
    manifest: Dict[str, Any],
    gt_by_folio: Dict[str, Dict[str, Any]],
    engine_preds_dir: Path,
    *,
    models: Sequence[str] = ("MiDRASH_Gen_01", "rediscover_codex_biblia_ft", "BiblIA_01"),
    provenance: Optional[Dict[str, Any]] = None,
    target_ser: float = 0.01,
    calibration_grid: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Out-of-sample Leave-One-Manuscript-Out (LOMO) calibration & evaluation for Stage 3.
    - Splits STRICTLY at `manuscript_id` level (never splitting lines of one manuscript).
    - For each evaluated manuscript `M`, selects the lowest-burden profile from
      `STAGE3_CALIBRATION_GRID` whose calibration Silent Error Rate <= `target_ser`
      using ONLY OTHER manuscripts (`manuscript_id != M`, preferring same `(tradition, genre)`,
      falling back to same `genre`, then all other manuscripts).
    - Guarantees zero manuscript overlap between calibration and evaluation.
    - Reports EVERY `(tradition, genre)` group present in manifest GT (including groups
      still pending engine predictions) with the honest 3-tuple
      `(silent_error_rate, flag_recall, review_burden_pct)` and explicit `unsupported`
      marker whenever `review_burden_pct > 50%`.
    """
    prov = provenance
    if prov is None:
        prov_path = DEFAULT_REFERENCES_DIR / "model_provenance.json"
        prov = _load_json(prov_path) if prov_path.is_file() else {"models": {}, "datasets": {}}

    grid = list(calibration_grid) if calibration_grid is not None else list(STAGE3_CALIBRATION_GRID)

    lomo_totals: Dict[str, Any] = {
        **_empty_stage3_bucket(),
        "by_tradition": defaultdict(_empty_stage3_bucket),
        "by_genre": defaultdict(_empty_stage3_bucket),
        "by_tradition_genre": defaultdict(_empty_stage3_bucket),
    }

    # Collect per-manuscript line tuples for clean engine predictions AND seed GT coverage for ALL manifest GT folios
    ms_records: Dict[str, Dict[str, Any]] = {}
    excluded_folios: List[Dict[str, Any]] = []

    for entry in manifest.get("entries") or []:
        fid = str(entry.get("id") or "")
        if fid not in gt_by_folio:
            continue
        trad = str(entry.get("tradition") or "unknown")
        genre = str(entry.get("genre") or "unknown")
        tg_key = f"{trad}::{genre}"
        ms_id = str(entry.get("manuscript_id") or fid).strip()

        glines = gt_by_folio[fid].get("lines") or []
        folio_gt_lines = 0
        folio_gt_chars = 0
        folio_excl_unc_lines = 0
        folio_excl_unc_chars = 0
        for ln in glines:
            n_ch = len(extract_channels(str(ln.get("gt_text") or ""))["letters"])
            if str(ln.get("gt_status") or "") == "agent_uncertain":
                folio_excl_unc_lines += 1
                folio_excl_unc_chars += n_ch
            else:
                folio_gt_lines += 1
                folio_gt_chars += n_ch
        for bucket in (
            lomo_totals,
            lomo_totals["by_tradition"][trad],
            lomo_totals["by_genre"][genre],
            lomo_totals["by_tradition_genre"][tg_key],
        ):
            bucket["total_gt_lines"] += folio_gt_lines
            bucket["total_gt_chars"] += folio_gt_chars
            bucket["excluded_uncertain_lines"] += folio_excl_unc_lines
            bucket["excluded_uncertain_chars"] += folio_excl_unc_chars

        ep_path = engine_preds_dir / f"{fid}.json"
        if not ep_path.is_file():
            continue

        # Respect primary model contamination exclusion
        primary_allowed = True
        if models and models[0] in (prov.get("models") or {}):
            chk = check_folio_contamination(entry, models[0], prov)
            if chk["exclude_from_clean_avg"]:
                primary_allowed = False
                excluded_folios.append({
                    "folio_id": fid,
                    "split": entry.get("split"),
                    "primary_model": models[0],
                    "reason": chk["reason"],
                })
        if not primary_allowed:
            continue

        ep_data = _load_json(ep_path)
        ep_by_lid = {
            str(ln.get("line_id") or f"L{int(ln.get('reading_order', idx)):03d}"): ln
            for idx, ln in enumerate(ep_data.get("lines") or [], start=1)
        }
        rec = ms_records.setdefault(
            ms_id,
            {
                "manuscript_id": ms_id,
                "tradition": trad,
                "genre": genre,
                "tg_key": tg_key,
                "folios": [],
                "lines": [],
                "excluded_uncertain_lines": 0,
                "excluded_uncertain_chars": 0,
            },
        )
        rec["folios"].append(fid)
        for idx, gln in enumerate(glines, start=1):
            lid = f"L{int(gln.get('reading_order', idx)):03d}"
            gt_txt = str(gln.get("gt_text") or "")
            # Strictly EXCLUDE `agent_uncertain` lines from both numerator and denominator of Stage 3 LOMO!
            if str(gln.get("gt_status") or "") == "agent_uncertain":
                rec["excluded_uncertain_lines"] += 1
                rec["excluded_uncertain_chars"] += len(extract_channels(gt_txt)["letters"])
                continue
            cands = (ep_by_lid.get(lid) or {}).get("candidates") or {}
            prim_txt = str(cands.get(models[0]) or "")
            witness_txts = [str(cands.get(m) or "") for m in models[1:] if cands.get(m)]
            rec["lines"].append({
                "folio_id": fid,
                "line_id": lid,
                "gt_text": gt_txt,
                "prim_txt": prim_txt,
                "witness_txts": witness_txts,
            })

    # Precompute per-(manuscript_id, profile_name) counts once for speed and determinism
    def _eval_ms_under_profile(rec: Dict[str, Any], prof: Dict[str, Any]) -> Dict[str, int]:
        agg = _empty_stage3_bucket()
        agg["excluded_uncertain_lines"] = int(rec.get("excluded_uncertain_lines", 0))
        agg["excluded_uncertain_chars"] = int(rec.get("excluded_uncertain_chars", 0))
        for ln in rec["lines"]:
            flagged_idx, line_flagged = _compute_consensus_flagged_indices(
                ln["prim_txt"],
                ln["witness_txts"],
                tradition=rec["tradition"],
                genre=rec["genre"],
                return_line_flagged=True,
                profile_override=prof,
            )
            sc = score_line(
                ln["gt_text"],
                {"text": ln["prim_txt"], "flagged_indices": flagged_idx, "line_flagged": line_flagged},
            )
            v = sc["verification"]
            agg["silent_errors"] += int(v["silent_errors"])
            agg["verified_chars"] += int(v["verified_chars"])
            agg["flagged_errors"] += int(v["flagged_errors"])
            agg["total_errors"] += int(v["total_errors"])
            agg["flagged_chars"] += int(v["flagged_chars"])
            agg["total_pred_chars"] += int(v["total_pred_chars"])
            agg["lines_with_engine_predictions"] += 1
            agg["total_gt_lines"] += 1
            agg["total_gt_chars"] += len(extract_channels(ln["gt_text"])["letters"])
        return agg

    precomp: Dict[str, Dict[str, Dict[str, int]]] = {}
    for ms_id, rec in sorted(ms_records.items()):
        precomp[ms_id] = {prof["name"]: _eval_ms_under_profile(rec, prof) for prof in grid}

    all_ms_ids = sorted(ms_records.keys())
    per_manuscript_folds: List[Dict[str, Any]] = []

    for ms_id in all_ms_ids:
        rec = ms_records[ms_id]
        same_tg = [m for m in all_ms_ids if m != ms_id and ms_records[m]["tg_key"] == rec["tg_key"]]
        same_genre = [m for m in all_ms_ids if m != ms_id and ms_records[m]["genre"] == rec["genre"]]
        any_other = [m for m in all_ms_ids if m != ms_id]

        if same_tg:
            cal_ms = same_tg
            split_mode = "lomo_within_tradition_genre"
        elif same_genre:
            cal_ms = same_genre
            split_mode = "lomo_same_genre_cross_tradition"
        elif any_other:
            cal_ms = any_other
            split_mode = "lomo_cross_group"
        else:
            cal_ms = []
            split_mode = "no_other_manuscript_fallback_default"

        assert ms_id not in cal_ms, f"LOMO leakage detected: {ms_id} in calibration set"

        # Choose lowest-burden profile achieving cal_ser <= target_ser on `cal_ms` ONLY
        selected_prof = grid[-1]
        if cal_ms:
            best_feasible: Optional[Tuple[float, float, Dict[str, Any]]] = None
            best_fallback: Optional[Tuple[float, float, Dict[str, Any]]] = None
            for prof in grid:
                pname = prof["name"]
                c_sil = sum(precomp[m][pname]["silent_errors"] for m in cal_ms)
                c_ver = sum(precomp[m][pname]["verified_chars"] for m in cal_ms)
                c_flg = sum(precomp[m][pname]["flagged_chars"] for m in cal_ms)
                c_tot = sum(precomp[m][pname]["total_pred_chars"] for m in cal_ms)
                c_burden = c_flg / float(c_tot) if c_tot > 0 else 1.0
                if c_ver > 0:
                    c_ser = c_sil / float(c_ver)
                    if c_ser <= target_ser:
                        cand = (c_burden, c_ser, prof)
                        if best_feasible is None or cand[:2] < best_feasible[:2]:
                            best_feasible = cand
                    fb = (c_ser, c_burden, prof)
                    if best_fallback is None or fb[:2] < best_fallback[:2]:
                        best_fallback = fb
            if best_feasible is not None:
                selected_prof = best_feasible[2]
            elif best_fallback is not None:
                # If no non-empty-verified profile meets target_ser on calibration manuscripts,
                # escalate to strictest profile (g7_full_escalate) so silent errors stay bounded
                selected_prof = grid[-1]
        else:
            selected_prof = grid[min(2, len(grid) - 1)]

        eval_counts = precomp[ms_id][selected_prof["name"]]
        trad = rec["tradition"]
        genre = rec["genre"]
        tg_key = rec["tg_key"]
        for bucket in (
            lomo_totals,
            lomo_totals["by_tradition"][trad],
            lomo_totals["by_genre"][genre],
            lomo_totals["by_tradition_genre"][tg_key],
        ):
            for k in (
                "silent_errors",
                "verified_chars",
                "flagged_errors",
                "total_errors",
                "flagged_chars",
                "total_pred_chars",
                "lines_with_engine_predictions",
            ):
                bucket[k] += eval_counts[k]

        per_manuscript_folds.append({
            "evaluated_manuscript": ms_id,
            "folios": sorted(rec["folios"]),
            "tradition": trad,
            "genre": genre,
            "calibration_split_mode": split_mode,
            "calibration_manuscripts": sorted(cal_ms),
            "zero_manuscript_overlap": (ms_id not in cal_ms),
            "selected_profile": selected_prof["name"],
            "metrics": _format_stage3_bucket(eval_counts),
        })

    return {
        "calibration_method": "leave_one_manuscript_out_zero_line_splitting",
        "target_silent_error_rate": target_ser,
        "unsupported_burden_threshold": STAGE3_REVIEW_BURDEN_UNSUPPORTED_THRESHOLD,
        "zero_manuscript_overlap_verified": all(f["zero_manuscript_overlap"] for f in per_manuscript_folds),
        "evaluated_manuscripts_count": len(per_manuscript_folds),
        "excluded_folios": excluded_folios,
        **_format_stage3_bucket(lomo_totals),
        "by_tradition": {
            t: _format_stage3_bucket(v) for t, v in sorted(lomo_totals["by_tradition"].items())
        },
        "by_genre": {
            g: _format_stage3_bucket(v) for g, v in sorted(lomo_totals["by_genre"].items())
        },
        "by_tradition_genre": {
            tg: _format_stage3_bucket(v) for tg, v in sorted(lomo_totals["by_tradition_genre"].items())
        },
        "per_manuscript_folds": per_manuscript_folds,
    }


def _score_engine_suite_against_gt(
    manifest: Dict[str, Any],
    gt_by_folio: Dict[str, Dict[str, Any]],
    engine_preds_dir: Path,
    *,
    models: Sequence[str] = ("MiDRASH_Gen_01", "rediscover_codex_biblia_ft", "BiblIA_01"),
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compute Stage 2 per-engine Letters CER + Stage 3 consensus metrics (both static
    profiles and unbiased manuscript-level Leave-One-Manuscript-Out calibration)
    broken down by tradition, genre, AND `(tradition, genre)`.
    - Always includes EVERY `(tradition, genre)` group present in manifest GT
      (explicitly marking groups without engine predictions yet as
      `pending_engine_predictions`, never dropping them).
    - Always reports the 3-tuple `(silent_error_rate, flag_recall, review_burden_pct)`
      and flags `review_burden_pct > 50%` as `unsupported_burden_over_50pct`.
    - Enforces `check_folio_contamination()` per `(entry, model)` so `seen_for_midrash_only`
      folios (including `ts-e1-1` and `ts-13j13-3`) are STRICTLY excluded from `MiDRASH_Gen_01`.
    """
    prov = provenance
    if prov is None:
        prov_path = DEFAULT_REFERENCES_DIR / "model_provenance.json"
        prov = _load_json(prov_path) if prov_path.is_file() else {"models": {}, "datasets": {}}

    per_model_totals: Dict[str, Dict[str, Any]] = {
        m: {
            "errors": 0,
            "ref_len": 0,
            "clean_folios": [],
            "excluded_folios": [],
            "by_tradition": defaultdict(lambda: {"errors": 0, "ref_len": 0}),
            "by_genre": defaultdict(lambda: {"errors": 0, "ref_len": 0}),
            "by_tradition_genre": defaultdict(lambda: {"errors": 0, "ref_len": 0}),
        }
        for m in models
    }

    consensus_totals: Dict[str, Any] = {
        **_empty_stage3_bucket(),
        "excluded_folios": [],
        "by_tradition": defaultdict(_empty_stage3_bucket),
        "by_genre": defaultdict(_empty_stage3_bucket),
        "by_tradition_genre": defaultdict(_empty_stage3_bucket),
    }

    for entry in manifest.get("entries") or []:
        fid = str(entry.get("id") or "")
        if fid not in gt_by_folio:
            continue
        trad = str(entry.get("tradition") or "unknown")
        genre = str(entry.get("genre") or "unknown")
        tg_key = f"{trad}::{genre}"

        glines = gt_by_folio[fid].get("lines") or []
        folio_gt_lines = 0
        folio_gt_chars = 0
        folio_excl_unc_lines = 0
        folio_excl_unc_chars = 0
        for ln in glines:
            n_ch = len(extract_channels(str(ln.get("gt_text") or ""))["letters"])
            if str(ln.get("gt_status") or "") == "agent_uncertain":
                folio_excl_unc_lines += 1
                folio_excl_unc_chars += n_ch
            else:
                folio_gt_lines += 1
                folio_gt_chars += n_ch
        for bucket in (
            consensus_totals,
            consensus_totals["by_tradition"][trad],
            consensus_totals["by_genre"][genre],
            consensus_totals["by_tradition_genre"][tg_key],
        ):
            bucket["total_gt_lines"] += folio_gt_lines
            bucket["total_gt_chars"] += folio_gt_chars
            bucket["excluded_uncertain_lines"] += folio_excl_unc_lines
            bucket["excluded_uncertain_chars"] += folio_excl_unc_chars

        ep_path = engine_preds_dir / f"{fid}.json"
        if not ep_path.is_file():
            continue
        ep_data = _load_json(ep_path)
        ep_by_lid = {
            str(ln.get("line_id") or f"L{int(ln.get('reading_order', idx)):03d}"): ln
            for idx, ln in enumerate(ep_data.get("lines") or [], start=1)
        }

        # Per-model contamination check (strictly excludes `seen_for_midrash_only` from MiDRASH_Gen_01)
        model_allowed: Dict[str, bool] = {}
        for m in models:
            if m in (prov.get("models") or {}):
                chk = check_folio_contamination(entry, m, prov)
                if chk["exclude_from_clean_avg"]:
                    model_allowed[m] = False
                    per_model_totals[m]["excluded_folios"].append({
                        "folio_id": fid,
                        "split": entry.get("split"),
                        "status": chk["status"],
                        "reason": chk["reason"],
                    })
                else:
                    model_allowed[m] = True
                    per_model_totals[m]["clean_folios"].append(fid)
            else:
                model_allowed[m] = True
                per_model_totals[m]["clean_folios"].append(fid)

        primary_allowed = model_allowed.get(models[0], True)
        if not primary_allowed:
            consensus_totals["excluded_folios"].append({
                "folio_id": fid,
                "split": entry.get("split"),
                "primary_model": models[0],
                "reason": "primary_model_contamination_excluded",
            })

        for idx, gln in enumerate(glines, start=1):
            lid = f"L{int(gln.get('reading_order', idx)):03d}"
            gt_txt = str(gln.get("gt_text") or "")
            is_uncertain = str(gln.get("gt_status") or "") == "agent_uncertain"
            ep_ln = ep_by_lid.get(lid) or {}
            cands = ep_ln.get("candidates") or {}

            if not is_uncertain:
                for m in models:
                    if not model_allowed.get(m, True):
                        continue
                    hyp_txt = str(cands.get(m) or "")
                    sc = score_line(gt_txt, {"text": hyp_txt})
                    errs = int(sc["letters"]["errors"])
                    rlen = int(sc["letters"]["ref_len"])
                    per_model_totals[m]["errors"] += errs
                    per_model_totals[m]["ref_len"] += rlen
                    per_model_totals[m]["by_tradition"][trad]["errors"] += errs
                    per_model_totals[m]["by_tradition"][trad]["ref_len"] += rlen
                    per_model_totals[m]["by_genre"][genre]["errors"] += errs
                    per_model_totals[m]["by_genre"][genre]["ref_len"] += rlen
                    per_model_totals[m]["by_tradition_genre"][tg_key]["errors"] += errs
                    per_model_totals[m]["by_tradition_genre"][tg_key]["ref_len"] += rlen

            if not primary_allowed or is_uncertain:
                continue

            # Stage 3 static consensus profile metrics (strictly excludes agent_uncertain)
            prim_txt = str(cands.get(models[0]) or "")
            witness_txts = [str(cands.get(m) or "") for m in models[1:] if cands.get(m)]
            flagged_idx, line_flagged = _compute_consensus_flagged_indices(
                prim_txt,
                witness_txts,
                tradition=trad,
                genre=genre,
                return_line_flagged=True,
            )
            sc_cons = score_line(
                gt_txt,
                {"text": prim_txt, "flagged_indices": flagged_idx, "line_flagged": line_flagged},
            )
            v = sc_cons["verification"]
            for bucket in (
                consensus_totals,
                consensus_totals["by_tradition"][trad],
                consensus_totals["by_genre"][genre],
                consensus_totals["by_tradition_genre"][tg_key],
            ):
                bucket["silent_errors"] += int(v["silent_errors"])
                bucket["verified_chars"] += int(v["verified_chars"])
                bucket["flagged_errors"] += int(v["flagged_errors"])
                bucket["total_errors"] += int(v["total_errors"])
                bucket["flagged_chars"] += int(v["flagged_chars"])
                bucket["total_pred_chars"] += int(v["total_pred_chars"])
                bucket["lines_with_engine_predictions"] += 1

    def _rate(num: int, den: int) -> float:
        return round(num / float(den), 6) if den > 0 else 0.0

    models_out: Dict[str, Any] = {}
    for m, d in per_model_totals.items():
        models_out[m] = {
            "letters_cer": _rate(d["errors"], d["ref_len"]),
            "errors": d["errors"],
            "ref_chars": d["ref_len"],
            "clean_folios_count": len(d["clean_folios"]),
            "excluded_folios": d["excluded_folios"],
            "by_tradition": {
                t: {"letters_cer": _rate(v["errors"], v["ref_len"]), "errors": v["errors"], "ref_chars": v["ref_len"]}
                for t, v in sorted(d["by_tradition"].items())
            },
            "by_genre": {
                g: {"letters_cer": _rate(v["errors"], v["ref_len"]), "errors": v["errors"], "ref_chars": v["ref_len"]}
                for g, v in sorted(d["by_genre"].items())
            },
            "by_tradition_genre": {
                tg: {"letters_cer": _rate(v["errors"], v["ref_len"]), "errors": v["errors"], "ref_chars": v["ref_len"]}
                for tg, v in sorted(d["by_tradition_genre"].items())
            },
        }

    lomo_out = evaluate_stage3_lomo_manuscript_split(
        manifest,
        gt_by_folio,
        engine_preds_dir,
        models=models,
        provenance=prov,
    )

    cons_out = {
        **_format_stage3_bucket(consensus_totals),
        "in_sample_static_profiles_warning": (
            "Static STAGE3_DOUBT_GATE_PROFILES were tuned on clean_eval; "
            "always cite `lomo_out_of_sample` for unbiased manuscript-split calibration metrics."
        ),
        "excluded_folios": consensus_totals["excluded_folios"],
        "calibration_profiles": {
            f"{t}::{g}": prof for (t, g), prof in sorted(STAGE3_DOUBT_GATE_PROFILES.items())
        },
        "by_tradition": {
            t: _format_stage3_bucket(v) for t, v in sorted(consensus_totals["by_tradition"].items())
        },
        "by_genre": {
            g: _format_stage3_bucket(v) for g, v in sorted(consensus_totals["by_genre"].items())
        },
        "by_tradition_genre": {
            tg: _format_stage3_bucket(v) for tg, v in sorted(consensus_totals["by_tradition_genre"].items())
        },
        "lomo_out_of_sample": lomo_out,
    }
    return {"models": models_out, "stage3_consensus": cons_out}


_AGENT_DECISION_FILENAME_RE = re.compile(
    r"^[A-Za-z0-9._-]+(?:_r\d+_decisions|_agent_decisions|_decisions)(?:__[A-Za-z0-9_-]+)?\.json$",
    re.IGNORECASE,
)


def _infer_agent_reader_id(doc: Dict[str, Any], filename: str = "") -> str:
    """
    Resolve reader identity from `verified_by` / `agent_id`, or infer `hark_agent_rN`
    from filenames like `*_r2_decisions.json` / `*_r1_decisions.json` when omitted.
    """
    explicit = str(doc.get("verified_by") or doc.get("agent_id") or "").strip()
    if explicit:
        return explicit
    m = re.search(r"(?:^|[_-])r(\d+)(?:[_.-]|$)", Path(filename).name, flags=re.IGNORECASE)
    if m:
        return f"hark_agent_r{m.group(1)}"
    return "unspecified_agent"


def _is_valid_agent_decision_filename(rel_path: Path) -> bool:
    """
    Accept ONLY real agent decision JSONs (e.g. `decisions/*_agent_decisions.json`,
    `*_r2_decisions.json`, `*_r1_decisions.json`, `*_agent_decisions.json`,
    `*_decisions.json`) and skip summary/metadata/report JSONs.
    """
    name = rel_path.name
    if not name.lower().endswith(".json"):
        return False
    if _AGENT_DECISION_FILENAME_RE.match(name):
        return True
    parts_lower = [p.lower() for p in rel_path.parts[:-1]]
    if "decisions" in parts_lower and re.match(r"^[A-Za-z0-9._-]+\.json$", name):
        # Still exclude obvious non-decision summaries inside decisions/
        if name.lower() in ("index.json", "summary.json", "manifest.json", "report.json", "metrics.json"):
            return False
        return True
    return False


def _is_valid_agent_decision_doc(doc: Any) -> bool:
    """Validate that a parsed JSON object conforms to the agent review decisions schema."""
    if not isinstance(doc, dict):
        return False
    decs = doc.get("decisions")
    if not isinstance(decs, list) or len(decs) == 0:
        return False
    sample = decs[0]
    if not isinstance(sample, dict):
        return False
    has_id = bool(sample.get("review_id") or sample.get("line_id"))
    has_folio = bool(doc.get("folio_id") or sample.get("folio_id"))
    has_choice = any(
        k in sample for k in (
            "diplomatic_gt_text", "final_text", "text", "chosen_text",
            "chosen_option_id", "reading", "reads", "independent_reads",
        )
    )
    return has_id and has_folio and has_choice


def import_and_recompute_agent_reviews(
    manifest: Dict[str, Any],
    *,
    references_dir: Path,
    keys_dir: Path,
    engine_preds_dir: Path,
    agent_reviews_dir: Path,
    zip_path: Optional[Path] = None,
    decisions_dir: Optional[Path] = None,
    out_json: Optional[Path] = None,
    out_md: Optional[Path] = None,
    apply_to_drafts: bool = False,
) -> Dict[str, Any]:
    """
    Import blind agent review decision JSONs (e.g., `decisions/*_agent_decisions.json`,
    `*_r2_decisions.json`, `*_decisions.json` inside a ZIP or local folder) into
    `benchmarks/agent_reviews/`, strictly filtering by BOTH decision filename and schema.
    After ingesting new files, scans ALL valid decision files persisted in
    `agent_reviews_dir` so sequential Round-1 and Round-2 (`hark_agent_r2`) imports
    automatically pair into `agent_double_read` (keeping `gt_status = "draft_agent_gt"`),
    and recomputes Stage 2 CER & Stage 3 LOMO 3-tuple metrics side-by-side.
    """
    agent_reviews_dir.mkdir(parents=True, exist_ok=True)
    agent_reviews_root = agent_reviews_dir.resolve()
    imported_files: List[Path] = []
    skipped_non_decision_files: List[str] = []

    def _try_ingest_bytes(rel: Path, raw_bytes: bytes, *, source_path: Optional[Path] = None) -> None:
        if not _is_valid_agent_decision_filename(rel):
            skipped_non_decision_files.append(str(rel))
            return
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except Exception:
            skipped_non_decision_files.append(str(rel))
            return
        if not _is_valid_agent_decision_doc(parsed):
            skipped_non_decision_files.append(str(rel))
            return
        # If source_path is already persisted inside agent_reviews_dir (e.g. decisions/ or decisions_r2/),
        # keep it in place rather than writing duplicate top-level copies.
        if source_path is not None:
            resolved_src = source_path.resolve()
            if str(resolved_src).startswith(str(agent_reviews_root) + os.sep):
                imported_files.append(resolved_src)
                return
        # Preserve reader suffix if filename collides across distinct verified_by passes
        inferred_reader = _infer_agent_reader_id(parsed, rel.name)
        reader_slug = re.sub(
            r"[^A-Za-z0-9_-]+",
            "_",
            "" if inferred_reader == "unspecified_agent" else inferred_reader,
        ).strip("_")
        safe_name = rel.name
        if reader_slug and reader_slug.lower() not in safe_name.lower():
            stem = safe_name[:-5]
            safe_name = f"{stem}__{reader_slug}.json"
        if not re.match(r"^[A-Za-z0-9._-]+\.json$", safe_name):
            skipped_non_decision_files.append(str(rel))
            return
        dest = (agent_reviews_dir / safe_name).resolve()
        if not str(dest).startswith(str(agent_reviews_root) + os.sep):
            skipped_non_decision_files.append(str(rel))
            return
        dest.write_bytes(raw_bytes)
        imported_files.append(dest)

    if zip_path is not None and zip_path.is_file():
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir() or not member.filename.lower().endswith(".json"):
                    continue
                rel = Path(member.filename)
                if rel.is_absolute() or ".." in rel.parts:
                    skipped_non_decision_files.append(member.filename)
                    continue
                _try_ingest_bytes(rel, zf.read(member))

    if decisions_dir is not None and decisions_dir.is_dir():
        for p in sorted(decisions_dir.rglob("*.json")):
            rel = p.relative_to(decisions_dir)
            _try_ingest_bytes(rel, p.read_bytes(), source_path=p)

    # Always scan ALL valid decision files stored in `agent_reviews_dir` (including subdirectories
    # such as `decisions/` and `decisions_r2/`) so sequential r1 + r2 imports pair seamlessly!
    all_stored_files: List[Path] = []
    for p in sorted(agent_reviews_dir.rglob("*.json")):
        rel_name = str(p.relative_to(agent_reviews_dir))
        if not _is_valid_agent_decision_filename(Path(p.name)):
            if zip_path is None and decisions_dir is None:
                skipped_non_decision_files.append(rel_name)
            continue
        try:
            doc = _load_json(p)
        except Exception:
            if zip_path is None and decisions_dir is None:
                skipped_non_decision_files.append(rel_name)
            continue
        if _is_valid_agent_decision_doc(doc):
            all_stored_files.append(p)
        elif zip_path is None and decisions_dir is None:
            skipped_non_decision_files.append(rel_name)

    if not imported_files and zip_path is None and decisions_dir is None:
        imported_files = list(all_stored_files)

    # Group ALL stored valid decision files by (folio_id -> distinct normalized verified_by)
    decisions_by_folio_reader: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for pf in all_stored_files:
        try:
            doc = _load_json(pf)
        except Exception:
            continue
        if not _is_valid_agent_decision_doc(doc):
            continue
        fid = str(doc.get("folio_id") or "")
        if not fid and doc["decisions"]:
            fid = str(doc["decisions"][0].get("folio_id") or "")
        if not fid:
            continue
        reader_id = _infer_agent_reader_id(doc, pf.name)
        if not (doc.get("verified_by") or doc.get("agent_id")):
            doc = {**doc, "verified_by": reader_id}
        reader_key = reader_id.lower()
        decisions_by_folio_reader[fid][reader_key] = doc

    # Load original pre-review draft GT for all manifest folios with GT, and merge R1+R2+R3
    orig_gt_by_folio: Dict[str, Dict[str, Any]] = {}
    revised_gt_by_folio: Dict[str, Dict[str, Any]] = {}
    gt_paths_by_folio: Dict[str, Path] = {}
    total_accepted = 0
    total_r1_r2_majority = 0
    total_r3_majority = 0
    total_r3_uncertain = 0
    total_escalated = 0
    total_changed_lines = 0
    total_changed_chars = 0
    total_agent_custom_edits = 0
    total_draft_chars = 0
    total_gt_lines = 0
    line_status_totals: Counter[str] = Counter()
    distinct_readers_seen: set[str] = set()

    def _is_r3_adjudicator_key(rk: str, doc: Dict[str, Any]) -> bool:
        rl = rk.lower()
        vb = str(doc.get("verified_by") or "").lower()
        if "r3" in rl or "adjudicator" in rl or "r3" in vb or "adjudicator" in vb:
            return True
        decs = doc.get("decisions") or []
        return bool(decs and isinstance(decs[0], dict) and "agrees_with" in decs[0])

    for entry in manifest.get("entries") or []:
        gt_rel = entry.get("gt_path")
        if not gt_rel:
            continue
        gt_file = references_dir / gt_rel
        if not gt_file.is_file():
            continue
        fid = str(entry["id"])
        gt_doc = _load_json(gt_file)
        gt_paths_by_folio[fid] = gt_file
        key_path = keys_dir / f"{fid}_blinding_key.json"
        key_doc = _load_json(key_path) if key_path.is_file() else {}
        key_by_lid = {
            str((v or {}).get("line_id") or ""): v
            for v in (key_doc.get("items") or {}).values()
            if isinstance(v, dict) and v.get("line_id")
        }

        # Reconstruct true original pre-review draft baseline for cumulative diff reporting
        orig_snapshot = json.loads(json.dumps(gt_doc))
        for idx, ln in enumerate(orig_snapshot.get("lines") or [], start=1):
            lid = f"L{int(ln.get('reading_order', idx)):03d}"
            orig_txt = ln.get("original_draft_gt_text")
            if not orig_txt:
                orig_txt = ((key_by_lid.get(lid) or {}).get("raw_diplomatic_by_source") or {}).get("draft_agent_gt")
            if orig_txt:
                ln["gt_text"] = str(orig_txt)
            ln.pop("gt_status", None)
            total_draft_chars += len(extract_channels(str(ln.get("gt_text") or ""))["letters"])
            total_gt_lines += 1
        orig_gt_by_folio[fid] = orig_snapshot

        reader_map = decisions_by_folio_reader.get(fid) or {}
        if reader_map:
            r3_keys = [rk for rk in sorted(reader_map.keys()) if _is_r3_adjudicator_key(rk, reader_map[rk])]
            base_keys = [rk for rk in sorted(reader_map.keys()) if rk not in r3_keys]
            for rk in sorted(reader_map.keys()):
                distinct_readers_seen.add(
                    str(reader_map[rk].get("verified_by") or reader_map[rk].get("agent_id") or rk)
                )
            if base_keys:
                doc_r1 = reader_map[base_keys[0]]
                doc_r2 = reader_map[base_keys[1]] if len(base_keys) >= 2 else None
                doc_r3 = reader_map[r3_keys[0]] if r3_keys else None
            else:
                doc_r1 = {"folio_id": fid, "verified_by": "none", "decisions": []}
                doc_r2 = None
                doc_r3 = reader_map[r3_keys[0]] if r3_keys else None

            merged = merge_agent_double_read(
                gt_doc,
                doc_r1,
                second_decisions_doc=doc_r2,
                third_decisions_doc=doc_r3,
                blinding_key=key_doc,
            )
            revised_gt_by_folio[fid] = merged
            s = merged["agent_double_read_summary"]
            total_accepted += int(s["accepted_high_confidence_agreements"])
            total_r1_r2_majority += int(s.get("r1_r2_double_read_majority_count", 0))
            total_r3_majority += int(s.get("r3_adjudicated_majority_count", 0))
            total_r3_uncertain += int(s.get("r3_adjudicated_uncertain_count", 0))
            total_escalated += int(s["escalated_to_scholar_count"])
            total_changed_lines += int(s["changed_lines_count"])
            total_changed_chars += int(s["changed_chars_count"])
            total_agent_custom_edits += int(s.get("agent_custom_edits", 0))
            for st_k, st_v in (s.get("line_status_counts") or {}).items():
                line_status_totals[st_k] += int(st_v)
            if apply_to_drafts:
                gt_file.write_text(_dump_deterministic_json(merged), encoding="utf-8")
        else:
            # Still unify per-manuscript Divine Name tags & ensure unreviewed_draft status
            cleaned_doc = json.loads(json.dumps(gt_doc))
            changed_unrev = False
            for idx, ln in enumerate(cleaned_doc.get("lines") or [], start=1):
                lid = f"L{int(ln.get('reading_order', idx)):03d}"
                if not ln.get("original_draft_gt_text"):
                    ln["original_draft_gt_text"] = str(ln.get("gt_text") or "")
                norm_t = normalize_divine_name_for_folio(fid, lid, str(ln.get("gt_text") or ""))
                if norm_t != ln.get("gt_text"):
                    ln["gt_text"] = norm_t
                    changed_unrev = True
                if not ln.get("gt_status"):
                    ln["gt_status"] = "unreviewed_draft"
                    changed_unrev = True
                line_status_totals[str(ln.get("gt_status") or "unreviewed_draft")] += 1
            revised_gt_by_folio[fid] = cleaned_doc
            if apply_to_drafts and changed_unrev:
                gt_file.write_text(_dump_deterministic_json(cleaned_doc), encoding="utf-8")

    prov_path = references_dir / "model_provenance.json"
    prov_doc = _load_json(prov_path) if prov_path.is_file() else None
    orig_metrics = _score_engine_suite_against_gt(manifest, orig_gt_by_folio, engine_preds_dir, provenance=prov_doc)
    rev_metrics = _score_engine_suite_against_gt(manifest, revised_gt_by_folio, engine_preds_dir, provenance=prov_doc)

    has_three_readers = len(distinct_readers_seen) >= 3
    basis_label = (
        "אמת מידה של שלושה קוראים סוכנים, ללא אימות חוקר; ה-holdout נבחר על ידי סוכן ואינו עצמאי."
        if has_three_readers
        else "השוואה זו-לצד-זו: טיוטה מקורית מול טיוטה מתוקנת (agent_double_read — עדיין draft_agent_gt עד חתימת חוקר; ה-holdout נבחר על ידי סוכן ואינו עצמאי)"
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_basis_label": basis_label,
        "gt_status": "draft_agent_gt",
        "scholar_verified": False,
        "holdout_independent_selection": False,
        "agent_reviews_dir": str(agent_reviews_dir),
        "imported_decision_files": len(imported_files),
        "total_stored_decision_files": len(all_stored_files),
        "skipped_non_decision_files_count": len(skipped_non_decision_files),
        "skipped_non_decision_files": skipped_non_decision_files[:30],
        "distinct_reviewers_detected": sorted(distinct_readers_seen),
        "folios_with_agent_reviews": sorted(decisions_by_folio_reader.keys()),
        "folios_with_two_independent_readers": sorted(
            fid for fid, rmap in decisions_by_folio_reader.items() if len(rmap) >= 2
        ),
        "folios_with_three_agent_readers": sorted(
            fid for fid, rmap in decisions_by_folio_reader.items() if len(rmap) >= 3
        ),
        "line_status_breakdown": {
            "total_gt_lines": total_gt_lines,
            "agent_majority": int(line_status_totals.get("agent_majority", 0)),
            "agent_majority_from_r1_r2": total_r1_r2_majority,
            "agent_majority_from_r3_adjudicator": total_r3_majority,
            "agent_uncertain": int(line_status_totals.get("agent_uncertain", 0)),
            "unreviewed_draft": int(line_status_totals.get("unreviewed_draft", 0)),
            "lines_included_in_stage3_scoring": (
                int(line_status_totals.get("agent_majority", 0))
                + int(line_status_totals.get("unreviewed_draft", 0))
            ),
            "lines_excluded_from_stage3_scoring": int(line_status_totals.get("agent_uncertain", 0)),
        },
        "double_read_gate_summary": {
            "accepted_high_confidence_agreements": total_accepted,
            "r1_r2_double_read_majority_count": total_r1_r2_majority,
            "r3_adjudicated_majority_count": total_r3_majority,
            "r3_adjudicated_uncertain_count": total_r3_uncertain,
            "escalated_to_scholar_count": total_escalated,
            "cumulative_changed_lines_vs_original_draft": total_changed_lines,
            "cumulative_changed_chars_vs_original_draft": total_changed_chars,
            "changed_lines_count": total_changed_lines,
            "changed_chars_count": total_changed_chars,
            "total_draft_chars": total_draft_chars,
            "draft_char_change_rate": round(total_changed_chars / float(total_draft_chars), 6) if total_draft_chars else 0.0,
            "scholar_custom_edits": 0,
            "agent_custom_edits": total_agent_custom_edits,
        },
        "side_by_side": {
            "original_draft_gt": orig_metrics,
            "revised_draft_gt_after_double_read": rev_metrics,
        },
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(_dump_deterministic_json(report), encoding="utf-8")

    if out_md is not None:
        def _fmt_opt_pct(val: Optional[float], digits: int = 2) -> str:
            return "N/A" if val is None else f"{val * 100.0:.{digits}f}%"

        def _fmt_opt_diff(v0: Optional[float], v1: Optional[float]) -> str:
            if v0 is None or v1 is None:
                return "N/A"
            return f"{(v1 - v0) * 100.0:+.2f}pp"

        lsb = report["line_status_breakdown"]
        lines_md = [
            "# אמת מידה של שלושה קוראים סוכנים, ללא אימות חוקר; ה-holdout נבחר על ידי סוכן ואינו עצמאי",
            "",
            f"> **סטטוס אמת המידה:** `{report['gt_status']}` (`scholar_verified=false`, `holdout_independent_selection=false`). "
            "אין חוקר אנושי בנתונים אלו. שורות `agent_uncertain` (אי-הכרעה / ודאות `low`) מעודכנות לקריאת `r3` אך **מוחרגות מהמונה ומהמכנה** של מדדי שלב 3.",
            "",
            f"- **קבצי החלטות תקינים שנטענו (`benchmarks/agent_reviews/`):** `{len(imported_files)}` (סה״כ שמורים בתיקייה: `{len(all_stored_files)}`, דולגו `{len(skipped_non_decision_files)}` קבצים שאינם הכרעות)",
            f"- **קוראים נפרדים שזוהו (`verified_by`):** `{', '.join(sorted(distinct_readers_seen)) or 'none'}`",
            f"- **התפלגות סטטוס שורות (מתוך `{lsb['total_gt_lines']}` שורות ב-27 דפים):**",
            f"  - `agent_majority` (נכללות במדידה): **`{lsb['agent_majority']}`** (`{lsb['agent_majority_from_r1_r2']}` מדו-קריאה `agent_double_read` R1+R2 + `{lsb['agent_majority_from_r3_adjudicator']}` מהכרעת R3)",
            f"  - `agent_uncertain` (מוחרגות מהמונה ומהמכנה של השגיאה השקטה): **`{lsb['agent_uncertain']}`**",
            f"  - `unreviewed_draft` (טיוטה שלא נבדקה, נכללות במדידה): **`{lsb['unreviewed_draft']}`**",
            f"- **סך השינויים המצטבר מול הטיוטה המקורית (לפני סבבי הביקורת):** `{total_changed_lines}` שורות שתוקנו באותיות | `{total_changed_chars}` / `{total_draft_chars}` אותיות ({report['double_read_gate_summary']['draft_char_change_rate']*100:.2f}%) | `agent_custom_edits={total_agent_custom_edits}` (`scholar_custom_edits=0`)",
            "",
            "| מנוע / מדד | מול טיוטה מקורית | מול אמת מידה מעודכנת (`agent_majority` + `unreviewed_draft`, ללא `agent_uncertain`) | הפרש |",
            "| :--- | :---: | :---: | :---: |",
        ]
        for m in ("MiDRASH_Gen_01", "rediscover_codex_biblia_ft", "BiblIA_01"):
            c0 = orig_metrics["models"][m]["letters_cer"] * 100.0
            c1 = rev_metrics["models"][m]["letters_cer"] * 100.0
            lines_md.append(f"| `{m}` Letters CER | {c0:.2f}% | {c1:.2f}% | {c1 - c0:+.2f}pp |")
        lo0 = orig_metrics["stage3_consensus"]["lomo_out_of_sample"]
        lo1 = rev_metrics["stage3_consensus"]["lomo_out_of_sample"]
        lines_md.append(
            f"| Stage 3 LOMO Silent Error | {_fmt_opt_pct(lo0['silent_error_rate'])} | {_fmt_opt_pct(lo1['silent_error_rate'])} | {_fmt_opt_diff(lo0['silent_error_rate'], lo1['silent_error_rate'])} |"
        )
        lines_md.append(
            f"| Stage 3 LOMO Flag Recall | {_fmt_opt_pct(lo0['flag_recall'], 1)} | {_fmt_opt_pct(lo1['flag_recall'], 1)} | {_fmt_opt_diff(lo0['flag_recall'], lo1['flag_recall'])} |"
        )
        lines_md.append(
            f"| Stage 3 LOMO Review Burden | {_fmt_opt_pct(lo0['review_burden_pct'], 1)} | {_fmt_opt_pct(lo1['review_burden_pct'], 1)} | {_fmt_opt_diff(lo0['review_burden_pct'], lo1['review_burden_pct'])} |"
        )
        lines_md.append("")
        lines_md.append("## פירוט שלב 3 בכיול חוץ-מדגמי לפי כתב יד (Leave-One-Manuscript-Out)")
        lines_md.append("")
        lines_md.append(
            "> **כלל שקיפות:** המספרים מחושבים **רק על שורות `agent_majority` ושורות `unreviewed_draft`** "
            f"(הוחרגו `{lo1['excluded_uncertain_lines']}` שורות `agent_uncertain` / `{lo1['excluded_uncertain_chars']}` אותיות מהמונה ומהמכנה). "
            "מדווחים תמיד שלושת המספרים יחד (שגיאה שקטה, תפיסה, עומס ביקורת). עומס מעל 50% משמעו שהמערכת עדיין אינה קוראת סוג זה באופן עצמאי."
        )
        lines_md.append("")
        lines_md.append("| קבוצה (`tradition::genre`) | שורות/אותיות במדידה (`מוחרגות`) | שגיאה שקטה | תפיסה (Recall) | עומס ביקורת | סטטוס קריאות |")
        lines_md.append("| :--- | :---: | :---: | :---: | :---: | :--- |")
        for tg, bv in sorted(lo1["by_tradition_genre"].items()):
            ser_cell = (
                f"{bv['silent_error_rate']*100:.2f}% ({bv['silent_errors']}/{bv['verified_chars']})"
                if bv["silent_error_rate"] is not None
                else f"N/A (0/{bv['total_pred_chars']} מאומתות)"
            )
            excl_note = f", הוחרגו {bv['excluded_uncertain_lines']} ש׳" if bv.get("excluded_uncertain_lines") else ""
            lines_md.append(
                f"| `{tg}` | {bv['total_gt_chars']} אות׳ ({bv['total_gt_lines']} ש׳{excl_note}) | {ser_cell} "
                f"| {_fmt_opt_pct(bv['flag_recall'], 1)} | {_fmt_opt_pct(bv['review_burden_pct'], 1)} | {bv['readability_note_he']} |"
            )
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(lines_md) + "\n", encoding="utf-8")

    return report


def _norm_ms_id(ms_id: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(ms_id or "").lower())


def build_stage6_finetune_corpus(
    manifest: Dict[str, Any],
    references_dir: Path,
    *,
    gt_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Programmatic Stage 6 fine-tuning corpus eligibility gate:
    1. HARD-REJECTS 100% of `clean_holdout` folios AND any folio sharing a
       normalized `manuscript_id` with any `clean_holdout` folio (even if verified).
    2. Admits ONLY lines that are EITHER:
       - Human-scholar verified (`gt_status == "verified_diplomatic_gt"` with a
         human `verified_by` classified as `"scholar"`), OR
       - Approved by independent `agent_double_read` (`line["double_read_approved"] is True`
         with >= 2 distinct non-empty `double_read_reviewers`).
    3. Unapproved `draft_agent_gt` lines are NEVER admitted into Stage 6 fine-tuning.
    """
    entries = manifest.get("entries") or []
    holdout_ms_ids: set[str] = set()
    for e in entries:
        if str(e.get("split") or "").strip() == "clean_holdout":
            nid = _norm_ms_id(e.get("manuscript_id") or e.get("id"))
            if nid:
                holdout_ms_ids.add(nid)

    admitted_lines: List[Dict[str, Any]] = []
    admitted_by_source: Counter[str] = Counter()
    admitted_folios: set[str] = set()
    rejected_holdout_folios: List[Dict[str, Any]] = []
    rejected_unapproved_lines_count = 0

    for entry in entries:
        fid = str(entry.get("id") or "")
        ms_id = str(entry.get("manuscript_id") or fid)
        split = str(entry.get("split") or "").strip()
        norm_ms = _norm_ms_id(ms_id)

        if split == "clean_holdout" or (norm_ms and norm_ms in holdout_ms_ids):
            reason = "clean_holdout_split" if split == "clean_holdout" else "shares_manuscript_id_with_clean_holdout"
            rejected_holdout_folios.append({
                "folio_id": fid,
                "manuscript_id": ms_id,
                "split": split,
                "reason": reason,
            })
            continue

        gt_doc: Optional[Dict[str, Any]] = None
        if gt_overrides is not None and fid in gt_overrides:
            gt_doc = gt_overrides[fid]
        else:
            gt_rel = entry.get("gt_path")
            if gt_rel and (references_dir / gt_rel).is_file():
                gt_doc = _load_json(references_dir / gt_rel)
        if not gt_doc:
            continue

        gt_status = str(gt_doc.get("gt_status") or entry.get("gt_status") or "").strip()
        verified_by = str(gt_doc.get("verified_by") or entry.get("verified_by") or "").strip()
        folio_human_verified = (
            gt_status == "verified_diplomatic_gt"
            and bool(verified_by)
            and classify_reviewer_role(verified_by) == "scholar"
        )

        for idx, ln in enumerate(gt_doc.get("lines") or [], start=1):
            lid = f"L{int(ln.get('reading_order', idx)):03d}"
            gt_txt = str(ln.get("gt_text") or "").strip()
            if not gt_txt:
                continue

            dr_reviewers = [
                str(r).strip()
                for r in (ln.get("double_read_reviewers") or [])
                if str(r).strip()
            ]
            distinct_dr = sorted({r.lower(): r for r in dr_reviewers}.values())
            line_double_read_ok = bool(ln.get("double_read_approved") is True and len(distinct_dr) >= 2)

            if folio_human_verified:
                approval_source = "human_scholar"
                reviewers = [verified_by]
            elif line_double_read_ok:
                approval_source = "agent_double_read"
                reviewers = distinct_dr
            else:
                rejected_unapproved_lines_count += 1
                continue

            admitted_by_source[approval_source] += 1
            admitted_folios.add(fid)
            admitted_lines.append({
                "folio_id": fid,
                "manuscript_id": ms_id,
                "tradition": str(entry.get("tradition") or "unknown"),
                "genre": str(entry.get("genre") or "unknown"),
                "split": split,
                "line_id": lid,
                "gt_text": gt_txt,
                "approval_source": approval_source,
                "reviewers": reviewers,
            })

    result = {
        "schema_version": SCHEMA_VERSION,
        "ready_for_stage6": len(admitted_lines) > 0,
        "policy": "ONLY human-scholar verified (verified_diplomatic_gt) OR independent agent_double_read (>=2 distinct readers, high confidence) lines strictly outside clean_holdout.",
        "admitted_lines_count": len(admitted_lines),
        "admitted_by_source": {
            "human_scholar": int(admitted_by_source.get("human_scholar", 0)),
            "agent_double_read": int(admitted_by_source.get("agent_double_read", 0)),
        },
        "admitted_folios": sorted(admitted_folios),
        "rejected_unapproved_lines_count": rejected_unapproved_lines_count,
        "rejected_holdout_folios": rejected_holdout_folios,
        "holdout_manuscripts_blocked": sorted(holdout_ms_ids),
        "admitted_lines": admitted_lines,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_dump_deterministic_json(result), encoding="utf-8")
    return result


_SAFE_BLIND_SCHOLAR_ITEM_KEYS = (
    "review_id",
    "line_id",
    "folio_id",
    "tradition",
    "column",
    "line_in_column",
    "review_mode",
    "options",
    "crop_url",
    "crop_region",
    "master_image_url",
    "target_rel",
    "next_line_start_crop_url",
    "next_line_start_crop_region",
    "next_line_id",
)


def build_scholar_escalation_review_pack(
    manifest: Dict[str, Any],
    *,
    references_dir: Path,
    source_packs_dir: Path,
    out_dir: Path,
    template_html_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Build a strictly blinded Scholar Escalation Review Pack containing ONLY the
    unapproved items escalated after `agent_double_read` (e.g. 185 items), with
    ZERO agent decisions, ZERO agent notes, ZERO reader IDs, ZERO blinding keys,
    and ZERO `next_line_start` text leaks.
    """
    import shutil

    tpl_path = template_html_path or (Path(__file__).resolve().parent / "review_disagreements.html")
    tpl_html = tpl_path.read_text(encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)

    active_fids: set[str] = set()
    folio_summaries: List[Dict[str, Any]] = []
    combined_items: List[Dict[str, Any]] = []
    total_approved_excluded = 0

    for entry in manifest.get("entries") or []:
        gt_rel = entry.get("gt_path")
        if not gt_rel:
            continue
        gt_file = references_dir / gt_rel
        if not gt_file.is_file():
            continue
        gt_doc = _load_json(gt_file)
        dr_summary = gt_doc.get("agent_double_read_summary") or {}
        total_approved_excluded += int(dr_summary.get("accepted_high_confidence_agreements") or 0)
        escalated = dr_summary.get("escalated_to_scholar") or []
        if not escalated:
            continue

        fid = str(entry["id"])
        src_pack_path = source_packs_dir / fid / "review_pack.json"
        if not src_pack_path.is_file():
            continue
        src_pack = _load_json(src_pack_path)
        src_items = src_pack.get("items") or []
        by_rid = {str(it.get("review_id") or ""): it for it in src_items}
        by_lid = {str(it.get("line_id") or ""): it for it in src_items}

        # Extract ONLY the target (review_id, line_id) selectors — NEVER touch read_a/read_b/reason/confidence!
        filtered_items: List[Dict[str, Any]] = []
        seen_rids: set[str] = set()
        for esc in escalated:
            rid = str(esc.get("review_id") or "")
            lid = str(esc.get("line_id") or "")
            src_it = by_rid.get(rid) or by_lid.get(lid)
            if not src_it:
                continue
            item_rid = str(src_it.get("review_id") or rid)
            if item_rid in seen_rids:
                continue
            seen_rids.add(item_rid)

            clean_opts: List[Dict[str, str]] = []
            for opt in src_it.get("options") or []:
                clean_opts.append({
                    "option_id": str(opt.get("option_id") or ""),
                    "text": normalize_for_blind_display(str(opt.get("text") or "")),
                })

            clean_item: Dict[str, Any] = {}
            for k in _SAFE_BLIND_SCHOLAR_ITEM_KEYS:
                if k == "options":
                    clean_item["options"] = clean_opts
                elif k in src_it:
                    clean_item[k] = src_it[k]
            filtered_items.append(clean_item)

            combined_entry = dict(clean_item)
            combined_entry["source_review_id"] = item_rid
            combined_entry["review_id"] = f"{fid}__{item_rid}"
            combined_entry["shelfmark"] = str(entry.get("shelfmark") or fid)
            combined_items.append(combined_entry)

        if not filtered_items:
            continue

        active_fids.add(fid)
        dis_only = sum(1 for it in filtered_items if it.get("review_mode") == "disagreement_only")
        audit_with_dis = sum(1 for it in filtered_items if it.get("review_mode") == "full_line_audit_with_disagreement")
        audit_only = sum(1 for it in filtered_items if it.get("review_mode") == "full_line_audit_only")

        folio_pack: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "pack_kind": "scholar_escalation_blind_only",
            "blinded": True,
            "source_labels_exposed": False,
            "agent_decisions_excluded": True,
            "diplomatic_markup_stripped": True,
            "folio_id": fid,
            "shelfmark": str(entry.get("shelfmark") or fid),
            "tradition": str(entry.get("tradition") or "unknown"),
            "gt_status": str(gt_doc.get("gt_status") or "draft_agent_gt"),
            "master_image_url": src_pack.get("master_image_url") or "",
            "crop_delivery_mode": src_pack.get("crop_delivery_mode") or "none",
            "engines_count": int(src_pack.get("engines_count") or 0),
            "total_input_lines": int(src_pack.get("total_input_lines") or len(gt_doc.get("lines") or [])),
            "total_review_items": len(filtered_items),
            "disagreement_only_items": dis_only,
            "full_line_audit_with_disagreement_items": audit_with_dis,
            "full_line_audit_only_items": audit_only,
            "disagreement_items_total": dis_only + audit_with_dis,
            "full_line_audit_items": audit_with_dis + audit_only,
            "items": filtered_items,
        }

        fdir = out_dir / fid
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / "review_pack.json").write_text(_dump_deterministic_json(folio_pack), encoding="utf-8")

        safe_json = json.dumps(folio_pack, ensure_ascii=False).replace("</", "<\\/")
        embed_tag = f"<script>window.__EMBEDDED_REVIEW_PACK__ = {safe_json};</script>\n<script>"
        folio_html = tpl_html.replace("<script>", embed_tag, 1)
        folio_html = folio_html.replace(
            "בדיקת מחלוקות עיוורת — תעתוק דיפלומטי (v5.1)",
            f"חבילת חוקר עיוורת (הסלמה בלבד) — {folio_pack['shelfmark']} ({len(filtered_items)} פריטים)",
            1,
        )
        (fdir / "review_disagreements.html").write_text(folio_html, encoding="utf-8")

        folio_summaries.append({
            "folio_id": fid,
            "shelfmark": folio_pack["shelfmark"],
            "tradition": folio_pack["tradition"],
            "gt_status": folio_pack["gt_status"],
            "review_items": len(filtered_items),
            "items_with_crop": sum(1 for it in filtered_items if bool(it.get("crop_url"))),
            "crop_delivery_mode": folio_pack["crop_delivery_mode"],
            "html_path": f"{fid}/review_disagreements.html",
            "pack_path": f"{fid}/review_pack.json",
        })

    # Clean up any stale subdirectories from previous runs
    for child in list(out_dir.iterdir()):
        if child.is_dir() and child.name not in active_fids:
            shutil.rmtree(child)

    combined_pack: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "pack_kind": "scholar_escalation_blind_only_combined",
        "blinded": True,
        "source_labels_exposed": False,
        "agent_decisions_excluded": True,
        "diplomatic_markup_stripped": True,
        "folio_id": "all_escalated_scholar_items",
        "shelfmark": f"חבילת חוקר מרוכזת — {len(combined_items)} פריטים שלא אושרו",
        "gt_status": "draft_agent_gt",
        "total_folios": len(folio_summaries),
        "total_review_items": len(combined_items),
        "items": combined_items,
    }
    (out_dir / "all_185_review_pack.json").write_text(_dump_deterministic_json(combined_pack), encoding="utf-8")

    safe_all_json = json.dumps(combined_pack, ensure_ascii=False).replace("</", "<\\/")
    embed_all_tag = f"<script>window.__EMBEDDED_REVIEW_PACK__ = {safe_all_json};</script>\n<script>"
    all_html = tpl_html.replace("<script>", embed_all_tag, 1)
    all_html = all_html.replace(
        "בדיקת מחלוקות עיוורת — תעתוק דיפלומטי (v5.1)",
        f"חבילת חוקר עיוורת מרוכזת — {len(combined_items)} פריטים שלא אושרו",
        1,
    )
    (out_dir / "all_185_review_disagreements.html").write_text(all_html, encoding="utf-8")

    tot_rev = len(combined_items)
    tot_crops = sum(s["items_with_crop"] for s in folio_summaries)
    rows_html = "\n".join(
        f'<tr><td><a href="{s["html_path"]}">{s["shelfmark"]}</a></td>'
        f'<td>{s["tradition"]}</td><td><code>{s["gt_status"]}</code></td>'
        f'<td><strong>{s["review_items"]}</strong></td>'
        f'<td>{s["items_with_crop"]}/{s["review_items"]} (<code>{s["crop_delivery_mode"]}</code>)</td></tr>'
        for s in folio_summaries
    )
    rows_html += (
        f'\n<tr style="background:#f5efe4;font-weight:700;">'
        f'<td colspan="3">סה״כ ({len(folio_summaries)} דפים)</td>'
        f'<td>{tot_rev}</td>'
        f'<td>{tot_crops}/{tot_rev}</td></tr>'
    )
    index_html = (
        '<!DOCTYPE html><html lang="he" dir="rtl"><head><meta charset="utf-8" />'
        f'<title>חבילת חוקר עיוורת — {tot_rev} פריטים להכרעה</title>'
        '<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:28px auto;padding:0 16px;background:#f6f4ef;color:#1d1b18;}'
        'table{width:100%;border-collapse:collapse;background:#fff;border:1px solid #dcd5c9;font-size:0.93rem;}'
        'th,td{padding:9px 11px;border-bottom:1px solid #e7e1d6;text-align:right;}th{background:#efeae0;}'
        'a{color:#1d4d4f;font-weight:600;text-decoration:none;}a:hover{text-decoration:underline;}'
        '.cta{display:inline-block;margin:10px 0 18px;padding:10px 16px;background:#1d4d4f;color:#fff;border-radius:8px;}</style>'
        '</head><body>'
        f'<h1>חבילת חוקר עיוורת — {tot_rev} פריטים להכרעה</h1>'
        f'<p>חבילה זו כוללת <strong>רק את {tot_rev} הפריטים שלא אושרו</strong> בקריאה הכפולה (הוצאו {total_approved_excluded} שורות מאושרות), '
        '<strong>ללא הכרעות הסוכנים וללא הערותיהם</strong>. כל האפשרויות מעורבבות בעיוורון מלא ללא חשיפת מקור, '
        'ועם חיתוך תמונה של השורה ושל תחילת השורה הבאה.</p>'
        f'<p><a class="cta" href="all_185_review_disagreements.html">פתח את כל {tot_rev} הפריטים ברצף אחד</a></p>'
        '<table><thead><tr><th>דף</th><th>מסורת</th><th>סטטוס</th><th>פריטים להכרעה</th><th>חיתוכי תמונה</th></tr></thead>'
        f'<tbody>{rows_html}</tbody></table></body></html>'
    )
    (out_dir / "index.html").write_text(index_html, encoding="utf-8")

    summary = {
        "schema_version": SCHEMA_VERSION,
        "pack_kind": "scholar_escalation_blind_only",
        "blinded": True,
        "source_labels_exposed": False,
        "agent_decisions_excluded": True,
        "out_dir": str(out_dir),
        "folios_count": len(folio_summaries),
        "total_review_items": tot_rev,
        "approved_items_excluded": total_approved_excluded,
        "combined_pack_path": str(out_dir / "all_185_review_pack.json"),
        "combined_html_path": str(out_dir / "all_185_review_disagreements.html"),
        "index_html_path": str(out_dir / "index.html"),
        "folios": folio_summaries,
    }
    (out_dir / "review_index.json").write_text(_dump_deterministic_json(summary), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# 10. Built-in Reproducibility Smoke Matrix
# ---------------------------------------------------------------------------

def run_smoke_matrix(
    manifest: Dict[str, Any],
    provenance: Dict[str, Any],
    *,
    seed: int = 42,
    n_resamples: int = 400,
) -> Dict[str, Any]:
    """
    Run a deterministic synthetic end-to-end verification covering all 4 traditions,
    3 diplomatic channels, character verification states, layout metrics, residual
    audit, `seen`/`potential_overlap` exclusion, and 2-run byte-identical check.
    NOTE: Explicitly labeled SYNTHETIC — never reported as real HTR accuracy.
    """
    synth_predictions = {
        "dialect": "canonical",
        "pages": [
            {
                "folio_id": "bsb-cod-hebr-2-98r",
                "seconds_per_page": 12.4,
                "review_minutes": 4.2,
                "gt_line_geoms": [[10, 10, 400, 40], [10, 50, 400, 80], [10, 90, 400, 120]],
                "pred_line_geoms": [[12, 11, 398, 41], [11, 51, 399, 81], [10, 92, 398, 122]],
                "gt_region_types": ["Main", "Main", "MasoraMagna"],
                "pred_region_types": ["Main", "Main", "MasoraMagna"],
                "lines": [
                    {"gt_text": "בראשית ברא אלהים את השמים", "text": "בראשית ברא אלהים את השמים"},
                    {"gt_text": "ואת הארץ והארץ היתה תהו", "text": "ואת הארץ והארץ היתה בהו", "flagged_indices": [20]},
                    {"gt_text": "ורוח אלהים מרחפת על פני המים", "text": "ורוח אלהים מרחפת על פני המים"},
                ],
                "residual_audit_lines": [
                    {"approved_text": "בראשית ברא אלהים את השמים", "audit_gt_text": "בראשית ברא אלהים את השמים"},
                ],
            },
            {
                "folio_id": "bl-add-15250-198r",
                "seconds_per_page": 14.8,
                "review_minutes": 5.5,
                "gt_line_geoms": [[20, 20, 420, 55], [20, 65, 420, 100]],
                "pred_line_geoms": [[21, 21, 419, 54], [20, 66, 418, 99]],
                "gt_region_types": ["Main", "Main"],
                "pred_region_types": ["Main", "Main"],
                "lines": [
                    {"gt_text": "ויאמר ה׳ אל משה <לאמר> ~", "text": "ויאמר ה׳ אל משה <לאמר> ~"},
                    {"gt_text": "דבר אל בני ישר׳ {ואמרת} אלהם", "text": "דבר אל בני ישר׳ {ואמרת} אלהם"},
                ],
            },
            {
                "folio_id": "bsb-cod-hebr-342-50v",
                "seconds_per_page": 9.6,
                "review_minutes": 6.1,
                "gt_line_geoms": [[15, 15, 350, 45], [15, 55, 350, 85]],
                "pred_line_geoms": [[15, 16, 349, 44], [16, 56, 348, 86]],
                "gt_region_types": ["Main", "Margin"],
                "pred_region_types": ["Main", "Margin"],
                "lines": [
                    {"gt_text": "אמ׳ רש״י ז״ל על הפסוק [...]", "text": "אמ׳ רש״י ז״ל על הפסוק [...]"},
                    {"gt_text": "ופירש הטעם כדאיתא בגמ׳", "text": "ופירש הטעם כדאיחא בגמ׳", "flagged_indices": [15]},
                ],
            },
            {
                "folio_id": "vat-ebr-30-50v",
                "seconds_per_page": 11.2,
                "review_minutes": 3.8,
                "gt_line_geoms": [[10, 10, 380, 42], [10, 52, 380, 84]],
                "pred_line_geoms": [[11, 11, 379, 41], [10, 53, 378, 83]],
                "gt_region_types": ["Main", "Main"],
                "pred_region_types": ["Main", "Main"],
                "lines": [
                    {"gt_text": "אמ׳ ר׳ הושעיא אמן פדגוג", "text": "אמ׳ ר׳ הושעיא אמן פדגוג"},
                    {"gt_text": "אמן מכוסה אמן מוצנע", "text": "אמן מכוסה אמן מוצנע"},
                ],
            },
            # Intentionally contaminated BiblIA folio to prove automatic exclusion!
            {
                "folio_id": "vat-ebr-31-synthetic-leak-test",
                "manuscript_id": "BAV_Vat.ebr.31",
                "shelfmark": "Vat.ebr.31 f. 10r",
                "collection": "BAV Vatican",
                "tradition": "italian",
                "lines": [
                    {"gt_text": "טקסט מזוהם לבדיקת סינון", "text": "שגיאה מוחלטת"},
                ],
            },
        ],
    }

    run1 = evaluate_predictions(
        manifest, synth_predictions, provenance, "BiblIA_01", seed=seed, n_resamples=n_resamples
    )
    run2 = evaluate_predictions(
        manifest, synth_predictions, provenance, "BiblIA_01", seed=seed, n_resamples=n_resamples
    )
    json1 = json.dumps(run1, ensure_ascii=False, sort_keys=True, indent=2)
    json2 = json.dumps(run2, ensure_ascii=False, sort_keys=True, indent=2)
    md1 = render_markdown_report(run1)
    md2 = render_markdown_report(run2)

    return {
        "synthetic_fixture": True,
        "byte_identical_json": (json1 == json2),
        "byte_identical_markdown": (md1 == md2),
        "sha256_json": hashlib.sha256(json1.encode("utf-8")).hexdigest(),
        "sha256_md": hashlib.sha256(md1.encode("utf-8")).hexdigest(),
        "report": run1,
        "markdown": md1,
    }


# ---------------------------------------------------------------------------
# 11. CLI Entry Point
# ---------------------------------------------------------------------------

def _default_ref_path(name: str) -> Path:
    return Path(__file__).resolve().parent.parent / "references" / name


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _dump_deterministic_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evaluate_pipeline.py",
        description="v5.1 Diplomatic Transcription & Layout Evaluation Pipeline",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1) validate-manifest
    p_val = sub.add_parser("validate-manifest", help="Audit manifest splits, contamination, and line budgets")
    p_val.add_argument("--manifest", type=Path, default=_default_ref_path("clean_eval_manifest.json"))
    p_val.add_argument("--provenance", type=Path, default=_default_ref_path("model_provenance.json"))
    p_val.add_argument("--out-json", type=Path, default=None)

    # 2) check-contamination
    p_con = sub.add_parser("check-contamination", help="Print (folio, model) contamination matrix")
    p_con.add_argument("--manifest", type=Path, default=_default_ref_path("clean_eval_manifest.json"))
    p_con.add_argument("--provenance", type=Path, default=_default_ref_path("model_provenance.json"))
    p_con.add_argument("--models", nargs="*", default=None)
    p_con.add_argument("--out-json", type=Path, default=None)

    # 3) evaluate
    p_ev = sub.add_parser("evaluate", help="Evaluate model predictions with 95%% bootstrap CIs")
    p_ev.add_argument("--manifest", type=Path, default=_default_ref_path("clean_eval_manifest.json"))
    p_ev.add_argument("--provenance", type=Path, default=_default_ref_path("model_provenance.json"))
    p_ev.add_argument("--predictions", type=Path, required=True)
    p_ev.add_argument("--model", required=True)
    p_ev.add_argument("--seed", type=int, default=42)
    p_ev.add_argument("--bootstrap", type=int, default=1000)
    p_ev.add_argument("--out-json", type=Path, default=None)
    p_ev.add_argument("--out-md", type=Path, default=None)

    # 4) audit-sample
    p_aud = sub.add_parser("audit-sample", help="Draw deterministic 10%% sample of approved lines for residual audit")
    p_aud.add_argument("--approved", type=Path, required=True)
    p_aud.add_argument("--rate", type=float, default=0.10)
    p_aud.add_argument("--seed", type=int, default=42)
    p_aud.add_argument("--out", type=Path, default=None)

    # 5) build-review-pack
    p_rev = sub.add_parser("build-review-pack", help="Generate blinded disagreement + 10%% full-line audit pack")
    p_rev.add_argument("--candidates", type=Path, required=True)
    p_rev.add_argument("--audit-rate", type=float, default=0.10)
    p_rev.add_argument("--seed", type=int, default=42)
    p_rev.add_argument("--out-pack", type=Path, required=True)
    p_rev.add_argument("--out-key", type=Path, default=None)

    # 6) build-folio-reviews
    p_fr = sub.add_parser(
        "build-folio-reviews",
        help="Generate per-folio offline review_disagreements.html (disagreements + 10%% full-line audit)",
    )
    p_fr.add_argument("--manifest", type=Path, default=_default_ref_path("clean_eval_manifest.json"))
    p_fr.add_argument("--engine-preds-dir", type=Path, default=None)
    p_fr.add_argument("--out-dir", type=Path, default=Path("benchmarks/review_packs"))
    p_fr.add_argument("--keys-dir", type=Path, default=None)
    p_fr.add_argument("--audit-rate", type=float, default=0.10)
    p_fr.add_argument("--seed", type=int, default=42)

    # 6b) merge-review-decisions
    p_mr = sub.add_parser(
        "merge-review-decisions",
        help="Merge review decisions with private blinding key (supports standard & agent_double_read modes)",
    )
    p_mr.add_argument("--gt-json", type=Path, required=True)
    p_mr.add_argument("--decisions", type=Path, required=True)
    p_mr.add_argument("--second-decisions", type=Path, default=None, help="Second independent blind decisions file for agent_double_read mode")
    p_mr.add_argument("--blinding-key", type=Path, required=True)
    p_mr.add_argument("--mode", choices=["standard", "agent_double_read"], default="standard")
    p_mr.add_argument("--out-gt", type=Path, default=None)

    # 6c) export-review-bundle
    p_eb = sub.add_parser(
        "export-review-bundle",
        help="Export a standalone zero-server review bundle (local 2x-3x JPG crops + double-click index.html) outside git",
    )
    p_eb.add_argument("--packs-dir", type=Path, default=Path("benchmarks/review_packs"))
    p_eb.add_argument("--out-dir", type=Path, default=Path("review_bundle"))
    p_eb.add_argument("--folios", nargs="*", default=None, help="Optional subset of folio IDs to export")
    p_eb.add_argument(
        "--openn-only",
        action="store_true",
        help="Crop local JPGs only for OPenn/non-IIIF folios and keep live IIIF URLs for IIIF folios",
    )
    p_eb.add_argument(
        "--master-cache-dir",
        type=Path,
        default=None,
        help="Optional local folder with pre-downloaded <folio_id>.jpg masters",
    )
    p_eb.add_argument("--jpeg-quality", type=int, default=90)
    p_eb.add_argument("--max-width", type=int, default=2800)
    p_eb.add_argument("--upscale", type=float, default=2.0, help="Master crop upscale factor (2.0-3.0 recommended for ד/ר and ב/כ)")

    # 6d) import-agent-reviews
    p_ar = sub.add_parser(
        "import-agent-reviews",
        help="Import blind agent decisions (ZIP or folder) into benchmarks/agent_reviews/ and recompute CER & silent error side-by-side",
    )
    p_ar.add_argument("--manifest", type=Path, default=_default_ref_path("clean_eval_manifest.json"))
    p_ar.add_argument("--keys-dir", type=Path, default=Path("benchmarks/review_keys"))
    p_ar.add_argument("--engine-preds-dir", type=Path, default=Path("benchmarks/engine_predictions"))
    p_ar.add_argument("--agent-reviews-dir", type=Path, default=Path("benchmarks/agent_reviews"))
    p_ar.add_argument("--zip", dest="zip_path", type=Path, default=None, help="Path to hark_agent_review.zip")
    p_ar.add_argument("--decisions-dir", type=Path, default=None, help="Optional folder containing decision JSON files")
    p_ar.add_argument("--out-json", type=Path, default=Path("benchmarks/results/agent_review_recomputed_comparison.json"))
    p_ar.add_argument("--out-md", type=Path, default=Path("benchmarks/results/agent_review_recomputed_comparison.md"))
    p_ar.add_argument("--apply-to-drafts", action="store_true", help="Apply high-confidence double-read fixes to draft GT files (keeps gt_status=draft_agent_gt)")

    # 6e) build-stage6-corpus
    p_s6 = sub.add_parser(
        "build-stage6-corpus",
        help="Build Stage 6 fine-tuning corpus strictly from human-verified or double-read approved non-holdout lines",
    )
    p_s6.add_argument("--manifest", type=Path, default=_default_ref_path("clean_eval_manifest.json"))
    p_s6.add_argument("--out-json", type=Path, default=None)

    # 6f) build-scholar-review-pack
    p_sr = sub.add_parser(
        "build-scholar-review-pack",
        help="Build strictly blinded scholar review pack containing ONLY unapproved escalated items without agent decisions",
    )
    p_sr.add_argument("--manifest", type=Path, default=_default_ref_path("clean_eval_manifest.json"))
    p_sr.add_argument("--source-packs-dir", type=Path, default=Path("benchmarks/review_packs"))
    p_sr.add_argument("--out-dir", type=Path, default=Path("benchmarks/scholar_review_pack"))

    # 7) smoke-matrix
    p_sm = sub.add_parser("smoke-matrix", help="Verify deterministic 2-run reproducibility on synthetic fixture")
    p_sm.add_argument("--manifest", type=Path, default=_default_ref_path("clean_eval_manifest.json"))
    p_sm.add_argument("--provenance", type=Path, default=_default_ref_path("model_provenance.json"))
    p_sm.add_argument("--seed", type=int, default=42)
    p_sm.add_argument("--bootstrap", type=int, default=400)

    args = parser.parse_args(argv)

    if args.cmd == "validate-manifest":
        manifest = _load_json(args.manifest)
        prov = _load_json(args.provenance)
        res = validate_manifest(manifest, prov, references_dir=args.manifest.parent)
        payload = _dump_deterministic_json(res)
        if args.out_json:
            args.out_json.write_text(payload, encoding="utf-8")
        else:
            sys.stdout.write(payload)
        return 0 if res["valid"] else 1

    if args.cmd == "check-contamination":
        manifest = _load_json(args.manifest)
        prov = _load_json(args.provenance)
        res = build_contamination_matrix(manifest, prov, model_ids=args.models)
        payload = _dump_deterministic_json(res)
        if args.out_json:
            args.out_json.write_text(payload, encoding="utf-8")
        else:
            sys.stdout.write(payload)
        return 0

    if args.cmd == "evaluate":
        manifest = _load_json(args.manifest)
        prov = _load_json(args.provenance)
        preds = _load_json(args.predictions)
        rep = evaluate_predictions(
            manifest, preds, prov, args.model, seed=args.seed, n_resamples=args.bootstrap
        )
        json_text = _dump_deterministic_json(rep)
        md_text = render_markdown_report(rep)
        if args.out_json:
            args.out_json.write_text(json_text, encoding="utf-8")
        if args.out_md:
            args.out_md.write_text(md_text, encoding="utf-8")
        if not args.out_json and not args.out_md:
            sys.stdout.write(md_text)
        return 0

    if args.cmd == "audit-sample":
        data = _load_json(args.approved)
        lines = data.get("lines", data) if isinstance(data, dict) else data
        sampled = sample_residual_audit(lines, rate=args.rate, seed=args.seed)
        payload = _dump_deterministic_json({
            "schema_version": SCHEMA_VERSION,
            "rate": args.rate,
            "seed": args.seed,
            "total_approved": len(lines),
            "sampled_count": len(sampled),
            "lines": sampled,
        })
        if args.out:
            args.out.write_text(payload, encoding="utf-8")
        else:
            sys.stdout.write(payload)
        return 0

    if args.cmd == "build-review-pack":
        data = _load_json(args.candidates)
        lines = data.get("lines", data) if isinstance(data, dict) else data
        pack, key = build_blind_review_pack(lines, audit_rate=args.audit_rate, seed=args.seed)
        args.out_pack.write_text(_dump_deterministic_json(pack), encoding="utf-8")
        if args.out_key:
            args.out_key.write_text(_dump_deterministic_json(key), encoding="utf-8")
        return 0

    if args.cmd == "build-folio-reviews":
        manifest = _load_json(args.manifest)
        summary = generate_folio_review_html_packs(
            manifest,
            references_dir=args.manifest.parent,
            out_dir=args.out_dir,
            keys_dir=args.keys_dir,
            engine_predictions_dir=args.engine_preds_dir,
            audit_rate=args.audit_rate,
            seed=args.seed,
        )
        sys.stdout.write(_dump_deterministic_json(summary))
        return 0

    if args.cmd == "merge-review-decisions":
        gt_doc = _load_json(args.gt_json)
        dec_doc = _load_json(args.decisions)
        dec_doc_2 = _load_json(args.second_decisions) if args.second_decisions else None
        key_doc = _load_json(args.blinding_key)
        merged = merge_review_decisions(
            gt_doc,
            dec_doc,
            key_doc,
            mode=args.mode,
            second_decisions_doc=dec_doc_2,
        )
        payload = _dump_deterministic_json(merged)
        if args.out_gt:
            args.out_gt.write_text(payload, encoding="utf-8")
        else:
            sys.stdout.write(payload)
        return 0

    if args.cmd == "export-review-bundle":
        res = export_review_bundle(
            packs_dir=args.packs_dir,
            out_dir=args.out_dir,
            folio_ids=args.folios,
            include_iiif_local=not args.openn_only,
            master_cache_dir=args.master_cache_dir,
            jpeg_quality=args.jpeg_quality,
            max_width=args.max_width,
            upscale_factor=args.upscale,
        )
        sys.stdout.write(_dump_deterministic_json(res))
        return 0

    if args.cmd == "import-agent-reviews":
        manifest = _load_json(args.manifest)
        res = import_and_recompute_agent_reviews(
            manifest,
            references_dir=args.manifest.parent,
            keys_dir=args.keys_dir,
            engine_preds_dir=args.engine_preds_dir,
            agent_reviews_dir=args.agent_reviews_dir,
            zip_path=args.zip_path,
            decisions_dir=args.decisions_dir,
            out_json=args.out_json,
            out_md=args.out_md,
            apply_to_drafts=args.apply_to_drafts,
        )
        sys.stdout.write(_dump_deterministic_json(res))
        return 0

    if args.cmd == "build-stage6-corpus":
        manifest = _load_json(args.manifest)
        res = build_stage6_finetune_corpus(
            manifest,
            references_dir=args.manifest.parent,
            out_path=args.out_json,
        )
        if not args.out_json:
            sys.stdout.write(_dump_deterministic_json(res))
        return 0

    if args.cmd == "build-scholar-review-pack":
        manifest = _load_json(args.manifest)
        res = build_scholar_escalation_review_pack(
            manifest,
            references_dir=args.manifest.parent,
            source_packs_dir=args.source_packs_dir,
            out_dir=args.out_dir,
        )
        sys.stdout.write(_dump_deterministic_json(res))
        return 0

    if args.cmd == "smoke-matrix":
        manifest = _load_json(args.manifest)
        prov = _load_json(args.provenance)
        res = run_smoke_matrix(manifest, prov, seed=args.seed, n_resamples=args.bootstrap)
        sys.stdout.write(res["markdown"] + "\n")
        sys.stdout.write(
            f"Reproducibility check: byte_identical_json={res['byte_identical_json']} "
            f"byte_identical_markdown={res['byte_identical_markdown']} "
            f"sha256_json={res['sha256_json'][:16]}\n"
        )
        return 0 if (res["byte_identical_json"] and res["byte_identical_markdown"]) else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
