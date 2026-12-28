#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Confidence-Gated & Paleography-Aware HTR <-> Vision Consensus & Ketos GT Exporter (v3.4).
Pure Python 3 stdlib — zero external dependencies.

Why confidence-gated + paleography-aware?
  1. Base Hebrew Kraken models (BiblIA_01, Ashkenazi_01, etc.) were trained primarily on bookhands.
     In `--stage pre-finetune` (default), random low-confidence cursive gibberish (< 0.78) is suppressed
     so `[?]` does not flood the page, while high-confidence divergences and skipped lines are caught.
  2. v3.4 Paleographic Confusion-Pair Detector: If HTR and Vision differ ONLY by a classic Hebrew
     paleographic confusion pair (`ב/כ`, `ד/ר`, `ה/ח/ת`, `ו/י/ז/ן`, `ע/צ`, `ס/ם`, `מ/ט`, `ג/נ`),
     this is a high-risk scribal trap — NOT random cursive noise! The consensus engine lowers the
     alert threshold (`min_confidence - 0.18`, floor `0.50`) and tags the exact confusion pair so
     the scholar verifies it visually in `word_quad_3x.png` + `confusion_pairs.png`.
  3. In `--stage post-finetune`, activates strict full-page consensus (default 0.55).

Subcommands:
    compare          Align HTR (`*_htr_lines.json` / `.alto.xml` / `.md`) against Vision draft & flag `[?]`.
    export-ketos-gt  Export 100%-verified lines paired with `line_XX.png` crops -> `ketos_gt/` for fine-tuning.
    evaluate-cer     Measure exact held-out CER & WER (before vs after fine-tuning) on human-verified lines.
"""

import argparse
import difflib
import json
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FINAL_MAP = str.maketrans({"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"})
NIKUD_RE = re.compile(r"[\u0591-\u05C7]")
LINE_PREFIX_RE = re.compile(r"^\s*(?:[-*]\s*)?(\d+)[.):]\s*(?:\[[^\]]*\]\s*)?(.*)$")


def _ortho_key(word: str) -> str:
    w = NIKUD_RE.sub("", word)
    w = re.sub(r'["״\'׳.,;:!?()\[\]{}<>—–\-]', "", w).strip()
    w = w.translate(FINAL_MAP)
    if len(w) > 1:
        w = w[0] + re.sub(r"[וי]", "", w[1:])
    return w


def _clean_word(word: str) -> str:
    w = NIKUD_RE.sub("", word)
    return re.sub(r"[.,;:!?()\[\]{}<>—–\-]", "", w).strip()


PALEOGRAPHIC_CONFUSION_GROUPS: List[Tuple[str, str]] = [
    ("ב/כ", "בכך"),
    ("ד/ר", "דר"),
    ("ה/ח/ת", "החת"),
    ("ו/י/ז/ן", "ויזן"),
    ("ע/צ", "עצץ"),
    ("ס/ם", "סמם"),
    ("מ/ט", "מט"),
    ("ג/נ", "גנ"),
    ("א/ע", "אע"),
    ("ש/מ", "שמ"),
]


def detect_paleographic_confusion(vis_word: str, htr_word: str) -> Optional[str]:
    """
    Returns the confusion-pair label (e.g. 'ב/כ' or 'ד/ר') if two equal-length Hebrew words
    differ solely by 1-2 letters belonging to known paleographic confusion pairs.
    """
    v = re.sub(r'[^א-ת]', '', _clean_word(vis_word))
    h = re.sub(r'[^א-ת]', '', _clean_word(htr_word))
    if not v or not h or len(v) != len(h) or v == h:
        return None
    diffs = [(cv, ch) for cv, ch in zip(v, h) if cv != ch]
    if not diffs or len(diffs) > 2:
        return None
    matched_labels: List[str] = []
    for cv, ch in diffs:
        pair_label = None
        for label, chars in PALEOGRAPHIC_CONFUSION_GROUPS:
            if cv in chars and ch in chars:
                pair_label = label
                break
        if not pair_label:
            return None
        if pair_label not in matched_labels:
            matched_labels.append(pair_label)
    return "+".join(matched_labels) if matched_labels else None


def load_htr_lines(htr_path: Path) -> List[Dict[str, Any]]:
    """Loads lines + per-word confidences from *_htr_lines.json, ALTO-XML, or numbered Markdown."""
    suffix = htr_path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(htr_path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict) and payload.get("detailed_lines"):
            return payload["detailed_lines"]
        raw_lines = payload.get("lines", []) if isinstance(payload, dict) else payload
        out: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_lines, start=1):
            if isinstance(item, dict):
                row = dict(item)
                row.setdefault("line_no", idx)
                row.setdefault("zone", "Main")
                txt_s = str(row.get("text", "")).strip()
                row["text"] = txt_s
                row.setdefault("mean_conf", 0.65)
                row.setdefault("words", [{"text": t, "conf": 0.65} for t in txt_s.split() if t])
                out.append(row)
                continue
            txt_s = str(item).strip()
            toks = [t for t in txt_s.split() if t]
            out.append(
                {
                    "line_no": idx,
                    "zone": "Main",
                    "text": txt_s,
                    "mean_conf": 0.65,
                    "words": [{"text": t, "conf": 0.65} for t in toks],
                }
            )
        return out

    if suffix == ".xml":
        tree = ET.parse(htr_path)
        root = tree.getroot()
        ns_uri = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
        ns = {"a": ns_uri} if ns_uri else {}
        q = (lambda tag: f"a:{tag}") if ns else (lambda tag: tag)
        detailed: List[Dict[str, Any]] = []
        idx = 0
        for tl in root.findall(f".//{q('TextLine')}", ns):
            words = []
            for st in tl.findall(f".//{q('String')}", ns):
                c = (st.attrib.get("CONTENT") or "").strip()
                if c:
                    wc = float(st.attrib.get("WC", "0.70"))
                    words.append({"text": c, "conf": round(wc, 4)})
            if words:
                idx += 1
                detailed.append(
                    {
                        "line_no": idx,
                        "zone": "Main",
                        "text": " ".join(w["text"] for w in words),
                        "mean_conf": round(sum(w["conf"] for w in words) / len(words), 4),
                        "words": words,
                    }
                )
        return detailed

    # Plain / Markdown numbered lines
    lines: List[Dict[str, Any]] = []
    for raw in htr_path.read_text(encoding="utf-8-sig").splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith(">"):
            continue
        m = LINE_PREFIX_RE.match(s)
        txt = m.group(2).strip() if m else s
        if not txt or txt.startswith("- **"):
            continue
        toks = [t for t in txt.split() if t]
        lines.append(
            {
                "line_no": len(lines) + 1,
                "zone": "Main",
                "text": txt,
                "mean_conf": 0.65,
                "words": [{"text": t, "conf": 0.65} for t in toks],
            }
        )
    return lines


def load_vision_lines(vision_path: Path) -> List[Tuple[int, str]]:
    """Parses numbered diplomatic transcription lines (1. ... / 2. ...)."""
    result: List[Tuple[int, str]] = []
    for raw in vision_path.read_text(encoding="utf-8-sig").splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith(">") or s.startswith("|"):
            continue
        m = LINE_PREFIX_RE.match(s)
        if m:
            num = int(m.group(1))
            txt = m.group(2).strip()
            if txt:
                result.append((num, txt))
        elif re.search(r"[\u05D0-\u05EA]", s) and not s.startswith("- **"):
            result.append((len(result) + 1, s))
    return result


def compare_htr_and_vision(
    htr_lines: List[Dict[str, Any]],
    vision_lines: List[Tuple[int, str]],
    stage: str = "pre-finetune",
    min_confidence: Optional[float] = None,
    ignore_orthography: bool = True,
) -> Dict[str, Any]:
    """
    Runs confidence-gated alignment between Kraken HTR and Vision diplomatic transcription.
    Returns structured report + annotated diplomatic lines.
    """
    if min_confidence is None:
        min_confidence = 0.78 if stage == "pre-finetune" else 0.55

    max_len = max(len(htr_lines), len(vision_lines))
    line_count_delta = len(htr_lines) - len(vision_lines)
    key_fn = _ortho_key if ignore_orthography else _clean_word

    report_lines: List[Dict[str, Any]] = []
    total_flagged = 0
    total_suppressed_low_conf = 0
    total_verified_clean = 0

    for idx in range(max_len):
        h_rec = htr_lines[idx] if idx < len(htr_lines) else None
        v_rec = vision_lines[idx] if idx < len(vision_lines) else None
        line_no = v_rec[0] if v_rec else (h_rec["line_no"] if h_rec else idx + 1)

        if h_rec is None and v_rec is not None:
            report_lines.append(
                {
                    "line_no": line_no,
                    "status": "vision-only",
                    "zone": "Main",
                    "vision_text": v_rec[1],
                    "htr_text": "",
                    "annotated_text": v_rec[1],
                    "flagged_words": [],
                    "suppressed_low_conf": 0,
                    "ketos_ready": ("[?]" not in v_rec[1] and "[...]" not in v_rec[1]),
                }
            )
            continue

        if v_rec is None and h_rec is not None:
            total_flagged += 1
            report_lines.append(
                {
                    "line_no": line_no,
                    "status": "possible-skipped-line",
                    "zone": h_rec.get("zone", "Main"),
                    "vision_text": "",
                    "htr_text": h_rec["text"],
                    "annotated_text": f"[שורה חסרה בתעתוק? HTR: {h_rec['text']}]",
                    "flagged_words": [{"vision": "", "htr": h_rec["text"], "conf": h_rec.get("mean_conf", 0.0), "reason": "skipped-line"}],
                    "suppressed_low_conf": 0,
                    "ketos_ready": False,
                }
            )
            continue

        assert h_rec is not None and v_rec is not None
        v_tokens = v_rec[1].split()
        h_words = h_rec.get("words") or [{"text": t, "conf": h_rec.get("mean_conf", 0.65)} for t in h_rec["text"].split()]
        v_keys = [key_fn(t) for t in v_tokens]
        h_keys = [key_fn(w["text"]) for w in h_words]

        matcher = difflib.SequenceMatcher(None, v_keys, h_keys, autojunk=False)
        annotated = list(v_tokens)
        flagged_words: List[Dict[str, Any]] = []
        suppressed = 0

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                continue

            # For equal-length replace spans, evaluate word-by-word so a low-confidence
            # neighbor (e.g. cursive noise 0.35) never masks an adjacent high-confidence divergence (0.91).
            if tag == "replace" and (i2 - i1) == (j2 - j1):
                pairs = [(i1 + k, i1 + k + 1, j1 + k, j1 + k + 1) for k in range(i2 - i1)]
            else:
                pairs = [(i1, i2, j1, j2)]

            for pi1, pi2, pj1, pj2 in pairs:
                htr_slice = h_words[pj1:pj2]
                htr_conf = (
                    max(w["conf"] for w in htr_slice)
                    if htr_slice
                    else h_rec.get("mean_conf", 0.0)
                )
                htr_txt = " ".join(w["text"] for w in htr_slice)
                vis_txt = " ".join(v_tokens[pi1:pi2])

                already_doubtful = "[?]" in vis_txt or "[...]" in vis_txt
                paleo_pair = detect_paleographic_confusion(vis_txt, htr_txt) if (pi2 - pi1 == 1 and pj2 - pj1 == 1) else None
                effective_threshold = max(0.50, min_confidence - 0.18) if paleo_pair else min_confidence
                should_flag = already_doubtful or (htr_conf >= effective_threshold)

                if should_flag:
                    if pi1 < pi2:
                        for k in range(pi1, pi2):
                            if "[?]" not in annotated[k] and "[...]" not in annotated[k]:
                                annotated[k] = annotated[k] + "[?]"
                    reason = (
                        "already-uncertain"
                        if already_doubtful
                        else (f"paleographic-pair({paleo_pair})" if paleo_pair else f"htr-conf>={min_confidence:.2f}")
                    )
                    flagged_words.append(
                        {
                            "vision": vis_txt,
                            "htr": htr_txt,
                            "conf": round(htr_conf, 3),
                            "reason": reason,
                            **({"paleographic_pair": paleo_pair} if paleo_pair else {}),
                        }
                    )
                else:
                    suppressed += 1

        total_flagged += len(flagged_words)
        total_suppressed_low_conf += suppressed
        ketos_ready = len(flagged_words) == 0 and "[?]" not in v_rec[1] and "[...]" not in v_rec[1]
        if ketos_ready:
            total_verified_clean += 1

        report_lines.append(
            {
                "line_no": line_no,
                "status": "review-needed" if flagged_words else "aligned",
                "zone": h_rec.get("zone", "Main"),
                "htr_mean_conf": h_rec.get("mean_conf", 0.0),
                "vision_text": v_rec[1],
                "htr_text": h_rec["text"],
                "annotated_text": " ".join(annotated),
                "flagged_words": flagged_words,
                "suppressed_low_conf": suppressed,
                "ketos_ready": ketos_ready,
            }
        )

    return {
        "stage": stage,
        "min_confidence": min_confidence,
        "ignore_orthography": ignore_orthography,
        "htr_line_count": len(htr_lines),
        "vision_line_count": len(vision_lines),
        "line_count_delta": line_count_delta,
        "total_flagged_divergences": total_flagged,
        "total_suppressed_low_conf": total_suppressed_low_conf,
        "ketos_ready_lines": total_verified_clean,
        "lines": report_lines,
    }


def export_ketos_gt(
    vision_path: Path,
    lines_dir: Path,
    out_dir: Path,
    folio: str,
    allow_brackets: bool = False,
) -> Dict[str, Any]:
    """
    Exports 100%-verified lines as paired `<folio>_L001.png` + `<folio>_L001.gt.txt` files
    for `run_htr.py finetune` (ketos). Skips any line containing `[?]` or `[...]`.
    """
    vision_lines = load_vision_lines(vision_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_folio = re.sub(r"[^a-zA-Z0-9_\-]+", "_", folio).strip("_") or "folio"

    exported: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    for line_no, text in vision_lines:
        if "[?]" in text or "[...]" in text:
            skipped.append({"line_no": line_no, "reason": "uncertain-or-lacuna"})
            continue
        if not allow_brackets and ("<" in text or "{" in text or "[" in text):
            skipped.append({"line_no": line_no, "reason": "editorial-markup"})
            continue

        candidates = [
            lines_dir / f"line_{line_no:02d}.png",
            lines_dir / f"line_{line_no:03d}.png",
            lines_dir / f"col1" / f"line_{line_no:02d}.png",
        ]
        src_img = next((p for p in candidates if p.exists()), None)
        if not src_img:
            skipped.append({"line_no": line_no, "reason": "missing-line-image"})
            continue

        stem = f"{safe_folio}_L{line_no:03d}"
        dst_img = out_dir / f"{stem}.png"
        dst_gt = out_dir / f"{stem}.gt.txt"
        shutil.copy2(src_img, dst_img)
        dst_gt.write_text(text.strip() + "\n", encoding="utf-8")
        exported.append({"line_no": line_no, "image": dst_img.name, "gt": dst_gt.name, "text": text.strip()})

    manifest = {
        "folio": folio,
        "exported_count": len(exported),
        "skipped_count": len(skipped),
        "exported": exported,
        "skipped": skipped,
    }
    (out_dir / f"{safe_folio}_gt_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def levenshtein_distance(seq_a: Any, seq_b: Any) -> int:
    """Exact Wagner-Fischer Levenshtein edit distance for strings or token lists (pure stdlib)."""
    la, lb = len(seq_a), len(seq_b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        seq_a, seq_b = seq_b, seq_a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        ai = seq_a[i - 1]
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[lb]


HEB_CHAR_RE = re.compile(r"[\u05D0-\u05EA]")
FGP_BRACKET_RE = re.compile(r"\[[^\]]*\]")
FGP_BRACE_RE = re.compile(r"\{[^}]*\}")
FGP_FILLER_RE = re.compile(r"(?:\.{2,}|…+|·+|//|[&#|])")


def normalize_fgp_text(text: str, keep_nikud: bool = False) -> Tuple[str, Dict[str, Any]]:
    """
    Partial-word-safe FGP / PGP diplomatic transcription normalizer (v4.5):
    - Strips editorial reconstructions `[...]`, erasures `{...}`, lacuna filler dots
      (`...`, `..`, `…`), and Genizah editorial markers (`&`, `#`, `//`, `|`).
    - Detects partial-word bracket completions (e.g. `[וי]אמר`, `אמ[ר]`, `ו[אל]כתאב`) where
      a bracketed reconstruction touches surviving Hebrew letters inside the same token,
      recording their post-normalization word indices so `evaluate-cer` can report both
      exact WER and `wer_excluding_partial_brackets`.
    Returns `(cleaned_text, info_dict)`.
    """
    raw = text if keep_nikud else NIKUD_RE.sub("", text)
    raw_tokens = raw.strip().split()
    cleaned_tokens: List[str] = []
    partial_word_indices: List[int] = []
    partial_raw_tokens: List[str] = []

    for tok in raw_tokens:
        has_bracket = "[" in tok and "]" in tok
        tok_no_br = FGP_BRACKET_RE.sub("", tok)
        tok_no_br = FGP_BRACE_RE.sub("", tok_no_br)
        tok_clean = FGP_FILLER_RE.sub("", tok_no_br)
        # Strip stray unmatched editorial brackets/braces or lone lacuna dots
        tok_clean = re.sub(r"[\[\]{}]", "", tok_clean).strip(".,;:")

        is_partial = (
            has_bracket
            and bool(HEB_CHAR_RE.search(tok_clean))
            and bool(FGP_BRACKET_RE.search(tok))
        )
        if tok_clean:
            if is_partial:
                partial_word_indices.append(len(cleaned_tokens))
                partial_raw_tokens.append(tok)
            cleaned_tokens.append(tok_clean)

    cleaned = " ".join(cleaned_tokens)
    return cleaned, {
        "partial_word_bracket_tokens": len(partial_word_indices),
        "partial_word_indices": partial_word_indices,
        "partial_raw_tokens": partial_raw_tokens,
    }


def _word_edits_excluding_indices(
    ref_words: List[str],
    hyp_words: List[str],
    excluded_ref_indices: set,
) -> Tuple[int, int]:
    """
    Computes Levenshtein word edit count & reference word count excluding aligned reference
    positions in `excluded_ref_indices` (e.g. partial-word FGP bracket completions like `[וי]אמר`).
    """
    if not excluded_ref_indices:
        return levenshtein_distance(ref_words, hyp_words), len(ref_words)
    la, lb = len(ref_words), len(hyp_words)
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    # Backtrace optimal alignment
    edits = 0
    kept_ref = 0
    i, j = la, lb
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if (i - 1) not in excluded_ref_indices:
                    kept_ref += 1
                    edits += cost
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            if (i - 1) not in excluded_ref_indices:
                kept_ref += 1
                edits += 1
            i -= 1
        else:
            # Insertion in hyp
            edits += 1
            j -= 1
    return edits, kept_ref


def _normalize_eval_text(text: str, keep_nikud: bool = False) -> str:
    s = text if keep_nikud else NIKUD_RE.sub("", text)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_heldout_gt(gt_source: Path) -> List[Tuple[str, str]]:
    """
    Loads held-out human-verified reference lines from either:
      - a directory of `*.gt.txt` files (sorted naturally by line number / filename), or
      - a numbered Markdown/text diplomatic transcription file (`1. ...`, `2. ...`).
    Returns list of `(label, text)`.
    """
    if gt_source.is_dir():
        def _nat_key(p: Path) -> Tuple[int, str]:
            m = re.search(r"(\d+)", p.stem)
            return (int(m.group(1)) if m else 999999, p.name)

        pairs: List[Tuple[str, str]] = []
        for p in sorted(gt_source.glob("*.gt.txt"), key=_nat_key):
            txt = p.read_text(encoding="utf-8-sig").strip()
            if txt:
                pairs.append((p.stem.replace(".gt", ""), txt))
        return pairs

    vis = load_vision_lines(gt_source)
    return [(f"L{num:02d}", txt) for num, txt in vis]


def evaluate_cer_against_gt(
    gt_lines: List[Tuple[str, str]],
    htr_lines: List[Dict[str, Any]],
    keep_nikud: bool = False,
    normalize_fgp: bool = False,
) -> Dict[str, Any]:
    """
    Computes micro-averaged Character Error Rate (CER) and Word Error Rate (WER)
    on a fixed held-out set of verified reference lines vs HTR predictions.
    When `normalize_fgp=True`, strips FGP/PGP editorial markup (`[...]`, `{...}`, `...`,
    `&`, `#`) and also reports `partial_word_bracket_tokens` and `wer_excluding_partial_brackets`.
    """
    total_char_edits = 0
    total_ref_chars = 0
    total_word_edits = 0
    total_ref_words = 0
    total_word_edits_excl_partial = 0
    total_ref_words_excl_partial = 0
    total_partial_tokens = 0
    per_line: List[Dict[str, Any]] = []

    for idx, (label, ref_raw) in enumerate(gt_lines):
        hyp_raw = htr_lines[idx]["text"] if idx < len(htr_lines) else ""
        partial_indices: set = set()
        partial_cnt = 0
        if normalize_fgp:
            ref, fgp_info = normalize_fgp_text(ref_raw, keep_nikud=keep_nikud)
            hyp, _ = normalize_fgp_text(hyp_raw, keep_nikud=keep_nikud)
            partial_indices = set(fgp_info["partial_word_indices"])
            partial_cnt = int(fgp_info["partial_word_bracket_tokens"])
            total_partial_tokens += partial_cnt
        else:
            ref = _normalize_eval_text(ref_raw, keep_nikud=keep_nikud)
            hyp = _normalize_eval_text(hyp_raw, keep_nikud=keep_nikud)

        c_dist = levenshtein_distance(ref, hyp)
        ref_words = ref.split()
        hyp_words = hyp.split()
        w_dist = levenshtein_distance(ref_words, hyp_words)
        w_dist_excl, w_ref_excl = _word_edits_excluding_indices(ref_words, hyp_words, partial_indices)

        total_char_edits += c_dist
        total_ref_chars += len(ref)
        total_word_edits += w_dist
        total_ref_words += len(ref_words)
        total_word_edits_excl_partial += w_dist_excl
        total_ref_words_excl_partial += w_ref_excl

        line_cer = c_dist / max(1, len(ref))
        line_wer = w_dist / max(1, len(ref_words))
        per_line.append(
            {
                "line": label,
                "ref": ref,
                "hyp": hyp,
                "char_edits": c_dist,
                "ref_chars": len(ref),
                "cer": round(line_cer, 4),
                "wer": round(line_wer, 4),
                "partial_word_bracket_tokens": partial_cnt,
            }
        )

    cer = total_char_edits / max(1, total_ref_chars)
    wer = total_word_edits / max(1, total_ref_words)
    wer_excl = total_word_edits_excl_partial / max(1, total_ref_words_excl_partial)
    return {
        "evaluated_lines": len(gt_lines),
        "htr_lines_available": len(htr_lines),
        "line_count_mismatch": len(htr_lines) - len(gt_lines),
        "normalize_fgp": normalize_fgp,
        "total_ref_chars": total_ref_chars,
        "total_char_edits": total_char_edits,
        "cer": round(cer, 4),
        "cer_pct": round(cer * 100.0, 2),
        "wer": round(wer, 4),
        "wer_pct": round(wer * 100.0, 2),
        "partial_word_bracket_tokens": total_partial_tokens,
        "wer_excluding_partial_brackets": round(wer_excl, 4),
        "wer_excluding_partial_brackets_pct": round(wer_excl * 100.0, 2),
        "lines": per_line,
    }


def render_cer_markdown(
    after_report: Dict[str, Any],
    before_report: Optional[Dict[str, Any]] = None,
) -> str:
    md = [
        "# דוח מדידת CER / WER על סט מבחן קבוע (Held-Out Benchmark)",
        "",
        f"- **מספר שורות במבחן:** `{after_report['evaluated_lines']}` (שורות HTR זמינות: `{after_report['htr_lines_available']}`)",
    ]
    if after_report.get("normalize_fgp"):
        md.append(
            f"- **נרמול דיפלומטי FGP/PGP (`--normalize-fgp`):** פעיל | "
            f"מילים עם השלמת סוגריים חלקית: `{after_report.get('partial_word_bracket_tokens', 0)}` | "
            f"WER ללא השלמות חלקיות: `{after_report.get('wer_excluding_partial_brackets_pct', 0.0):.2f}%`"
        )
    if before_report is not None:
        delta_cer = after_report["cer_pct"] - before_report["cer_pct"]
        rel_imp = (
            ((before_report["cer"] - after_report["cer"]) / before_report["cer"]) * 100.0
            if before_report["cer"] > 0
            else 0.0
        )
        md.append(
            f"- **לפני אימון (Baseline):** CER = `{before_report['cer_pct']:.2f}%` | WER = `{before_report['wer_pct']:.2f}%`"
        )
        md.append(
            f"- **אחרי שינוי/אימון:** CER = `{after_report['cer_pct']:.2f}%` | WER = `{after_report['wer_pct']:.2f}%` "
            f"(שינוי: `{delta_cer:+.2f} נקודות אחוז`, שיפור יחסי: `{rel_imp:+.1f}%`)"
        )
    else:
        md.append(
            f"- **תוצאה נמדדת:** CER = `{after_report['cer_pct']:.2f}%` "
            f"(`{after_report['total_char_edits']}/{after_report['total_ref_chars']}` תווים) | "
            f"WER = `{after_report['wer_pct']:.2f}%`"
        )
    md.extend(
        [
            "",
            "| שורה | CER | תעתוק אמת (GT) | פלט HTR |",
            "| :---: | :---: | :--- | :--- |",
        ]
    )
    for ln in after_report["lines"]:
        md.append(f"| {ln['line']} | {ln['cer'] * 100.0:.1f}% | {ln['ref']} | {ln['hyp']} |")
    return "\n".join(md) + "\n"


def render_markdown(report: Dict[str, Any]) -> str:
    md = [
        f"# דוח הצלבת HTR ↔ Vision ({report['stage']})",
        "",
        f"- **שלב מודל:** `{report['stage']}` (סף ביטחון Kraken לסימון `[?]`: `{report['min_confidence']:.2f}`)",
        f"- **ספירת שורות:** HTR = `{report['htr_line_count']}` | Vision = `{report['vision_line_count']}` (הפרש: `{report['line_count_delta']:+d}`)",
        f"- **חריגות שסומנו לבדיקה חוזרת:** `{report['total_flagged_divergences']}`",
        f"- **רעשי HTR בביטחון נמוך שסוננו (מניעת הצפת `[?]`):** `{report['total_suppressed_low_conf']}`",
        f"- **שורות נקיות מוכנות לייצוא GT ל-`ketos`:** `{report['ketos_ready_lines']}`",
        "",
        "| שורה | אזור | סטטוס | תעתוק מסומן לבדיקה | פירוט אי-התאמות |",
        "| :---: | :--- | :--- | :--- | :--- |",
    ]
    for ln in report["lines"]:
        diffs = "; ".join(
            f"`{fw['vision'] or '∅'}` מול HTR `{fw['htr'] or '∅'}` (conf={fw['conf']:.2f})"
            for fw in ln["flagged_words"]
        )
        md.append(
            f"| {ln['line_no']} | {ln.get('zone', 'Main')} | {ln['status']} | {ln['annotated_text']} | {diffs or 'תואם / נקי'} |"
        )
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Confidence-Gated & Paleography-Aware HTR <-> Vision Consensus, Ketos GT Exporter & Held-Out CER Evaluator (v4.3)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cmp = sub.add_parser("compare", help="Compare Kraken HTR output against Vision diplomatic draft.")
    p_cmp.add_argument("--htr", required=True, help="Path to *_htr_lines.json, ALTO-XML, or *_htr_draft.md.")
    p_cmp.add_argument("--vision", required=True, help="Path to numbered Vision diplomatic transcription (.md/.txt).")
    p_cmp.add_argument(
        "--stage",
        choices=["pre-finetune", "post-finetune"],
        default="pre-finetune",
        help="Use pre-finetune for base bookhand models on cursive hands; post-finetune after ketos scribe training.",
    )
    p_cmp.add_argument("--min-confidence", type=float, default=None, help="Override Kraken confidence threshold for flagging [?].")
    p_cmp.add_argument("--strict-orthography", action="store_true", help="Do NOT ignore plene/defective (מלא/חסר) differences.")
    p_cmp.add_argument("--format", choices=["md", "json"], default="md")
    p_cmp.add_argument("--output", default="", help="Optional output file path.")

    p_gt = sub.add_parser("export-ketos-gt", help="Export 100%%-verified lines + line PNGs as ketos ground-truth pairs.")
    p_gt.add_argument("--vision", required=True, help="Path to verified diplomatic transcription (.md/.txt).")
    p_gt.add_argument("--lines-dir", required=True, help="Directory with cropped line_XX.png images.")
    p_gt.add_argument("--out-dir", required=True, help="Destination directory for ketos .png + .gt.txt pairs.")
    p_gt.add_argument("--folio", required=True, help="Folio label (e.g., 12r).")
    p_gt.add_argument("--allow-brackets", action="store_true", help="Also allow editorial markup (<...>, {...}, [...]) lines.")

    p_cer = sub.add_parser("evaluate-cer", help="Measure exact Levenshtein CER & WER on a held-out human-verified GT test set (before vs after fine-tuning).")
    p_cer.add_argument("--gt", required=True, help="Directory of held-out *.gt.txt files OR a numbered human transcription (.md/.txt).")
    p_cer.add_argument("--htr", required=True, help="HTR output to evaluate (*_htr_lines.json, ALTO-XML, or numbered .md/.txt).")
    p_cer.add_argument("--before-htr", default="", help="Optional baseline/pre-finetune HTR file to report exact CER delta.")
    p_cer.add_argument("--keep-nikud", action="store_true", help="Include Hebrew diacritics/nikud in CER computation (default strips nikud).")
    p_cer.add_argument("--normalize-fgp", action="store_true", help="Strip FGP/PGP diplomatic editorial markup ([...], {...}, ..., &, #) and report partial-word-safe WER.")
    p_cer.add_argument("--format", choices=["md", "json"], default="md")
    p_cer.add_argument("--output", default="", help="Optional output file path.")

    args = ap.parse_args()
    if args.cmd == "compare":
        htr_lines = load_htr_lines(Path(args.htr))
        vis_lines = load_vision_lines(Path(args.vision))
        report = compare_htr_and_vision(
            htr_lines,
            vis_lines,
            stage=args.stage,
            min_confidence=args.min_confidence,
            ignore_orthography=not args.strict_orthography,
        )
        out_txt = json.dumps(report, ensure_ascii=False, indent=2) if args.format == "json" else render_markdown(report)
        if args.output:
            Path(args.output).write_text(out_txt, encoding="utf-8")
            print(f"Wrote consensus report to {args.output}")
        else:
            sys.stdout.buffer.write(out_txt.encode("utf-8"))
        return

    if args.cmd == "evaluate-cer":
        gt_lines = load_heldout_gt(Path(args.gt))
        after_htr = load_htr_lines(Path(args.htr))
        after_rep = evaluate_cer_against_gt(
            gt_lines, after_htr, keep_nikud=args.keep_nikud, normalize_fgp=args.normalize_fgp
        )
        before_rep = None
        if args.before_htr:
            before_htr = load_htr_lines(Path(args.before_htr))
            before_rep = evaluate_cer_against_gt(
                gt_lines, before_htr, keep_nikud=args.keep_nikud, normalize_fgp=args.normalize_fgp
            )

        if args.format == "json":
            payload: Dict[str, Any] = dict(after_rep)
            if before_rep is not None:
                payload["before"] = {
                    "cer": before_rep["cer"],
                    "cer_pct": before_rep["cer_pct"],
                    "wer": before_rep["wer"],
                    "wer_pct": before_rep["wer_pct"],
                }
                payload["cer_delta_pct"] = round(after_rep["cer_pct"] - before_rep["cer_pct"], 2)
            out_txt = json.dumps(payload, ensure_ascii=False, indent=2)
        else:
            out_txt = render_cer_markdown(after_rep, before_rep)

        if args.output:
            Path(args.output).write_text(out_txt, encoding="utf-8")
            print(f"Wrote held-out CER report to {args.output}")
        else:
            sys.stdout.buffer.write(out_txt.encode("utf-8"))
        return

    manifest = export_ketos_gt(
        Path(args.vision),
        Path(args.lines_dir),
        Path(args.out_dir),
        args.folio,
        allow_brackets=args.allow_brackets,
    )
    print(
        f"Exported {manifest['exported_count']} ketos GT line pairs "
        f"(skipped {manifest['skipped_count']}) -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
