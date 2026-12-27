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
        for idx, txt in enumerate(raw_lines, start=1):
            toks = [t for t in str(txt).split() if t]
            out.append(
                {
                    "line_no": idx,
                    "zone": "Main",
                    "text": str(txt).strip(),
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
        description="Confidence-Gated & Paleography-Aware HTR <-> Vision Consensus & Ketos GT Exporter (v3.4)."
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
