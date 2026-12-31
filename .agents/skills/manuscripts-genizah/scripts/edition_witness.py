#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Arabic-to-Judeo-Arabic Scientific Edition Transliterator & Witness Aligner (v3.5).
Pure Python 3 stdlib — zero external dependencies.

Purpose:
  Many medieval Judeo-Arabic works (e.g. Leon Nemoy's critical edition of al-Qirqisani's
  *Kitab al-Anwar*, Saadia Gaon, Maimonides, Karaite commentaries) were published in
  Arabic script, while their manuscripts are written in Hebrew script (often in difficult
  Oriental/Karaite paper hands with feathered ink, or as abridgments).

  This tool:
    1. `transliterate`: Converts Arabic-script editions into Classical Medieval Judeo-Arabic
       Hebrew orthography (Blau standard, plain diplomatic or with Judeo-Arabic diacritics),
       preserving any embedded Hebrew/Aramaic biblical quotations intact.
    2. `align`: Aligns a rough manuscript draft (`*_htr_lines.json` or numbered `.md`)
       against a scientific edition (Arabic OR Hebrew script) using a Judeo-Arabic
       consonant-skeleton sliding window (robust to abridgments, omissions, ta-marbuta ה/ת,
       alif-maqsura א/י, and plene/defective spelling), proposing line-by-line witness
       candidates while explicitly marking manuscript variants.

IRONCLAD SCHOLARLY RULE:
  Edition candidates are ONLY a comparison witness — NEVER copy a blurred word from a
  printed edition without stroke-by-stroke visual verification against the manuscript scan!

Usage:
    python3 edition_witness.py transliterate --input nemoy_excerpt.txt --output nemoy_ja.txt
    python3 edition_witness.py align --draft folio1_htr_lines.json --edition nemoy_excerpt.txt
"""

import argparse
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Arabic diacritics (tashkil), tatweel, Quranic marks
ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
ARABIC_CHAR_RE = re.compile(r"[\u0621-\u064A\u0671]")
NIKUD_RE = re.compile(r"[\u0591-\u05C7]")
LINE_PREFIX_RE = re.compile(r"^\s*(?:[-*]\s*)?(\d+)[.):]\s*(?:\[[^\]]*\]\s*)?(.*)$")

# Classical Medieval Judeo-Arabic mapping (Joshua Blau standard)
ARABIC_TO_HEB_PLAIN: Dict[str, str] = {
    "ا": "א",
    "أ": "א",
    "إ": "א",
    "آ": "א",
    "ٱ": "א",
    "ء": "א",
    "ب": "ב",
    "ت": "ת",
    "ث": "ת",
    "ج": "ג",
    "ح": "ח",
    "خ": "כ",
    "د": "ד",
    "ذ": "ד",
    "ر": "ר",
    "ز": "ז",
    "س": "ס",
    "ش": "ש",
    "ص": "צ",
    "ض": "צ",
    "ط": "ט",
    "ظ": "ט",
    "ع": "ע",
    "غ": "ג",
    "ف": "פ",
    "ق": "ק",
    "ك": "כ",
    "ل": "ל",
    "م": "מ",
    "ن": "נ",
    "ه": "ה",
    "ة": "ה",
    "و": "ו",
    "ؤ": "ו",
    "ي": "י",
    "ئ": "י",
    "ى": "י",
    "ی": "י",
    "ک": "כ",
}

# Dotted Judeo-Arabic mapping (using U+05C4 upper dot for kh/dh/th/d/z/gh/j distinctions)
ARABIC_TO_HEB_DIACRITIC: Dict[str, str] = {
    **ARABIC_TO_HEB_PLAIN,
    "ث": "ת\u05C4",
    "ج": "ג\u05C4",
    "خ": "כ\u05C4",
    "ذ": "ד\u05C4",
    "ض": "צ\u05C4",
    "ظ": "ט\u05C4",
    "غ": "ג\u05C4",
}

FINAL_FORMS: Dict[str, str] = {"כ": "ך", "מ": "ם", "נ": "ן", "פ": "ף", "צ": "ץ"}
REVERSE_FINALS = str.maketrans({"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"})


def _apply_final_hebrew_letter(word: str) -> str:
    """Converts trailing Hebrew consonant (ignoring trailing dot U+05C4) to final form."""
    if not word:
        return word
    if word.endswith("\u05C4") and len(word) >= 2 and word[-2] in FINAL_FORMS:
        return word[:-2] + FINAL_FORMS[word[-2]] + "\u05C4"
    if word[-1] in FINAL_FORMS:
        return word[:-1] + FINAL_FORMS[word[-1]]
    return word


def transliterate_arabic_word(word: str, use_diacritics: bool = False, alif_maqsura: str = "י") -> str:
    """
    Transliterates a single Arabic-script word into Classical Judeo-Arabic Hebrew orthography.
    Preserves non-Arabic words (e.g. embedded Hebrew biblical verses) unchanged.
    """
    if not ARABIC_CHAR_RE.search(word):
        return word

    cleaned = ARABIC_DIACRITICS_RE.sub("", word)
    # Normalize Arabic lam-alif presentation forms if present
    cleaned = cleaned.replace("\uFEF5", "لا").replace("\uFEF6", "لا").replace("\uFEF7", "لا").replace("\uFEF8", "لا")
    cleaned = cleaned.replace("\uFEF9", "لا").replace("\uFEFA", "لا").replace("\uFEFB", "لا").replace("\uFEFC", "لا")

    # High-frequency classical Judeo-Arabic spelling conventions
    special_plain = {
        "الذي": "אלדי",
        "التي": "אלתי",
        "الذين": "אלדין",
        "هذا": "הדא",
        "هذه": "הדה",
        "ذلك": "דלך",
        "على": "עלי",
        "إلى": "אלי",
        "الى": "אלי",
        "في": "פי",
        "الله": "אללה",
        "تعالى": "תעאלי",
        "أيضا": "איצא",
        "ايضا": "איצא",
        "لكن": "לכן",
        "ولكن": "ולכן",
    }
    if not use_diacritics and cleaned in special_plain:
        return special_plain[cleaned]

    table = ARABIC_TO_HEB_DIACRITIC if use_diacritics else ARABIC_TO_HEB_PLAIN
    out: List[str] = []
    for idx, ch in enumerate(cleaned):
        if ch == "ى":
            out.append(alif_maqsura)
        elif ch in table:
            # Handle medial/initial hamza-on-ya or final alif of accusative tanwin cleanly
            out.append(table[ch])
        elif ch in "،؛؟":
            out.append({ "،": ",", "؛": ";", "؟": "?" }[ch])
        else:
            out.append(ch)
    result = "".join(out)
    # Apply final Hebrew form on pure Hebrew-letter suffix
    m = re.match(r"^([\u05D0-\u05EA\u05C4]+)([^\u05D0-\u05EA\u05C4]*)$", result)
    if m:
        return _apply_final_hebrew_letter(m.group(1)) + m.group(2)
    return result


def transliterate_arabic_to_judeo_arabic(
    text: str,
    use_diacritics: bool = False,
    alif_maqsura: str = "י",
) -> str:
    """Transliterates full Arabic-script text into Hebrew-script Judeo-Arabic line-by-line."""
    out_lines: List[str] = []
    for line in text.splitlines():
        tokens = re.split(r"(\s+)", line)
        conv = [
            tok if tok.isspace() else transliterate_arabic_word(tok, use_diacritics=use_diacritics, alif_maqsura=alif_maqsura)
            for tok in tokens
        ]
        out_lines.append("".join(conv))
    return "\n".join(out_lines)


def _ja_skeleton(word: str) -> str:
    """
    Judeo-Arabic consonant skeleton for robust fuzzy alignment against printed editions:
      - Strips nikud, diacritics (U+05C4), punctuation, and [?]/[...].
      - Normalizes final letters (ךםןףץ -> כמנפצ).
      - Normalizes ta marbuta ending ה/ת -> ה and alif maqsura ending א/י -> י.
      - Strips internal matres lectionis (ו/י) for plene/defective tolerance.
    """
    w = NIKUD_RE.sub("", word)
    w = re.sub(r"\[[^\]]*\]", "", w)
    w = re.sub(r"[^\u05D0-\u05EA]", "", w)
    w = w.translate(REVERSE_FINALS)
    if len(w) > 2 and w.endswith("ת"):
        w = w[:-1] + "ה"
    if len(w) > 2 and w.endswith("א"):
        w = w[:-1] + "י"
    if len(w) > 2:
        w = w[0] + re.sub(r"[וי]", "", w[1:-1]) + w[-1]
    return w


def _load_draft_lines(path: Path) -> List[Tuple[int, str]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict) and payload.get("detailed_lines"):
            return [(int(d.get("line_no", i + 1)), str(d.get("text", ""))) for i, d in enumerate(payload["detailed_lines"])]
        raw_lines = payload.get("lines", []) if isinstance(payload, dict) else payload
        return [(i + 1, str(t)) for i, t in enumerate(raw_lines)]
    result: List[Tuple[int, str]] = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith(">") or s.startswith("|"):
            continue
        m = LINE_PREFIX_RE.match(s)
        if m:
            result.append((int(m.group(1)), m.group(2).strip()))
        elif re.search(r"[\u05D0-\u05EA]", s):
            result.append((len(result) + 1, s))
    return result


def align_draft_to_edition(
    draft_lines: List[Tuple[int, str]],
    edition_text: str,
    use_diacritics: bool = False,
    min_similarity: float = 0.42,
) -> Dict[str, Any]:
    """
    Aligns each manuscript draft line against a scientific edition (Arabic or Hebrew script).
    Automatically transliterates Arabic script into Judeo-Arabic first, then searches a
    sliding word window across the edition (tolerating abridgments & skipped passages).
    """
    edition_was_arabic = bool(ARABIC_CHAR_RE.search(edition_text))
    ja_edition = (
        transliterate_arabic_to_judeo_arabic(edition_text, use_diacritics=use_diacritics)
        if edition_was_arabic
        else edition_text
    )
    ed_tokens = [t for t in re.findall(r"[\u05D0-\u05EA\u05C4\"״'׳]+", ja_edition) if t]
    ed_skels = [_ja_skeleton(t) for t in ed_tokens]

    aligned_lines: List[Dict[str, Any]] = []
    cursor_hint = 0
    matched_count = 0

    for line_no, draft_txt in draft_lines:
        ms_tokens = [t for t in draft_txt.split() if t]
        ms_skels = [_ja_skeleton(t) for t in ms_tokens]
        ms_joined = " ".join(s for s in ms_skels if s)
        n = max(1, len(ms_tokens))

        if not ed_tokens or not ms_joined:
            aligned_lines.append(
                {
                    "line_no": line_no,
                    "draft_text": draft_txt,
                    "edition_candidate": "",
                    "similarity": 0.0,
                    "status": "no-edition-match",
                    "word_suggestions": [],
                }
            )
            continue

        # Search globally (so abridgments that jump chapters still align!) with a tiny locality bonus near cursor_hint
        best_score = -1.0
        best_span = (0, 0)
        win_sizes = sorted({max(1, n - 2), max(1, n - 1), n, n + 1, n + 2})
        # Fast prefilter using token skeleton overlap
        ms_set = {s for s in ms_skels if len(s) >= 2}

        for start in range(len(ed_tokens)):
            # Quick check: at least 1 shared skeleton or short edition
            if len(ed_tokens) > 80 and ms_set:
                probe_end = min(len(ed_tokens), start + n + 2)
                if not (ms_set & set(ed_skels[start:probe_end])):
                    continue
            for wlen in win_sizes:
                end = min(len(ed_tokens), start + wlen)
                if end <= start:
                    continue
                cand_joined = " ".join(s for s in ed_skels[start:end] if s)
                ratio = difflib.SequenceMatcher(None, ms_joined, cand_joined, autojunk=False).ratio()
                # Small monotonic tie-breaker favoring forward reading order
                if start >= cursor_hint and start - cursor_hint < 35:
                    ratio += 0.03
                if ratio > best_score:
                    best_score = ratio
                    best_span = (start, end)

        clean_score = min(1.0, max(0.0, best_score - (0.03 if best_span[0] >= cursor_hint and best_span[0] - cursor_hint < 35 else 0.0)))
        if clean_score < min_similarity:
            aligned_lines.append(
                {
                    "line_no": line_no,
                    "draft_text": draft_txt,
                    "edition_candidate": "",
                    "similarity": round(clean_score, 3),
                    "status": "ms-unique-or-abridgment-bridge",
                    "word_suggestions": [],
                }
            )
            continue

        matched_count += 1
        s0, s1 = best_span
        cursor_hint = s1
        ed_slice = ed_tokens[s0:s1]
        ed_slice_skels = ed_skels[s0:s1]

        # Word-level witness comparison (NEVER normalize plene/defective spelling to the edition!)
        matcher = difflib.SequenceMatcher(None, ms_skels, ed_slice_skels, autojunk=False)
        suggestions: List[Dict[str, Any]] = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                # Even when consonant skeletons match, EVERY plene/defective (כתיב מלא/חסר)
                # difference (e.g. אחתם vs אחותם, שלחה vs שלוחה, דיוי vs דיי) MUST become a review item!
                for ms_tok, ed_tok in zip(ms_tokens[i1:i2], ed_slice[j1:j2]):
                    ms_base = "".join(re.findall(r"[\u05D0-\u05EA]", ms_tok))
                    ed_base = "".join(re.findall(r"[\u05D0-\u05EA]", ed_tok))
                    if ms_base and ed_base and ms_base != ed_base:
                        suggestions.append(
                            {
                                "draft": ms_tok,
                                "edition_witness": ed_tok,
                                "kind": "plene_defective_orthography",
                                "requires_review_item": True,
                                "forbid_copy_from_edition": True,
                                "action": "הבדל כתיב מלא/חסר — אסור להעתיק אות מהנוסח המוכר כשהמנועים קוראים אחרת; יש להפוך לפריט ביקורת חזותי",
                            }
                        )
                continue
            ms_seg = " ".join(ms_tokens[i1:i2])
            ed_seg = " ".join(ed_slice[j1:j2])
            suggestions.append(
                {
                    "draft": ms_seg,
                    "edition_witness": ed_seg,
                    "kind": "consonant_or_lexical_variant",
                    "requires_review_item": True,
                    "forbid_copy_from_edition": True,
                    "action": "אמת כל אות בתמונה — אסור להעתיק אות מהמהדורה כשהמנועים קוראים אחרת; פריט ביקורת חובה",
                }
            )

        aligned_lines.append(
            {
                "line_no": line_no,
                "draft_text": draft_txt,
                "edition_candidate": " ".join(ed_slice),
                "edition_token_range": [s0, s1],
                "similarity": round(clean_score, 3),
                "status": "edition-witness-aligned",
                "word_suggestions": suggestions,
            }
        )

    return {
        "edition_was_arabic": edition_was_arabic,
        "edition_total_tokens": len(ed_tokens),
        "draft_line_count": len(draft_lines),
        "aligned_line_count": matched_count,
        "anti_normalization_guard": True,
        "scholarly_rule": "עד השוואה בלבד — אסור להעתיק אות מהנוסח המוכר כשהמנועים קוראים אחרת, וכל הבדל כתיב מלא/חסר (כגון אחותם/אחתם, שלוחה/שלחה, דיי/דיוי) הופך אוטומטית לפריט ביקורת חזותי.",
        "lines": aligned_lines,
    }


def render_alignment_md(report: Dict[str, Any]) -> str:
    md = [
        "# הצלבת טיוטת כתב יד מול מהדורה מדעית (עד השוואה בלבד — v3.5)",
        "",
        f"> **כלל ברזל:** {report['scholarly_rule']}",
        "",
        f"- **שפת קובץ המהדורה:** {'ערבית (תועתקה אוטומטית לערבית-יהודית)' if report['edition_was_arabic'] else 'עברית / ערבית-יהודית'}",
        f"- **שורות שאותרו מול המהדורה:** `{report['aligned_line_count']} / {report['draft_line_count']}`",
        "",
        "| שורה | דמיון | טיוטת כתב היד | הצעת עד-מהדורה (לבדיקת עין בלבד) | פערים לאימות בתמונה |",
        "| :---: | :---: | :--- | :--- | :--- |",
    ]
    for ln in report["lines"]:
        diffs = "; ".join(f"`{s['draft'] or '∅'}` מול מהדורה `{s['edition_witness'] or '∅'}`" for s in ln["word_suggestions"])
        md.append(
            f"| {ln['line_no']} | {ln['similarity']:.2f} | {ln['draft_text']} | {ln['edition_candidate'] or '*(ללא מקבילה / נוסח ייחודי)*'} | {diffs or 'תואם'} |"
        )
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Arabic-to-Judeo-Arabic Scientific Edition Transliterator & Witness Aligner (v3.5)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("transliterate", help="Transliterate an Arabic-script edition into Classical Judeo-Arabic Hebrew script.")
    p_tr.add_argument("--input", required=True, help="Path to Arabic-script edition text file.")
    p_tr.add_argument("--output", default="", help="Optional output file path (stdout if omitted).")
    p_tr.add_argument("--diacritics", action="store_true", help="Include Judeo-Arabic upper dots (U+05C4) on גׄ/כׄ/דׄ/תׄ/צׄ/טׄ.")
    p_tr.add_argument("--alif-maqsura", choices=["י", "א"], default="י", help="Render Arabic ى as י (default) or א.")

    p_al = sub.add_parser("align", help="Align a manuscript draft against a printed edition (Arabic or Hebrew script) as witness only.")
    p_al.add_argument("--draft", required=True, help="Path to *_htr_lines.json or numbered Vision draft (.md/.txt).")
    p_al.add_argument("--edition", required=True, help="Path to scientific edition text (Arabic or Hebrew script).")
    p_al.add_argument("--diacritics", action="store_true", help="Include Judeo-Arabic upper dots in transliterated edition witness.")
    p_al.add_argument("--min-similarity", type=float, default=0.42, help="Minimum consonant-skeleton similarity to propose a witness match.")
    p_al.add_argument("--format", choices=["md", "json"], default="md")
    p_al.add_argument("--output", default="", help="Optional output file path.")

    args = ap.parse_args()
    if args.cmd == "transliterate":
        raw = Path(args.input).read_text(encoding="utf-8-sig")
        conv = transliterate_arabic_to_judeo_arabic(raw, use_diacritics=args.diacritics, alif_maqsura=args.alif_maqsura)
        if args.output:
            Path(args.output).write_text(conv + "\n", encoding="utf-8")
            print(f"Transliterated Arabic edition -> {args.output}")
        else:
            sys.stdout.buffer.write((conv + "\n").encode("utf-8"))
        return

    draft_lines = _load_draft_lines(Path(args.draft))
    ed_text = Path(args.edition).read_text(encoding="utf-8-sig")
    report = align_draft_to_edition(
        draft_lines,
        ed_text,
        use_diacritics=args.diacritics,
        min_similarity=args.min_similarity,
    )
    out_txt = json.dumps(report, ensure_ascii=False, indent=2) if args.format == "json" else render_alignment_md(report)
    if args.output:
        Path(args.output).write_text(out_txt, encoding="utf-8")
        print(f"Wrote edition witness alignment -> {args.output}")
    else:
        sys.stdout.buffer.write(out_txt.encode("utf-8"))


if __name__ == "__main__":
    main()
