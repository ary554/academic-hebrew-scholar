#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paleographic Word Disambiguator (disambiguate_word.py — v3.5).
Generates paleographically plausible candidate readings for an uncertain word in difficult
Hebrew and Judeo-Arabic hands (Ashkenazi cursive, Italian cursive, Sephardi/Solitreo,
Maghrebi, Oriental/Karaite, Yemenite) using tradition-specific letter-confusion tables,
and ranks candidates against:
  1. The manuscript's own already-transcribed pages (--context-file / --context-dir),
  2. The bundled Medieval Judeo-Arabic lexicon (references/judeo_arabic_lexicon.json) with
     proclitic + definite-article stripping (ו/ב/כ/ל/פ + אל),
  3. An optional scientific edition file (--edition-file, Arabic or Hebrew script — Arabic
     editions such as Nemoy's Kitab al-Anwar are auto-transliterated via edition_witness.py),
  4. The bundled rabbinic/paleographic abbreviations dictionary (references/abbreviations.json),
  5. Optional MiDRASH-ERC/JABERT contextual language model (--use-jabert --context-line, CC-BY-4.0,
     LT4HALA 2026) for scoring Judeo-Arabic candidates in full sentence context (with automatic
     graceful fallback to the 272-entry lexicon when transformers/internet are unavailable),
  6. Optional Sefaria (Hebrew/Aramaic) or local Otzaria verification.

IMPORTANT SCHOLARLY RULE: Candidates returned by this tool are ONLY hypotheses to be
visually verified stroke-by-stroke against the manuscript image — never accepted from memory.

Pure Python 3 stdlib (transformers + torch optional for --use-jabert).

Usage:
    python disambiguate_word.py --pattern "ו[בכ]ת[דר]" --context-dir drafts/
    python disambiguate_word.py --word "ואלבתאב" --tradition oriental-karaite --language judeo-arabic
    python disambiguate_word.py --word "ואלבתאב" --tradition oriental-karaite --language judeo-arabic --use-jabert --context-line "קאל אלקרקסאני פי ואלבתאב אלאול"
    python disambiguate_word.py --word "אלקיאץ" --tradition oriental-karaite --language judeo-arabic --edition-file nemoy_excerpt.txt
"""

import argparse
import importlib.util
import itertools
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REFS_DIR = Path(__file__).resolve().parent.parent / "references"
DICT_PATH = REFS_DIR / "abbreviations.json"
JA_LEXICON_PATH = REFS_DIR / "judeo_arabic_lexicon.json"
JABERT_MODEL_ID = "MiDRASH-ERC/JABERT"

# Tradition-specific paleographic letter-confusion sets (graphically similar letters in that hand)
CONFUSION_GROUPS: Dict[str, List[str]] = {
    "ashkenazi":         ["בכ", "דר", "החת", "ויזן", "סם", "עצ", "גנ", "טמ", "פכ"],
    "ashkenazi-cursive": ["בכ", "דר", "החת", "ויזן", "סם", "עצ", "גנ", "טמ", "פכ", "אע", "לכ", "שמ"],
    "italian":           ["בכ", "דר", "החת", "ויזן", "סם", "גנ", "מע"],
    "italian-cursive":   ["בכ", "דר", "החת", "ויזן", "סםמ", "אע", "גנ", "עצ", "תט"],
    "sephardi":          ["בכ", "דר", "החת", "ויזן", "סם", "גז", "עצ"],
    "solitreo":          ["בכ", "דר", "החת", "ויזן", "שמ", "גז", "עצ", "אע", "טפ"],
    "maghrebi":          ["בכ", "דר", "החת", "ויזן", "גנ", "עצ", "טפ", "סם"],
    "oriental":          ["בכ", "דר", "החת", "ויזן", "גנ", "עצ", "סם", "טפ", "כפ", "תט"],
    "oriental-karaite":  ["בכ", "דר", "החת", "ויזן", "גנ", "עצ", "סם", "טפ", "אע", "כפ", "קפ", "דז", "תט", "ץס", "צס"],
    "karaite":           ["בכ", "דר", "החת", "ויזן", "גנ", "עצ", "סם", "טפ", "אע", "כפ", "קפ", "דז", "תט", "ץס", "צס"],
    "judeo-arabic":      ["בכ", "דר", "החת", "ויזן", "גנ", "עצ", "סם", "טפ", "אע", "כפ", "קפ", "דז", "תט", "ץס", "צס"],
    "yemenite":          ["בכ", "דר", "החת", "ויזן", "גנ", "סם", "עצ", "תט"],
    "yiddish-mashait":   ["בכ", "דר", "החת", "ויזן", "סם", "עצ", "טמ", "פכ"],
}

JA_TRADITIONS = {"oriental", "oriental-karaite", "karaite", "judeo-arabic", "maghrebi", "yemenite"}

HEB_WORD_RE = re.compile(r"[\u05D0-\u05EA\"״'׳]{2,}")
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
NIKUD_RE = re.compile(r"[\u0591-\u05C7]")
FINAL_TO_MEDIAL = str.maketrans({"ך": "כ", "ם": "מ", "ן": "נ", "ף": "פ", "ץ": "צ"})
MEDIAL_TO_FINAL = {"כ": "ך", "מ": "ם", "נ": "ן", "פ": "ף", "צ": "ץ"}


def _norm(w: str) -> str:
    w = NIKUD_RE.sub("", w)
    return w.replace("״", '"').replace("׳", "'")


def _apply_final_letter(w: str) -> str:
    if not w:
        return w
    body = w[:-1].translate(FINAL_TO_MEDIAL)
    last = MEDIAL_TO_FINAL.get(w[-1], w[-1])
    return body + last


def _confusion_map(tradition: str) -> Dict[str, Set[str]]:
    groups = CONFUSION_GROUPS.get(tradition.lower(), CONFUSION_GROUPS["ashkenazi"])
    cmap: Dict[str, Set[str]] = {}
    for grp in groups:
        for ch in grp:
            cmap.setdefault(ch, set()).update(grp)
    # Mirror final-letter confusions (e.g., ך<->כ, ץ<->ס/צ) cleanly
    for final_ch, med_ch in (("ך", "כ"), ("ם", "מ"), ("ן", "נ"), ("ף", "פ"), ("ץ", "צ")):
        if med_ch in cmap:
            cmap.setdefault(final_ch, set()).add(final_ch)
            for alt in list(cmap[med_ch]):
                cmap[final_ch].add(MEDIAL_TO_FINAL.get(alt, alt))
    return cmap


def expand_pattern(pattern: str, max_candidates: int = 400) -> List[str]:
    """Expands bracketed paleographic patterns like 'ו[בכ]ת[דר]' or '?' wildcards."""
    slots: List[List[str]] = []
    i = 0
    while i < len(pattern):
        if pattern[i] == "[":
            end = pattern.find("]", i + 1)
            if end == -1:
                raise ValueError(f"Unclosed '[' in pattern: {pattern}")
            opts = list(dict.fromkeys(pattern[i + 1 : end]))
            slots.append(opts)
            i = end + 1
        elif pattern[i] == "?":
            slots.append(list("אבגדהוזחטיכלמנסעפצקרשתךםןףץ"))
            i += 1
        else:
            slots.append([pattern[i]])
            i += 1
    out: List[str] = []
    for tup in itertools.product(*slots):
        out.append("".join(tup))
        if len(out) >= max_candidates:
            break
    return out


def generate_confusions(word: str, tradition: str, max_edits: int = 1, max_candidates: int = 400) -> List[Tuple[str, int]]:
    """Generates (candidate, edit_distance) pairs using only tradition-valid letter confusions."""
    cmap = _confusion_map(tradition)
    w = _norm(word.strip())
    results: Dict[str, int] = {w: 0}
    positions = [i for i, ch in enumerate(w) if ch in cmap]

    for k in range(1, max_edits + 1):
        for combo in itertools.combinations(positions, k):
            alt_lists = [[c for c in cmap[w[pos]] if c != w[pos]] for pos in combo]
            for repls in itertools.product(*alt_lists):
                chars = list(w)
                for pos, r in zip(combo, repls):
                    chars[pos] = r
                cand = _apply_final_letter("".join(chars))
                if cand not in results:
                    results[cand] = k
                    if len(results) >= max_candidates:
                        return list(results.items())
    return list(results.items())


def load_judeo_arabic_lexicon() -> Tuple[Dict[str, Dict[str, str]], List[str], str]:
    """Loads references/judeo_arabic_lexicon.json."""
    if not JA_LEXICON_PATH.exists():
        return {}, ["ו", "ב", "כ", "ל", "פ"], "אל"
    data = json.loads(JA_LEXICON_PATH.read_text(encoding="utf-8-sig"))
    meta = data.get("metadata") or {}
    proclitics = meta.get("proclitics") or ["ו", "ב", "כ", "ל", "פ"]
    article = meta.get("article") or "אל"
    raw_entries = data.get("entries") or {}
    entries: Dict[str, Dict[str, str]] = {}
    for k, v in raw_entries.items():
        nk = _norm(k)
        entries[nk] = v
        # Also index normalized final-letter form so lookups work regardless of final vs medial
        entries.setdefault(_apply_final_letter(nk), v)
    return entries, proclitics, article


def lookup_judeo_arabic(
    cand: str,
    ja_entries: Dict[str, Dict[str, str]],
    proclitics: List[str],
    article: str = "אל",
) -> Optional[str]:
    """
    Matches a candidate word against the Classical Judeo-Arabic lexicon, supporting:
      - Exact match (e.g., פי, מן, עלי, קיאס, כתאב),
      - Definite article stripping: אל + stem (e.g., אלכתאב -> כתאב),
      - Proclitic stripping: ו/ב/כ/ל/פ + stem (e.g., ופי -> פי, בקיאס -> קיאס),
      - Proclitic + article stripping: ו/ב/כ/ל/פ + אל + stem (e.g., ואלכתאב -> כתאב, באלקיאס -> קיאס),
      - Optional pronominal suffix stripping (ה/הא/הם/נא/ך) on stems >= 3 letters.
    """
    if not ja_entries:
        return None
    w = _norm(cand)

    def fmt(entry: Dict[str, str], prefix: str = "", stem: str = "", suffix: str = "") -> str:
        ar = entry.get("ar", "")
        he = entry.get("he", "")
        morph = ""
        if prefix or suffix:
            parts = [p for p in (prefix, stem, suffix) if p]
            morph = f" [{'+'.join(parts)}]"
        return f"ערבית-יהודית: {ar} ({he}){morph}"

    # 1. Exact match
    if w in ja_entries:
        return fmt(ja_entries[w])

    # 2. Strip proclitics + definite article (אל)
    prefix_splits: List[Tuple[str, str]] = []
    if w.startswith(article) and len(w) > len(article) + 1:
        prefix_splits.append((article, w[len(article):]))
    if len(w) >= 3 and w[0] in proclitics:
        rem = w[1:]
        prefix_splits.append((w[0], rem))
        if rem.startswith(article) and len(rem) > len(article) + 1:
            prefix_splits.append((w[0] + "+" + article, rem[len(article):]))
        # Double proclitic like וב / וכ / ול / פב
        if len(rem) >= 3 and rem[0] in proclitics:
            rem2 = rem[1:]
            prefix_splits.append((w[0] + "+" + rem[0], rem2))
            if rem2.startswith(article) and len(rem2) > len(article) + 1:
                prefix_splits.append((w[0] + "+" + rem[0] + "+" + article, rem2[len(article):]))

    for pref, stem in prefix_splits:
        if stem in ja_entries:
            return fmt(ja_entries[stem], prefix=pref, stem=stem)

    # 3. Pronominal suffixes on bare or prefixed stems (>= 3 letters)
    suffixes = ("המא", "הם", "הא", "נא", "ה", "ך")
    check_list = [("", w)] + prefix_splits
    for pref, base in check_list:
        for suf in suffixes:
            if base.endswith(suf) and len(base) - len(suf) >= 3:
                stem_raw = base[: -len(suf)]
                stem_fin = _apply_final_letter(stem_raw)
                if stem_fin in ja_entries:
                    return fmt(ja_entries[stem_fin], prefix=pref, stem=stem_fin, suffix=suf)
                if stem_raw in ja_entries:
                    return fmt(ja_entries[stem_raw], prefix=pref, stem=stem_raw, suffix=suf)

    return None


def build_context_vocab(paths: List[Path]) -> Counter:
    vocab: Counter = Counter()
    for p in paths:
        if p.is_dir():
            files = [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in (".md", ".txt", ".json")]
        elif p.is_file():
            files = [p]
        else:
            continue
        for f in files:
            try:
                txt = f.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                continue
            for m in HEB_WORD_RE.finditer(txt):
                vocab[_norm(m.group(0))] += 1
    return vocab


def build_edition_vocab(paths: List[Path]) -> Counter:
    """
    Loads one or more scientific edition files (Hebrew OR Arabic script).
    If Arabic script is detected (e.g., Nemoy's Kitab al-Anwar), auto-transliterates
    it to Judeo-Arabic Hebrew script via edition_witness.py.
    """
    vocab: Counter = Counter()
    if not paths:
        return vocab
    scripts_dir = Path(__file__).resolve().parent
    transliterator = None
    for p in paths:
        if not p.is_file():
            continue
        try:
            txt = p.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        if ARABIC_CHAR_RE.search(txt):
            if transliterator is None:
                if str(scripts_dir) not in sys.path:
                    sys.path.insert(0, str(scripts_dir))
                try:
                    import edition_witness as ew  # type: ignore
                    transliterator = ew.transliterate_arabic_to_judeo_arabic
                except Exception:
                    transliterator = None
            if transliterator is not None:
                txt = transliterator(txt, use_diacritics=False)
        for m in HEB_WORD_RE.finditer(txt):
            w = _apply_final_letter(_norm(m.group(0)))
            vocab[w] += 1
    return vocab


def lookup_sefaria_word(word: str, timeout: int = 8) -> Optional[str]:
    """Checks Sefaria's lexicon API (Jastrow/Klein/BDB/Even-Shoshan) for a real attested word."""
    url = "https://www.sefaria.org/api/words/" + urllib.parse.quote(word)
    req = urllib.request.Request(url, headers={"User-Agent": "academic-hebrew-scholar/3.5"})
    try:
        data = json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8"))
        if isinstance(data, list) and data:
            heads = []
            for item in data[:2]:
                hw = (item.get("headword") or "").strip()
                lex = (item.get("parent_lexicon") or "").strip()
                if hw:
                    heads.append(f"{hw} ({lex})" if lex else hw)
            return ", ".join(heads) if heads else "מתועד בספריא"
    except Exception:
        return None
    return None


def lookup_otzaria_book(words: List[str], book_filter: str) -> Dict[str, int]:
    """Counts occurrences of candidate words in local Otzaria books matching `book_filter`."""
    mcp_dir = Path(__file__).resolve().parents[3] / "mcp"
    if not (mcp_dir / "scholar_sources_mcp.py").exists():
        return {}
    sys.path.insert(0, str(mcp_dir))
    try:
        import scholar_sources_mcp as mcp  # type: ignore
        counts: Dict[str, int] = {}
        for w in words:
            res = mcp.otzaria_search_text(query=w, book_title_contains=book_filter, max_results=5)
            hits = res.get("results") or []
            if hits:
                counts[w] = len(hits)
        return counts
    except Exception:
        return {}
    finally:
        if str(mcp_dir) in sys.path:
            sys.path.remove(str(mcp_dir))


def _find_jabert_python() -> Optional[Path]:
    """
    Locates the isolated JABERT venv Python created by `setup_htr_linux.sh --with-jabert`
    or Google Colab Cell 1 (`/content/jabert_venv`), so regular `python3 disambiguate_word.py
    --use-jabert` works seamlessly without requiring users or agents to specify the venv path.
    """
    candidates: List[Path] = []
    env_dir = os.environ.get("JABERT_VENV_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir) / "bin" / "python3")
        candidates.append(Path(env_dir) / "bin" / "python")
        candidates.append(Path(env_dir) / "Scripts" / "python.exe")
    home_venv = Path.home() / ".cache" / "academic-hebrew-scholar" / "jabert_venv"
    candidates.extend(
        [
            home_venv / "bin" / "python3",
            home_venv / "bin" / "python",
            home_venv / "Scripts" / "python.exe",
            Path("/content/jabert_venv/bin/python3"),
            Path("/content/jabert_venv/bin/python"),
        ]
    )
    for cand in candidates:
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    return None


def _maybe_reexec_in_jabert_venv() -> None:
    """
    If `--use-jabert` was requested under a Python interpreter that lacks `transformers`/`torch`,
    transparently re-run this script inside the isolated `jabert_venv` when present.
    """
    if os.environ.get("_JABERT_VENV_REEXEC") == "1":
        return
    has_tf = importlib.util.find_spec("transformers") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    if has_tf and has_torch:
        return
    venv_py = _find_jabert_python()
    if venv_py is None:
        return
    try:
        if venv_py.resolve() == Path(sys.executable).resolve():
            return
    except OSError:
        pass
    env = dict(os.environ)
    env["_JABERT_VENV_REEXEC"] = "1"
    proc = subprocess.run([str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
    sys.exit(proc.returncode)


def score_candidates_with_jabert(
    context_line: str,
    candidates: List[str],
    target_word: str = "",
    model_id: str = JABERT_MODEL_ID,
    max_candidates: int = 25,
) -> Tuple[Dict[str, float], Optional[str]]:
    """
    Scores paleographic candidate readings inside a full Judeo-Arabic sentence context
    using MiDRASH-ERC/JABERT (CC-BY-4.0 Masked Language Model, LT4HALA 2026) via
    Salazar-style subword pseudo-log-likelihood (PLL).
    Gracefully falls back with an explanatory notice (returning empty dict) if
    `transformers`/`torch` are not installed or Hugging Face cannot be reached.
    """
    if not candidates:
        return {}, None
    try:
        import torch  # type: ignore
        from transformers import AutoModelForMaskedLM, AutoTokenizer  # type: ignore
    except ImportError:
        return (
            {},
            f"JABERT (`{model_id}`) לא מותקן בסביבה זו (`pip install transformers torch`) — חוזר אוטומטית למילון הערבית-היהודית המובנה (272 ערכים).",
        )

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForMaskedLM.from_pretrained(model_id)
        model.eval()
        mask_id = tokenizer.mask_token_id
        if mask_id is None:
            return {}, f"JABERT (`{model_id}`) missing mask_token_id — falling back to lexicon."

        line = (context_line or "").strip()
        placeholder = "__CAND_SLOT__"
        if "[MASK]" in line:
            template = line.replace("[MASK]", placeholder, 1)
        elif target_word and target_word in line:
            template = line.replace(target_word, placeholder, 1)
        elif line:
            template = f"{line} {placeholder}"
        else:
            template = placeholder

        prefix_txt, suffix_txt = template.split(placeholder, 1)
        pref_ids = tokenizer.encode(prefix_txt, add_special_tokens=False) if prefix_txt.strip() else []
        suff_ids = tokenizer.encode(suffix_txt, add_special_tokens=False) if suffix_txt.strip() else []
        cls_ids = [tokenizer.cls_token_id] if tokenizer.cls_token_id is not None else []
        sep_ids = [tokenizer.sep_token_id] if tokenizer.sep_token_id is not None else []

        scores: Dict[str, float] = {}
        with torch.no_grad():
            for cand in candidates[:max_candidates]:
                cand_ids = tokenizer.encode(cand, add_special_tokens=False)
                if not cand_ids:
                    continue
                full_ids = cls_ids + pref_ids + cand_ids + suff_ids + sep_ids
                start_idx = len(cls_ids) + len(pref_ids)
                log_prob_sum = 0.0
                for offset, tok_id in enumerate(cand_ids):
                    masked = list(full_ids)
                    masked[start_idx + offset] = mask_id
                    inp = torch.tensor([masked], dtype=torch.long)
                    logits = model(inp).logits[0, start_idx + offset]
                    log_probs = torch.log_softmax(logits, dim=-1)
                    log_prob_sum += float(log_probs[tok_id].item())
                # Exact Salazar joint pseudo-log-likelihood (PLL) sum across candidate subwords.
                # Unlike mean PLL, summing penalizes gibberish mutations that shatter into 4-5
                # tiny subwords instead of 1-2 valid Judeo-Arabic morphemes.
                scores[cand] = round(log_prob_sum, 4)
        return scores, None
    except Exception as exc:
        return (
            {},
            f"JABERT (`{model_id}`) לא זמין כעת ({exc.__class__.__name__}) — חוזר אוטומטית למילון הערבית-היהודית המובנה.",
        )


def rank_candidates(
    cands: List[Tuple[str, int]],
    *,
    vocab: Optional[Dict[str, int]] = None,
    edition_vocab: Optional[Dict[str, int]] = None,
    ja_entries: Optional[Dict[str, Any]] = None,
    ja_proclitics: Optional[List[str]] = None,
    ja_article: str = "אל",
    abbr_table: Optional[Dict[str, Any]] = None,
    sef_hits: Optional[Dict[str, str]] = None,
    otz_hits: Optional[Dict[str, int]] = None,
    otzaria_book: str = "",
    jabert_scores: Optional[Dict[str, float]] = None,
    use_ja: bool = False,
    use_sefaria: bool = False,
    htr_conf: Optional[float] = None,
    doubt_margin_threshold: float = 1.0,
) -> Dict[str, Any]:
    """
    Combines paleographic distance, optional HTR character confidence (`htr_conf` in 0..1),
    manuscript/edition attestation, Judeo-Arabic/Hebrew lexicon lookup, and JABERT contextual PLL.
    - Uses exact log-likelihood delta `(jb_pll - jb_max) * 3.0` (no min-max distortion) so a higher-PLL
      unattested candidate NEVER sorts below a lower-PLL candidate when JABERT is active.
    - Computes exact top-1 vs top-2 JABERT margin (`jabert_margin`) and flags `is_doubtful=True`
      whenever `jabert_margin < doubt_margin_threshold` (default 1.0).
    """
    vocab = vocab or {}
    edition_vocab = edition_vocab or {}
    ja_entries = ja_entries or {}
    ja_proclitics = ja_proclitics or []
    abbr_table = abbr_table or {}
    sef_hits = sef_hits or {}
    otz_hits = otz_hits or {}
    jabert_scores = jabert_scores or {}

    jb_max = max(jabert_scores.values()) if jabert_scores else 0.0
    sorted_plls = sorted(jabert_scores.values(), reverse=True)
    jabert_margin: Optional[float] = round(sorted_plls[0] - sorted_plls[1], 3) if len(sorted_plls) >= 2 else None
    is_doubtful = jabert_margin is not None and jabert_margin < doubt_margin_threshold

    # Principled edit-distance prior:
    # - When HTR character confidence is provided (0..1), weight staying on the HTR reading proportionally
    #   only above 0.50 (uncertain glyphs <=0.50 defer to JABERT + lexicon).
    # - When JABERT is active without explicit HTR confidence, use a tiny tie-breaker (0.05/edit) so
    #   higher-PLL candidates are NEVER inverted below lower-PLL ones.
    # - Without JABERT or HTR confidence, keep the classic 2.0/edit paleographic tie-breaker.
    if htr_conf is not None:
        clamped_conf = max(0.0, min(1.0, float(htr_conf)))
        edit_weight = max(0.05, (clamped_conf - 0.50) * 6.0)
    elif jabert_scores:
        edit_weight = 0.05
    else:
        edit_weight = 2.0

    rows: List[Dict[str, Any]] = []
    for cand, dist in cands:
        ms_freq = vocab.get(cand, 0)
        ed_freq = edition_vocab.get(_apply_final_letter(cand), 0)
        ja_info = lookup_judeo_arabic(cand, ja_entries, ja_proclitics, ja_article) if ja_entries else None
        abbr_hit = abbr_table.get(cand)
        if not abbr_hit and len(cand) > 2 and cand[0] in "והבכלמשד":
            abbr_hit = abbr_table.get(cand[1:])
        sef_info = sef_hits.get(cand)
        otz_cnt = otz_hits.get(cand, 0)
        jb_pll = jabert_scores.get(cand)

        ja_bonus = (18.0 if use_ja else 9.0) if ja_info else 0.0
        ed_bonus = min(ed_freq, 6) * 8.0
        jb_delta = (jb_pll - jb_max) if jb_pll is not None else None
        jb_component = (jb_delta * 3.0) if jb_delta is not None else 0.0
        lex_score = (
            ms_freq * 10.0
            + ja_bonus
            + ed_bonus
            + (12.0 if abbr_hit else 0.0)
            + (10.0 if sef_info else 0.0)
            + otz_cnt * 4.0
        )
        combined_score = round(lex_score + jb_component - dist * edit_weight, 3)

        if (
            ms_freq > 0
            or ed_freq > 0
            or ja_info
            or abbr_hit
            or sef_info
            or otz_cnt > 0
            or jb_pll is not None
            or (not use_sefaria and len(cands) <= 25)
        ):
            notes = []
            if ms_freq > 0:
                notes.append(f"מופיע {ms_freq}× בדפי כתה\"י")
            if ed_freq > 0:
                notes.append(f"עד מהדורה מדעית ({ed_freq}×)")
            if ja_info:
                notes.append(ja_info)
            if abbr_hit:
                notes.append("קיצור: " + " / ".join(abbr_hit.get("expansions", [])[:2]))
            if sef_info:
                notes.append(f"מילון ספריא: {sef_info}")
            if otz_cnt > 0:
                notes.append(f"אוצריא ({otzaria_book}): {otz_cnt}+ מופעים")
            rows.append(
                {
                    "candidate": cand,
                    "score": combined_score,
                    "dist": dist,
                    "jabert_pll": jb_pll,
                    "jabert_delta": round(jb_delta, 3) if jb_delta is not None else None,
                    "has_lexical_support": bool(ms_freq > 0 or ed_freq > 0 or ja_info or abbr_hit or sef_info or otz_cnt > 0),
                    "note": " ; ".join(notes) or "מועמד פלאוגרפי",
                }
            )

    rows.sort(
        key=lambda r: (
            -r["score"],
            -(r["jabert_pll"] if r["jabert_pll"] is not None else -1e9),
            r["dist"],
            r["candidate"],
        )
    )
    combined_margin: Optional[float] = (
        round(rows[0]["score"] - rows[1]["score"], 3) if len(rows) >= 2 else None
    )
    return {
        "ranked": rows,
        "jabert_margin": jabert_margin,
        "combined_margin": combined_margin,
        "is_doubtful": is_doubtful,
        "doubt_margin_threshold": doubt_margin_threshold,
        "edit_weight": round(edit_weight, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Paleographic confusion disambiguator for hard Hebrew & Judeo-Arabic scripts (v4.4).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pattern", help="Explicit paleographic pattern, e.g. 'ו[בכ]ת[דר]'.")
    g.add_argument("--word", help="Tentative word reading to expand via tradition confusion table.")
    ap.add_argument("--tradition", default="ashkenazi-cursive", choices=sorted(CONFUSION_GROUPS.keys()))
    ap.add_argument(
        "--language",
        default="auto",
        choices=["auto", "hebrew", "judeo-arabic"],
        help="Language mode: 'judeo-arabic' prioritizes Judeo-Arabic lexicon & proclitics; 'auto' enables it for Oriental/Karaite/Yemenite/Maghrebi traditions.",
    )
    ap.add_argument("--max-edits", type=int, default=1, help="Max letter confusions for --word (default 1).")
    ap.add_argument(
        "--htr-conf",
        type=float,
        default=None,
        help="Optional HTR character/word confidence (0.0-1.0) to balance original HTR reading against JABERT + lexicon.",
    )
    ap.add_argument("--context-file", action="append", default=[], help="Already-transcribed file(s) from the same manuscript.")
    ap.add_argument("--context-dir", action="append", default=[], help="Directory of already-transcribed pages.")
    ap.add_argument("--edition-file", action="append", default=[], help="Scientific edition file (Arabic or Hebrew script) used as comparative witness vocabulary.")
    ap.add_argument("--use-sefaria", action="store_true", help="Verify candidates against Sefaria lexicon (Hebrew/Aramaic only).")
    ap.add_argument("--otzaria-book", default="", help="Optional local Otzaria book title filter to verify candidates in rabbinic corpus.")
    ap.add_argument(
        "--use-jabert",
        action="store_true",
        help="Rerank Judeo-Arabic candidates in full sentence context using MiDRASH-ERC/JABERT (CC-BY-4.0); falls back cleanly to bundled lexicon if unavailable.",
    )
    ap.add_argument(
        "--context-line",
        default="",
        help="Full Judeo-Arabic/Hebrew line containing the uncertain word (or '[MASK]') for JABERT contextual scoring.",
    )
    ap.add_argument("--jabert-model", default=JABERT_MODEL_ID, help="Hugging Face model ID or local path for JABERT (default: MiDRASH-ERC/JABERT).")
    ap.add_argument("--top", type=int, default=15, help="Max ranked candidates to show.")
    args = ap.parse_args()

    if args.use_jabert:
        _maybe_reexec_in_jabert_venv()

    use_ja = (args.language == "judeo-arabic") or (
        args.language == "auto" and args.tradition.lower() in JA_TRADITIONS
    )
    abbr_table = json.loads(DICT_PATH.read_text(encoding="utf-8-sig")) if DICT_PATH.exists() else {}
    ja_entries, ja_proclitics, ja_article = load_judeo_arabic_lexicon() if (use_ja or args.language == "auto") else ({}, [], "אל")

    ctx_paths = [Path(p) for p in (args.context_file + args.context_dir)]
    vocab = build_context_vocab(ctx_paths)
    edition_vocab = build_edition_vocab([Path(p) for p in args.edition_file])

    if args.pattern:
        cands = [(c, 0) for c in expand_pattern(args.pattern)]
    else:
        cands = generate_confusions(args.word, args.tradition, args.max_edits)

    # Optional fast parallel Sefaria lexicon check (up to 40 candidates; skipped if strictly judeo-arabic unless explicitly requested)
    sef_hits: Dict[str, str] = {}
    if args.use_sefaria and cands:
        probe = [c for c, _ in cands[:40]]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for w, hit in zip(probe, pool.map(lookup_sefaria_word, probe)):
                if hit:
                    sef_hits[w] = hit

    # Optional local Otzaria verification against a focused book/corpus
    otz_hits: Dict[str, int] = {}
    if args.otzaria_book and cands:
        probe = [c for c, _ in cands[:25]]
        otz_hits = lookup_otzaria_book(probe, args.otzaria_book)

    # Optional MiDRASH-ERC/JABERT contextual MLM reranking (graceful fallback to lexicon if offline)
    jabert_scores: Dict[str, float] = {}
    jabert_notice: Optional[str] = None
    if args.use_jabert and cands:
        probe = [c for c, _ in cands[:25]]
        jabert_scores, jabert_notice = score_candidates_with_jabert(
            context_line=args.context_line,
            candidates=probe,
            target_word=args.word or "",
            model_id=args.jabert_model,
        )

    ranking = rank_candidates(
        cands,
        vocab=vocab,
        edition_vocab=edition_vocab,
        ja_entries=ja_entries,
        ja_proclitics=ja_proclitics,
        ja_article=ja_article,
        abbr_table=abbr_table,
        sef_hits=sef_hits,
        otz_hits=otz_hits,
        otzaria_book=args.otzaria_book,
        jabert_scores=jabert_scores,
        use_ja=use_ja,
        use_sefaria=args.use_sefaria,
        htr_conf=args.htr_conf,
    )
    scored = ranking["ranked"]
    jb_margin = ranking["jabert_margin"]
    is_doubtful = ranking["is_doubtful"]

    lang_label = "ערבית-יהודית" if use_ja else ("עברית/ארמית" if args.language == "hebrew" else "אוטומטי")
    out = [
        f"# הצעות פתיחת עמימות פלאוגרפית (`{args.pattern or args.word}`, מסורת: `{args.tradition}`, שפה: `{lang_label}`)",
        "",
        "> **חובת אימות ויזואלי:** מועמדים אלה הם השערות לבדיקה בלבד — יש לאמת כל אות מול תקריב `--word-quad` בתמונה.",
    ]
    if args.htr_conf is not None:
        out.append(f"> **ביטחון HTR משוקלל:** `{args.htr_conf:.2f}` (קנס חילוף: `{ranking['edit_weight']:.2f}` לאות).")
    if jabert_notice:
        out.append(f"> **הערת JABERT:** {jabert_notice}")
    elif jabert_scores:
        margin_str = f" | הפרש בין #1 ל-#2: `Δ = {jb_margin:.2f}`" if jb_margin is not None else ""
        out.append(f"> **דירוג הקשרי פעיל:** `MiDRASH-ERC/JABERT` (CC-BY-4.0, joint PLL) דירג `{len(jabert_scores)}` מועמדים{margin_str}.")
        if is_doubtful:
            out.append(
                f"> **⚠️ סטטוס: מפוקפק [?]** — הפרש JABERT בין המועמד הראשון לשני קטן מ-1.0 (`Δ = {jb_margin:.2f}`); יש להסתמך על תקריב האותיות (`--word-quad`) ועל המילון/מהדורה."
            )
    out.extend(
        [
            "",
            "| מועמד | ציון משולב | JABERT PLL (Δ) | מרחק חילוף | תיעוד / הקשר |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ]
    )
    for idx, row in enumerate(scored[: args.top]):
        cand_label = f"`{row['candidate']}`" + (" [?]" if (idx == 0 and is_doubtful and not row["has_lexical_support"]) else "")
        if row["jabert_pll"] is not None:
            pll_str = f"{row['jabert_pll']:.2f} ({row['jabert_delta']:+.2f})"
        else:
            pll_str = "—"
        out.append(f"| {cand_label} | {row['score']:.2f} | {pll_str} | {row['dist']} | {row['note']} |")
    if not scored:
        tip = "הוסף `--edition-file` למהדורה מדעית או `--max-edits 2`" if use_ja else "בדוק ב-`otzaria_search_text` או הוסף `--max-edits 2`"
        out.append(f"| *(אין התאמה במילון/בהקשר המקומי)* | — | — | — | {tip} |")
    sys.stdout.buffer.write(("\n".join(out) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
