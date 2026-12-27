#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Iterative Visual Scribe Anchor & Character-Level Confusion-Pair Builder (scribe_anchor.py, v3.3).
Built directly on `sefer-issur-ve-heter` (`4c7d9bc`) with full CLI backward compatibility.

v3.3 upgrades:
  - Preserves 100% of existing line-anchor commands (`add`, `refine`, `prune`, `status`).
  - Adds `add-glyph` & `build-pairs`: stores cropped 100%-certain single-letter specimens
    for confusing letter groups (`ב/כ`, `ד/ר`, `ה/ח/ת`, `ו/י/ז/ן`, `ע/צ`, `ס/ם`, `א/ע`, `ש/מ`)
    and compiles a side-by-side `confusion_pairs.png` + `confusion_pairs.md` visual key
    for direct stroke-by-stroke verification alongside `word_quad_3x.png`!

Pure Python 3 + Pillow (glyph metadata & Markdown work even without Pillow; PNG rendering uses Pillow).
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore

ALL_HEB_LETTERS = list("אבגדהוזחטיכלמנסעפצקרשתךםןףץ")
HEB_SET = set(ALL_HEB_LETTERS)
STATE_FILE = "scribe_anchor.json"

DEFAULT_CONFUSION_PAIRS: Dict[str, List[str]] = {
    "ב/כ": ["ב", "כ"],
    "ד/ר": ["ד", "ר"],
    "ה/ח/ת": ["ה", "ח", "ת"],
    "ו/י/ז/ן": ["ו", "י", "ז", "ן"],
    "ע/צ": ["ע", "צ"],
    "ס/ם": ["ס", "ם"],
    "א/ע": ["א", "ע"],
    "ש/מ": ["ש", "מ"],
}


def _letters_in(text: str) -> Set[str]:
    return {ch for ch in text if ch in HEB_SET}


def _infer_group(letter: str) -> str:
    for grp, members in DEFAULT_CONFUSION_PAIRS.items():
        if letter in members:
            return grp
    return "אחר"


def _load_state(anchor_dir: Path) -> Dict[str, Any]:
    p = anchor_dir / STATE_FILE
    if not p.exists():
        return {"scribe_name": "", "tradition": "", "specimens": [], "active_ids": [], "glyphs": []}
    st = json.loads(p.read_text(encoding="utf-8-sig"))
    st.setdefault("glyphs", [])
    return st


def _save_state(anchor_dir: Path, state: Dict[str, Any]) -> None:
    anchor_dir.mkdir(parents=True, exist_ok=True)
    (anchor_dir / STATE_FILE).write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _greedy_select(specimens: List[Dict[str, Any]], max_lines: int) -> List[Dict[str, Any]]:
    remaining = list(specimens)
    chosen: List[Dict[str, Any]] = []
    covered: Set[str] = set()
    while remaining and len(chosen) < max_lines:
        def _score(sp: Dict[str, Any]):
            letters = _letters_in(sp["text"])
            new_letters = len(letters - covered)
            vpass = int(sp.get("verified_pass", 1))
            return (new_letters, vpass, len(letters))

        best = max(remaining, key=_score)
        chosen.append(best)
        covered |= _letters_in(best["text"])
        remaining.remove(best)
    return chosen


def render_confusion_pairs(anchor_dir: Path, state: Dict[str, Any]) -> Dict[str, Any]:
    glyphs: List[Dict[str, Any]] = state.get("glyphs") or []
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for g in glyphs:
        grouped.setdefault(g.get("group") or _infer_group(g["letter"]), []).append(g)

    md = [
        f"# לוח זוגות אותיות מבלבלות — {state.get('scribe_name') or anchor_dir.name}",
        "",
        f"- **מסורת כתב:** {state.get('tradition') or 'לא צוין'}",
        f"- **סך דגימות אות ודאיות:** {len(glyphs)}",
        "",
        "| קבוצת בלבול | אות | מילת עוגן | דף/שורה | סבב | הערה פלאוגרפית |",
        "| :---: | :---: | :--- | :--- | :---: | :--- |",
    ]
    for grp, items in grouped.items():
        for g in items:
            md.append(
                f"| `{grp}` | **{g['letter']}** | {g['anchor_word']} | `{g['folio']}:L{g['line']}` | {g.get('verified_pass', 1)} | {g.get('notes', '')} |"
            )
    (anchor_dir / "confusion_pairs.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    png_built = False
    if Image is not None and glyphs:
        cell_w, cell_h = 110, 118
        pad = 12
        rows_data = list(grouped.items())
        max_cols = max(len(v) for _, v in rows_data)
        canvas_w = max(560, 140 + max_cols * (cell_w + pad) + pad)
        canvas_h = 44 + len(rows_data) * (cell_h + pad) + pad
        canvas = Image.new("RGB", (canvas_w, canvas_h), (249, 247, 242))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, canvas_w, 36], fill=(28, 34, 46))
        draw.text(
            (12, 10),
            f"CONFUSION PAIRS ({state.get('tradition') or 'Hebrew MS'}) | {len(glyphs)} verified letter crops",
            fill=(255, 255, 255),
        )
        y = 44
        for grp, items in rows_data:
            draw.rectangle([pad, y, 126, y + cell_h], fill=(235, 230, 220))
            draw.text((pad + 10, y + 48), f"Group: {grp}", fill=(28, 25, 23))
            x = 138
            for g in items:
                draw.rectangle([x, y, x + cell_w, y + cell_h], outline=(210, 202, 190), fill=(255, 255, 255))
                img_p = anchor_dir / g["stored_image"]
                if img_p.exists():
                    im = Image.open(img_p).convert("RGB")
                    im.thumbnail((cell_w - 14, 72), Image.Resampling.LANCZOS)
                    canvas.paste(im, (x + (cell_w - im.width) // 2, y + 8))
                draw.text((x + 8, y + 86), f"{g['folio']}:L{g['line']} (p{g.get('verified_pass', 1)})", fill=(87, 83, 78))
                x += cell_w + pad
            y += cell_h + pad
        canvas.save(anchor_dir / "confusion_pairs.png")
        png_built = True

    return {"glyphs": len(glyphs), "groups": len(grouped), "png_built": png_built}


def render_anchor(anchor_dir: Path, state: Dict[str, Any], max_lines: int) -> Dict[str, Any]:
    specimens = state.get("specimens") or []
    active = _greedy_select(specimens, max_lines)
    state["active_ids"] = [s["id"] for s in active]
    _save_state(anchor_dir, state)

    covered: Set[str] = set()
    for s in active:
        covered |= _letters_in(s["text"])
    missing = [ch for ch in ALL_HEB_LETTERS if ch not in covered]

    if Image is not None and active:
        loaded = []
        max_w = 0
        for s in active:
            img_p = anchor_dir / s["stored_image"]
            if not img_p.exists():
                continue
            im = Image.open(img_p).convert("RGB")
            if im.width > 1400:
                sc = 1400.0 / im.width
                im = im.resize((1400, max(24, int(im.height * sc))), Image.Resampling.LANCZOS)
            max_w = max(max_w, im.width)
            loaded.append((s, im))
        if loaded:
            pad = 10
            hdr_h = 26
            top_banner = 34
            total_h = top_banner + pad + sum(hdr_h + im.height + pad for _, im in loaded)
            canvas_w = max(600, max_w + pad * 2)
            canvas = Image.new("RGB", (canvas_w, total_h), (248, 248, 246))
            draw = ImageDraw.Draw(canvas)
            draw.rectangle([0, 0, canvas_w, top_banner], fill=(30, 35, 45))
            banner_txt = (
                f"SCRIBE ANCHOR ({state.get('tradition') or 'Hebrew MS'}) | "
                f"{len(loaded)} verified lines | Alphabet: {len(covered)}/{len(ALL_HEB_LETTERS)}"
            )
            draw.text((12, 9), banner_txt, fill=(255, 255, 255))
            y = top_banner + pad
            for idx, (s, im) in enumerate(loaded, start=1):
                draw.rectangle([pad, y, canvas_w - pad, y + hdr_h], fill=(230, 234, 240))
                lbl = f"#{idx}  [{s['id']}]  pass={s.get('verified_pass', 1)}  (see scribe_anchor.md #{idx} for verified text)"
                draw.text((pad + 8, y + 6), lbl, fill=(20, 30, 50))
                y += hdr_h
                canvas.paste(im, (pad, y))
                y += im.height + pad
            canvas.save(anchor_dir / "scribe_anchor.png")

    md = [
        f"# עוגן סופר ויזואלי — {state.get('scribe_name') or anchor_dir.name}",
        "",
        f"- **מסורת כתב:** {state.get('tradition') or 'לא צוין'}",
        f"- **שורות פעילות בעוגן:** {len(active)} (מתוך {len(specimens)} שורות מאומתות במאגר)",
        f"- **דגימות אותיות מבלבלות (`confusion_pairs`):** {len(state.get('glyphs') or [])}",
        f"- **כיסוי אלפבית עברי:** {len(covered)}/{len(ALL_HEB_LETTERS)} אותיות",
        f"- **אותיות שעדיין חסרות בעוגן:** {' '.join(missing) if missing else 'כיסוי מלא (27/27)!'}",
        "",
        "> **הוראת עבודה:** טען את `scribe_anchor.png` ואת `confusion_pairs.png` לפני פענוח דף חדש של אותו סופר.",
        "",
        "| # | מזהה (דף/שורה) | סבב אימות | תעתוק מאומת (100% ודאות) |",
        "| :---: | :--- | :---: | :--- |",
    ]
    for idx, s in enumerate(active, start=1):
        md.append(f"| {idx} | `{s['id']}` | {s.get('verified_pass', 1)} | {s['text']} |")
    (anchor_dir / "scribe_anchor.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"active": len(active), "total": len(specimens), "covered": len(covered), "missing": missing}


def main() -> None:
    ap = argparse.ArgumentParser(description="Iterative Visual Scribe Anchor & Confusion-Pair Builder (v3.3).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add", help="Add a 100%%-certain line specimen and refresh anchor.")
    p_add.add_argument("--dir", required=True, help="Anchor directory.")
    p_add.add_argument("--image", required=True, help="Path to cropped line PNG.")
    p_add.add_argument("--text", required=True, help="100%%-certain verified transcription (no [?] or [...]).")
    p_add.add_argument("--folio", required=True)
    p_add.add_argument("--line", type=int, required=True)
    p_add.add_argument("--verified-pass", type=int, default=1)
    p_add.add_argument("--tradition", default="")
    p_add.add_argument("--scribe-name", default="")
    p_add.add_argument("--max-lines", type=int, default=6)

    p_gl = sub.add_parser("add-glyph", help="Add a 100%%-certain cropped single-letter specimen for confusion-pair comparison.")
    p_gl.add_argument("--dir", required=True, help="Anchor directory.")
    p_gl.add_argument("--image", required=True, help="Path to cropped single-letter PNG.")
    p_gl.add_argument("--letter", required=True, help="Single Hebrew letter (e.g. ב, כ, ד, ר).")
    p_gl.add_argument("--anchor-word", required=True, help="Confirmed anchor word containing this letter.")
    p_gl.add_argument("--folio", required=True)
    p_gl.add_argument("--line", type=int, required=True)
    p_gl.add_argument("--group", default="", help="Optional confusion group (e.g. 'ב/כ', 'ד/ר'). Auto-inferred if omitted.")
    p_gl.add_argument("--verified-pass", type=int, default=1)
    p_gl.add_argument("--notes", default="")

    p_bp = sub.add_parser("build-pairs", help="Render confusion_pairs.png and confusion_pairs.md from saved glyph crops.")
    p_bp.add_argument("--dir", required=True)

    p_ref = sub.add_parser("refine", help="Re-select optimal 100%%-certain lines maximizing alphabet coverage.")
    p_ref.add_argument("--dir", required=True)
    p_ref.add_argument("--max-lines", type=int, default=6)

    p_pr = sub.add_parser("prune", help="Remove an earlier specimen by id (e.g. '1r:L4').")
    p_pr.add_argument("--dir", required=True)
    p_pr.add_argument("--id", required=True)
    p_pr.add_argument("--max-lines", type=int, default=6)

    p_st = sub.add_parser("status", help="Show anchor coverage, specimens, and glyph pairs.")
    p_st.add_argument("--dir", required=True)

    args = ap.parse_args()
    anchor_dir = Path(args.dir)
    state = _load_state(anchor_dir)

    if args.cmd == "add":
        txt = args.text.strip()
        if "[?]" in txt or "[...]" in txt:
            print("ERROR: Scribe anchor only accepts 100%-certain lines (remove [?] / [...] lines).", file=sys.stderr)
            sys.exit(1)
        src_img = Path(args.image)
        if not src_img.exists():
            print(f"ERROR: Line image not found: {src_img}", file=sys.stderr)
            sys.exit(1)
        if args.tradition:
            state["tradition"] = args.tradition
        if args.scribe_name:
            state["scribe_name"] = args.scribe_name
        spec_dir = anchor_dir / "specimens"
        spec_dir.mkdir(parents=True, exist_ok=True)
        sid = f"{args.folio}:L{args.line}"
        stored_rel = f"specimens/{args.folio.replace('/', '_')}_L{args.line:03d}.png"
        shutil.copy2(src_img, anchor_dir / stored_rel)
        state["specimens"] = [s for s in state["specimens"] if s["id"] != sid]
        state["specimens"].append(
            {
                "id": sid,
                "folio": args.folio,
                "line": args.line,
                "text": txt,
                "stored_image": stored_rel,
                "verified_pass": args.verified_pass,
            }
        )
        stats = render_anchor(anchor_dir, state, args.max_lines)
        print(f"Updated anchor ({sid}): active={stats['active']}/{stats['total']}, alphabet={stats['covered']}/27")
    elif args.cmd == "add-glyph":
        letter = args.letter.strip()
        if letter not in HEB_SET:
            print(f"ERROR: '{letter}' is not a valid single Hebrew letter.", file=sys.stderr)
            sys.exit(1)
        src_img = Path(args.image)
        if not src_img.exists():
            print(f"ERROR: Glyph image not found: {src_img}", file=sys.stderr)
            sys.exit(1)
        g_dir = anchor_dir / "glyphs"
        g_dir.mkdir(parents=True, exist_ok=True)
        gid = f"{args.folio}:L{args.line}:{ord(letter):x}"
        stored_rel = f"glyphs/{args.folio.replace('/', '_')}_L{args.line:03d}_{ord(letter):x}.png"
        shutil.copy2(src_img, anchor_dir / stored_rel)
        grp = args.group.strip() or _infer_group(letter)
        state["glyphs"] = [g for g in state["glyphs"] if g["id"] != gid]
        state["glyphs"].append(
            {
                "id": gid,
                "letter": letter,
                "group": grp,
                "anchor_word": args.anchor_word.strip(),
                "folio": args.folio,
                "line": args.line,
                "verified_pass": args.verified_pass,
                "notes": args.notes.strip(),
                "stored_image": stored_rel,
            }
        )
        _save_state(anchor_dir, state)
        pstats = render_confusion_pairs(anchor_dir, state)
        print(f"Added glyph '{letter}' ({grp}) from '{args.anchor_word}': total_glyphs={pstats['glyphs']}, groups={pstats['groups']}")
    elif args.cmd == "build-pairs":
        pstats = render_confusion_pairs(anchor_dir, state)
        print(f"Built confusion_pairs: glyphs={pstats['glyphs']}, groups={pstats['groups']}, png={pstats['png_built']}")
    elif args.cmd == "refine":
        stats = render_anchor(anchor_dir, state, args.max_lines)
        print(f"Refined anchor: active={stats['active']}/{stats['total']}, alphabet={stats['covered']}/27")
    elif args.cmd == "prune":
        before = len(state["specimens"])
        state["specimens"] = [s for s in state["specimens"] if s["id"] != args.id]
        if len(state["specimens"]) == before:
            print(f"Specimen not found: {args.id}", file=sys.stderr)
            sys.exit(1)
        stats = render_anchor(anchor_dir, state, args.max_lines)
        print(f"Pruned {args.id}: active={stats['active']}/{stats['total']}, alphabet={stats['covered']}/27")
    elif args.cmd == "status":
        active_ids = set(state.get("active_ids") or [])
        covered: Set[str] = set()
        for s in state.get("specimens") or []:
            if s["id"] in active_ids:
                covered |= _letters_in(s["text"])
        missing = [ch for ch in ALL_HEB_LETTERS if ch not in covered]
        print(f"Scribe: {state.get('scribe_name') or anchor_dir.name} ({state.get('tradition') or 'unspecified'})")
        print(f"Specimens: {len(state.get('specimens') or [])} total, {len(active_ids)} active | Glyphs: {len(state.get('glyphs') or [])}")
        print(f"Alphabet coverage: {len(covered)}/27 | Missing: {' '.join(missing) if missing else 'NONE'}")


if __name__ == "__main__":
    main()
