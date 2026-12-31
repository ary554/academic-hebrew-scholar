#!/usr/bin/env python3
"""
Memory-safe Stage 2 Kraken 7.3 runner + 3-line context crop generator.

Generates lightweight JSON files (ZERO raw images stored in git) under:
  benchmarks/engine_predictions/<folio_id>.json

Architecture (safe for 4 GB RAM CPU machines):
  - Downloads master images to `/tmp/v51_masters/` (outside git).
  - Pass 1: Loads `BiblIA_main_seg` ONCE, segments all folios at `max_seg_width=1000`
            (scaling line boxes cleanly back to exact master pixel coordinates),
            then frees the segmentation model.
  - Pass 2: Loads ONE recognition model at a time (`MiDRASH_Gen_01`,
            `rediscover_codex_biblia_ft`, `BiblIA_01`), automatically applying
            `kraken.binarization.nlbin` for binary (`one_channel_mode == '1'`)
            models, runs `rpred.rpred` across all folios, then frees the model.
  - Pass 3: Aligns segmented lines column-by-column to `draft_agent_gt` via
            order-preserving DP similarity, computes 3-line context crop boxes
            (line above + target line + line below), and builds IIIF region URLs
            for IIIF folios.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image, ImageOps
from kraken import binarization, blla, rpred
from kraken.containers import BaselineLine, Segmentation
from kraken.lib import models as kraken_models
from kraken.lib import vgsl

Image.MAX_IMAGE_PIXELS = None
torch.set_num_threads(int(os.environ.get("HTR_TORCH_THREADS", "2")))

DEFAULT_MANIFEST = Path(".agents/skills/manuscripts-genizah/references/clean_eval_manifest.json")
DEFAULT_MODELS_DIR = Path.home() / ".cache" / "academic-hebrew-scholar" / "htr_models"
DEFAULT_CACHE_DIR = Path("/tmp/v51_masters")
DEFAULT_OUT_DIR = Path("benchmarks/engine_predictions")

RECOG_MODELS = [
    ("MiDRASH_Gen_01", "MiDRASH_Gen_01.mlmodel"),
    ("rediscover_codex_biblia_ft", "hebrew_codex_biblia_ft.mlmodel"),
    ("BiblIA_01", "BiblIA_01.mlmodel"),
]
SEG_MODEL_FILE = "BiblIAlong02_se3_2_tl.mlmodel"

FINAL_MAP = str.maketrans("ךםןףץ", "כמנפצ")
HEB_RE = re.compile(r"[א-ת]+")


def normalize_letters(text: str) -> str:
    """Strip niqqud/cantillation/punctuation and fold final letters for robust alignment."""
    t = unicodedata.normalize("NFKD", text or "")
    t = "".join(ch for ch in t if not ("\u0591" <= ch <= "\u05C7"))
    t = t.translate(FINAL_MAP)
    return "".join(HEB_RE.findall(t))


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def char_similarity(a: str, b: str) -> float:
    na = normalize_letters(a)
    nb = normalize_letters(b)
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    d = levenshtein(na, nb)
    return max(0.0, 1.0 - d / max(len(na), len(nb)))


def download_master(url: str, dest: Path, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 10_000:
        return dest
    tmp = dest.with_suffix(".tmp")
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; academic-hebrew-scholar/5.1)",
            "Accept": "image/jpeg,image/*,*/*",
        },
    )
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if len(data) < 5_000:
                raise RuntimeError(f"Master image too small ({len(data)} bytes)")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return dest
        except Exception as exc:
            if attempt == 3:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            time.sleep(2 * attempt)
    return dest


def _scale_pts(pts: Sequence[Sequence[float]], sx: float, sy: float) -> List[List[int]]:
    return [[int(round(p[0] * sx)), int(round(p[1] * sy))] for p in pts]


def _bbox_from_line_dict(ln: Dict[str, Any], img_w: int, img_h: int) -> List[int]:
    pts = ln.get("boundary") or ln.get("baseline") or []
    if not pts:
        return [0, 0, img_w, min(100, img_h)]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1 = max(0, min(img_w - 1, int(round(min(xs)))))
    y1 = max(0, min(img_h - 1, int(round(min(ys)))))
    x2 = max(x1 + 1, min(img_w, int(round(max(xs)))))
    y2 = max(y1 + 1, min(img_h, int(round(max(ys)))))
    if y2 - y1 < 20:
        pad_y = max(35, int(round(img_h * 0.008)))
        y1 = max(0, y1 - pad_y)
        y2 = min(img_h, y2 + pad_y)
    return [x1, y1, x2, y2]


def _build_scaled_segmentation(
    seg_lines_master: List[Dict[str, Any]],
    orig_w: int,
    orig_h: int,
    run_w: int,
    run_h: int,
) -> Segmentation:
    sx = run_w / float(orig_w)
    sy = run_h / float(orig_h)
    bl_lines: List[BaselineLine] = []
    for idx, ln in enumerate(seg_lines_master):
        bl = [tuple(p) for p in _scale_pts(ln["baseline"], sx, sy)]
        bd = [tuple(p) for p in _scale_pts(ln["boundary"], sx, sy)] if ln.get("boundary") else None
        bl_lines.append(
            BaselineLine(
                id=f"line_{idx}",
                baseline=bl,
                boundary=bd,
            )
        )
    return Segmentation(
        type="baselines",
        imagename="folio",
        text_direction="horizontal-rl",
        script_detection=False,
        lines=bl_lines,
    )


def assign_columns_rtl(
    seg_records: List[Dict[str, Any]],
    num_cols: int,
    img_w: int,
) -> Dict[int, List[Dict[str, Any]]]:
    if num_cols <= 1 or not seg_records:
        return {1: sorted(seg_records, key=lambda r: r["cy"])}

    xs = sorted(r["cx"] for r in seg_records if r["w"] >= img_w * 0.04)
    if len(xs) < num_cols:
        xs = sorted(r["cx"] for r in seg_records)
    if not xs:
        return {c: [] for c in range(1, num_cols + 1)}

    lo, hi = xs[0], xs[-1]
    centroids = [hi - (hi - lo) * (i + 0.5) / num_cols for i in range(num_cols)]

    for _ in range(15):
        buckets: List[List[float]] = [[] for _ in range(num_cols)]
        for x in xs:
            k = min(range(num_cols), key=lambda idx: abs(x - centroids[idx]))
            buckets[k].append(x)
        new_centroids = [
            (sum(buckets[idx]) / len(buckets[idx])) if buckets[idx] else centroids[idx]
            for idx in range(num_cols)
        ]
        if all(abs(a - b) < 1.0 for a, b in zip(centroids, new_centroids)):
            break
        centroids = sorted(new_centroids, reverse=True)

    centroids = sorted(centroids, reverse=True)
    col_map: Dict[int, List[Dict[str, Any]]] = {c: [] for c in range(1, num_cols + 1)}
    for r in seg_records:
        k = min(range(num_cols), key=lambda idx: abs(r["cx"] - centroids[idx]))
        col_map[k + 1].append(r)
    for c in col_map:
        col_map[c].sort(key=lambda r: r["cy"])
    return col_map


def best_sim_to_gt(gt_text: str, seg_rec: Dict[str, Any]) -> float:
    return max(
        (char_similarity(gt_text, cand) for cand in seg_rec["candidates"].values()),
        default=0.0,
    )


def align_monotone_dp(
    gt_lines: List[Dict[str, Any]],
    seg_lines: List[Dict[str, Any]],
    min_sim: float = 0.16,
) -> List[Tuple[Optional[Dict[str, Any]], float]]:
    m = len(gt_lines)
    n = len(seg_lines)
    if m == 0:
        return []
    if n == 0:
        return [(None, 0.0) for _ in range(m)]

    sim_mat = [
        [best_sim_to_gt(str(gt_lines[i].get("gt_text") or ""), seg_lines[j]) for j in range(n)]
        for i in range(m)
    ]

    skip_seg_pen = 0.02
    skip_gt_pen = 0.12

    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    bt = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = dp[i - 1][0] - skip_gt_pen
        bt[i][0] = 2
    for j in range(1, n + 1):
        dp[0][j] = dp[0][j - 1] - skip_seg_pen
        bt[0][j] = 3

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            s = sim_mat[i - 1][j - 1]
            match_score = dp[i - 1][j - 1] + (s if s >= min_sim else s - 0.25)
            del_gt = dp[i - 1][j] - skip_gt_pen
            del_seg = dp[i][j - 1] - skip_seg_pen
            if match_score >= del_gt and match_score >= del_seg:
                dp[i][j] = match_score
                bt[i][j] = 1
            elif del_seg >= del_gt:
                dp[i][j] = del_seg
                bt[i][j] = 3
            else:
                dp[i][j] = del_gt
                bt[i][j] = 2

    matched: List[Tuple[Optional[Dict[str, Any]], float]] = [(None, 0.0)] * m
    i, j = m, n
    while i > 0 and j > 0:
        move = bt[i][j]
        if move == 1:
            s = sim_mat[i - 1][j - 1]
            if s >= min_sim:
                matched[i - 1] = (seg_lines[j - 1], s)
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1
    return matched


def interpolate_missing_bboxes(col_gt_entries: List[Dict[str, Any]], img_w: int, img_h: int) -> None:
    known_idx = [i for i, x in enumerate(col_gt_entries) if x["bbox"] is not None]
    if not known_idx:
        return
    heights = [col_gt_entries[i]["bbox"][3] - col_gt_entries[i]["bbox"][1] for i in known_idx]
    med_h = sorted(heights)[len(heights) // 2]
    med_x1 = sorted(col_gt_entries[i]["bbox"][0] for i in known_idx)[len(known_idx) // 2]
    med_x2 = sorted(col_gt_entries[i]["bbox"][2] for i in known_idx)[len(known_idx) // 2]

    for i, item in enumerate(col_gt_entries):
        if item["bbox"] is not None:
            continue
        prev_k = max((k for k in known_idx if k < i), default=None)
        next_k = min((k for k in known_idx if k > i), default=None)
        if prev_k is not None and next_k is not None:
            b1 = col_gt_entries[prev_k]["bbox"]
            b2 = col_gt_entries[next_k]["bbox"]
            frac = (i - prev_k) / float(next_k - prev_k)
            yc = 0.5 * (b1[1] + b1[3]) * (1.0 - frac) + 0.5 * (b2[1] + b2[3]) * frac
            x1 = int(round(b1[0] * (1.0 - frac) + b2[0] * frac))
            x2 = int(round(b1[2] * (1.0 - frac) + b2[2] * frac))
            y1 = max(0, int(round(yc - 0.5 * med_h)))
            y2 = min(img_h, int(round(yc + 0.5 * med_h)))
        elif prev_k is not None:
            b1 = col_gt_entries[prev_k]["bbox"]
            step = int(round(med_h * 1.15))
            yc = 0.5 * (b1[1] + b1[3]) + step * (i - prev_k)
            x1, x2 = med_x1, med_x2
            y1 = max(0, int(round(yc - 0.5 * med_h)))
            y2 = min(img_h, int(round(yc + 0.5 * med_h)))
        else:
            b2 = col_gt_entries[next_k]["bbox"]
            step = int(round(med_h * 1.15))
            yc = 0.5 * (b2[1] + b2[3]) - step * (next_k - i)
            x1, x2 = med_x1, med_x2
            y1 = max(0, int(round(yc - 0.5 * med_h)))
            y2 = min(img_h, int(round(yc + 0.5 * med_h)))
        item["bbox"] = [max(0, x1), max(0, y1), min(img_w, max(x1 + 20, x2)), min(img_h, max(y1 + 20, y2))]
        item["bbox_interpolated"] = True


def build_iiif_region_url(master_url: str, cx: int, cy: int, cw: int, ch: int, target_width: int = 2800) -> str:
    if "/full/full/0/" in master_url:
        prefix, suffix = master_url.split("/full/full/0/", 1)
        size_seg = f"{target_width}," if cw > target_width else "full"
        return f"{prefix}/{cx},{cy},{cw},{ch}/{size_seg}/0/{suffix}"
    if "/full/max/0/" in master_url:
        prefix, suffix = master_url.split("/full/max/0/", 1)
        size_seg = f"{target_width}," if cw > target_width else "max"
        return f"{prefix}/{cx},{cy},{cw},{ch}/{size_seg}/0/{suffix}"
    return ""


def run_batch(
    entries: List[Dict[str, Any]],
    references_dir: Path,
    models_dir: Path,
    cache_dir: Path,
    out_dir: Path,
    max_seg_width: int = 1050,
    max_recog_width: int = 1800,
) -> None:
    seg_cache_dir = cache_dir / "seg_cache"
    seg_cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download all master images first
    folio_meta: Dict[str, Dict[str, Any]] = {}
    for entry in entries:
        fid = str(entry["id"])
        gt_doc = json.loads((references_dir / str(entry["gt_path"])).read_text(encoding="utf-8"))
        master_url = str(entry.get("master_image_url") or gt_doc.get("source_master_url") or "")
        t0 = time.time()
        img_path = download_master(master_url, cache_dir / f"{fid}.jpg")
        with Image.open(img_path) as im_chk:
            im_t = ImageOps.exif_transpose(im_chk)
            orig_w, orig_h = im_t.size
        folio_meta[fid] = {
            "entry": entry,
            "gt_doc": gt_doc,
            "master_url": master_url,
            "img_path": img_path,
            "orig_size": (orig_w, orig_h),
        }
        print(f"[DL]  {fid:25s} {orig_w}x{orig_h} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Pass A: Segment all folios with BiblIA_main_seg at memory-safe width
    need_seg = [fid for fid in folio_meta if not (seg_cache_dir / f"{fid}.json").is_file()]
    if need_seg:
        print(f"Loading segmentation model ({SEG_MODEL_FILE}) for {len(need_seg)} folios...", flush=True)
        seg_model = vgsl.TorchVGSLModel.load_model(str(models_dir / SEG_MODEL_FILE))
        for fid in need_seg:
            meta = folio_meta[fid]
            orig_w, orig_h = meta["orig_size"]
            t0 = time.time()
            with Image.open(meta["img_path"]) as im_raw:
                im_rgb = ImageOps.exif_transpose(im_raw).convert("RGB")
                if orig_w > max_seg_width:
                    scale = max_seg_width / float(orig_w)
                    sw, sh = max_seg_width, int(round(orig_h * scale))
                    im_seg = im_rgb.resize((sw, sh), Image.Resampling.LANCZOS)
                else:
                    im_seg = im_rgb
                    sw, sh = orig_w, orig_h
            seg = blla.segment(im_seg, text_direction="horizontal-rl", model=seg_model, device="cpu")
            sx = orig_w / float(sw)
            sy = orig_h / float(sh)
            lines_master = []
            for ln in seg.lines:
                bl = _scale_pts(ln.baseline, sx, sy) if ln.baseline else []
                bd = _scale_pts(ln.boundary, sx, sy) if ln.boundary else []
                lines_master.append({"baseline": bl, "boundary": bd})
            (seg_cache_dir / f"{fid}.json").write_text(
                json.dumps({"orig_size": [orig_w, orig_h], "lines": lines_master}),
                encoding="utf-8",
            )
            del im_seg, seg
            gc.collect()
            print(f"[SEG] {fid:25s} {len(lines_master):3d} lines ({time.time()-t0:.1f}s)", flush=True)
        del seg_model
        gc.collect()

    # Load cached segmentation data
    seg_by_folio: Dict[str, List[Dict[str, Any]]] = {}
    for fid in folio_meta:
        seg_by_folio[fid] = json.loads((seg_cache_dir / f"{fid}.json").read_text(encoding="utf-8"))["lines"]

    # 3. Pass B: Run ONE recognition model at a time across all folios (low peak RAM!)
    recog_cache: Dict[str, Dict[str, List[str]]] = {fid: {} for fid in folio_meta}
    for m_name, m_file in RECOG_MODELS:
        print(f"Loading recognition model {m_name} ({m_file})...", flush=True)
        net = kraken_models.load_any(str(models_dir / m_file), device="cpu")
        is_binary = getattr(getattr(net, "nn", None), "one_channel_mode", "") == "1"
        print(f"  {m_name}: binary_mode={is_binary}", flush=True)

        for fid, meta in folio_meta.items():
            t0 = time.time()
            orig_w, orig_h = meta["orig_size"]
            num_cols = int(meta["entry"].get("columns") or 1)
            recog_w = min(orig_w, 2200 if num_cols >= 3 else max_recog_width)
            recog_h = int(round(orig_h * (recog_w / float(orig_w))))

            with Image.open(meta["img_path"]) as im_raw:
                im_rgb = ImageOps.exif_transpose(im_raw).convert("RGB")
                im_run = im_rgb.resize((recog_w, recog_h), Image.Resampling.LANCZOS) if recog_w < orig_w else im_rgb

            if is_binary:
                im_in = binarization.nlbin(im_run)
            else:
                im_in = im_run

            seg_obj = _build_scaled_segmentation(seg_by_folio[fid], orig_w, orig_h, recog_w, recog_h)
            texts: List[str] = []
            for rec in rpred.rpred(net, im_in, seg_obj, bidi_reordering="R"):
                texts.append(rec.prediction.strip())
            while len(texts) < len(seg_by_folio[fid]):
                texts.append("")
            recog_cache[fid][m_name] = texts[:len(seg_by_folio[fid])]
            del im_in, im_run, seg_obj
            gc.collect()
            print(f"[REC] {m_name:26s} | {fid:25s} {len(texts):3d} lines ({time.time()-t0:.1f}s)", flush=True)

        del net
        gc.collect()

    # 4. Pass C: Align per column + compute 3-line context crops + emit JSON
    for fid, meta in folio_meta.items():
        entry = meta["entry"]
        gt_doc = meta["gt_doc"]
        master_url = meta["master_url"]
        img_w, img_h = meta["orig_size"]
        num_cols = int(entry.get("columns") or gt_doc.get("columns") or 1)

        seg_records: List[Dict[str, Any]] = []
        for idx, sln in enumerate(seg_by_folio[fid]):
            b = _bbox_from_line_dict(sln, img_w, img_h)
            cands = {m_name: recog_cache[fid][m_name][idx] for m_name, _ in RECOG_MODELS}
            seg_records.append({
                "seg_idx": idx,
                "bbox": b,
                "cx": 0.5 * (b[0] + b[2]),
                "cy": 0.5 * (b[1] + b[3]),
                "w": b[2] - b[0],
                "h": b[3] - b[1],
                "candidates": cands,
            })

        gt_lines = gt_doc.get("lines") or []
        col_seg = assign_columns_rtl(seg_records, num_cols=num_cols, img_w=img_w)

        gt_by_col: Dict[int, List[Tuple[int, Dict[str, Any]]]] = {c: [] for c in range(1, num_cols + 1)}
        for idx, gln in enumerate(gt_lines):
            c = int(gln.get("column") or 1)
            gt_by_col.setdefault(c, []).append((idx, gln))

        aligned_by_idx: Dict[int, Dict[str, Any]] = {}
        matched_count = 0
        sim_sum = 0.0

        for c in sorted(gt_by_col.keys()):
            col_pairs = gt_by_col[c]
            col_gt = [p[1] for p in col_pairs]
            raw_col_s = col_seg.get(c, [])
            # Filter out tiny marginalia / stray noise fragments so main lines align cleanly
            widths = sorted(r["w"] for r in raw_col_s)
            med_w = widths[len(widths) // 2] if widths else 0
            col_s = [r for r in raw_col_s if r["w"] >= max(med_w * 0.30, img_w * 0.05)] or raw_col_s
            matches = align_monotone_dp(col_gt, col_s, min_sim=0.28)

            col_items: List[Dict[str, Any]] = []
            for (orig_idx, gln), (seg_match, sim) in zip(col_pairs, matches):
                lid = f"L{int(gln.get('reading_order', orig_idx + 1)):03d}"
                if seg_match is not None:
                    matched_count += 1
                    sim_sum += sim
                    item = {
                        "orig_idx": orig_idx,
                        "line_id": lid,
                        "reading_order": int(gln.get("reading_order", orig_idx + 1)),
                        "column": c,
                        "line_in_column": int(gln.get("line_in_column", len(col_items) + 1)),
                        "bbox": list(seg_match["bbox"]),
                        "bbox_interpolated": False,
                        "match_similarity": round(sim, 4),
                        "candidates": dict(seg_match["candidates"]),
                    }
                else:
                    item = {
                        "orig_idx": orig_idx,
                        "line_id": lid,
                        "reading_order": int(gln.get("reading_order", orig_idx + 1)),
                        "column": c,
                        "line_in_column": int(gln.get("line_in_column", len(col_items) + 1)),
                        "bbox": None,
                        "bbox_interpolated": True,
                        "match_similarity": 0.0,
                        "candidates": {},
                    }
                col_items.append(item)

            interpolate_missing_bboxes(col_items, img_w, img_h)

            # Enforce full column width across all 3-line context crops in this column
            valid_boxes = [it["bbox"] for it in col_items if it["bbox"] is not None and not it["bbox_interpolated"]]
            if not valid_boxes:
                valid_boxes = [it["bbox"] for it in col_items if it["bbox"] is not None]
            if valid_boxes:
                xs1 = sorted(b[0] for b in valid_boxes)
                xs2 = sorted(b[2] for b in valid_boxes)
                col_x1_full = xs1[max(0, int(len(xs1) * 0.15))]
                col_x2_full = xs2[min(len(xs2) - 1, int(len(xs2) * 0.85))]
            else:
                col_x1_full, col_x2_full = 0, img_w

            for pos, item in enumerate(col_items):
                b = item["bbox"]
                if b is None:
                    item["context_bbox"] = [0, 0, img_w, img_h]
                    item["target_rel"] = {"y": 0.0, "h": 1.0}
                    item["crop_url"] = ""
                    aligned_by_idx[item["orig_idx"]] = item
                    continue

                lh = max(24, b[3] - b[1])
                col_span_w = max(b[2] - b[0], col_x2_full - col_x1_full)
                pad_x = max(36, int(round(col_span_w * 0.04)))
                pad_y = max(16, int(round(lh * 0.25)))

                prev_b = col_items[pos - 1]["bbox"] if pos > 0 and col_items[pos - 1]["bbox"] else None
                next_b = col_items[pos + 1]["bbox"] if pos + 1 < len(col_items) and col_items[pos + 1]["bbox"] else None

                cx1 = min(col_x1_full, b[0], prev_b[0] if prev_b else b[0], next_b[0] if next_b else b[0]) - pad_x
                cx2 = max(col_x2_full, b[2], prev_b[2] if prev_b else b[2], next_b[2] if next_b else b[2]) + pad_x
                cy1 = (prev_b[1] if prev_b else b[1] - int(round(lh * 1.15))) - pad_y
                cy2 = (next_b[3] if next_b else b[3] + int(round(lh * 1.15))) + pad_y

                cx1 = max(0, cx1)
                cy1 = max(0, cy1)
                cx2 = min(img_w, max(cx1 + 40, cx2))
                cy2 = min(img_h, max(cy1 + 40, cy2))

                cw = cx2 - cx1
                ch = cy2 - cy1
                item["context_bbox"] = [cx1, cy1, cx2, cy2]
                item["target_rel"] = {
                    "y": round((b[1] - cy1) / float(ch), 4),
                    "h": round((b[3] - b[1]) / float(ch), 4),
                }
                item["crop_url"] = build_iiif_region_url(master_url, cx1, cy1, cw, ch, target_width=1200)
                aligned_by_idx[item["orig_idx"]] = item

        ordered_lines = []
        for idx in range(len(gt_lines)):
            it = aligned_by_idx[idx]
            it.pop("orig_idx", None)
            ordered_lines.append(it)

        is_iiif = bool(ordered_lines and ordered_lines[0].get("crop_url"))
        payload = {
            "schema_version": "5.1",
            "folio_id": fid,
            "manuscript_id": entry.get("manuscript_id", ""),
            "shelfmark": entry.get("shelfmark", fid),
            "tradition": entry.get("tradition", ""),
            "master_image_url": master_url,
            "crop_delivery_mode": "iiif_region" if is_iiif else "openn_master_crop",
            "image_dimensions": [img_w, img_h],
            "segmentation_model": "BiblIA_main_seg",
            "recognition_models": [m for m, _ in RECOG_MODELS],
            "segmented_lines_total": len(seg_records),
            "gt_lines_total": len(gt_lines),
            "matched_lines": matched_count,
            "mean_match_similarity": round(sim_sum / matched_count, 4) if matched_count else 0.0,
            "lines": ordered_lines,
        }
        (out_dir / f"{fid}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[OUT] {fid:25s} | seg={len(seg_records):3d} gt={len(gt_lines):3d} "
            f"matched={matched_count:3d}/{len(gt_lines):3d} sim={payload['mean_match_similarity']:.3f} "
            f"mode={payload['crop_delivery_mode']}",
            flush=True,
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Memory-safe Stage 2 Kraken models + 3-line context crops")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--folio", action="append", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--max-seg-width", type=int, default=1050)
    ap.add_argument("--max-recog-width", type=int, default=1800)
    args = ap.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = [e for e in (manifest.get("entries") or []) if e.get("gt_path")]
    if args.folio:
        wanted = set(args.folio)
        entries = [e for e in entries if e["id"] in wanted]
    if args.skip_existing:
        entries = [e for e in entries if not (args.out_dir / f"{e['id']}.json").is_file()]
    if not entries:
        print("No folios to process.", flush=True)
        return 0

    run_batch(
        entries,
        references_dir=args.manifest.parent,
        models_dir=args.models_dir,
        cache_dir=args.cache_dir,
        out_dir=args.out_dir,
        max_seg_width=args.max_seg_width,
        max_recog_width=args.max_recog_width,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
