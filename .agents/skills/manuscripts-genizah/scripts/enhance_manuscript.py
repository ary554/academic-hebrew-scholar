#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-platform Manuscript Enhancement & Line Segmentation Lab (v3.5).
Upgraded directly on top of `sefer-issur-ve-heter` (`4c7d9bc`) with zero flag regressions.

Key v3.5 upgrades (from real-world Karaite/Judeo-Arabic bled-ink paper testing):
  - Low-resolution guard: warns prominently if input image max dimension < 2500px
    (e.g. OPenn/IIIF web preview vs full master scan).
  - Text-block border & black-caption removal (`--trim-borders`, default ON when `--lines`
    is active; disable with `--no-trim-borders`): strips black photography backgrounds,
    library caption bars, and binding strips BEFORE line segmentation.
  - Stroke-transition filtering in `segment_lines`: rejects solid dark/uniform bars so
    headers/bindings are never miscounted as text lines.
  - Generous ascender/descender line padding (`--line-pad-ratio 0.38`, min 12px) to prevent
    clipping tall `ל` ascenders and `ך/ן/ף/ץ/ק` descenders.
  - Dedicated catchword (`שומר דף`) detector below the last main line (`catchword.png` +
    green `CW` box on `07_lines_overview.png`).
  - Feathered / bled paper ink mode (`--ink-mode bled`): skips Sauvola binarization (which
    turns soft ink halos into blobs), automatically scores RGB + PCA channels by local
    stroke sharpness, exports `03_best_bled_channel.png`, and uses PCA/channel instead of
    Sauvola inside `word_quad_3x.png`.

Retains all v3.3/v3.4 features: `--pca`, `--crop-boxes`, `--channels`, `--margins`,
`--clahe`, `--sauvola`, `--bleed-through`, `--seam-lines`, `--word-quad`, `--crop-pct`.
"""

import argparse
from collections import deque
import json
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps
except ImportError:
    print(
        "ERROR: Pillow (PIL) is required. Install with:\n"
        "  pip install pillow\n"
        "or run: bash skills/manuscripts-genizah/scripts/setup_imaging_linux.sh",
        file=sys.stderr,
    )
    sys.exit(2)


def _row_darkness_profile(gray: Image.Image) -> List[float]:
    w, h = gray.size
    data = gray.tobytes()
    prof = []
    for y in range(h):
        row = data[y * w : (y + 1) * w]
        prof.append(255.0 - (sum(row) / w))
    return prof


def _col_darkness_profile(gray: Image.Image) -> List[float]:
    w, h = gray.size
    data = gray.tobytes()
    prof = [0.0] * w
    for y in range(h):
        off = y * w
        for x in range(w):
            prof[x] += 255 - data[off + x]
    return [v / h for v in prof]


def _is_effectively_grayscale(rgb_small: Image.Image) -> bool:
    """Detect monochrome/B&W microfilm scans even when saved as 3-channel RGB."""
    data = rgb_small.tobytes()
    n = len(data) // 3
    if n == 0:
        return True
    step = max(1, n // 4000)
    chromas: List[int] = []
    for idx in range(0, n, step):
        off = idx * 3
        r, g, b = data[off], data[off + 1], data[off + 2]
        chromas.append(max(r, g, b) - min(r, g, b))
    chromas.sort()
    p95 = chromas[min(len(chromas) - 1, int(0.95 * len(chromas)))]
    mean_c = sum(chromas) / len(chromas)
    return p95 <= 12 and mean_c <= 5.0


def _fill_color_from_mask(rgb_small: Image.Image, mask_bytes: bytes) -> Tuple[int, int, int]:
    """Estimate warm parchment/paper tone (75th percentile of kept pixels) for seamless fill."""
    data = rgb_small.tobytes()
    rs: List[int] = []
    gs: List[int] = []
    bs: List[int] = []
    n = len(mask_bytes)
    step = max(1, n // 6000)
    for i in range(0, n, step):
        if mask_bytes[i]:
            off = i * 3
            rs.append(data[off])
            gs.append(data[off + 1])
            bs.append(data[off + 2])
    if not rs:
        return (238, 232, 218)
    rs.sort()
    gs.sort()
    bs.sort()
    p = min(len(rs) - 1, int(0.75 * len(rs)))
    return (rs[p], gs[p], bs[p])


def _mask_bbox(mask_bytes: bytes, sw: int, sh: int) -> Optional[Tuple[int, int, int, int]]:
    x0, y0, x1, y1 = sw, sh, -1, -1
    for y in range(sh):
        off = y * sw
        for x in range(sw):
            if mask_bytes[off + x]:
                if x < x0:
                    x0 = x
                if x > x1:
                    x1 = x
                if y < y0:
                    y0 = y
                if y > y1:
                    y1 = y
    if x1 < x0 or y1 < y0:
        return None
    return (x0, y0, x1 + 1, y1 + 1)


def _compute_grayscale_ink_retention(
    rgb_small: Image.Image,
    mask_bytes: Optional[bytes],
    dark_thr: int = 72,
) -> float:
    """
    Measures the percentage of local-BG-subtracted page handwriting ink retained inside
    `mask_bytes` on a monochrome/microfilm scan (excluding solid black outer borders
    `gray < dark_thr`). Always returns 100.0 when no mask is applied or no ink exists.
    """
    if mask_bytes is None:
        return 100.0
    gray = rgb_small.convert("L")
    sw, sh = gray.size
    blur_r = max(6, min(22, min(sw, sh) // 26))
    bg = gray.filter(ImageFilter.BoxBlur(radius=blur_r))
    diff = ImageChops.subtract(bg, gray).tobytes()
    gb = gray.tobytes()
    min_g = max(24, int(dark_thr))
    total_ink = 0
    kept_ink = 0
    for i in range(len(gb)):
        d = diff[i]
        if d > 12 and gb[i] >= min_g:
            w_ink = d - 10
            total_ink += w_ink
            if mask_bytes[i]:
                kept_ink += w_ink
    if total_ink <= 0:
        return 100.0
    return round((kept_ink / float(total_ink)) * 100.0, 2)


def split_microfilm_spread(img: Image.Image) -> Optional[Dict[str, Any]]:
    """
    Opt-in (`--split-spread`) center spine-gutter splitter for wide two-page microfilm
    openings (e.g. Ben-Zvi 4051). Finds the lowest-stroke-transition / dark-spine fold
    within [42%..58%] width and returns RTL right-then-left page boxes.
    """
    w, h = img.size
    if w < 400 or h < 200 or w <= int(h * 1.15):
        return None
    scale = min(1.0, 560.0 / float(max(w, h)))
    sw = max(64, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    sm = img.convert("L").resize((sw, sh), Image.Resampling.BILINEAR)
    data = sm.tobytes()
    y0 = int(sh * 0.12)
    y1 = max(y0 + 10, int(sh * 0.88))
    yspan = float(max(1, y1 - y0))

    col_trans = [0.0] * sw
    col_luma = [0.0] * sw
    for y in range(y0, y1):
        off = y * sw
        for x in range(1, sw - 1):
            v = data[off + x]
            col_luma[x] += float(v)
            if abs(v - data[off + x + 1]) > 18:
                col_trans[x] += 1.0
    for x in range(sw):
        col_trans[x] /= yspan
        col_luma[x] /= yspan

    lo = max(4, int(sw * 0.42))
    hi = min(sw - 5, int(sw * 0.58))
    win = max(5, int(round(sw * 0.022)))
    if hi - lo <= win:
        split_x = w // 2
    else:
        center = sw * 0.5
        best_score = float("inf")
        best_cx = sw // 2
        for x in range(lo, hi - win + 1):
            t_avg = sum(col_trans[x : x + win]) / float(win)
            l_avg = sum(col_luma[x : x + win]) / float(win)
            cx = x + win // 2
            # Favor low stroke-transition spine gutter, mild dark-fold bonus & center tie-break
            dark_bonus = max(0.0, (200.0 - l_avg) / 255.0) * 0.04
            center_pen = (abs(cx - center) / float(sw)) * 0.12
            score = t_avg - dark_bonus + center_pen
            if score < best_score:
                best_score = score
                best_cx = cx
        split_x = max(int(w * 0.38), min(int(w * 0.62), int(round((best_cx / float(sw)) * w))))

    return {
        "split_x": split_x,
        "orig_size": [w, h],
        "pages": [
            {"index": 1, "side": "right", "bbox": (split_x, 0, w, h)},
            {"index": 2, "side": "left", "bbox": (0, 0, split_x, h)},
        ],
    }


def invert_point_through_chain(
    x: float,
    y: float,
    chain: List[Dict[str, Any]],
) -> Tuple[float, float]:
    """
    Projects a point `(x, y)` from the final column/deskewed coordinate frame back into
    original raw scan coordinates by inverting every crop and `PIL.Image.rotate(..., expand=True)`
    step recorded in `chain` in reverse order.
    """
    cx, cy = float(x), float(y)
    for step in reversed(chain):
        op = step.get("op")
        if op == "crop":
            cx += float(step.get("dx", 0.0))
            cy += float(step.get("dy", 0.0))
        elif op == "rotate":
            ang = float(step.get("angle_deg", 0.0))
            if abs(ang) < 1e-6:
                continue
            w_in, h_in = step["in_size"]
            w_out, h_out = step["out_size"]
            t = math.radians(ang)
            ct = math.cos(t)
            st = math.sin(t)
            dx = cx - (w_out * 0.5)
            dy = cy - (h_out * 0.5)
            cx = dx * ct - dy * st + (w_in * 0.5)
            cy = dx * st + dy * ct + (h_in * 0.5)
    return cx, cy


def map_box_to_original_coords(
    box: Tuple[int, int, int, int],
    chain: List[Dict[str, Any]],
    orig_size: Tuple[int, int],
) -> Dict[str, Any]:
    """
    Projects a rectangle `(x0, y0, x1, y1)` backwards through `chain` into original image space,
    returning both the exact 4-corner polygon and the clamped axis-aligned bounding box.
    """
    x0, y0, x1, y1 = box
    w0, h0 = orig_size
    corners = [
        invert_point_through_chain(x0, y0, chain),
        invert_point_through_chain(x1, y0, chain),
        invert_point_through_chain(x1, y1, chain),
        invert_point_through_chain(x0, y1, chain),
    ]
    max_x = float(max(0, w0 - 1))
    max_y = float(max(0, h0 - 1))
    poly = [
        [round(max(0.0, min(max_x, px)), 1), round(max(0.0, min(max_y, py)), 1)]
        for px, py in corners
    ]
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    bx0 = int(max(0, min(max(0, w0 - 2), math.floor(min(xs)))))
    by0 = int(max(0, min(max(0, h0 - 2), math.floor(min(ys)))))
    bx1 = int(max(bx0 + 1, min(max(1, w0 - 1), math.ceil(max(xs)))))
    by1 = int(max(by0 + 1, min(max(1, h0 - 1), math.ceil(max(ys)))))
    bbox = [bx0, by0, bx1, by1]
    return {"bbox": bbox, "polygon": poly}


def detect_fragment_masks(
    img: Image.Image,
    mode: str = "auto",
    max_work_dim: int = 560,
) -> Dict[str, Any]:
    """
    Center-relative, multi-fragment parchment/mount separator (v4.6, zero scipy).
    - Compares outer border ring against the interior 40% dominant tone so white
      B&W microfilm pages (e.g. Ben-Zvi 4051) are NEVER masked as cardboard mounts.
    - Grayscale/microfilm scans strip ONLY border-connected black frames (`L < 72`)
      and always compute `grayscale_ink_retention_pct` (target >= 85%).
    - Color scans strip blue/cyan/green Genizah backing, bright/neutral cardboard mat
      frames (`T-S NS 329.156`), cream folder flaps (`T-S 13J13.3`), dark studio borders,
      and yellow OR crisp white/gray rectangular calibration cards & rulers.
    - Retains ALL valid parchment fragments >= 4.5% of frame area (or >= 5% of largest
      fragment) so detached bifolium halves or multi-piece mounts are never dropped.
    - Applies gentle closing (`MaxFilter(5)->MinFilter(5)`) without eroding ink adjacent
      to tear holes; interior blue tear holes stay `0` so `Image.composite` fills them
      with the estimated parchment tone.
    """
    w, h = img.size
    empty_res: Dict[str, Any] = {
        "applied": False,
        "mode": mode,
        "is_grayscale": img.mode in ("L", "1"),
        "grayscale_ink_retention_pct": 100.0 if img.mode in ("L", "1") else None,
        "fill_color": (240, 236, 224),
        "fragments": [],
        "combined_mask_small": None,
        "combined_bbox": (0, 0, w, h),
        "rejected_labels_count": 0,
    }
    if mode == "off" or w < 80 or h < 80:
        return empty_res

    scale = min(1.0, float(max_work_dim) / max(w, h))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    rgb_small = img.convert("RGB").resize((sw, sh), Image.Resampling.BILINEAR)
    is_gray = _is_effectively_grayscale(rgb_small)
    data = rgb_small.tobytes()
    total_px = sw * sh

    # Interior 40% reference statistics ([30%..70%] x [30%..70%]),
    # excluding saturated blue/cyan mount gaps that may fall between multi-fragments!
    cx0, cx1 = int(sw * 0.30), max(int(sw * 0.30) + 1, int(sw * 0.70))
    cy0, cy1 = int(sh * 0.30), max(int(sh * 0.30) + 1, int(sh * 0.70))
    c_r: List[int] = []
    c_g: List[int] = []
    c_b: List[int] = []
    c_l: List[int] = []
    c_sat: List[float] = []
    all_r: List[int] = []
    all_g: List[int] = []
    all_b: List[int] = []
    all_l: List[int] = []
    all_sat: List[float] = []
    for y in range(cy0, cy1, 2):
        off = y * sw
        for x in range(cx0, cx1, 2):
            p = (off + x) * 3
            r, g, b = data[p], data[p + 1], data[p + 2]
            mx = max(r, g, b)
            mn = min(r, g, b)
            chroma = mx - mn
            lv = (r + g + b) // 3
            sat = chroma / max(1, mx)
            all_r.append(r)
            all_g.append(g)
            all_b.append(b)
            all_l.append(lv)
            all_sat.append(sat)
            if not (chroma >= 16 and ((b - r >= 14) or (g - r >= 18 and b >= r))):
                c_r.append(r)
                c_g.append(g)
                c_b.append(b)
                c_l.append(lv)
                c_sat.append(sat)
    if len(c_l) < 16:
        c_r, c_g, c_b, c_l, c_sat = all_r, all_g, all_b, all_l, all_sat
    c_r.sort()
    c_g.sort()
    c_b.sort()
    c_l.sort()
    c_sat.sort()
    mid = len(c_l) // 2
    center_r = c_r[mid]
    center_g = c_g[mid]
    center_b = c_b[mid]
    center_l = c_l[mid]
    center_warmth = center_r - center_b
    center_gb = center_g - center_b
    center_sat = c_sat[mid]

    # Classify mount/label candidates per pixel
    definite_mount = bytearray(total_px)
    border_mount_cand = bytearray(total_px)
    yellow_px = bytearray(total_px)

    if is_gray:
        # Grayscale / B&W microfilm: ONLY dark border-connected black pixels are mount!
        dark_thr = min(72, max(28, center_l - 35)) if center_l > 90 else 45
        for i in range(total_px):
            p = i * 3
            lv = (data[p] + data[p + 1] + data[p + 2]) // 3
            if lv < dark_thr:
                border_mount_cand[i] = 1
    else:
        allow_white_mount = (center_l < 228) or (center_warmth >= 10)
        dark_thr = min(62, max(28, center_l - 42)) if center_l > 95 else 42
        for i in range(total_px):
            p = i * 3
            r, g, b = data[p], data[p + 1], data[p + 2]
            mx = max(r, g, b)
            mn = min(r, g, b)
            chroma = mx - mn
            lv = (r + g + b) // 3
            sat = chroma / max(1, mx)

            # 1. Cool colored backing (blue/cyan/green museum mount; never natural parchment!)
            is_cool = chroma >= 16 and ((b - r >= 14) or (g - r >= 18 and b >= r))
            # 2. Saturated yellow Cambridge shelfmark label / ruler
            is_yellow = (
                r >= 165
                and g >= 130
                and b <= 135
                and (r - b) >= 58
                and (g - b) >= 40
                and sat >= 0.30
                and ((sat - center_sat >= 0.12) or ((g - b) - center_gb >= 28))
            )
            if is_yellow:
                yellow_px[i] = 1
            if is_cool or is_yellow:
                definite_mount[i] = 1
                border_mount_cand[i] = 1
                continue

            # 3. Dark studio / black photography border
            if lv < dark_thr:
                border_mount_cand[i] = 1
                continue

            # 4. Bright/neutral off-white/gray cardboard mat border (e.g. T-S NS 329.156)
            # or clean bright cream folder hinge touching outer edge (e.g. T-S 13J13.3).
            # Flood-filled ONLY from the 4 image edges so parchment interior stays untouched!
            if allow_white_mount:
                if lv >= 186 and chroma <= 24 and ((lv - center_l >= 18) or (center_warmth - (r - b) >= 14)):
                    border_mount_cand[i] = 1
                elif lv >= 216 and (lv - center_l >= 28) and chroma <= 34:
                    border_mount_cand[i] = 1

    # Flood-fill border-connected mount from all 4 image edges using a dedicated visited array
    # so BFS cleanly traverses blue mounts -> dark borders / black text inside yellow labels,
    # while NEVER leaking from interior blue tear holes into adjacent parchment ink!
    border_visited = bytearray(total_px)
    q: deque = deque()
    for x in range(sw):
        for y in (0, sh - 1):
            idx = y * sw + x
            if border_mount_cand[idx] and not border_visited[idx]:
                border_visited[idx] = 1
                q.append(idx)
    for y in range(1, sh - 1):
        for x in (0, sw - 1):
            idx = y * sw + x
            if border_mount_cand[idx] and not border_visited[idx]:
                border_visited[idx] = 1
                q.append(idx)

    while q:
        cur = q.popleft()
        cx = cur % sw
        cy = cur // sw
        if cx > 0:
            ni = cur - 1
            if border_mount_cand[ni] and not border_visited[ni]:
                border_visited[ni] = 1
                q.append(ni)
        if cx + 1 < sw:
            ni = cur + 1
            if border_mount_cand[ni] and not border_visited[ni]:
                border_visited[ni] = 1
                q.append(ni)
        if cy > 0:
            ni = cur - sw
            if border_mount_cand[ni] and not border_visited[ni]:
                border_visited[ni] = 1
                q.append(ni)
        if cy + 1 < sh:
            ni = cur + sw
            if border_mount_cand[ni] and not border_visited[ni]:
                border_visited[ni] = 1
                q.append(ni)

    mount = bytearray(1 if (border_visited[i] or definite_mount[i]) else 0 for i in range(total_px))

    # Auto-mode safety check: bypass on clean full-page scans with negligible border mount
    border_band_x = max(2, int(sw * 0.10))
    border_band_y = max(2, int(sh * 0.10))
    border_total = 0
    border_mount_cnt = 0
    total_mount_cnt = sum(mount)
    total_yellow_cnt = sum(yellow_px)
    for y in range(sh):
        off = y * sw
        is_tb = y < border_band_y or y >= sh - border_band_y
        for x in range(sw):
            if is_tb or x < border_band_x or x >= sw - border_band_x:
                border_total += 1
                if mount[off + x]:
                    border_mount_cnt += 1
    border_mount_frac = border_mount_cnt / max(1, border_total)
    total_mount_frac = total_mount_cnt / max(1, total_px)
    yellow_frac = total_yellow_cnt / max(1, total_px)

    if mode == "auto":
        if is_gray:
            if border_mount_frac < 0.08 or total_mount_frac < 0.03:
                empty_res["is_grayscale"] = True
                empty_res["grayscale_ink_retention_pct"] = 100.0
                return empty_res
        else:
            if border_mount_frac < 0.14 and total_mount_frac < 0.06 and yellow_frac < 0.008:
                empty_res["is_grayscale"] = False
                return empty_res

    # Build foreground connected components (`not mount`)
    fg = bytearray(1 - m for m in mount)
    visited = bytearray(total_px)
    raw_comps: List[Dict[str, Any]] = []

    for start in range(total_px):
        if not fg[start] or visited[start]:
            continue
        comp_pts: List[int] = []
        visited[start] = 1
        cq: deque = deque([start])
        min_x = max_x = start % sw
        min_y = max_y = start // sw
        while cq:
            cur = cq.popleft()
            comp_pts.append(cur)
            cx = cur % sw
            cy = cur // sw
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            if cx > 0:
                ni = cur - 1
                if fg[ni] and not visited[ni]:
                    visited[ni] = 1
                    cq.append(ni)
            if cx + 1 < sw:
                ni = cur + 1
                if fg[ni] and not visited[ni]:
                    visited[ni] = 1
                    cq.append(ni)
            if cy > 0:
                ni = cur - sw
                if fg[ni] and not visited[ni]:
                    visited[ni] = 1
                    cq.append(ni)
            if cy + 1 < sh:
                ni = cur + sw
                if fg[ni] and not visited[ni]:
                    visited[ni] = 1
                    cq.append(ni)

        area = len(comp_pts)
        area_frac = area / max(1, total_px)
        if area_frac < 0.004:
            continue
        bw = max_x - min_x + 1
        bh = max_y - min_y + 1
        fill_ratio = area / max(1, bw * bh)
        aspect = max(bw, bh) / max(1, min(bw, bh))

        # Component color & label-likeness statistics
        sr = sg = sb = y_like = 0
        step_c = max(1, area // 2000)
        sampled = 0
        for idx_i in range(0, area, step_c):
            pi = comp_pts[idx_i] * 3
            r, g, b = data[pi], data[pi + 1], data[pi + 2]
            sr += r
            sg += g
            sb += b
            mx = max(r, g, b)
            mn = min(r, g, b)
            if r >= 155 and g >= 120 and b <= 140 and (r - b) >= 48 and (g - b) >= 32 and (mx - mn) / max(1, mx) >= 0.25:
                y_like += 1
            sampled += 1
        mean_r = sr / max(1, sampled)
        mean_g = sg / max(1, sampled)
        mean_b = sb / max(1, sampled)
        mean_l = (mean_r + mean_g + mean_b) / 3.0
        warmth = mean_r - mean_b
        y_like_frac = y_like / max(1, sampled)

        # Also check immediate halo around bbox for yellow mount pixels (shelfmark text inside yellow box)
        hy0 = max(0, min_y - 3)
        hy1 = min(sh, max_y + 4)
        hx0 = max(0, min_x - 3)
        hx1 = min(sw, max_x + 4)
        halo_yellow = 0
        halo_total = max(1, (hx1 - hx0) * (hy1 - hy0))
        for y in range(hy0, hy1, 2):
            off = y * sw
            for x in range(hx0, hx1, 2):
                if yellow_px[off + x]:
                    halo_yellow += 1
        halo_yellow_frac = (halo_yellow * 4) / halo_total

        near_edge = (
            min_y <= int(sh * 0.14)
            or max_y >= int(sh * 0.86)
            or min_x <= int(sw * 0.14)
            or max_x >= int(sw * 0.86)
        )
        raw_comps.append(
            {
                "pts": comp_pts,
                "area": area,
                "area_frac": area_frac,
                "bbox_small": (min_x, min_y, max_x + 1, max_y + 1),
                "fill_ratio": fill_ratio,
                "aspect": aspect,
                "mean_l": mean_l,
                "warmth": warmth,
                "y_like_frac": y_like_frac,
                "halo_yellow_frac": halo_yellow_frac,
                "near_edge": near_edge,
            }
        )

    if not raw_comps:
        return empty_res

    # Reject yellow shelfmark labels & crisp rectangular rulers/labels EVEN IF > 4.5% of frame!
    max_raw_area = max(c["area"] for c in raw_comps)
    parchment_comps: List[Dict[str, Any]] = []
    rejected_labels_count = 0
    for c in raw_comps:
        is_yellow_label = (
            (not is_gray)
            and c["area_frac"] <= 0.25
            and (c["y_like_frac"] >= 0.22 or c["halo_yellow_frac"] >= 0.18)
        )
        # Rectangular calibration ruler or printed white/gray shelfmark card near edge
        # (including T-S NS 329.156 white ruler card and neutral calibration bars)
        is_rect_ruler_or_label = (
            c["area_frac"] <= 0.22
            and c["area"] < max_raw_area * 0.85
            and c["fill_ratio"] >= 0.78
            and (
                c["aspect"] >= 2.6
                or (
                    c["near_edge"]
                    and (not is_gray)
                    and (
                        (abs(c["warmth"]) <= 18.0 and (c["mean_l"] >= 170.0 or c["mean_l"] <= 80.0))
                        or (c["mean_l"] >= 200.0 and (c["mean_l"] - center_l >= 22.0))
                    )
                )
            )
        )
        if is_yellow_label or is_rect_ruler_or_label:
            rejected_labels_count += 1
            continue
        parchment_comps.append(c)

    if rejected_labels_count == 0 and yellow_frac >= 0.005:
        rejected_labels_count = 1

    if not parchment_comps:
        return empty_res

    max_p_area = max(c["area"] for c in parchment_comps)
    kept = [
        c
        for c in parchment_comps
        if c["area_frac"] >= 0.045 or (c["area"] >= 0.05 * max_p_area and c["area_frac"] >= 0.02)
    ]
    if not kept:
        kept = [max(parchment_comps, key=lambda c: c["area"])]

    # Sort multiple fragments: if arranged horizontally side-by-side -> RTL (right-to-left); else top-to-bottom
    if len(kept) > 1:
        xs = [(c["bbox_small"][0] + c["bbox_small"][2]) * 0.5 for c in kept]
        ys = [(c["bbox_small"][1] + c["bbox_small"][3]) * 0.5 for c in kept]
        if (max(xs) - min(xs)) > (max(ys) - min(ys)) * 1.15:
            kept.sort(key=lambda c: -(c["bbox_small"][0] + c["bbox_small"][2]))
        else:
            kept.sort(key=lambda c: (c["bbox_small"][1] + c["bbox_small"][3]))

    # Build per-fragment gentle-closed masks (preserving interior blue tear holes as 0 so they get filled with parchment tone!)
    combined_bytes = bytearray(total_px)
    fragments_out: List[Dict[str, Any]] = []
    inv_sx = w / float(sw)
    inv_sy = h / float(sh)
    pad_full = max(8, int(round(0.008 * max(w, h))))

    for fi, c in enumerate(kept, start=1):
        f_raw = bytearray(total_px)
        for pi in c["pts"]:
            f_raw[pi] = 255
        f_im = Image.frombytes("L", (sw, sh), bytes(f_raw))
        # Small closing (5px on ~560px mask) smooths jagged contours without eroding strokes near tears
        f_closed = f_im.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
        fb = bytearray(f_closed.tobytes())
        # Keep interior definite_mount (blue tear holes / yellow labels) as 0 so Image.composite fills them with parchment tone!
        for i in range(total_px):
            if definite_mount[i]:
                fb[i] = 0
            elif fb[i]:
                combined_bytes[i] = 255

        f_mask_im = Image.frombytes("L", (sw, sh), bytes(fb))
        sbb = _mask_bbox(fb, sw, sh) or c["bbox_small"]
        fx0 = max(0, int(math.floor(sbb[0] * inv_sx)) - pad_full)
        fy0 = max(0, int(math.floor(sbb[1] * inv_sy)) - pad_full)
        fx1 = min(w, int(math.ceil(sbb[2] * inv_sx)) + pad_full)
        fy1 = min(h, int(math.ceil(sbb[3] * inv_sy)) + pad_full)
        fragments_out.append(
            {
                "index": fi,
                "bbox": (fx0, fy0, fx1, fy1),
                "bbox_small": sbb,
                "area_frac": round(c["area_frac"], 4),
                "mask_small": f_mask_im,
            }
        )

    fill_color = _fill_color_from_mask(rgb_small, bytes(combined_bytes))
    if is_gray:
        gl = (fill_color[0] + fill_color[1] + fill_color[2]) // 3
        fill_color = (gl, gl, gl)

    cbb_s = _mask_bbox(combined_bytes, sw, sh)
    if cbb_s:
        cx0_f = max(0, int(math.floor(cbb_s[0] * inv_sx)) - pad_full)
        cy0_f = max(0, int(math.floor(cbb_s[1] * inv_sy)) - pad_full)
        cx1_f = min(w, int(math.ceil(cbb_s[2] * inv_sx)) + pad_full)
        cy1_f = min(h, int(math.ceil(cbb_s[3] * inv_sy)) + pad_full)
        combined_bbox = (cx0_f, cy0_f, cx1_f, cy1_f)
    else:
        combined_bbox = (0, 0, w, h)

    gray_ink_ret = _compute_grayscale_ink_retention(rgb_small, bytes(combined_bytes), dark_thr=dark_thr) if is_gray else None

    return {
        "applied": True,
        "mode": mode,
        "is_grayscale": is_gray,
        "grayscale_ink_retention_pct": gray_ink_ret,
        "fill_color": fill_color,
        "fragments": fragments_out,
        "combined_mask_small": Image.frombytes("L", (sw, sh), bytes(combined_bytes)),
        "combined_bbox": combined_bbox,
        "rejected_labels_count": rejected_labels_count,
    }


def apply_fragment_mask(
    img: Image.Image,
    mask_small: Image.Image,
    fill_color: Tuple[int, int, int],
    crop_bbox: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[Image.Image, Image.Image]:
    """
    C-level `Image.composite` application of a downscaled parchment mask onto the full-res
    image (replacing mount/label/blue-tear pixels with parchment-matched `fill_color`),
    returning `(masked_cropped_img, cropped_mask_small)` with minimal memory footprint.
    """
    w, h = img.size
    sw, sh = mask_small.size
    if crop_bbox is not None:
        x0, y0, x1, y1 = crop_bbox
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, max(x0 + 4, x1)), min(h, max(y0 + 4, y1))
        src = img.crop((x0, y0, x1, y1))
        sx0 = max(0, int(math.floor(x0 * sw / float(w))))
        sy0 = max(0, int(math.floor(y0 * sh / float(h))))
        sx1 = min(sw, max(sx0 + 2, int(math.ceil(x1 * sw / float(w)))))
        sy1 = min(sh, max(sy0 + 2, int(math.ceil(y1 * sh / float(h)))))
        sub_mask_small = mask_small.crop((sx0, sy0, sx1, sy1))
    else:
        src = img
        sub_mask_small = mask_small

    cw, ch = src.size
    full_mask = sub_mask_small.resize((cw, ch), Image.Resampling.BILINEAR)
    # Crisp soft-threshold to avoid fuzzy double-edges while keeping C-speed LUT
    full_mask = full_mask.point(lambda v: 255 if v >= 128 else 0)
    if src.mode == "L":
        gl = (fill_color[0] + fill_color[1] + fill_color[2]) // 3
        bg = Image.new("L", (cw, ch), gl)
        out = Image.composite(src, bg, full_mask)
    else:
        rgb = src.convert("RGB")
        bg = Image.new("RGB", (cw, ch), fill_color)
        out = Image.composite(rgb, bg, full_mask)
    return out, sub_mask_small


def estimate_kraken_baseline_slope_deg(path: Path) -> Optional[float]:
    """
    Estimate median text baseline tilt angle (degrees, CCW-positive to match PIL rotate)
    from a Kraken HTR JSON or ALTO-XML file for cross-checking auto-deskew.
    """
    if not path.exists():
        return None
    slopes: List[float] = []
    if path.suffix.lower() == ".xml":
        try:
            root = ET.parse(str(path)).getroot()
        except Exception:
            return None
        for el in root.iter():
            if not el.tag.endswith("TextLine"):
                continue
            b_str = el.attrib.get("BASELINE", "").strip()
            if not b_str:
                continue
            nums = [float(t) for t in re.split(r"[\s,]+", b_str) if t]
            if len(nums) >= 4:
                x0, y0 = nums[0], nums[1]
                x1, y1 = nums[-2], nums[-1]
                if x1 < x0:
                    x0, y0, x1, y1 = x1, y1, x0, y0
                if (x1 - x0) >= 40.0:
                    slopes.append(math.degrees(math.atan2(y1 - y0, x1 - x0)))
    else:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        lines = raw.get("detailed_lines") or raw.get("lines") or raw.get("boxes") or [] if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        for ln in lines:
            if not isinstance(ln, dict):
                continue
            bl = ln.get("baseline")
            if isinstance(bl, list) and len(bl) >= 2:
                try:
                    x0, y0 = float(bl[0][0]), float(bl[0][1])
                    x1, y1 = float(bl[-1][0]), float(bl[-1][1])
                except (TypeError, ValueError, IndexError):
                    continue
                if x1 < x0:
                    x0, y0, x1, y1 = x1, y1, x0, y0
                if (x1 - x0) >= 40.0:
                    slopes.append(math.degrees(math.atan2(y1 - y0, x1 - x0)))
    if len(slopes) < 3:
        return None
    slopes.sort()
    return round(slopes[len(slopes) // 2], 2)


def _median_image_bg_color(img: Image.Image, mask_small: Optional[Image.Image] = None) -> Any:
    """Compute a safe median/75th-percentile background color for rotation fill (NEVER hardcoded 255!)."""
    w, h = img.size
    sw = min(160, max(16, w))
    sh = min(160, max(16, int(round(h * (sw / max(1, w))))))
    if img.mode == "L":
        sm = img.resize((sw, sh), Image.Resampling.BILINEAR)
        mb = mask_small.resize((sw, sh), Image.Resampling.NEAREST).tobytes() if mask_small is not None else None
        vals = [v for i, v in enumerate(sm.tobytes()) if mb is None or mb[i] >= 128]
        if not vals:
            vals = list(sm.tobytes())
        vals.sort()
        return vals[min(len(vals) - 1, int(0.65 * len(vals)))]
    sm = img.convert("RGB").resize((sw, sh), Image.Resampling.BILINEAR)
    mb = mask_small.resize((sw, sh), Image.Resampling.NEAREST).tobytes() if mask_small is not None else None
    raw = sm.tobytes()
    rs: List[int] = []
    gs: List[int] = []
    bs: List[int] = []
    for i in range(sw * sh):
        if mb is None or mb[i] >= 128:
            off = i * 3
            rs.append(raw[off])
            gs.append(raw[off + 1])
            bs.append(raw[off + 2])
    if not rs:
        rs = list(raw[0::3])
        gs = list(raw[1::3])
        bs = list(raw[2::3])
    rs.sort()
    gs.sort()
    bs.sort()
    p = min(len(rs) - 1, int(0.65 * len(rs)))
    return (rs[p], gs[p], bs[p])


def auto_deskew_detailed(
    img: Image.Image,
    max_angle: float = 10.0,
    coarse_step: float = 1.0,
    fine_step: float = 0.25,
    min_gain_pct: float = 2.0,
    mask_small: Optional[Image.Image] = None,
) -> Tuple[Image.Image, float, float, bool]:
    """
    Coarse-to-fine (±10° default) ink-map deskew (v4.5):
    - Scores ONLY the local-background-subtracted ink map inside the parchment mask and
      central 72% interior window, with zero-filled rotation corners (`fillcolor=0`).
      Eliminates the dark-background white-triangle bug that pinned skew to ±max_angle!
    - Rejects boundary-clamped solutions (`abs(angle) >= max_angle - 0.15`) back to 0.0°
      with a clear warning.
    - Applies calibrated relative variance-gain significance floor (`min_gain_pct`, default
      2.0%) so genuine 0.5°–2° tilts on faded fragments are corrected while straight pages
      stay untouched.
    - Rotates the full image using its median background tone (never hardcoded 255).
    Returns `(image, angle_deg, gain_pct, boundary_rejected)`.
    """
    gray = img.convert("L")
    w, h = gray.size
    if w < 64 or h < 64:
        return img, 0.0, 0.0, False

    scale = min(1.0, 720.0 / max(w, h))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    small = gray.resize((sw, sh), Image.Resampling.BILINEAR)

    # Local-background-subtracted ink map (C-level BoxBlur, zero scipy)
    blur_r = max(6, min(22, min(sw, sh) // 22))
    local_bg = small.filter(ImageFilter.BoxBlur(radius=blur_r))
    sb = small.tobytes()
    bb = local_bg.tobytes()
    mb = mask_small.resize((sw, sh), Image.Resampling.NEAREST).tobytes() if mask_small is not None else None

    # Interior 72% scoring box (keeps rotated corners strictly out of projection)
    mx = max(2, int(sw * 0.14))
    my = max(2, int(sh * 0.14))
    ix0, ix1 = mx, max(mx + 8, sw - mx)
    iy0, iy1 = my, max(my + 8, sh - my)

    ink = bytearray(sw * sh)
    for i in range(sw * sh):
        if mb is not None and mb[i] < 128:
            continue
        diff = bb[i] - sb[i]
        if diff > 6:
            ink[i] = 255 if diff > 255 else diff
    ink_im = Image.frombytes("L", (sw, sh), bytes(ink))

    def _score_angle(ang: float) -> float:
        rot = ink_im if abs(ang) < 1e-6 else ink_im.rotate(ang, resample=Image.Resampling.BILINEAR, fillcolor=0)
        crop = rot.crop((ix0, iy0, ix1, iy1))
        cw, ch = crop.size
        cd = crop.tobytes()
        prof = [sum(cd[y * cw : (y + 1) * cw]) / float(cw) for y in range(ch)]
        mean = sum(prof) / max(1, ch)
        return sum((v - mean) ** 2 for v in prof) / max(1, ch)

    base_score = _score_angle(0.0)
    if base_score <= 1e-6:
        return img, 0.0, 0.0, False

    # Stage 1: coarse sweep across ±max_angle
    best_angle = 0.0
    best_score = base_score
    coarse_steps = max(2, int(round((2.0 * max_angle) / max(0.25, coarse_step))))
    for i in range(coarse_steps + 1):
        ang = -max_angle + i * (2.0 * max_angle / coarse_steps)
        sc = _score_angle(ang)
        if sc > best_score:
            best_score = sc
            best_angle = ang

    # Stage 2: fine sweep around coarse optimum
    f_lo = max(-max_angle, best_angle - max(coarse_step * 1.25, 1.0))
    f_hi = min(max_angle, best_angle + max(coarse_step * 1.25, 1.0))
    f_step = max(0.1, fine_step)
    n_fine = max(2, int(round((f_hi - f_lo) / f_step)))
    for i in range(n_fine + 1):
        ang = f_lo + i * ((f_hi - f_lo) / n_fine)
        sc = _score_angle(ang)
        if sc > best_score:
            best_score = sc
            best_angle = ang

    gain_pct = ((best_score - base_score) / max(base_score, 1e-9)) * 100.0

    # Reject boundary-clamped result (landing on ±max_angle cliff indicates failure, not true tilt)
    if abs(best_angle) >= (max_angle - 0.15):
        print(
            f"WARNING [DESKEW-BOUNDARY]: Deskew optimum hit search limit ({best_angle:+.2f}deg vs ±{max_angle:.1f}deg, "
            f"gain={gain_pct:+.1f}%). Rejecting boundary clamp and leaving image at 0.0deg.",
            file=sys.stderr,
        )
        return img, 0.0, round(gain_pct, 2), True

    if abs(best_angle) < 0.25 or gain_pct < min_gain_pct:
        return img, 0.0, round(gain_pct, 2), False

    bg = _median_image_bg_color(img, mask_small=mask_small)
    rot_full = img.rotate(best_angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg)
    return rot_full, round(best_angle, 2), round(gain_pct, 2), False


def auto_deskew(
    img: Image.Image,
    max_angle: float = 10.0,
    step: float = 0.5,
    min_gain_pct: float = 2.0,
    mask_small: Optional[Image.Image] = None,
) -> Tuple[Image.Image, float]:
    """Backward-compatible wrapper around `auto_deskew_detailed`."""
    rot, ang, _gain, _rej = auto_deskew_detailed(
        img,
        max_angle=max_angle,
        coarse_step=max(0.5, step * 2.0),
        fine_step=min(0.25, step),
        min_gain_pct=min_gain_pct,
        mask_small=mask_small,
    )
    return rot, ang


def apply_clahe_gray(gray: Image.Image, grid_x: int = 8, grid_y: int = 8, clip_limit: float = 2.5) -> Image.Image:
    """
    Pure-Python + Pillow Tile-Based Contrast-Limited Adaptive Histogram Equalization (CLAHE).
    Dramatically improves faded iron-gall ink across water-stained or unevenly illuminated folios.
    """
    w, h = gray.size
    if w < 32 or h < 32:
        return ImageOps.equalize(gray)
    gx = max(2, min(grid_x, w // 16))
    gy = max(2, min(grid_y, h // 16))
    tile_w = w / gx
    tile_h = h / gy
    data = gray.tobytes()

    # Build clipped CDF lookup table for each tile
    cdfs: List[List[List[int]]] = []
    for ty in range(gy):
        row_cdfs: List[List[int]] = []
        y0 = int(round(ty * tile_h))
        y1 = int(round((ty + 1) * tile_h))
        for tx in range(gx):
            x0 = int(round(tx * tile_w))
            x1 = int(round((tx + 1) * tile_w))
            hist = [0] * 256
            count = 0
            for y in range(y0, y1):
                off = y * w
                for x in range(x0, x1):
                    hist[data[off + x]] += 1
                    count += 1
            if count == 0:
                row_cdfs.append(list(range(256)))
                continue
            limit = max(1, int(round(clip_limit * (count / 256.0))))
            excess = 0
            for b in range(256):
                if hist[b] > limit:
                    excess += hist[b] - limit
                    hist[b] = limit
            add_per_bin = excess // 256
            rem = excess - add_per_bin * 256
            for b in range(256):
                hist[b] += add_per_bin + (1 if b < rem else 0)
            lut = [0] * 256
            acc = 0
            for b in range(256):
                acc += hist[b]
                lut[b] = min(255, int(round((acc * 255.0) / count)))
            row_cdfs.append(lut)
        cdfs.append(row_cdfs)

    # Bilinear interpolation across tile centers
    out = bytearray(w * h)
    for y in range(h):
        fy = (y + 0.5) / tile_h - 0.5
        ty0 = max(0, min(gy - 1, int(math.floor(fy))))
        ty1 = min(gy - 1, ty0 + 1)
        wy = max(0.0, min(1.0, fy - ty0)) if ty1 > ty0 else 0.0
        wy0 = 1.0 - wy
        off = y * w
        for x in range(w):
            fx = (x + 0.5) / tile_w - 0.5
            tx0 = max(0, min(gx - 1, int(math.floor(fx))))
            tx1 = min(gx - 1, tx0 + 1)
            wx = max(0.0, min(1.0, fx - tx0)) if tx1 > tx0 else 0.0
            v = data[off + x]
            c00 = cdfs[ty0][tx0][v]
            c10 = cdfs[ty0][tx1][v]
            c01 = cdfs[ty1][tx0][v]
            c11 = cdfs[ty1][tx1][v]
            top = c00 * (1.0 - wx) + c10 * wx
            bot = c01 * (1.0 - wx) + c11 * wx
            out[off + x] = int(round(top * wy0 + bot * wy))
    return Image.frombytes("L", (w, h), bytes(out))


def enhance_image(img: Image.Image, ink_mode: str, use_clahe: bool = False) -> Tuple[Image.Image, Image.Image]:
    rgb = img.convert("RGB")
    enhanced = ImageOps.autocontrast(rgb, cutoff=1)
    if ink_mode in ("faded", "brown"):
        enhanced = ImageEnhance.Contrast(enhanced).enhance(1.55)
        enhanced = ImageEnhance.Sharpness(enhanced).enhance(1.8)
    else:
        enhanced = ImageEnhance.Contrast(enhanced).enhance(1.3)
        enhanced = ImageEnhance.Sharpness(enhanced).enhance(1.4)
    gray = ImageOps.autocontrast(enhanced.convert("L"), cutoff=2)
    if use_clahe or ink_mode == "faded":
        gray = apply_clahe_gray(gray)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=1.5, percent=130, threshold=3))
    return enhanced, gray


def extract_red_ink(img: Image.Image) -> Image.Image:
    """Highlight reddish rubrics by computing R - max(G, B)."""
    rgb = img.convert("RGB")
    r, g, b = rgb.split()
    r_b, g_b, b_b = r.tobytes(), g.tobytes(), b.tobytes()
    out = bytes(max(0, min(255, 255 - max(0, rv - max(gv, bv)) * 4)) for rv, gv, bv in zip(r_b, g_b, b_b))
    res = Image.frombytes("L", rgb.size, out)
    return ImageOps.autocontrast(res, cutoff=1)


def extract_rgb_channels(img: Image.Image, out_dir: Path) -> List[Path]:
    """
    Export separated R, G, B grayscale channels plus a palimpsest difference map (B - R)
    useful for separating faded iron-gall undertext or red rubrics from parchment stains.
    """
    ch_dir = out_dir / "channels"
    ch_dir.mkdir(parents=True, exist_ok=True)
    rgb = img.convert("RGB")
    r, g, b = rgb.split()
    saved: List[Path] = []
    for name, ch in (("ch_R.png", r), ("ch_G.png", g), ("ch_B.png", b)):
        p = ch_dir / name
        _save_png_fast(ImageOps.autocontrast(ch, cutoff=1), p)
        saved.append(p)
    # Palimpsest / iron-gall vs warm-stain difference: emphasize where Blue drops relative to Red
    # Uses Pillow's C-speed RGB->L matrix conversion (zero 27M pure-Python loop on master scans!)
    p_diff = ch_dir / "ch_palimpsest_diff.png"
    diff_im = rgb.convert("L", matrix=(-2.0, 0.0, 2.0, 128.0))
    _save_png_fast(ImageOps.autocontrast(diff_im, cutoff=1), p_diff)
    saved.append(p_diff)
    return saved


def _jacobi_eigen_3x3(cov: List[List[float]]) -> List[Tuple[float, List[float]]]:
    """Exact Jacobi eigendecomposition for a symmetric 3x3 covariance matrix (pure stdlib)."""
    a = [row[:] for row in cov]
    v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for _ in range(30):
        # Find largest off-diagonal entry
        p, q = 0, 1
        max_val = abs(a[0][1])
        for i, j in ((0, 2), (1, 2)):
            if abs(a[i][j]) > max_val:
                max_val = abs(a[i][j])
                p, q = i, j
        if max_val < 1e-10:
            break
        diff = a[q][q] - a[p][p]
        if abs(diff) < 1e-12:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * a[p][q], diff)
        c = math.cos(theta)
        s = math.sin(theta)
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0
        for k in range(3):
            if k != p and k != q:
                akp, akq = a[k][p], a[k][q]
                a[k][p] = a[p][k] = c * akp - s * akq
                a[k][q] = a[q][k] = s * akp + c * akq
        for k in range(3):
            vkp, vkq = v[k][p], v[k][q]
            v[k][p] = c * vkp - s * vkq
            v[k][q] = s * vkp + c * vkq
    pairs = [(a[i][i], [v[0][i], v[1][i], v[2][i]]) for i in range(3)]
    pairs.sort(key=lambda item: item[0], reverse=True)
    return pairs


def compute_rgb_pca_components(img: Image.Image) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """
    Computes 3 orthogonal RGB Principal Component images (PC1, PC2, PC3):
      - PC1: dominant luminance / parchment illumination axis
      - PC2: chromatic ink-vs-stain separation (strong on faded iron-gall & rubrics)
      - PC3: orthogonal residual axis (surfaces faint palimpsest undertext & censored strokes)
    Works with pure Pillow + stdlib (uses NumPy automatically if installed).
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    # Sample covariance on a downscaled proxy (<= 400px) for speed, then project full image
    scale = min(1.0, 400.0 / max(w, h, 1))
    sw, sh = max(4, int(w * scale)), max(4, int(h * scale))
    small = rgb.resize((sw, sh), Image.Resampling.BILINEAR)
    s_bytes = small.tobytes()
    n = sw * sh
    sr = sg = sb = 0.0
    for i in range(0, len(s_bytes), 3):
        sr += s_bytes[i]
        sg += s_bytes[i + 1]
        sb += s_bytes[i + 2]
    mr, mg, mb = sr / n, sg / n, sb / n
    c00 = c01 = c02 = c11 = c12 = c22 = 0.0
    for i in range(0, len(s_bytes), 3):
        dr = s_bytes[i] - mr
        dg = s_bytes[i + 1] - mg
        db = s_bytes[i + 2] - mb
        c00 += dr * dr
        c01 += dr * dg
        c02 += dr * db
        c11 += dg * dg
        c12 += dg * db
        c22 += db * db
    inv = 1.0 / max(1, n - 1)
    cov = [
        [c00 * inv, c01 * inv, c02 * inv],
        [c01 * inv, c11 * inv, c12 * inv],
        [c02 * inv, c12 * inv, c22 * inv],
    ]
    eig = _jacobi_eigen_3x3(cov)
    vecs = [vec for _, vec in eig]

    # Estimate 1st..99th percentile stretch bounds on the <=400px proxy (instantaneous!)
    proxy_bounds: List[Tuple[float, float]] = []
    for vec in vecs:
        vr, vg, vb = vec
        pvals = [
            (s_bytes[i] - mr) * vr + (s_bytes[i + 1] - mg) * vg + (s_bytes[i + 2] - mb) * vb
            for i in range(0, len(s_bytes), 3)
        ]
        pvals.sort()
        lo = pvals[int(0.01 * (len(pvals) - 1))] if pvals else -1.0
        hi = pvals[int(0.99 * (len(pvals) - 1))] if pvals else 1.0
        proxy_bounds.append((lo, hi))

    try:
        import numpy as np  # type: ignore

        arr = np.asarray(rgb, dtype=np.float32) - np.array([mr, mg, mb], dtype=np.float32)
        comps: List[Image.Image] = []
        for vec, (lo, hi) in zip(vecs, proxy_bounds):
            proj = arr @ np.array(vec, dtype=np.float32)
            span = max(1e-5, hi - lo)
            norm = np.clip((proj - lo) * (255.0 / span), 0, 255).astype(np.uint8)
            comps.append(Image.fromarray(norm, mode="L"))
        return comps[0], comps[1], comps[2]
    except ImportError:
        pass

    # Pure-Pillow C-speed linear projection fallback (~0.1s on 4584x6076 vs >120s in pure Python!)
    imgs: List[Image.Image] = []
    for vec, (lo, hi) in zip(vecs, proxy_bounds):
        vr, vg, vb = vec
        span = max(1e-5, hi - lo)
        scale_f = 255.0 / span
        a = vr * scale_f
        b = vg * scale_f
        c = vb * scale_f
        offset = -(mr * vr + mg * vg + mb * vb + lo) * scale_f
        im_c = rgb.convert("L", matrix=(a, b, c, offset))
        imgs.append(ImageOps.autocontrast(im_c, cutoff=1))
    return imgs[0], imgs[1], imgs[2]


def extract_pca_channels(
    img: Image.Image,
    out_dir: Path,
    pca_components: Optional[Tuple[Image.Image, Image.Image, Image.Image]] = None,
) -> List[Path]:
    """Saves PC1 (parchment), PC2 (primary chromatic ink), and PC3 (palimpsest/faded undertext)."""
    ch_dir = out_dir / "channels"
    ch_dir.mkdir(parents=True, exist_ok=True)
    pc1, pc2, pc3 = pca_components if pca_components is not None else compute_rgb_pca_components(img)
    saved: List[Path] = []
    for name, im in (
        ("pca_pc1_parchment.png", pc1),
        ("pca_pc2_primary_ink.png", pc2),
        ("pca_pc3_undertext_faded.png", pc3),
    ):
        p = ch_dir / name
        _save_png_fast(im, p)
        saved.append(p)
    return saved


def select_best_bled_ink_channel(
    img: Image.Image,
    pca_components: Optional[Tuple[Image.Image, Image.Image, Image.Image]] = None,
) -> Tuple[str, Image.Image]:
    """
    For paper manuscripts with feathered/soaked ink (`--ink-mode bled`), Sauvola binarization
    turns ink halos into solid blobs. Evaluate R/G/B and PCA PC1/PC2 (explicitly excluding
    `pca_pc3`, which is reserved for palimpsest/undertext and amplifies JPEG/chromatic paper
    noise!) using a noise-resistant text-vs-smooth-paper contrast-to-noise ratio (SNR) weighted
    by horizontal line-row modulation, and return the single crispest non-binarized grayscale
    auxiliary channel (used as segmentation aid + saved as `03_best_bled_channel.png`).
    """
    rgb = img.convert("RGB")
    r, g, b = rgb.split()
    pc1, pc2, _pc3 = pca_components if pca_components is not None else compute_rgb_pca_components(rgb)
    candidates = [
        ("ch_R", ImageOps.autocontrast(r, cutoff=1)),
        ("ch_G", ImageOps.autocontrast(g, cutoff=1)),
        ("ch_B", ImageOps.autocontrast(b, cutoff=1)),
        ("pca_pc1", pc1),
        ("pca_pc2", pc2),
    ]

    lum_full = rgb.convert("L")
    sw0 = min(lum_full.width, 480)
    sh0 = max(12, int(lum_full.height * (sw0 / max(1, lum_full.width))))
    lum_sm = lum_full.resize((sw0, sh0), Image.Resampling.BILINEAR)
    x0, x1 = int(sw0 * 0.10), max(int(sw0 * 0.90), int(sw0 * 0.10) + 4)
    y0, y1 = int(sh0 * 0.10), max(int(sh0 * 0.90), int(sh0 * 0.10) + 4)
    lum_b = lum_sm.tobytes()
    step_y = max(1, (y1 - y0) // 60)
    step_x = max(1, (x1 - x0) // 60)
    sample_idx = [y * sw0 + x for y in range(y0, y1, step_y) for x in range(x0, x1, step_x)]
    lum_vals = [float(lum_b[idx]) for idx in sample_idx]
    n_lum = max(1, len(lum_vals))
    lum_mean = sum(lum_vals) / float(n_lum)
    lum_var = sum((v - lum_mean) ** 2 for v in lum_vals)
    lum_std = math.sqrt(lum_var)

    best_name = "ch_R"
    best_im = candidates[0][1]
    best_score = -1.0
    for name, ch in candidates:
        sm = ch.resize((sw0, sh0), Image.Resampling.BILINEAR)
        raw_b = sm.tobytes()
        ch_vals = [float(raw_b[idx]) for idx in sample_idx]
        if not ch_vals:
            continue

        # Compute Pearson correlation with optical luminance inside the page interior:
        # 1) Orients PCA eigenvectors deterministically (sign is arbitrary in PCA) so bright=paper, dark=ink.
        # 2) Rejects orthogonal stain/chromatic-noise components (e.g., PC2 when ink & paper are collinear
        #    in RGB, where PC2 isolates water stains and erases real ink!).
        ch_mean = sum(ch_vals) / float(len(ch_vals))
        ch_std = math.sqrt(sum((v - ch_mean) ** 2 for v in ch_vals))
        if lum_std > 1e-3 and ch_std > 1e-3:
            cov = sum((lv - lum_mean) * (cv - ch_mean) for lv, cv in zip(lum_vals, ch_vals))
            r_lum = cov / (lum_std * ch_std)
        else:
            r_lum = 0.0
        if abs(r_lum) < 0.55:
            continue

        orient_im = ch
        sm_eval = sm
        if r_lum < 0.0:
            orient_im = ImageOps.invert(ch)
            sm_eval = ImageOps.invert(sm)
            r_lum = -r_lum

        # Local smooth-paper background subtraction isolates true dark text strokes from
        # high-frequency chromatic/JPEG paper grain (which inflates `d_p75` background noise!)
        bg = sm_eval.filter(ImageFilter.BoxBlur(radius=max(7, min(20, sw0 // 28))))
        s_b = sm_eval.tobytes()
        b_b = bg.tobytes()
        diffs_int: List[int] = []
        for y in range(y0, y1):
            off = y * sw0
            for x in range(x0, x1):
                d = b_b[off + x] - s_b[off + x]
                diffs_int.append(d if d > 0 else 0)
        if not diffs_int:
            continue
        sample_d = sorted(diffs_int[:: max(1, len(diffs_int) // 4000)])
        n_s = len(sample_d)
        d_p75 = float(sample_d[int(0.75 * (n_s - 1))])
        d_p99 = float(sample_d[min(n_s - 1, int(0.99 * (n_s - 1)))])
        bg_noise = max(2.0, d_p75)
        ink_contrast = max(0.0, d_p99 - d_p75)
        if ink_contrast < 12.0:
            continue
        snr = ink_contrast / bg_noise

        # Horizontal text-line row modulation: genuine handwriting creates strong alternating
        # ink rows & blank interline valleys; uniform chromatic/JPEG noise has flat rows.
        ink_thr = max(10.0, d_p75 * 2.4 + 5.0)
        iw = max(1, x1 - x0)
        row_fracs: List[float] = []
        for y in range(y0, y1):
            off = y * sw0
            hits = sum(1 for x in range(x0, x1) if (b_b[off + x] - s_b[off + x]) >= ink_thr)
            row_fracs.append(hits / float(iw))
        r_mean = sum(row_fracs) / float(max(1, len(row_fracs)))
        r_var = sum((rf - r_mean) ** 2 for rf in row_fracs) / float(max(1, len(row_fracs)))
        row_mod = math.sqrt(r_var) / max(0.012, r_mean)

        score = snr * (0.35 + min(2.0, row_mod)) * (ink_contrast / 64.0) * r_lum
        if score > best_score:
            best_score = score
            best_name = name
            best_im = orient_im
    # Light gentle sharpening without thresholding halos
    polished = best_im.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=4))
    return best_name, polished


def estimate_background_unevenness(img: Image.Image) -> Tuple[float, float]:
    """
    Fast (<8ms) illumination & water-stain probe across a 7x7 grid of 85th-percentile
    paper-background luminance values. Used by `--bg-normalize auto` so clean, evenly-lit
    scans pay ZERO extra processing time while water-stained/folded/vignetted folios
    (such as BL Or. 2525) get automatically cleaned.
    Returns (bg_std, bg_range).
    """
    gray = img.convert("L")
    sw = min(280, max(35, gray.width))
    sh = max(35, int(gray.height * (sw / max(1, gray.width))))
    sm = gray.resize((sw, sh), Image.Resampling.BILINEAR)
    data = sm.tobytes()
    gx, gy = 7, 7
    cell_w = max(1, sw // gx)
    cell_h = max(1, sh // gy)
    bg_vals: List[float] = []
    for r in range(gy):
        y0 = r * cell_h
        y1 = sh if r == gy - 1 else (r + 1) * cell_h
        for c in range(gx):
            x0 = c * cell_w
            x1 = sw if c == gx - 1 else (c + 1) * cell_w
            vals = []
            for y in range(y0, y1):
                off = y * sw
                vals.extend(data[off + x0 : off + x1])
            if vals:
                vals.sort()
                # 85th percentile approximates paper background without ink interference
                bg_vals.append(float(vals[int(0.85 * (len(vals) - 1))]))
    if len(bg_vals) < 4:
        return 0.0, 0.0
    mean_v = sum(bg_vals) / len(bg_vals)
    var_v = sum((v - mean_v) ** 2 for v in bg_vals) / len(bg_vals)
    return math.sqrt(var_v), max(bg_vals) - min(bg_vals)


def normalize_background(img: Image.Image) -> Image.Image:
    """
    Flattens uneven parchment illumination, water stains, and spine fold shadows using a
    fast coarse Rolling-Ball paper-surface estimate (MaxFilter + wide GaussianBlur on a
    downsampled canvas, upsampled smoothly) followed by per-channel illumination division.
    Uses vectorized NumPy or Pillow C ImageMath when available so 4584x6076 master scans
    complete in <1s instead of stalling in a pure-Python pixel loop.
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    scale = min(1.0, 260.0 / max(w, h))
    sw, sh = max(24, int(w * scale)), max(24, int(h * scale))
    small = rgb.resize((sw, sh), Image.Resampling.BILINEAR)
    # Morphological max + broad blur estimates local paper illumination without ink strokes
    paper_est = small.filter(ImageFilter.MaxFilter(size=7)).filter(ImageFilter.GaussianBlur(radius=9))
    bg_full = paper_est.resize((w, h), Image.Resampling.BILINEAR)

    # Compute target paper brightness per channel from 75th percentile of paper_est
    p_bytes = paper_est.tobytes()
    targets: List[int] = []
    for ch in range(3):
        ch_vals = sorted(p_bytes[ch::3])
        t = ch_vals[int(0.75 * (len(ch_vals) - 1))] if ch_vals else 235
        targets.append(max(195, min(244, t)))

    try:
        import numpy as np  # type: ignore

        src_arr = np.asarray(rgb, dtype=np.float32)
        bg_arr = np.maximum(40.0, np.asarray(bg_full, dtype=np.float32))
        tgt = np.array(targets, dtype=np.float32).reshape(1, 1, 3)
        res = np.clip((src_arr * tgt) / bg_arr, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(res, mode="RGB")
    except ImportError:
        pass

    try:
        from PIL import ImageMath

        sr, sg, sb = rgb.split()
        br, bg_c, bb = bg_full.split()
        out_chs = []
        for s_ch, b_ch, t_val in ((sr, br, targets[0]), (sg, bg_c, targets[1]), (sb, bb, targets[2])):
            b_clamp = b_ch.point(lambda v: 40 if v < 40 else v)
            if hasattr(ImageMath, "lambda_eval"):
                res_ch = ImageMath.lambda_eval(
                    lambda args, tv=float(t_val): args["convert"](
                        args["min"](args["int"]((args["float"](args["a"]) * tv) / args["float"](args["b"])), 255),
                        "L",
                    ),
                    a=s_ch,
                    b=b_clamp,
                )
            else:
                res_ch = ImageMath.eval(f"convert(min(int(float(a) * {float(t_val)} / float(b)), 255), 'L')", a=s_ch, b=b_clamp)
            out_chs.append(res_ch)
        return Image.merge("RGB", tuple(out_chs))
    except Exception:
        pass

    src_bytes = rgb.tobytes()
    bg_bytes = bg_full.tobytes()
    out = bytearray(len(src_bytes))
    t0, t1, t2 = targets
    for i in range(0, len(src_bytes), 3):
        v0 = (src_bytes[i] * t0) // max(40, bg_bytes[i])
        v1 = (src_bytes[i + 1] * t1) // max(40, bg_bytes[i + 1])
        v2 = (src_bytes[i + 2] * t2) // max(40, bg_bytes[i + 2])
        out[i] = 255 if v0 > 255 else v0
        out[i + 1] = 255 if v1 > 255 else v1
        out[i + 2] = 255 if v2 > 255 else v2
    return Image.frombytes("RGB", (w, h), bytes(out))


def extract_alto_polygon_lines(
    img: Image.Image,
    alto_path: Path,
    out_dir: Path,
    pad: int = 4,
    group_size: int = 5,
) -> Dict[str, Any]:
    """
    Extracts curved baseline-polygon line crops directly from a Kraken / `sofer_mahir`
    ALTO-XML file (`<TextLine><Shape><Polygon POINTS="..."/>`), masking out encroaching
    ascenders/descenders from adjacent curved lines onto a parchment-matched canvas.
    """
    tree = ET.parse(str(alto_path))
    root = tree.getroot()
    rgb = img.convert("RGB")
    w, h = rgb.size

    # Estimate gentle parchment fill color from border/high percentile
    sm = rgb.resize((min(120, w), max(16, int(h * (min(120, w) / max(1, w))))), Image.Resampling.BILINEAR)
    sb = sm.tobytes()
    bg_color = tuple(
        sorted(sb[ch::3])[int(0.85 * (len(sb) // 3 - 1))] if len(sb) >= 3 else 245
        for ch in range(3)
    )

    poly_dir = out_dir / "polygon_lines"
    poly_dir.mkdir(parents=True, exist_ok=True)
    extracted: List[Dict[str, Any]] = []
    line_imgs: List[Image.Image] = []

    idx = 0
    for el in root.iter():
        if not el.tag.endswith("TextLine"):
            continue
        pts_str = ""
        for child in el.iter():
            if child.tag.endswith("Polygon") and child.attrib.get("POINTS"):
                pts_str = child.attrib["POINTS"]
                break
        coords: List[Tuple[int, int]] = []
        if pts_str:
            nums = [int(round(float(tok))) for tok in re.split(r"[\s,]+", pts_str.strip()) if tok]
            for j in range(0, len(nums) - 1, 2):
                coords.append((max(0, min(w - 1, nums[j])), max(0, min(h - 1, nums[j + 1]))))
        if len(coords) < 3:
            # Fall back to TextLine HPOS/VPOS/WIDTH/HEIGHT rectangle if Polygon is absent
            try:
                lx = int(round(float(el.attrib.get("HPOS", "0"))))
                ly = int(round(float(el.attrib.get("VPOS", "0"))))
                lw = int(round(float(el.attrib.get("WIDTH", "0"))))
                lh = int(round(float(el.attrib.get("HEIGHT", "0"))))
                if lw > 4 and lh > 4:
                    coords = [(lx, ly), (lx + lw, ly), (lx + lw, ly + lh), (lx, ly + lh)]
            except ValueError:
                continue
        if len(coords) < 3:
            continue

        xs = [p[0] for p in coords]
        ys = [p[1] for p in coords]
        x0 = max(0, min(xs) - pad)
        y0 = max(0, min(ys) - pad)
        x1 = min(w, max(xs) + pad)
        y1 = min(h, max(ys) + pad)
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue

        idx += 1
        crop = rgb.crop((x0, y0, x1, y1))
        mask = Image.new("L", (x1 - x0, y1 - y0), 0)
        rel_poly = [(px - x0, py - y0) for px, py in coords]
        ImageDraw.Draw(mask).polygon(rel_poly, fill=255)
        canvas = Image.new("RGB", (x1 - x0, y1 - y0), bg_color)
        canvas.paste(crop, (0, 0), mask=mask)
        fname = f"line_{idx:03d}.png"
        canvas.save(poly_dir / fname)
        line_imgs.append(canvas)
        extracted.append({"line_no": idx, "id": el.attrib.get("ID", fname), "file": fname, "bbox": [x0, y0, x1, y1]})

    groups_written = 0
    if group_size > 0 and line_imgs:
        grp_dir = out_dir / "polygon_groups"
        grp_dir.mkdir(parents=True, exist_ok=True)
        for gi, start_i in enumerate(range(0, len(line_imgs), group_size), start=1):
            batch = line_imgs[start_i : start_i + group_size]
            max_w = max(im.width for im in batch)
            total_h = sum(im.height + 6 for im in batch) + 8
            gutter = 42
            strip = Image.new("RGB", (max_w + gutter, total_h), bg_color)
            draw = ImageDraw.Draw(strip)
            cy = 4
            for offset, im in enumerate(batch):
                strip.paste(im, (max_w - im.width, cy))
                draw.text((max_w + 8, cy + max(2, im.height // 2 - 6)), f"{start_i + offset + 1}", fill=(200, 0, 0))
                cy += im.height + 6
            strip.save(grp_dir / f"poly_group_{gi:02d}_L{start_i + 1:02d}-{start_i + len(batch):02d}.png")
            groups_written += 1

    manifest = {"alto": str(alto_path), "lines_extracted": len(extracted), "groups_written": groups_written, "lines": extracted}
    (out_dir / "polygon_lines_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def detect_text_block_bounds(img: Image.Image) -> Tuple[int, int, int, int]:
    """
    Locates the parchment/paper folio interior by trimming solid black photography borders,
    white-on-black library caption bars (e.g. BL/OPenn top strip), and dark binding edges.
    Returns (x0, y0, x1, y1) in original image coordinates.
    """
    gray = img.convert("L")
    w, h = gray.size
    if w < 120 or h < 120:
        return (0, 0, w, h)
    scale = min(1.0, 600.0 / max(w, h))
    sw, sh = max(20, int(w * scale)), max(20, int(h * scale))
    sm = gray.resize((sw, sh), Image.Resampling.BILINEAR)
    data = sm.tobytes()

    def row_is_border(y: int) -> bool:
        row = data[y * sw : (y + 1) * sw]
        dark_frac = sum(1 for v in row if v < 72) / sw
        mean_v = sum(row) / sw
        # Solid black photography background or white-on-black caption bar
        return dark_frac > 0.52 or mean_v < 82

    def col_is_border(x: int, ry0: int, ry1: int) -> bool:
        span = max(1, ry1 - ry0)
        dark = 0
        total = 0
        for y in range(ry0, ry1):
            v = data[y * sw + x]
            total += v
            if v < 72:
                dark += 1
        return (dark / span) > 0.52 or (total / span) < 82

    max_trim_y = int(sh * 0.22)
    max_trim_x = int(sw * 0.22)

    sy0 = 0
    while sy0 < max_trim_y and row_is_border(sy0):
        sy0 += 1
    # Also skip a small dark gap / caption strip separated by thin white frame in top 14%
    for probe_y in range(sy0, int(sh * 0.14)):
        if row_is_border(probe_y):
            sy0 = probe_y + 1

    sy1 = sh
    while sy1 > sh - max_trim_y and row_is_border(sy1 - 1):
        sy1 -= 1

    sx0 = 0
    while sx0 < max_trim_x and col_is_border(sx0, sy0, sy1):
        sx0 += 1

    sx1 = sw
    while sx1 > sw - max_trim_x and col_is_border(sx1 - 1, sy0, sy1):
        sx1 -= 1

    # Safety: never over-crop below 55% of original image dimensions
    if (sx1 - sx0) < sw * 0.55 or (sy1 - sy0) < sh * 0.55:
        return (0, 0, w, h)

    # Inset slightly past any trimmed dark border to strip the ragged paper-edge shadow
    inset_y = max(4, int(round(sh * 0.012)))
    inset_x = max(4, int(round(sw * 0.010)))
    if sy0 > 0:
        sy0 = min(sy1 - 20, sy0 + inset_y)
    if sy1 < sh:
        sy1 = max(sy0 + 20, sy1 - inset_y)
    if sx0 > 0:
        sx0 = min(sx1 - 20, sx0 + inset_x)
    if sx1 < sw:
        sx1 = max(sx0 + 20, sx1 - inset_x)

    inv = 1.0 / scale
    return (
        max(0, int(round(sx0 * inv))),
        max(0, int(round(sy0 * inv))),
        min(w, int(round(sx1 * inv))),
        min(h, int(round(sy1 * inv))),
    )


def detect_horizontal_text_bounds(
    gray_col: Image.Image,
    bands: List[Tuple[int, int]],
    is_multi_col: bool = False,
    is_fragment: bool = False,
) -> Tuple[int, int]:
    """
    Finds the clean horizontal text-block bounds `(tx0, tx1)` across detected line bands,
    stopping at the empty outer left/right parchment margins so facing-page letters (left),
    book-holder clips / folio edges (right), and marginal/inter-column Masora Parva
    (v4.7, via per-band vertical occupancy valleys) are NOT baked into `line_XX.png` strips
    and are instead captured cleanly by `uncovered_regions`.
    """
    w, h = gray_col.size
    if not bands or w < 120:
        return (0, w)

    sw = min(w, 600)
    scale = sw / float(w)
    sh = max(24, int(round(h * scale)))
    sm = gray_col.resize((sw, sh), Image.Resampling.BILINEAR) if scale < 1.0 else gray_col
    # Local 2D paper-background estimate eliminates spine gradients & water stains
    bg = sm.filter(ImageFilter.BoxBlur(radius=max(10, sw // 28)))
    s_b = sm.tobytes()
    b_b = bg.tobytes()

    # Collect row indices per band (middle 60% of each padded band = real core line ink)
    band_row_ranges: List[Tuple[int, int]] = []
    active_rows: List[int] = []
    for y0, y1 in bands:
        sy0 = max(0, min(sh - 1, int(round(y0 * scale))))
        sy1 = max(sy0 + 1, min(sh, int(round(y1 * scale))))
        bh = sy1 - sy0
        r0 = sy0 + bh // 5
        r1 = max(r0 + 1, min(sh, sy1 - bh // 5))
        band_row_ranges.append((r0, r1))
        active_rows.extend(range(r0, r1))
    if not active_rows:
        return (0, w)

    # Estimate dynamic ink darkness threshold above paper noise
    sample_diffs: List[int] = []
    step_r = max(1, len(active_rows) // 80)
    for y in active_rows[::step_r]:
        off = y * sw
        for x in range(int(sw * 0.10), int(sw * 0.90), 2):
            d = b_b[off + x] - s_b[off + x]
            if d > 0:
                sample_diffs.append(d)
    if not sample_diffs:
        return (0, w)
    sample_diffs.sort()
    p92 = sample_diffs[int(0.92 * (len(sample_diffs) - 1))]
    ink_thr = max(11.0, min(28.0, p92 * 0.55))

    # Per-column fraction of band-rows containing real ink + per-column fraction of DISTINCT
    # bands containing ink (`band_occ[x]`): justified body text has high `band_occ` across
    # almost every line, whereas Masora Parva notes appear only on sparse lines separated by
    # a crisp vertical margin/gutter valley!
    nrows = float(len(active_rows))
    nbands = float(max(1, len(band_row_ranges)))
    col_ink = [0.0] * sw
    band_occ = [0.0] * sw
    for r0, r1 in band_row_ranges:
        hit_x = bytearray(sw)
        for y in range(r0, r1):
            off = y * sw
            for x in range(sw):
                if (b_b[off + x] - s_b[off + x]) >= ink_thr:
                    col_ink[x] += 1.0
                    hit_x[x] = 1
        for x in range(sw):
            if hit_x[x]:
                band_occ[x] += 1.0
    col_ink = [c / nrows for c in col_ink]
    band_occ = [c / nbands for c in band_occ]

    # Smooth 5px window for col_ink (legacy ragged-line safety) and tight 3px window for band_occ
    # (preserves crisp narrow Masora Parva gutters without bridging across them!)
    smooth_c = [
        sum(col_ink[max(0, x - 2) : min(sw, x + 3)]) / float(min(sw, x + 3) - max(0, x - 2))
        for x in range(sw)
    ]
    smooth_occ = [
        sum(band_occ[max(0, x - 1) : min(sw, x + 2)]) / float(min(sw, x + 2) - max(0, x - 1))
        for x in range(sw)
    ]

    # Start from the actual horizontal center of text mass (not hardcoded 20%/80%!)
    # and walk outward until hitting a sustained empty outer margin valley.
    core_l, core_r = int(sw * 0.15), int(sw * 0.85)
    peak_c = max(smooth_c[core_l:core_r]) if core_r > core_l else max(smooth_c)
    if peak_c < 0.04:
        return (0, w)
    col_thr = max(0.025, peak_c * 0.14)

    mass_w = sum(smooth_c[x] for x in range(core_l, core_r))
    if mass_w > 1e-6:
        center_x = int(round(sum(x * smooth_c[x] for x in range(core_l, core_r)) / mass_w))
        center_x = max(int(sw * 0.22), min(int(sw * 0.78), center_x))
    else:
        center_x = sw // 2

    min_valley = max(7, int(round(sw * 0.018)))

    left_edge = center_x
    zero_run = 0
    for x in range(center_x, -1, -1):
        if smooth_c[x] >= col_thr:
            left_edge = x
            zero_run = 0
        else:
            zero_run += 1
            if zero_run >= min_valley:
                break

    right_edge = center_x
    zero_run = 0
    for x in range(center_x, sw):
        if smooth_c[x] >= col_thr:
            right_edge = x
            zero_run = 0
        else:
            zero_run += 1
            if zero_run >= min_valley:
                break

    # v4.7 Masora Parva Margin/Gutter Tightening (only on multi-line codex columns >= 10 lines):
    # Checks whether `[left_edge, right_edge]` still includes a sparse marginal/inter-column
    # Masora Parva hump separated from the dense main column body by a crisp band-occupancy
    # valley (`smooth_occ[x] < occ_thr`). Strictly guarded so ragged/torn single-column Genizah
    # fragments NEVER lose real body line ends!
    if (is_multi_col or not is_fragment) and len(band_row_ranges) >= 10 and (right_edge - left_edge) >= int(sw * 0.35):
        inner_occs = sorted(smooth_occ[x] for x in range(left_edge, right_edge + 1) if smooth_occ[x] > 0.05)
        body_occ_p75 = inner_occs[int(0.75 * (len(inner_occs) - 1))] if inner_occs else 0.0
        if body_occ_p75 >= 0.45:
            occ_thr = max(0.11, body_occ_p75 * (0.22 if is_multi_col else 0.16))
            mv_occ = max(4, int(round(sw * (0.011 if is_multi_col else 0.018))))
            # Walk outward from center_x using band-occupancy continuity
            occ_l = center_x
            z_run = 0
            hit_l_valley = False
            for x in range(center_x, left_edge - 1, -1):
                if smooth_occ[x] >= occ_thr:
                    occ_l = x
                    z_run = 0
                else:
                    z_run += 1
                    if z_run >= mv_occ:
                        hit_l_valley = True
                        break

            occ_r = center_x
            z_run = 0
            hit_r_valley = False
            for x in range(center_x, right_edge + 1):
                if smooth_occ[x] >= occ_thr:
                    occ_r = x
                    z_run = 0
                else:
                    z_run += 1
                    if z_run >= mv_occ:
                        hit_r_valley = True
                        break

            # Accept tighter left/right edge ONLY if:
            # - The remaining body is still substantial (>= 58% of old span and >= 36% of sw), AND
            # - The trimmed outer sliver is EITHER sparse marginalia/Masora Parva OR a narrow
            #   vertical marginal gloss (written at ±90deg alongside the text block, separated
            #   by a clean vertical whitespace valley!).
            span_old = max(1, right_edge - left_edge)
            tot_ink_mass = sum(col_ink[left_edge : right_edge + 1]) + 1e-6

            def _is_vertical_marginal_sliver(sx_a: int, sx_b: int) -> bool:
                sw_s = sx_b - sx_a
                if sw_s < 4 or sw_s > int(sw * 0.15):
                    return False
                # Find active vertical span inside the candidate outer sliver
                active_y: List[int] = []
                r_sums: List[int] = []
                c_sums = [0] * sw_s
                for y in active_rows:
                    off = y * sw
                    rc = 0
                    for k, xx in enumerate(range(sx_a, sx_b)):
                        if (b_b[off + xx] - s_b[off + xx]) >= ink_thr:
                            rc += 1
                            c_sums[k] += 1
                    if rc > 0:
                        active_y.append(y)
                        r_sums.append(rc)
                if len(active_y) < 10:
                    return False
                act_h = max(1, active_y[-1] - active_y[0] + 1)
                if act_h < sw_s * 1.8:
                    return False
                # Vertical text has structured column baselines (high col-projection CV vs row CV)
                # or continuous ink across inter-line gaps between body lines!
                c_mean = sum(c_sums) / float(sw_s)
                c_cv = math.sqrt(sum((v - c_mean) ** 2 for v in c_sums) / float(sw_s)) / max(1e-3, c_mean)
                r_mean = sum(r_sums) / float(len(r_sums))
                r_cv = math.sqrt(sum((v - r_mean) ** 2 for v in r_sums) / float(len(r_sums))) / max(1e-3, r_mean)
                # Also check ink continuity inside inter-band gaps within [active_y[0], active_y[-1]]
                gap_hits = 0
                gap_rows = 0
                band_set = set(active_rows)
                for y in range(active_y[0], active_y[-1] + 1):
                    if y in band_set:
                        continue
                    gap_rows += 1
                    off = y * sw
                    if any((b_b[off + xx] - s_b[off + xx]) >= ink_thr for xx in range(sx_a, sx_b)):
                        gap_hits += 1
                gap_cont = (gap_hits / float(gap_rows)) if gap_rows >= 8 else 0.0
                return (c_cv > r_cv * 1.15) or (gap_cont >= 0.42)

            # Helper: verify that an outer candidate region `[sx_a, sx_b]` is a DISTINCT feature
            # separated from the body by a real whitespace valley (valley_min -> outer rebound peak),
            # NOT a monotonic tapering tail of ragged/torn Genizah line ends!
            def _has_outer_rebound_peak(val_a: int, val_b: int, out_a: int, out_b: int, min_pk: float = 0.08, ratio: float = 1.8) -> bool:
                if out_b <= out_a or val_b <= val_a:
                    return False
                v_min = min(smooth_c[val_a:val_b])
                o_pk = max(smooth_c[out_a:out_b])
                return o_pk >= max(min_pk, v_min * ratio)

            if hit_l_valley and occ_l > left_edge + mv_occ and (is_multi_col or len(band_row_ranges) >= 14):
                outer_ink = sum(col_ink[left_edge:occ_l]) / tot_ink_mass
                outer_pk_occ = max(smooth_occ[left_edge:occ_l]) if occ_l > left_edge else 0.0
                rebound_ok_l = is_multi_col or _has_outer_rebound_peak(
                    max(left_edge, occ_l - mv_occ), occ_l + 1, left_edge, max(left_edge + 1, occ_l - mv_occ + 1)
                )
                if rebound_ok_l and (right_edge - occ_l) >= max(int(sw * 0.36), int(span_old * 0.58)):
                    if (
                        outer_ink <= (0.14 if is_multi_col else 0.08)
                        and outer_pk_occ <= body_occ_p75 * (0.58 if is_multi_col else 0.42)
                    ) or (
                        outer_ink <= 0.12
                        and outer_pk_occ <= body_occ_p75 * 0.62
                        and _is_vertical_marginal_sliver(left_edge, occ_l)
                    ):
                        left_edge = occ_l

            if hit_r_valley and occ_r < right_edge - mv_occ and (is_multi_col or len(band_row_ranges) >= 14):
                outer_ink = sum(col_ink[occ_r + 1 : right_edge + 1]) / tot_ink_mass
                outer_pk_occ = max(smooth_occ[occ_r + 1 : right_edge + 1]) if right_edge > occ_r else 0.0
                rebound_ok_r = is_multi_col or _has_outer_rebound_peak(
                    occ_r, min(right_edge + 1, occ_r + mv_occ + 1), min(right_edge, occ_r + mv_occ), right_edge + 1
                )
                if rebound_ok_r and (occ_r - left_edge) >= max(int(sw * 0.36), int(span_old * 0.58)):
                    if (
                        outer_ink <= (0.14 if is_multi_col else 0.08)
                        and outer_pk_occ <= body_occ_p75 * (0.58 if is_multi_col else 0.42)
                    ) or (
                        outer_ink <= 0.12
                        and outer_pk_occ <= body_occ_p75 * 0.62
                        and _is_vertical_marginal_sliver(occ_r + 1, right_edge + 1)
                    ):
                        right_edge = occ_r

            # v4.7 Adjacent Vertical Marginalia Probe (for justified single-column codices >= 14 lines
            # where a vertical gloss sits closer than `mv_occ` beside a justified text block):
            if (not is_multi_col) and len(band_row_ranges) >= 14 and body_occ_p75 >= 0.72:
                mv_tight = max(3, int(round(sw * 0.008)))
                occ_thr_t = max(0.08, body_occ_p75 * 0.12)
                for side in ("left", "right"):
                    if side == "left":
                        pos_t = center_x
                        zr = 0
                        hit_t = False
                        for x in range(center_x, left_edge - 1, -1):
                            if smooth_occ[x] >= occ_thr_t:
                                pos_t = x
                                zr = 0
                            else:
                                zr += 1
                                if zr >= mv_tight:
                                    hit_t = True
                                    break
                        if hit_t and pos_t > left_edge + mv_tight and (right_edge - pos_t) >= int(span_old * 0.72):
                            o_ink = sum(col_ink[left_edge:pos_t]) / tot_ink_mass
                            if (
                                o_ink <= 0.11
                                and _has_outer_rebound_peak(max(left_edge, pos_t - mv_tight), pos_t + 1, left_edge, max(left_edge + 1, pos_t - mv_tight + 1))
                                and _is_vertical_marginal_sliver(left_edge, pos_t)
                            ):
                                left_edge = pos_t
                    else:
                        pos_t = center_x
                        zr = 0
                        hit_t = False
                        for x in range(center_x, right_edge + 1):
                            if smooth_occ[x] >= occ_thr_t:
                                pos_t = x
                                zr = 0
                            else:
                                zr += 1
                                if zr >= mv_tight:
                                    hit_t = True
                                    break
                        if hit_t and pos_t < right_edge - mv_tight and (pos_t - left_edge) >= int(span_old * 0.72):
                            o_ink = sum(col_ink[pos_t + 1 : right_edge + 1]) / tot_ink_mass
                            if (
                                o_ink <= 0.11
                                and _has_outer_rebound_peak(pos_t, min(right_edge + 1, pos_t + mv_tight + 1), min(right_edge, pos_t + mv_tight), right_edge + 1)
                                and _is_vertical_marginal_sliver(pos_t + 1, right_edge + 1)
                            ):
                                right_edge = pos_t

            # v4.7 Line-Phase-Locked Outer-Sliver Guard (justified single-column codices >= 14 lines):
            # Horizontal body text sits ON detected line cores (`core_rows_ph`) with blank inter-line
            # valleys (`gap_rows_ph`), so `gap_ink / core_ink` is small inside the main body (`<= 0.38`).
            # In contrast, adjacent vertical marginalia (written at ±90deg right beside the text block),
            # stacked empty book-page/binding edges, and out-of-phase facing pages cut indiscriminately
            # across horizontal inter-line gaps (`gap_ink / core_ink >= 0.68`) AND form a distinct
            # bimodal outer peak beyond the margin gutter (`outer_pk >= 1.9 * valley_min`), unlike
            # monotonically tapering torn Genizah fragment line ends!
            if (not is_multi_col) and len(band_row_ranges) >= 14 and body_occ_p75 >= 0.72:
                core_rows_ph: List[int] = []
                gap_rows_ph: List[int] = []
                for bi_ph, (y0_b, y1_b) in enumerate(bands):
                    sy0_b = max(0, min(sh - 1, int(round(y0_b * scale))))
                    sy1_b = max(sy0_b + 1, min(sh, int(round(y1_b * scale))))
                    bh_b = sy1_b - sy0_b
                    cy_b = (sy0_b + sy1_b) // 2
                    rh_b = max(2, int(round(bh_b * 0.18)))
                    core_rows_ph.extend(range(max(0, cy_b - rh_b), min(sh, cy_b + rh_b + 1)))
                    if bi_ph + 1 < len(bands):
                        ny0_b, ny1_b = bands[bi_ph + 1]
                        ncy_b = int(round(0.5 * (ny0_b + ny1_b) * scale))
                        gy_b = (cy_b + ncy_b) // 2
                        gh_b = max(1, (ncy_b - cy_b) // 8)
                        gap_rows_ph.extend(range(max(0, gy_b - gh_b), min(sh, gy_b + gh_b + 1)))
                if len(core_rows_ph) >= 20 and len(gap_rows_ph) >= 10:
                    n_cr = float(len(core_rows_ph))
                    n_gr = float(len(gap_rows_ph))
                    c_core = [0.0] * sw
                    c_gap = [0.0] * sw
                    for y in core_rows_ph:
                        off = y * sw
                        for x in range(sw):
                            if (b_b[off + x] - s_b[off + x]) >= ink_thr:
                                c_core[x] += 1.0
                    for y in gap_rows_ph:
                        off = y * sw
                        for x in range(sw):
                            if (b_b[off + x] - s_b[off + x]) >= ink_thr:
                                c_gap[x] += 1.0
                    c_core = [v / n_cr for v in c_core]
                    c_gap = [v / n_gr for v in c_gap]

                    # Verify that the interior main body is genuinely phase-locked to horizontal lines
                    span_cur = max(1, right_edge - left_edge)
                    mid_a = left_edge + int(span_cur * 0.25)
                    mid_b = right_edge - int(span_cur * 0.25)
                    if mid_b > mid_a + 20:
                        body_c_sum = sum(c_core[mid_a:mid_b])
                        body_g_sum = sum(c_gap[mid_a:mid_b])
                        body_c_avg = body_c_sum / float(mid_b - mid_a)
                        body_gap_ratio = body_g_sum / max(1e-4, body_c_sum)
                        if body_c_avg >= 0.14 and body_gap_ratio <= 0.38:
                            mv_ph = max(3, int(round(sw * 0.007)))
                            val_c_thr = max(0.04, peak_c * 0.26)
                            val_occ_thr = max(0.18, body_occ_p75 * 0.44)
                            max_outer_frac = 0.24

                            # Right side: scan outward from center_x; find first gutter separating body
                            # from a distinct out-of-phase outer peak (vertical gloss / stacked page edges)
                            r_lim = max(center_x, right_edge - int(span_cur * max_outer_frac))
                            z_r = 0
                            cand_r: Optional[int] = None
                            for x in range(r_lim, right_edge + 1):
                                if smooth_c[x] <= val_c_thr or smooth_occ[x] <= val_occ_thr:
                                    z_r += 1
                                    if z_r >= mv_ph:
                                        cand_r = x - z_r + 1
                                        break
                                else:
                                    z_r = 0
                            if (
                                cand_r is not None
                                and cand_r < right_edge - mv_ph
                                and (cand_r - left_edge) >= max(int(sw * 0.38), int(span_cur * 0.60))
                                and _has_outer_rebound_peak(cand_r, min(right_edge + 1, cand_r + mv_ph + 2), cand_r + mv_ph, right_edge + 1, min_pk=0.11, ratio=1.9)
                            ):
                                oc = sum(c_core[cand_r + mv_ph : right_edge + 1])
                                og = sum(c_gap[cand_r + mv_ph : right_edge + 1])
                                if oc > 0.05 and (og / oc) >= 0.68:
                                    right_edge = cand_r

                            # Left side: mirror check for adjacent facing page / spine / left vertical gloss
                            l_lim = min(center_x, left_edge + int(span_cur * max_outer_frac))
                            z_l = 0
                            cand_l: Optional[int] = None
                            for x in range(l_lim, left_edge - 1, -1):
                                if smooth_c[x] <= val_c_thr or smooth_occ[x] <= val_occ_thr:
                                    z_l += 1
                                    if z_l >= mv_ph:
                                        cand_l = x + z_l - 1
                                        break
                                else:
                                    z_l = 0
                            if (
                                cand_l is not None
                                and cand_l > left_edge + mv_ph
                                and (right_edge - cand_l) >= max(int(sw * 0.38), int(span_cur * 0.60))
                                and _has_outer_rebound_peak(max(left_edge, cand_l - mv_ph - 1), cand_l + 1, left_edge, max(left_edge + 1, cand_l - mv_ph + 1), min_pk=0.11, ratio=1.9)
                            ):
                                oc = sum(c_core[left_edge : max(left_edge + 1, cand_l - mv_ph + 1)])
                                og = sum(c_gap[left_edge : max(left_edge + 1, cand_l - mv_ph + 1)])
                                if oc > 0.05 and (og / oc) >= 0.68:
                                    left_edge = cand_l

    # Safety: never over-crop below 36% of column width (or 42% on single-column folios)
    min_keep_frac = 0.36 if is_multi_col else 0.42
    if (right_edge - left_edge) < sw * min_keep_frac:
        return (0, w)

    # Add modest horizontal margin padding (~2.2% of text width), capped to stay inside the valley
    pad_cap = max(3, int(round(sw * (0.011 if is_multi_col else 0.016))))
    pad_x = max(5, min(pad_cap, int(round((right_edge - left_edge) * 0.022))))
    sx0 = max(0, left_edge - pad_x)
    sx1 = min(sw, right_edge + pad_x)

    inv = 1.0 / scale
    return (max(0, int(round(sx0 * inv))), min(w, int(round(sx1 * inv))))


def detect_catchword_box(
    gray_col: Image.Image,
    last_line_bottom: int,
    avg_line_h: float,
    text_bounds: Optional[Tuple[int, int]] = None,
    h_char_px: Optional[float] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Scans below the last main text line for an isolated Hebrew/Judeo-Arabic catchword
    (`שומר דף`, e.g. `עלי`, or quire mark like `הצפונות / ה`, typically bottom-left in RTL).
    Uses local 2D box-blur background subtraction inside the clean horizontal text-block
    bounds (`text_bounds`) with `H_char`-anchored minimum width/height/area and horizontal
    stroke-transition checks (v4.7) so small stains & moisture spots are rejected while
    faint feathered brown catchwords at 4584x6076 master resolution are preserved.
    """
    w, h = gray_col.size
    bx0, bx1 = text_bounds if text_bounds is not None else (0, w)
    bx0 = max(0, min(w - 1, bx0))
    bx1 = max(bx0 + 1, min(w, bx1))
    bw = bx1 - bx0

    y_start = min(h, last_line_bottom + max(4, int(avg_line_h * 0.14)))
    # Leave 1.8% buffer from bottom edge so residual paper-edge shadows don't pollute search
    y_limit = max(y_start, h - max(6, int(h * 0.018)))
    y_end = min(y_limit, last_line_bottom + int(avg_line_h * 4.8))
    if y_end - y_start < 10 or bw < 60:
        return None

    # Search the left 68% of the clean text block (where RTL catchwords appear, free of spine gutter)
    search_x0 = bx0
    search_x1 = min(bx1, bx0 + int(bw * 0.68))
    raw_sub = gray_col.crop((search_x0, y_start, search_x1, y_end))
    rw, rh = raw_sub.size
    if rw < 30 or rh < 10:
        return None

    scale = min(1.0, 640.0 / max(1, rw))
    sw = max(32, int(round(rw * scale)))
    sh = max(10, int(round(rh * scale)))
    sub = raw_sub.resize((sw, sh), Image.Resampling.BILINEAR) if scale < 1.0 else raw_sub
    scaled_line_h = max(8.0, avg_line_h * scale)
    eff_h_char = (
        float(h_char_px)
        if (h_char_px is not None and float(h_char_px) > 4.0)
        else max(6.0, avg_line_h * 0.55)
    )
    h_char_sm = max(5.0, eff_h_char * scale)

    # If a rotated black camera-border bar sits in the lower 45% of the bottom margin
    # (contiguous run >= 22% of strip width with raw luminance < 20 — never genuine text),
    # truncate the search strip cleanly above it BEFORE BoxBlur so no black edge or blur halo
    # can ever masquerade as a catchword or distort background statistics.
    raw_sub_b = sub.tobytes()
    min_bar_run = max(24, int(sw * 0.22))
    border_top_y: Optional[int] = None
    for y in range(int(sh * 0.55), sh):
        off = y * sw
        run_blk = 0
        hit_bar = False
        for x in range(sw):
            if raw_sub_b[off + x] < 20:
                run_blk += 1
                if run_blk >= min_bar_run:
                    hit_bar = True
                    break
            else:
                run_blk = 0
        if hit_bar:
            border_top_y = y
            break
    if border_top_y is not None:
        new_sh = max(0, border_top_y - 4)
        if new_sh < 10:
            return None
        sub = sub.crop((0, 0, sw, new_sh))
        sh = new_sh

    # Local 2D paper-background subtraction flattens water stains & uneven lighting to ~0
    blur_r = max(10, min(45, int(round(scaled_line_h * 0.85))))
    sub_bg = sub.filter(ImageFilter.BoxBlur(radius=blur_r))
    s_b = sub.tobytes()
    b_b = sub_bg.tobytes()
    diffs = [max(0, bv - sv) for sv, bv in zip(s_b, b_b)]

    # Scale-free noise-vs-ink statistics (zero magic upper caps!):
    # Since `diffs = max(0, blur - pixel)`, ~50% of background pixels are 0 and the positive
    # half-normal tail follows stain/grain sigma. Even on a tight bottom margin, a compact
    # catchword covers <15% of pixels, so d_p75 / d_p85 strictly measure background/stain noise
    # while d_p998 measures the real ink peak darkness.
    sample_d = sorted(diffs[:: max(1, len(diffs) // 2000)])
    n_sd = len(sample_d)
    d_p75 = float(sample_d[int(0.75 * (n_sd - 1))]) if n_sd else 2.0
    d_p85 = float(sample_d[int(0.85 * (n_sd - 1))]) if n_sd else 4.0
    d_p998 = float(sample_d[min(n_sd - 1, int(0.998 * (n_sd - 1)))]) if n_sd else 0.0

    # If the darkest 0.2% pixels don't rise cleanly above background stain texture, no catchword exists
    noise_sigma_est = max(d_p85, d_p75 * 1.5)
    if d_p998 < max(12.0, noise_sigma_est * 2.2 + 8.0):
        return None

    # Place pixel threshold strictly between 3-sigma stain ceiling and ink peak (no hardcoded 24/60 cap!)
    stain_ceil = max(9.5, noise_sigma_est * 2.6 + 4.0)
    px_thr = min(d_p998 * 0.72, max(stain_ceil, d_p998 * 0.35))
    px_thr = max(9.5, px_thr)

    # Tight 2-3 letter word window (~9% of left-side text block, fits short words like עלי)
    win = max(10, min(48, int(sw * 0.095)))
    x_min_scan = max(2, int(sw * 0.02))
    row_peaks: List[Tuple[float, int, float]] = []
    for y in range(sh):
        off = y * sw
        cur = sum(diffs[off + x] for x in range(x_min_scan, min(x_min_scan + win, sw)))
        best_w = cur
        best_x = x_min_scan
        for x in range(x_min_scan + 1, max(x_min_scan + 1, sw - win)):
            cur += diffs[off + x + win - 1] - diffs[off + x - 1]
            if cur > best_w:
                best_w = cur
                best_x = x
        w_end = min(sw, best_x + win)
        win_max = float(max(diffs[off + best_x : off + w_end])) if w_end > best_x else 0.0
        row_peaks.append((best_w / max(1, win), best_x, win_max))

    # Empirical background baseline of row_peaks: >=70% of bottom-margin rows have no catchword,
    # so rp_p70 adapts automatically to post-normalization water stains without any magic cap!
    rp_sorted = sorted(rp[0] for rp in row_peaks)
    rp_p70 = rp_sorted[int(0.70 * (len(rp_sorted) - 1))] if rp_sorted else 0.0
    rp_max = rp_sorted[-1] if rp_sorted else 0.0
    if rp_max < max(4.2, rp_p70 + 3.5):
        return None
    peak_thr = max(4.2, noise_sigma_est * 1.45 + 1.8, rp_p70 + max(3.5, (rp_max - rp_p70) * 0.32))

    active_flags: List[bool] = []
    for y, (peak_mean, _bx, win_max) in enumerate(row_peaks):
        off = y * sw
        ink_cnt = sum(1 for x in range(x_min_scan, sw) if diffs[off + x] >= px_thr)
        dark_frac = ink_cnt / max(1, sw - x_min_scan)
        is_hit = (peak_mean >= peak_thr) and (win_max >= px_thr) and (dark_frac < 0.50)
        active_flags.append(is_hit)

    # Bridge tiny 1-2px gaps inside letters
    for y in range(1, sh - 1):
        if not active_flags[y] and active_flags[y - 1] and active_flags[y + 1]:
            active_flags[y] = True

    min_cluster_h = max(4, int(round(scaled_line_h * 0.22)), int(round(h_char_sm * 0.45)))
    clusters: List[Tuple[int, int]] = []
    in_c = False
    c0 = 0
    for y, flag in enumerate(active_flags):
        if flag and not in_c:
            in_c = True
            c0 = y
        elif not flag and in_c:
            in_c = False
            if y - c0 >= min_cluster_h:
                clusters.append((c0, y - 1))
    if in_c and sh - c0 >= min_cluster_h:
        clusters.append((c0, sh - 1))

    if not clusters:
        return None

    # Pick strongest compact catchword cluster (height <= 2.6 * scaled_line_h, width <= 72% of search strip)
    # and crop tightly around the strongest connected horizontal ink run so distant left-margin stains
    # do not stretch the catchword box outward.
    bridge_gap = max(5, int(round(scaled_line_h * 0.70)))
    best_cluster: Optional[Tuple[int, int, int, int]] = None
    best_score = -1.0
    for ry0, ry1 in clusters:
        ch = ry1 - ry0 + 1
        if ch > int(scaled_line_h * 2.6):
            continue
        # Reject clipped descender tips hanging off the last main line (touching ry0 == 0)
        if ry0 == 0 and ch < int(scaled_line_h * 0.45):
            continue
        # Reject full-bottom-edge artifacts sitting flush against the bottom border
        if ry1 >= sh - 2 and ch < min_cluster_h + 2:
            continue
        col_mass = [0.0] * sw
        col_ink_rows = [0] * sw
        total_ink_px = 0
        peak_sum = 0.0
        box_min_v = 255
        box_max_v = 0
        for y in range(ry0, ry1 + 1):
            peak_sum += row_peaks[y][0]
            off = y * sw
            for x in range(x_min_scan, sw):
                d = diffs[off + x]
                if d >= px_thr:
                    col_ink_rows[x] += 1
                    col_mass[x] += float(d)
                    total_ink_px += 1
                v = s_b[off + x]
                if v < box_min_v:
                    box_min_v = v
                if v > box_max_v:
                    box_max_v = v
        if total_ink_px < 6 or (box_max_v - box_min_v) < 16:
            continue

        # Require >=2 vertical ink pixels per column (or >=12% of cluster height) so isolated 1px
        # noise specks cannot bridge the catchword into a distant left-margin water stain.
        min_col_rows = max(2, int(round(ch * 0.12)))
        if max(col_ink_rows) < min_col_rows:
            min_col_rows = 1

        # Build connected horizontal ink runs (bridging normal inter-letter spaces up to `bridge_gap`)
        # and keep the strongest run (highest ink mass), isolating the catchword from margin stains.
        runs: List[Tuple[int, int, float]] = []
        r_start: Optional[int] = None
        r_end = -1
        r_mass = 0.0
        for x in range(x_min_scan, sw):
            if col_ink_rows[x] >= min_col_rows:
                if r_start is None:
                    r_start = x
                    r_end = x
                    r_mass = col_mass[x]
                elif x - r_end <= bridge_gap:
                    r_end = x
                    r_mass += col_mass[x]
                else:
                    runs.append((r_start, r_end, r_mass))
                    r_start = x
                    r_end = x
                    r_mass = col_mass[x]
        if r_start is not None:
            runs.append((r_start, r_end, r_mass))

        # v4.7 H_char-anchored minimum width, ink area & crisp stroke-transition guard:
        # rejects tiny bottom-margin ink dots/stains (e.g. BL Or 2211) while keeping short
        # catchwords (`עלי` on BL Or 2525) and quire marks (`הצפונות / ה` on BSB Cod.hebr.342)!
        min_run_w = max(7, int(round(h_char_sm * 0.72)))
        min_run_ink = max(12, int(round(h_char_sm * h_char_sm * 0.13)))
        valid_runs = [r for r in runs if min_run_w <= (r[1] - r[0] + 1) <= int(sw * 0.72)]
        if not valid_runs:
            continue
        # Rank candidate runs by ink mass and validate crisp handwriting strokes
        valid_runs.sort(key=lambda r: (r[2], r[1] - r[0]), reverse=True)
        chosen_run: Optional[Tuple[int, int, float]] = None
        for r_ix0, r_ix1, r_mass_v in valid_runs:
            run_ink_px = sum(col_ink_rows[x] for x in range(r_ix0, r_ix1 + 1))
            if run_ink_px < min_run_ink:
                continue
            cw_tr, cw_mc = _band_horizontal_transitions(
                ry0, ry1 + 1, s_b, sw, max(0, r_ix0 - 2), min(sw, r_ix1 + 3)
            )
            if cw_tr < 1.8 or cw_mc < 22.0:
                continue
            chosen_run = (r_ix0, r_ix1, r_mass_v)
            break
        if chosen_run is None:
            continue
        ix0, ix1, best_run_mass = chosen_run
        score = (peak_sum / max(1, ch)) + (best_run_mass / max(1.0, ch * 100.0))
        if score > best_score:
            best_score = score
            best_cluster = (ix0, ry0, ix1, ry1)

    if best_cluster is None:
        return None

    ix0, ry0, ix1, ry1 = best_cluster
    inv = 1.0 / scale
    pad = max(12, int(round(avg_line_h * 0.42)))
    cx0 = max(bx0, search_x0 + int(round(ix0 * inv)) - pad)
    cx1 = min(bx1, search_x0 + int(round(ix1 * inv)) + pad)
    cy0 = max(0, y_start + int(round(ry0 * inv)) - pad)
    cy1 = min(h, y_start + int(round(ry1 * inv)) + pad)
    return (cx0, cy0, cx1, cy1)


def extract_margins(img: Image.Image, out_dir: Path, margin_pct: float = 16.0) -> List[Path]:
    """
    Crop outer right, outer left, top header, and bottom catchword/footer margin strips
    for marginal glosses, Masorah, rubric headings, and catchwords (שומרי דף).
    """
    m_dir = out_dir / "margins"
    m_dir.mkdir(parents=True, exist_ok=True)
    rgb = img.convert("RGB")
    w, h = rgb.size
    frac = max(0.05, min(0.35, margin_pct / 100.0))
    mx = max(24, int(round(w * frac)))
    my = max(24, int(round(h * frac)))

    regions = [
        ("margin_right.png", (w - mx, 0, w, h), (30, 80, 180)),
        ("margin_left.png", (0, 0, mx, h), (30, 80, 180)),
        ("margin_top.png", (0, 0, w, my), (165, 50, 25)),
        ("margin_bottom.png", (0, h - my, w, h), (25, 120, 65)),
    ]
    overview = rgb.copy()
    draw = ImageDraw.Draw(overview)
    saved: List[Path] = []
    for fname, box, color in regions:
        crop = rgb.crop(box)
        p = m_dir / fname
        crop.save(p)
        saved.append(p)
        draw.rectangle(box, outline=color, width=3)
    ov_path = out_dir / "08_margins_overview.png"
    overview.save(ov_path)
    saved.append(ov_path)
    return saved


def adaptive_binarize(gray: Image.Image, window: int = 25, offset: int = 12) -> Image.Image:
    """Fast local-mean adaptive thresholding using box blur."""
    bg = gray.filter(ImageFilter.BoxBlur(radius=max(1, window // 2)))
    g_b, b_b = gray.tobytes(), bg.tobytes()
    out = bytes(0 if g < (b - offset) else 255 for g, b in zip(g_b, b_b))
    return Image.frombytes("L", gray.size, out)


def sauvola_binarize(gray: Image.Image, window: int = 25, k: float = 0.20, r: float = 128.0) -> Image.Image:
    """
    True local Sauvola adaptive thresholding:
        T(x, y) = m(x, y) * [1 + k * (s(x, y) / R - 1)]
    Uses 2D integral images (summed-area tables) for O(1)-per-pixel local mean & std-dev
    in pure Python (or NumPy if installed), handling stains and uneven lighting cleanly.
    """
    w, h = gray.size
    half = max(3, window // 2)
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(gray, dtype=np.float64)
        pad_arr = np.pad(arr, half, mode="edge")
        ii = np.pad(pad_arr, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        ii2 = np.pad(pad_arr * pad_arr, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        side = 2 * half + 1
        area = float(side * side)
        s1 = ii[side:, side:] - ii[:-side, side:] - ii[side:, :-side] + ii[:-side, :-side]
        s2 = ii2[side:, side:] - ii2[:-side, side:] - ii2[side:, :-side] + ii2[:-side, :-side]
        mean = s1 / area
        var = np.maximum(0.0, (s2 / area) - mean * mean)
        std = np.sqrt(var)
        thresh = mean * (1.0 + k * ((std / r) - 1.0))
        bin_arr = np.where(arr < thresh, 0, 255).astype(np.uint8)
        return Image.fromarray(bin_arr, mode="L")
    except ImportError:
        pass

    # Pure-Python integral image fallback (works anywhere Pillow is installed)
    data = gray.tobytes()
    row_w = w + 1
    integ = [0] * ((h + 1) * row_w)
    integ2 = [0] * ((h + 1) * row_w)
    for y in range(h):
        rs1 = 0
        rs2 = 0
        src_off = y * w
        cur_off = (y + 1) * row_w
        prev_off = y * row_w
        for x in range(w):
            v = data[src_off + x]
            rs1 += v
            rs2 += v * v
            integ[cur_off + x + 1] = integ[prev_off + x + 1] + rs1
            integ2[cur_off + x + 1] = integ2[prev_off + x + 1] + rs2

    out = bytearray(w * h)
    inv_r = 1.0 / r
    for y in range(h):
        y0 = max(0, y - half)
        y1 = min(h, y + half + 1)
        r0 = y0 * row_w
        r1 = y1 * row_w
        dy = y1 - y0
        src_off = y * w
        for x in range(w):
            x0 = max(0, x - half)
            x1 = min(w, x + half + 1)
            area = dy * (x1 - x0)
            s1 = integ[r1 + x1] - integ[r0 + x1] - integ[r1 + x0] + integ[r0 + x0]
            s2 = integ2[r1 + x1] - integ2[r0 + x1] - integ2[r1 + x0] + integ2[r0 + x0]
            mean = s1 / area
            var = (s2 / area) - mean * mean
            std = math.sqrt(var) if var > 0.0 else 0.0
            thresh = mean * (1.0 + k * (std * inv_r - 1.0))
            out[src_off + x] = 0 if data[src_off + x] < thresh else 255
    return Image.frombytes("L", (w, h), bytes(out))


def remove_bleed_through(img: Image.Image, radius: int = 18, strength: float = 0.36) -> Image.Image:
    """Suppress faint verso bleed-through while preserving primary recto dark ink strokes."""
    gray = ImageOps.autocontrast(img.convert("L"), cutoff=1)
    bg = gray.filter(ImageFilter.BoxBlur(radius=radius))
    g_b, b_b = gray.tobytes(), bg.tobytes()
    diffs = [max(0, b - g) for g, b in zip(g_b, b_b)]
    nonzero = [d for d in diffs if d > 4]
    if not nonzero:
        return gray
    nonzero.sort()
    p85 = nonzero[int(len(nonzero) * 0.85)]
    cut = max(10, int(p85 * strength))
    span = max(12, p85 - cut)
    out = bytearray(len(g_b))
    for i, d in enumerate(diffs):
        if d <= cut:
            out[i] = 248
        else:
            darkness = min(1.0, (d - cut) / span)
            out[i] = int(round(248 - darkness * 238))
    res = Image.frombytes("L", gray.size, bytes(out))
    return res.filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=2))


def _render_quad_from_crop(crop: Image.Image, ink_mode: str, out_path: Path, header_note: str = "") -> Path:
    crop_rgb = crop.convert("RGB")
    zw, zh = max(72, int(crop_rgb.width * 3)), max(44, int(crop_rgb.height * 3))
    v1 = crop_rgb.resize((zw, zh), Image.Resampling.BICUBIC)
    v2_rgb, v2_gray = enhance_image(v1, ink_mode, use_clahe=True)
    # In faded/bled mode, PC2/best channel reveals feathered strokes without turning halos into blobs
    if ink_mode in ("faded", "bled"):
        _, pc2, pc3 = compute_rgb_pca_components(v1)
        v3 = pc2.convert("RGB")
        v3_title = "3. PCA Primary Ink (PC2) 3x"
        if ink_mode == "bled":
            best_ch_name, best_ch_im = select_best_bled_ink_channel(v1)
            v4 = best_ch_im.convert("RGB")
            v4_title = f"4. Best Channel ({best_ch_name}, No Binarize) 3x"
        else:
            v4 = sauvola_binarize(v2_gray, window=31, k=0.20).convert("RGB")
            v4_title = "4. Sauvola Binarized 3x"
    else:
        v3 = remove_bleed_through(v1).convert("RGB")
        v3_title = "3. Bleed-Cleaned 3x"
        v4 = sauvola_binarize(v2_gray, window=31, k=0.20).convert("RGB")
        v4_title = "4. Sauvola Binarized 3x"

    hdr = 22
    pad = 8
    top_banner = 24 if header_note else 0
    cw = zw * 2 + pad * 3
    ch = top_banner + (zh + hdr) * 2 + pad * 3
    quad = Image.new("RGB", (cw, ch), (242, 240, 236))
    draw = ImageDraw.Draw(quad)
    if header_note:
        draw.rectangle([0, 0, cw, top_banner], fill=(24, 44, 96))
        draw.text((pad, 5), header_note[:80], fill=(255, 255, 255))
    panels = [
        ("1. Original 3x", v1, pad, top_banner + pad),
        ("2. Enhanced + CLAHE 3x", v2_rgb, pad * 2 + zw, top_banner + pad),
        (v3_title, v3, pad, top_banner + pad * 2 + zh + hdr),
        (v4_title, v4, pad * 2 + zw, top_banner + pad * 2 + zh + hdr),
    ]
    for title, im, px, py in panels:
        draw.rectangle([px, py, px + zw, py + hdr], fill=(35, 38, 46))
        draw.text((px + 6, py + 5), title, fill=(255, 255, 255))
        quad.paste(im, (px, py + hdr))
    quad.save(out_path)
    return out_path


def build_word_quad(img: Image.Image, crop_pct: str, ink_mode: str, out_path: Path) -> Path:
    """
    Build a 2x2 diagnostic 3x-magnified quad for an uncertain word `[?]`:
      [1] Original RGB 3x    | [2] Enhanced + CLAHE 3x
      [3] Bleed/PCA 3x       | [4] Sauvola Binarized 3x
    """
    parts = [float(p.strip()) for p in crop_pct.split(",")]
    if len(parts) != 4:
        raise ValueError("--word-quad requires 4 comma-separated percentages: X,Y,W,H")
    x0 = int(img.width * parts[0] / 100.0)
    y0 = int(img.height * parts[1] / 100.0)
    x1 = int(img.width * min(100.0, parts[0] + parts[2]) / 100.0)
    y1 = int(img.height * min(100.0, parts[1] + parts[3]) / 100.0)
    crop = img.crop((x0, y0, max(x0 + 4, x1), max(y0 + 4, y1)))
    return _render_quad_from_crop(crop, ink_mode, out_path)


def batch_crop_word_quads(img: Image.Image, boxes_json: Path, ink_mode: str, out_dir: Path) -> List[Path]:
    """
    Batch-generates 3x diagnostic word quads from a JSON target list produced by
    `triage_manuscript.py`. Each target has pixel `bbox: [x, y, w, h]` (or `crop_pct: [x,y,w,h]`),
    `line_no`, `word_index`, and optional `text`/`conf`.
    """
    payload = json.loads(boxes_json.read_text(encoding="utf-8-sig"))
    targets: List[Dict[str, Any]] = payload.get("targets", payload) if isinstance(payload, dict) else payload
    q_dir = out_dir / "word_quads"
    q_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    w_img, h_img = img.size
    for idx, t in enumerate(targets, start=1):
        line_no = int(t.get("line_no", 0))
        word_idx = int(t.get("word_index", idx))
        pad_px = int(t.get("pad_px", 14))
        if "bbox" in t and isinstance(t["bbox"], list) and len(t["bbox"]) == 4:
            bx, by, bw, bh = [float(v) for v in t["bbox"]]
            x0 = max(0, int(round(bx)) - pad_px)
            y0 = max(0, int(round(by)) - pad_px)
            x1 = min(w_img, int(round(bx + bw)) + pad_px)
            y1 = min(h_img, int(round(by + bh)) + pad_px)
        elif "crop_pct" in t and isinstance(t["crop_pct"], list) and len(t["crop_pct"]) == 4:
            px, py, pw, ph = [float(v) for v in t["crop_pct"]]
            x0 = max(0, int(w_img * px / 100.0))
            y0 = max(0, int(h_img * py / 100.0))
            x1 = min(w_img, int(w_img * min(100.0, px + pw) / 100.0))
            y1 = min(h_img, int(h_img * min(100.0, py + ph) / 100.0))
        else:
            continue
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue
        crop = img.crop((x0, y0, x1, y1))
        conf_str = f"conf={float(t['conf']):.2f}" if "conf" in t else ""
        label_slug = re.sub(r"[^0-9A-Za-z_-]+", "", str(t.get("id", "")))
        fname = f"L{line_no:02d}_W{word_idx:02d}" + (f"_{label_slug}" if label_slug else "") + "_quad_3x.png"
        header = f"Line {line_no} Word {word_idx} {conf_str}".strip()
        out_p = q_dir / fname
        _render_quad_from_crop(crop, ink_mode, out_p, header_note=header)
        saved.append(out_p)
    return saved


def _find_valley_seam(gray_strip: Image.Image) -> List[int]:
    """
    Dynamic-programming lowest-darkness seam between two crowded cursive lines.
    Downscales wide master-resolution strips (`w > 640`) before DP and linearly upsamples
    the smooth seam polyline back to full width `w` (~15x faster on 28MP scans with identical accuracy).
    """
    orig_w, orig_h = gray_strip.size
    if orig_h <= 2 or orig_w <= 2:
        return [orig_h // 2] * max(1, orig_w)

    sx = min(1.0, 640.0 / float(orig_w))
    sy = min(1.0, 96.0 / float(orig_h))
    if sx < 1.0 or sy < 1.0:
        w = max(8, int(round(orig_w * sx)))
        h = max(4, int(round(orig_h * sy)))
        work = gray_strip.resize((w, h), Image.Resampling.BILINEAR)
    else:
        w, h = orig_w, orig_h
        work = gray_strip

    data = work.tobytes()
    mid = h / 2.0
    dp = [0.0] * h
    back = [[0] * h for _ in range(w)]
    for y in range(h):
        dp[y] = (255 - data[y * w]) + abs(y - mid) * 1.5
    for x in range(1, w):
        ndp = [0.0] * h
        for y in range(h):
            best_p = y
            best_v = dp[y]
            if y > 0 and dp[y - 1] + 2.5 < best_v:
                best_v = dp[y - 1] + 2.5
                best_p = y - 1
            if y + 1 < h and dp[y + 1] + 2.5 < best_v:
                best_v = dp[y + 1] + 2.5
                best_p = y + 1
            ndp[y] = best_v + (255 - data[y * w + x]) + abs(y - mid) * 0.6
            back[x][y] = best_p
        dp = ndp
    cur = min(range(h), key=lambda y: dp[y])
    seam_sm = [0] * w
    for x in range(w - 1, -1, -1):
        seam_sm[x] = cur
        cur = back[x][cur]

    if w == orig_w and h == orig_h:
        return seam_sm
    y_scale = orig_h / float(h)
    x_ratio = (w - 1) / float(max(1, orig_w - 1))
    seam_full: List[int] = [0] * orig_w
    for x in range(orig_w):
        fx = x * x_ratio
        ix = int(fx)
        frac = fx - ix
        v0 = seam_sm[ix]
        v1 = seam_sm[min(w - 1, ix + 1)]
        seam_full[x] = max(0, min(orig_h - 1, int(round((v0 + (v1 - v0) * frac) * y_scale))))
    return seam_full


def _crop_line_with_seams(
    enhanced: Image.Image, cx0: int, cx1: int, sy0: int, sy1: int, top_seam: List[int], bot_seam: List[int]
) -> Image.Image:
    """
    C-speed seam-polygon crop via Pillow `ImageDraw.polygon` + `Image.composite`
    (~100x faster than per-pixel Python loops on 4700px master scans!).
    """
    crop = enhanced.crop((cx0, sy0, cx1, sy1)).convert("RGB")
    w, h = crop.size
    if w <= 2 or h <= 2:
        return crop
    bg = (248, 246, 240)
    step = max(1, w // 400)
    xs = list(range(0, w, step))
    if xs[-1] != w - 1:
        xs.append(w - 1)
    n_top = len(top_seam)
    n_bot = len(bot_seam)
    top_pts = [(x, max(0, min(h - 1, top_seam[min(x, n_top - 1)] - sy0))) for x in xs]
    bot_pts = [(x, max(0, min(h, bot_seam[min(x, n_bot - 1)] - sy0))) for x in reversed(xs)]
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon(top_pts + bot_pts, fill=255)
    bg_im = Image.new("RGB", (w, h), bg)
    return Image.composite(crop, bg_im, mask)


def _block_row_pitch_autocorr(
    d_bytes: bytes,
    sw: int,
    bx0: int,
    bx1: int,
    y0: int,
    y1: int,
    ink_floor: float,
    sh: int,
) -> Tuple[float, float, List[float]]:
    """
    Computes the normalized 1D horizontal-projection autocorrelation for a vertical strip
    `[bx0, bx1)` over rows `[y0, y1)`. Returns `(best_ac_peak, best_pitch_lag, ac_by_lag)`
    where `ac_by_lag` is indexed by lag (`0..max_lag`). Used to verify that adjacent
    candidate columns share genuine horizontal line periodicity and comparable line pitch
    (preventing vertical micrography carpets/borders from being mistaken for columns).
    """
    bw = max(1, bx1 - bx0)
    yspan = max(1, y1 - y0)
    if bw < 6 or yspan < 24:
        return 0.0, 0.0, []
    prof: List[float] = []
    for y in range(y0, y1):
        off = y * sw
        s = 0.0
        for x in range(bx0, bx1):
            v = d_bytes[off + x]
            if v >= ink_floor:
                s += float(v - ink_floor)
        prof.append(s / float(bw))
    n = len(prof)
    mean_v = sum(prof) / float(n)
    centered = [v - mean_v for v in prof]
    denom = sum(v * v for v in centered)
    if denom <= 1e-6:
        return 0.0, 0.0, []
    min_lag = max(4, int(round(sh * 0.011)))
    max_lag = min(n // 2, max(min_lag + 6, int(round(sh * 0.14))))
    if max_lag <= min_lag:
        return 0.0, 0.0, []
    ac = [0.0] * (max_lag + 1)
    for lag in range(min_lag, max_lag + 1):
        ac[lag] = sum(centered[i] * centered[i + lag] for i in range(n - lag)) / denom

    # Find strongest local peak (snapping to half-lag if fundamental P is also strong)
    best_lag = 0
    best_val = 0.0
    for lag in range(min_lag + 1, max_lag):
        if ac[lag] >= ac[lag - 1] and ac[lag] >= ac[lag + 1] and ac[lag] > best_val:
            best_val = ac[lag]
            best_lag = lag
    if best_lag == 0:
        for lag in range(min_lag, max_lag + 1):
            if ac[lag] > best_val:
                best_val = ac[lag]
                best_lag = lag
    if best_lag > 0:
        half_l = int(round(best_lag * 0.5))
        if min_lag <= half_l <= max_lag:
            lo_h = max(min_lag, half_l - 2)
            hi_h = min(max_lag, half_l + 2)
            h_val = max(ac[lo_h : hi_h + 1])
            if h_val >= max(0.24, best_val * 0.72):
                best_lag = max(range(lo_h, hi_h + 1), key=lambda k: ac[k])
                best_val = ac[best_lag]
    return float(best_val), float(best_lag), ac


def _detect_columns_detailed(
    gray: Image.Image,
    mode: str,
    mask_small: Optional[Image.Image] = None,
    body_y_range: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """
    General N-Column RTL Detector (v4.7, 1..4 columns) with Masora-Parva-resilient gutter
    scoring and Pitch-Similarity Decoration Guard (`decoration != column`).

    Returns:
      - `columns`: RTL-ordered list of `(x0, x1)` column slices in full-image coordinates.
      - `gutters_full`: LTR list of `(gx0, gx1)` inter-column gutter bands in full-image coords.
      - `column_text_blocks_full`: LTR list of `(bx0, bx1)` detected text body envelopes.
      - `decoration_blocks_full`: LTR list of `(dx0, dx1)` rejected non-column vertical
        decorations (e.g., micrography carpets in BL Add 15250 / Add MS 15282).
    """
    w, h = gray.size
    single_res: Dict[str, Any] = {
        "columns": [(0, w)],
        "gutters_full": [],
        "column_text_blocks_full": [(0, w)],
        "decoration_blocks_full": [],
    }
    if mode == "1" or w < 120 or h < 60:
        return single_res

    explicit_n: Optional[int] = int(mode) if mode in ("2", "3", "4") else None

    def _even_split_rtl(n_cols: int) -> Dict[str, Any]:
        pts = [int(round(w * i / float(n_cols))) for i in range(n_cols + 1)]
        ltr = [(pts[i], pts[i + 1]) for i in range(n_cols)]
        gutters = [(max(0, pts[i] - 4), min(w, pts[i] + 4)) for i in range(1, n_cols)]
        return {
            "columns": list(reversed(ltr)),
            "gutters_full": gutters,
            "column_text_blocks_full": ltr,
            "decoration_blocks_full": [],
        }

    sw = min(w, 640)
    scale = sw / float(w)
    sh = max(32, int(round(h * scale)))
    small = gray.resize((sw, sh), Image.Resampling.BILINEAR) if scale < 1.0 else gray
    bg = small.filter(ImageFilter.BoxBlur(radius=max(10, sw // 26)))
    diff_im = ImageChops.subtract(bg, small)
    if mask_small is not None:
        m_sm = mask_small.convert("L").resize((sw, sh), Image.Resampling.NEAREST)
        erode_r = max(2, min(6, int(round(min(sw, sh) * 0.012))))
        m_sm = m_sm.filter(ImageFilter.MinFilter(size=erode_r * 2 + 1))
        diff_im = ImageChops.darker(diff_im, m_sm)
        m_b: Optional[bytes] = m_sm.tobytes()
    else:
        m_b = None
    d_b = diff_im.tobytes()

    if body_y_range is not None:
        y0 = max(0, min(sh - 16, int(round(body_y_range[0] * scale))))
        y1 = max(y0 + 16, min(sh, int(round(body_y_range[1] * scale))))
    else:
        # Exclude top/bottom 13% Masora Magna zones when probing multi-column body gutters
        y0 = int(sh * (0.08 if mask_small is not None else 0.13))
        y1 = max(y0 + 16, int(sh * (0.92 if mask_small is not None else 0.87)))
    y_span = float(max(1, y1 - y0))

    # Estimate background noise floor from interior in-mask positive diffs
    pos_diffs: List[int] = []
    step_y = max(1, (y1 - y0) // 90)
    for y in range(y0, y1, step_y):
        off = y * sw
        for x in range(int(sw * 0.05), int(sw * 0.95), 2):
            idx = off + x
            if m_b is not None and m_b[idx] < 128:
                continue
            d = d_b[idx]
            if d > 0:
                pos_diffs.append(d)
    if not pos_diffs:
        return _even_split_rtl(explicit_n) if explicit_n else single_res
    pos_diffs.sort()
    p75 = float(pos_diffs[int(0.75 * (len(pos_diffs) - 1))])
    p95 = float(pos_diffs[int(0.95 * (len(pos_diffs) - 1))])
    if p95 < 10.0:
        return _even_split_rtl(explicit_n) if explicit_n else single_res
    ink_floor = max(7.0, min(26.0, max(p75 * 1.5, p95 * 0.30)))

    col_ink = [0.0] * sw
    col_rows = [0] * sw
    for y in range(y0, y1):
        off = y * sw
        for x in range(sw):
            d = d_b[off + x]
            if d >= ink_floor:
                col_ink[x] += float(d)
                col_rows[x] += 1
    col_prof = [v / y_span for v in col_ink]
    col_row_frac = [r / y_span for r in col_rows]

    smooth_p = [
        sum(col_prof[max(0, x - 1) : min(sw, x + 2)]) / float(min(sw, x + 2) - max(0, x - 1))
        for x in range(sw)
    ]
    smooth_r = [
        sum(col_row_frac[max(0, x - 1) : min(sw, x + 2)]) / float(min(sw, x + 2) - max(0, x - 1))
        for x in range(sw)
    ]

    # Compute body-column reference activity strictly over ink-bearing interior columns
    x_lo = int(sw * (0.02 if mask_small is not None else 0.045))
    x_hi = int(sw * (0.98 if mask_small is not None else 0.955))
    act_ps = sorted(smooth_p[x] for x in range(x_lo, x_hi) if smooth_r[x] >= 0.025)
    act_rs = sorted(smooth_r[x] for x in range(x_lo, x_hi) if smooth_r[x] >= 0.025)
    if len(act_ps) < 12:
        return _even_split_rtl(explicit_n) if explicit_n else single_res
    p90 = act_ps[int(0.90 * (len(act_ps) - 1))]
    r90 = act_rs[int(0.90 * (len(act_rs) - 1))]
    if p90 < 0.8 or r90 < 0.04:
        return _even_split_rtl(explicit_n) if explicit_n else single_res

    # Step 1: Identify candidate vertical blocks (sparse inter-column Masora Parva falls below r_thr)
    p_thr = max(0.55, p90 * 0.22)
    r_thr = max(0.035, r90 * 0.25)
    active_x = [
        (x_lo <= x < x_hi) and (smooth_p[x] >= p_thr) and (smooth_r[x] >= r_thr)
        for x in range(sw)
    ]
    # Bridge tiny intra-column inter-word gaps (<= 1.4% page width) without bridging true gutters
    bridge_w = max(3, int(round(sw * 0.014)))
    raw_runs: List[Tuple[int, int]] = []
    in_r = False
    r0 = 0
    for x in range(sw):
        if active_x[x] and not in_r:
            in_r = True
            r0 = x
        elif not active_x[x] and in_r:
            in_r = False
            raw_runs.append((r0, x))
    if in_r:
        raw_runs.append((r0, sw))

    merged_runs: List[Tuple[int, int]] = []
    for a, b in raw_runs:
        if merged_runs and (a - merged_runs[-1][1]) <= bridge_w:
            merged_runs[-1] = (merged_runs[-1][0], b)
        else:
            merged_runs.append((a, b))

    # Measure each candidate block's ink mass, row occupancy, and horizontal-line autocorrelation pitch
    min_cand_w = max(10, int(round(sw * 0.045)))
    blocks: List[Dict[str, Any]] = []
    for bx0, bx1 in merged_runs:
        bw = bx1 - bx0
        if bw < min_cand_w:
            continue
        ps = sorted(smooth_p[bx0:bx1])
        rs = sorted(col_row_frac[bx0:bx1])
        bp75 = ps[int(0.75 * (len(ps) - 1))]
        br75 = rs[int(0.75 * (len(rs) - 1))]
        ac_pk, pitch_lag, ac_vec = _block_row_pitch_autocorr(
            d_b, sw, bx0, bx1, y0, y1, ink_floor, sh
        )
        blocks.append(
            {
                "x0": bx0,
                "x1": bx1,
                "w": bw,
                "p75": bp75,
                "r75": br75,
                "ac_peak": ac_pk,
                "pitch": pitch_lag,
                "ac_vec": ac_vec,
            }
        )

    if not blocks:
        return _even_split_rtl(explicit_n) if explicit_n else single_res

    # Step 2: Distinguish true text columns from narrow Masora Parva strips, facing-page slivers,
    #         and vertical micrography decorations via width + pitch-similarity guard!
    min_col_w = max(16, int(round(sw * 0.10)))
    wide_cands = [
        b
        for b in blocks
        if b["w"] >= min_col_w
        and not ((b["x0"] <= int(sw * 0.03) or b["x1"] >= int(sw * 0.97)) and b["w"] < int(sw * 0.13))
    ]
    if not wide_cands:
        return _even_split_rtl(explicit_n) if explicit_n else single_res

    # Establish reference line pitch & column width from strongest periodic wide text blocks
    periodic_wide = [b for b in wide_cands if b["ac_peak"] >= 0.25 and b["pitch"] > 0.0]
    ref_pitch = 0.0
    ref_ac = 0.0
    if periodic_wide:
        # Weighted median pitch favoring wider, stronger-periodicity text columns
        pw_sorted = sorted(periodic_wide, key=lambda b: b["pitch"])
        tot_wt = sum(b["w"] * b["ac_peak"] for b in pw_sorted)
        acc = 0.0
        for b in pw_sorted:
            acc += b["w"] * b["ac_peak"]
            if acc >= tot_wt * 0.5:
                ref_pitch = float(b["pitch"])
                break
        ref_ac = max(b["ac_peak"] for b in periodic_wide)

    max_wide_w = max(b["w"] for b in wide_cands)
    overall_mean = sum(smooth_p[x_lo:x_hi]) / max(1, x_hi - x_lo)

    def _matches_ref_pitch(blk: Dict[str, Any]) -> bool:
        if ref_pitch <= 0.0 or ref_ac < 0.28:
            return True
        # Check direct autocorrelation response near ref_pitch (±24%) or harmonic agreement
        ac_vec = blk["ac_vec"]
        if ac_vec:
            lo_l = max(1, int(round(ref_pitch * 0.76)))
            hi_l = min(len(ac_vec) - 1, int(round(ref_pitch * 1.26)))
            if hi_l >= lo_l and max(ac_vec[lo_l : hi_l + 1]) >= 0.20:
                return True
        if blk["ac_peak"] >= 0.22 and blk["pitch"] > 0.0:
            ratio = blk["pitch"] / ref_pitch
            if 0.62 <= ratio <= 1.60:
                return True
        return False

    valid_cols: List[Dict[str, Any]] = []
    decorations: List[Dict[str, Any]] = []
    for b in blocks:
        is_facing_edge = (b["x0"] <= int(sw * 0.03) or b["x1"] >= int(sw * 0.97)) and b["w"] < int(sw * 0.13)
        if is_facing_edge:
            continue
        is_wide_enough = b["w"] >= min_col_w and b["w"] >= int(round(max_wide_w * 0.42))
        has_ink = b["p75"] >= max(0.8, overall_mean * 0.35) and b["r75"] >= 0.04
        if is_wide_enough and has_ink and _matches_ref_pitch(b):
            valid_cols.append(b)
        else:
            # Track substantial vertical non-column bands (e.g. micrography carpets) so outer
            # column boundaries clip cleanly before them instead of swallowing them!
            if b["w"] >= max(10, int(round(sw * 0.045))) and b["r75"] >= 0.12:
                decorations.append(b)

    if not valid_cols:
        valid_cols = [max(wide_cands, key=lambda b: b["w"] * b["p75"])]

    # Step 3: Validate every interior gutter between adjacent valid columns; merge pairs lacking a real valley
    def _eval_gutter(b_l: Dict[str, Any], b_r: Dict[str, Any]) -> Tuple[bool, float, float, int, int, int]:
        gap_l = b_l["x1"]
        gap_r = b_r["x0"]
        gap_w = gap_r - gap_l
        if gap_w < max(5, int(round(sw * 0.015))):
            return False, 999.0, 1.0, (gap_l + gap_r) // 2, gap_l, gap_r
        gw = max(4, min(int(round(sw * 0.022)), max(4, gap_w // 2)))
        best_p = float("inf")
        best_r = 1.0
        best_gx = gap_l
        for gx in range(gap_l, max(gap_l + 1, gap_r - gw + 1)):
            gp = sum(smooth_p[gx : gx + gw]) / float(gw)
            gr = sum(col_row_frac[gx : gx + gw]) / float(gw)
            if gp < best_p:
                best_p = gp
                best_r = gr
                best_gx = gx
        min_p75 = min(b_l["p75"], b_r["p75"])
        min_r75 = min(b_l["r75"], b_r["r75"])
        is_deep = (best_p < 0.30 * min_p75) and (best_r < 0.30 * min_r75)

        # Center split inside the widest contiguous clean low-ink valley run around best_gx
        # (or exact midpoint of the gap when Masora Parva sits symmetrically inside the gutter)
        p_ceil = max(best_p * 1.45 + 0.12, min_p75 * 0.18)
        r_ceil = max(best_r * 1.50 + 0.008, min_r75 * 0.22)
        run_l = best_gx + gw // 2
        while run_l > gap_l and smooth_p[run_l - 1] <= p_ceil and col_row_frac[run_l - 1] <= r_ceil:
            run_l -= 1
        run_r = best_gx + gw // 2
        while run_r + 1 < gap_r and smooth_p[run_r + 1] <= p_ceil and col_row_frac[run_r + 1] <= r_ceil:
            run_r += 1
        # If gap is wide with Masora Parva inside, midpoint of full gap [gap_l, gap_r] avoids clipping either column
        split_c = (gap_l + gap_r) // 2 if (run_r - run_l) < gap_w * 0.45 else (run_l + run_r) // 2
        return is_deep, best_p, best_r, split_c, gap_l, gap_r

    # Iteratively merge adjacent blocks that fail the gutter depth test
    merged_cols: List[Dict[str, Any]] = [valid_cols[0]]
    for nxt in valid_cols[1:]:
        prev = merged_cols[-1]
        ok_g, _gp, _gr, _sc, _gl, _grx = _eval_gutter(prev, nxt)
        if ok_g:
            merged_cols.append(nxt)
        else:
            nx0, nx1 = prev["x0"], nxt["x1"]
            ps = sorted(smooth_p[nx0:nx1])
            rs = sorted(col_row_frac[nx0:nx1])
            merged_cols[-1] = {
                "x0": nx0,
                "x1": nx1,
                "w": nx1 - nx0,
                "p75": ps[int(0.75 * (len(ps) - 1))],
                "r75": rs[int(0.75 * (len(rs) - 1))],
                "ac_peak": max(prev["ac_peak"], nxt["ac_peak"]),
                "pitch": prev["pitch"] or nxt["pitch"],
                "ac_vec": prev["ac_vec"] or nxt["ac_vec"],
            }

    # Cap auto mode to <= 4 columns (merging the shallowest interior gutter if > 4)
    max_cols = explicit_n if explicit_n is not None else 4
    while len(merged_cols) > max_cols:
        worst_i = 0
        worst_p = -1.0
        for i in range(len(merged_cols) - 1):
            _, gp, _, _, _, _ = _eval_gutter(merged_cols[i], merged_cols[i + 1])
            if gp > worst_p:
                worst_p = gp
                worst_i = i
        a, b = merged_cols[worst_i], merged_cols[worst_i + 1]
        nx0, nx1 = a["x0"], b["x1"]
        ps = sorted(smooth_p[nx0:nx1])
        rs = sorted(col_row_frac[nx0:nx1])
        merged_cols[worst_i : worst_i + 2] = [
            {
                "x0": nx0,
                "x1": nx1,
                "w": nx1 - nx0,
                "p75": ps[int(0.75 * (len(ps) - 1))],
                "r75": rs[int(0.75 * (len(rs) - 1))],
                "ac_peak": max(a["ac_peak"], b["ac_peak"]),
                "pitch": a["pitch"] or b["pitch"],
                "ac_vec": a["ac_vec"] or b["ac_vec"],
            }
        ]

    # Explicit numeric mode ("2", "3", "4") fallback when auto found fewer gutters than requested
    if explicit_n is not None and len(merged_cols) < explicit_n:
        # Search for (explicit_n - 1) well-spaced lowest-ink valleys across active text envelope
        env_l = min(b["x0"] for b in merged_cols)
        env_r = max(b["x1"] for b in merged_cols)
        env_w = env_r - env_l
        if env_w < sw * 0.25:
            return _even_split_rtl(explicit_n)
        gw = max(6, int(round(sw * 0.02)))
        splits_sm: List[int] = []
        for k in range(1, explicit_n):
            target_x = env_l + int(round(env_w * k / float(explicit_n)))
            s_lo = max(env_l + gw, target_x - int(round(env_w * 0.14)))
            s_hi = min(env_r - gw, target_x + int(round(env_w * 0.14)))
            if s_hi <= s_lo:
                splits_sm.append(target_x)
                continue
            best_x = target_x
            best_sc = float("inf")
            for gx in range(s_lo, s_hi - gw + 1):
                g_avg = sum(smooth_p[gx : gx + gw]) / float(gw)
                cx = gx + gw // 2
                sc = g_avg + (abs(cx - target_x) / float(sw)) * 0.05
                if sc < best_sc:
                    best_sc = sc
                    best_x = cx
            splits_sm.append(best_x)
        splits_full = [0] + [int(round((sx / float(sw)) * w)) for sx in sorted(splits_sm)] + [w]
        ltr_cols = [(splits_full[i], splits_full[i + 1]) for i in range(len(splits_full) - 1)]
        gutters_full = [
            (max(0, splits_full[i] - int(round(w * 0.012))), min(w, splits_full[i] + int(round(w * 0.012))))
            for i in range(1, len(splits_full) - 1)
        ]
        return {
            "columns": list(reversed(ltr_cols)),
            "gutters_full": gutters_full,
            "column_text_blocks_full": ltr_cols,
            "decoration_blocks_full": [
                (int(round(d["x0"] / scale)), int(round(d["x1"] / scale))) for d in decorations
            ],
        }

    inv = 1.0 / scale
    dec_full = [(max(0, int(round(d["x0"] * inv))), min(w, int(round(d["x1"] * inv)))) for d in decorations]
    text_blocks_full = [
        (max(0, int(round(b["x0"] * inv))), min(w, int(round(b["x1"] * inv)))) for b in merged_cols
    ]

    if len(merged_cols) <= 1:
        # Even for 1 column, if a substantial vertical decoration sits clearly outside it, keep full page
        # (uncovered_regions / detect_horizontal_text_bounds handles trimming safely).
        return {
            "columns": [(0, w)],
            "gutters_full": [],
            "column_text_blocks_full": text_blocks_full,
            "decoration_blocks_full": dec_full,
        }

    # Build clean LTR column bounds + interior gutters, clipping outer edge before any rejected decoration
    # (e.g. vertical micrography carpet to the left of Col 3 in BL Add 15250 / Add MS 15282!)
    split_pts_full: List[int] = []
    gutters_full: List[Tuple[int, int]] = []
    for i in range(len(merged_cols) - 1):
        _, _, _, sc_sm, gl_sm, gr_sm = _eval_gutter(merged_cols[i], merged_cols[i + 1])
        split_pts_full.append(max(1, min(w - 1, int(round(sc_sm * inv)))))
        gutters_full.append((max(0, int(round(gl_sm * inv))), min(w, int(round(gr_sm * inv)))))

    outer_left_full = 0
    left_decs = [d for d in decorations if d["x1"] < merged_cols[0]["x0"] - max(3, int(round(sw * 0.01)))]
    if left_decs:
        nearest_ld = max(left_decs, key=lambda d: d["x1"])
        outer_left_full = max(0, int(round(((nearest_ld["x1"] + merged_cols[0]["x0"]) * 0.5) * inv)))

    outer_right_full = w
    right_decs = [d for d in decorations if d["x0"] > merged_cols[-1]["x1"] + max(3, int(round(sw * 0.01)))]
    if right_decs:
        nearest_rd = min(right_decs, key=lambda d: d["x0"])
        outer_right_full = min(w, int(round(((merged_cols[-1]["x1"] + nearest_rd["x0"]) * 0.5) * inv)))

    edges = [outer_left_full] + split_pts_full + [outer_right_full]
    ltr_cols = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    return {
        "columns": list(reversed(ltr_cols)),
        "gutters_full": gutters_full,
        "column_text_blocks_full": text_blocks_full,
        "decoration_blocks_full": dec_full,
    }


def detect_columns_rtl(
    gray: Image.Image,
    mode: str,
    mask_small: Optional[Image.Image] = None,
    body_y_range: Optional[Tuple[int, int]] = None,
) -> List[Tuple[int, int]]:
    """
    Return list of `(x0, x1)` columns in RTL reading order (rightmost column first).
    v4.7: Supports 1..4 columns automatically (`--columns auto|1|2|3|4`) with Masora-Parva-
    resilient gutter scoring and pitch-similarity decoration guard (`decoration != column`).
    """
    return _detect_columns_detailed(
        gray,
        mode=mode,
        mask_small=mask_small,
        body_y_range=body_y_range,
    )["columns"]


def _split_full_width_zone_lines(
    gray: Image.Image,
    x0: int,
    x1: int,
    zy0: int,
    zy1: int,
) -> List[Tuple[int, int]]:
    """
    Splits a detected full-width top/bottom band (e.g. 1–4 lines of Masora Magna or a
    bottom colophon line) inside `[x0, x1) × [zy0, zy1)` into individual full-resolution
    `(y0, y1)` line strips, filtering out faint parchment-edge shadows.
    """
    zh = zy1 - zy0
    zw = x1 - x0
    if zh < 10 or zw < 40:
        return [(zy0, zy1)] if zh >= 6 else []

    crop = gray.crop((x0, zy0, x1, zy1))
    sw = min(1200, zw)
    sc = sw / float(zw)
    sh = max(8, int(round(zh * sc)))
    g_sm = crop.resize((sw, sh), Image.Resampling.BILINEAR)
    blur_r = max(5, min(25, int(round(min(sw, sh) * 0.16))))
    bg = g_sm.filter(ImageFilter.BoxBlur(blur_r))
    gb = g_sm.tobytes()
    bb = bg.tobytes()
    ink_b = bytes(max(0, bb[i] - gb[i]) for i in range(sw * sh))

    prof = [0.0] * sh
    dark_row = [0.0] * sh
    for y in range(sh):
        off = y * sw
        row_i = ink_b[off : off + sw]
        prof[y] = sum(row_i) / float(sw)
        dark_row[y] = sum(1 for v in row_i if v >= 16) / float(sw)
    sm = _smooth_1d(prof, 1)
    pk_max = max(sm) if sm else 0.0
    if pk_max < 2.2:
        return []

    sorted_sm = sorted(sm)
    base = sorted_sm[int(0.12 * (len(sorted_sm) - 1))]
    thr = max(base + (pk_max - base) * 0.24, pk_max * 0.22, 1.8)
    min_bh = max(3, int(round(sh * 0.06))) if sh <= 80 else max(4, int(round(sw * 0.0045)))

    raw: List[Tuple[int, int]] = []
    in_b = False
    st = 0
    for y, v in enumerate(sm):
        if v >= thr and not in_b:
            in_b = True
            st = y
        elif v < thr and in_b:
            in_b = False
            if y - st >= min_bh:
                raw.append((st, y))
    if in_b and sh - st >= min_bh:
        raw.append((st, sh))
    if not raw:
        return []

    # Iteratively split merged Masora lines where a clear horizontal valley dips below 62% of neighbors
    def _split_fw(blist: List[Tuple[int, int]], depth: int = 0) -> List[Tuple[int, int]]:
        if depth >= 4 or not blist:
            return blist
        est_min = max(4, int(round(sw * 0.006)))
        out: List[Tuple[int, int]] = []
        changed = False
        for a, b in blist:
            bh = b - a
            if bh < est_min * 2 + 2:
                out.append((a, b))
                continue
            lo = a + max(est_min, int(round(bh * 0.18)))
            hi = b - max(est_min, int(round(bh * 0.18)))
            if hi <= lo:
                out.append((a, b))
                continue
            best_vy = -1
            best_vr = 1.0
            for vy in range(lo, hi + 1):
                p_top = max(sm[a:vy]) if vy > a else 0.0
                p_bot = max(sm[vy:b]) if b > vy else 0.0
                mp = min(p_top, p_bot)
                if mp <= 1.5:
                    continue
                vr = sm[vy] / mp
                if vr < 0.62 and vr < best_vr:
                    best_vr = vr
                    best_vy = vy
            if best_vy > 0:
                t1, c1 = _band_horizontal_transitions(a, best_vy, gb, sw, 0, sw)
                t2, c2 = _band_horizontal_transitions(best_vy, b, gb, sw, 0, sw)
                if min(t1, t2) >= 3.5 and min(c1, c2) >= 22.0:
                    out.append((a, best_vy))
                    out.append((best_vy, b))
                    changed = True
                    continue
            out.append((a, b))
        return _split_fw(out, depth + 1) if changed else out

    bands_sm = _split_fw(raw, 0)
    # Filter out smooth parchment-edge shadow strips (low stroke transitions or extreme darkness)
    kept_sm: List[Tuple[int, int]] = []
    for a, b in bands_sm:
        mt, mc = _band_horizontal_transitions(a, b, gb, sw, 0, sw)
        avg_d = sum(dark_row[a:b]) / float(max(1, b - a))
        if avg_d > 0.65:
            continue
        if mt < 4.0 or mc < 24.0:
            continue
        kept_sm.append((a, b))
    if not kept_sm:
        return []

    # Scale back to full-res coordinates with gentle vertical padding
    inv = 1.0 / sc
    full_b: List[Tuple[int, int]] = []
    med_fh = sorted(int(round((b - a) * inv)) for a, b in kept_sm)[len(kept_sm) // 2]
    pad = max(8, int(round(med_fh * 0.24)))
    for a, b in kept_sm:
        fy0 = max(zy0, zy0 + int(round(a * inv)) - pad)
        fy1 = min(zy1, zy0 + int(round(b * inv)) + pad)
        if fy1 - fy0 >= 8:
            full_b.append((fy0, fy1))
    return full_b


def detect_full_width_bands(
    gray: Image.Image,
    col_det: Dict[str, Any],
    mask_small: Optional[Image.Image] = None,
) -> Dict[str, Any]:
    """
    v4.7 Pre-Column Full-Width Band Isolation:
    On multi-column manuscripts (`len(columns) >= 2`), detects top/bottom full-width bands
    (Masora Magna, colophons, full-width bottom lines) that bridge the interior column
    gutter(s) with continuous horizontal handwriting BEFORE per-column segmentation.

    Returns:
      - `top_bands`: list of `(y0, y1)` full-res strips above the multi-column body
      - `bottom_bands`: list of `(y0, y1)` full-res strips below the multi-column body
      - `body_y_range`: `(body_y0, body_y1)` vertical crop for column segmentation
      - `span_x`: `(ex0, ex1)` horizontal span covering the multi-column envelope
    """
    w, h = gray.size
    cols = col_det.get("columns", [])
    gutters = col_det.get("gutters_full", [])
    tblocks = col_det.get("column_text_blocks_full", [])
    empty = {
        "top_bands": [],
        "bottom_bands": [],
        "body_y_range": (0, h),
        "span_x": (0, w),
    }
    if len(cols) < 2 or not gutters or len(tblocks) < 2 or w < 120 or h < 120:
        return empty

    ex0 = max(0, min(b[0] for b in tblocks))
    ex1 = min(w, max(b[1] for b in tblocks))
    if ex1 - ex0 < int(w * 0.25):
        return empty

    sw = min(900, w)
    sc = sw / float(w)
    sh = max(64, int(round(h * sc)))
    g_sm = gray.resize((sw, sh), Image.Resampling.BILINEAR)
    bg = g_sm.filter(ImageFilter.BoxBlur(max(9, int(round(sw * 0.025)))))
    gb = g_sm.tobytes()
    bb = bg.tobytes()

    if mask_small is not None:
        m_sm = mask_small.resize((sw, sh), Image.Resampling.NEAREST)
        mb = m_sm.tobytes()
    else:
        mb = bytes([255]) * (sw * sh)

    sx0 = max(0, int(round(ex0 * sc)))
    sx1 = min(sw, int(round(ex1 * sc)))
    if sx1 - sx0 < 40:
        return empty

    g_sm_ranges = [
        (max(sx0, int(round(gl * sc))), min(sx1, int(round(gr * sc))))
        for gl, gr in gutters
        if int(round(gr * sc)) > int(round(gl * sc)) + 2
    ]
    if not g_sm_ranges:
        return empty

    tb_sm_ranges = [
        (max(sx0, int(round(bx0 * sc))), min(sx1, int(round(bx1 * sc))))
        for bx0, bx1 in tblocks
    ]

    row_all = [0.0] * sh
    row_gut = [0.0] * sh
    row_gmask = [0.0] * sh
    span_w = float(max(1, sx1 - sx0))
    for y in range(sh):
        off = y * sw
        s_all = 0
        m_all = 0
        for x in range(sx0, sx1):
            if mb[off + x] >= 128:
                m_all += 1
                if bb[off + x] - gb[off + x] >= 18:
                    s_all += 1
        row_all[y] = (s_all / float(max(1, m_all))) if m_all >= span_w * 0.35 else 0.0

        g_dens_list: List[float] = []
        g_m_list: List[float] = []
        for gl, gr in g_sm_ranges:
            gw = max(1, gr - gl)
            gm = 0
            gi = 0
            for x in range(gl, gr):
                if mb[off + x] >= 128:
                    gm += 1
                    if bb[off + x] - gb[off + x] >= 18:
                        gi += 1
            g_m_list.append(gm / float(gw))
            g_dens_list.append((gi / float(max(1, gm))) if gm >= gw * 0.50 else 0.0)
        row_gmask[y] = sum(g_m_list) / float(len(g_m_list))
        row_gut[y] = sum(g_dens_list) / float(len(g_dens_list))

    # Extract contiguous active horizontal bands across the multi-column envelope
    raw_bands: List[Tuple[int, int]] = []
    in_b = False
    b_st = 0
    for y in range(sh):
        if row_all[y] >= 0.035 and not in_b:
            in_b = True
            b_st = y
        elif row_all[y] < 0.035 and in_b:
            in_b = False
            if y - b_st >= 3:
                raw_bands.append((b_st, y))
    if in_b and sh - b_st >= 3:
        raw_bands.append((b_st, sh))
    if len(raw_bands) < 2:
        return empty

    def _classify_band(y0: int, y1: int) -> str:
        """Returns 'border', 'full_width', or 'body'."""
        bh = max(1, y1 - y0)
        ga = sum(row_all[y0:y1]) / float(bh)
        gg = sum(row_gut[y0:y1]) / float(bh)
        gm = sum(row_gmask[y0:y1]) / float(bh)
        # Only thin bands sitting wholly inside the extreme top/bottom parchment rim (~5.5%)
        # can be discarded as rim shadows; tall zones starting deeper in the page carry real text!
        near_edge = (
            (y1 <= max(8, int(round(sh * 0.060))))
            or (y0 >= sh - max(8, int(round(sh * 0.060))))
        )

        # Solid black camera border bar or dark parchment lip
        if ga > 0.62:
            return "border"

        # Sparse outer-margin specks/stains/folio numbers (not multi-column body text)
        if ga < 0.075 and gg < 0.04:
            return "border"

        # Horizontal handwriting stroke transitions across envelope & inside gutter(s)
        all_tr, all_mc = _band_horizontal_transitions(y0, y1, gb, sw, sx0, sx1)
        if near_edge:
            # Parchment top/bottom rim shadows sit within 4.5% of the frame edge; only treat as
            # genuine full-width text if completely unmasked and carrying dense gutter strokes.
            max_gtr = max(
                (_band_horizontal_transitions(y0, y1, gb, sw, gl, gr)[0] for gl, gr in g_sm_ranges),
                default=0.0,
            )
            if gm < 0.94 or ga > 0.45 or all_tr < 25.0 or all_mc < 28.0 or max_gtr < 3.5:
                return "border"

        # Torn parchment fold / masked edge cannot be a Masora Magna band
        if gm < 0.70:
            return "body"

        ratio = gg / max(1e-4, ga)
        if gg < 0.08 or ratio < 0.68:
            return "body"
        if all_tr < 4.5 or all_mc < 25.0:
            return "body"

        # Verify gutter itself carries real handwriting strokes (not a smooth shadow) AND
        # ink spans into columns on BOTH sides of at least one interior gutter
        gut_ok = False
        for gi_idx, (gl, gr) in enumerate(g_sm_ranges):
            gtr, gmc = _band_horizontal_transitions(y0, y1, gb, sw, gl, gr)
            if gtr < 1.2 or gmc < 20.0:
                continue
            # Check ink in neighboring text blocks left & right of this gutter
            l_bx0, l_bx1 = tb_sm_ranges[min(gi_idx, len(tb_sm_ranges) - 1)]
            r_bx0, r_bx1 = tb_sm_ranges[min(gi_idx + 1, len(tb_sm_ranges) - 1)]
            l_cnt = 0
            r_cnt = 0
            for yy in range(y0, y1):
                off = yy * sw
                l_cnt += sum(1 for x in range(l_bx0, l_bx1) if bb[off + x] - gb[off + x] >= 18)
                r_cnt += sum(1 for x in range(r_bx0, r_bx1) if bb[off + x] - gb[off + x] >= 18)
            l_d = l_cnt / float(max(1, bh * max(1, l_bx1 - l_bx0)))
            r_d = r_cnt / float(max(1, bh * max(1, r_bx1 - r_bx0)))
            if l_d >= 0.055 and r_d >= 0.055:
                gut_ok = True
                break
        if gut_ok:
            return "full_width"
        return "body"

    top_fw_sm: List[Tuple[int, int]] = []
    first_body_idx = 0
    for idx, (y0, y1) in enumerate(raw_bands):
        if y1 > int(round(sh * 0.28)):
            first_body_idx = idx
            break
        kind = _classify_band(y0, y1)
        if kind == "border":
            first_body_idx = idx + 1
            continue
        if kind == "full_width":
            top_fw_sm.append((y0, y1))
            first_body_idx = idx + 1
        else:
            first_body_idx = idx
            break

    bot_fw_sm: List[Tuple[int, int]] = []
    last_body_idx = len(raw_bands) - 1
    for idx in range(len(raw_bands) - 1, first_body_idx - 1, -1):
        y0, y1 = raw_bands[idx]
        if y0 < int(round(sh * 0.70)):
            last_body_idx = idx
            break
        kind = _classify_band(y0, y1)
        if kind == "border":
            last_body_idx = idx - 1
            continue
        if kind == "full_width":
            bot_fw_sm.append((y0, y1))
            last_body_idx = idx - 1
        else:
            last_body_idx = idx
            break
    bot_fw_sm.reverse()

    if not top_fw_sm and not bot_fw_sm:
        return empty
    if last_body_idx < first_body_idx:
        # Guard: never consume the entire page as full-width
        return empty

    def _drop_extreme_rim_lines(zb: List[Tuple[int, int]], is_top: bool) -> List[Tuple[int, int]]:
        """Drop isolated parchment-rim shadows sitting in the outer 3.8% frame border."""
        if not zb:
            return []
        kept: List[Tuple[int, int]] = []
        for fy0, fy1 in zb:
            if is_top and fy1 <= int(round(h * 0.038)):
                continue
            if (not is_top) and fy0 >= int(round(h * 0.962)):
                continue
            sy0 = max(0, min(sh - 1, int(round(fy0 * sc))))
            sy1 = max(sy0 + 1, min(sh, int(round(fy1 * sc))))
            gm_line = sum(row_gmask[sy0:sy1]) / float(max(1, sy1 - sy0))
            if gm_line < 0.72:
                continue
            kept.append((fy0, fy1))
        return kept

    inv = 1.0 / sc
    # Compute clean vertical cut boundaries sitting in the whitespace gap between FW and body
    if top_fw_sm:
        t_last_y1 = top_fw_sm[-1][1]
        b_first_y0 = raw_bands[first_body_idx][0]
        gap_mid_top = (t_last_y1 + b_first_y0) * 0.5 if b_first_y0 > t_last_y1 else t_last_y1
        body_y0 = max(0, min(h - 32, int(round(gap_mid_top * inv))))
        top_zone_y0 = max(0, int(round(max(0, top_fw_sm[0][0] - 4) * inv)))
        top_zone_y1 = min(body_y0, int(round(min(sh, t_last_y1 + 6) * inv)))
        top_bands = _drop_extreme_rim_lines(
            _split_full_width_zone_lines(gray, ex0, ex1, top_zone_y0, top_zone_y1), is_top=True
        )
    else:
        body_y0 = 0
        top_bands = []

    if bot_fw_sm:
        b_last_y1 = raw_bands[last_body_idx][1]
        fw_first_y0 = bot_fw_sm[0][0]
        gap_mid_bot = (b_last_y1 + fw_first_y0) * 0.5 if fw_first_y0 > b_last_y1 else fw_first_y0
        body_y1 = max(body_y0 + 32, min(h, int(round(gap_mid_bot * inv))))
        bot_zone_y0 = max(body_y1, int(round(max(0, fw_first_y0 - 6) * inv)))
        bot_zone_y1 = min(h, int(round(min(sh, bot_fw_sm[-1][1] + 4) * inv)))
        bottom_bands = _drop_extreme_rim_lines(
            _split_full_width_zone_lines(gray, ex0, ex1, bot_zone_y0, bot_zone_y1), is_top=False
        )
    else:
        body_y1 = h
        bottom_bands = []

    # Safety fallback: if splitting rejected all bands in a zone, don't clip the body there
    if not top_bands:
        body_y0 = 0
    if not bottom_bands:
        body_y1 = h
    if body_y1 - body_y0 < int(h * 0.25):
        return empty

    return {
        "top_bands": top_bands,
        "bottom_bands": bottom_bands,
        "body_y_range": (body_y0, body_y1),
        "span_x": (ex0, ex1),
    }



def _band_horizontal_transitions(
    y0: int,
    y1: int,
    w_bytes: bytes,
    work_w: int,
    x0: int,
    x1: int,
) -> Tuple[float, float]:
    """
    Returns `(mean_transitions, mean_contrast)` inside the core 60% vertical rows of `[y0, y1)`
    within horizontal range `[x0, x1)`. Used to distinguish real handwriting lines from
    smooth stains, tall lamed ascenders, or solid border bars.
    """
    bh = max(1, y1 - y0)
    s0 = y0 + bh // 5
    s1 = max(s0 + 1, y1 - bh // 5)
    h_total = len(w_bytes) // max(1, work_w)
    s0 = max(0, min(h_total - 1, s0))
    s1 = max(s0 + 1, min(h_total, s1))
    rlen = max(1, x1 - x0)
    trans_vals: List[int] = []
    contrast_vals: List[int] = []
    for y in range(s0, s1):
        row = w_bytes[y * work_w + x0 : y * work_w + x1]
        if len(row) < 2:
            continue
        trans_vals.append(sum(1 for i in range(len(row) - 1) if abs(row[i] - row[i + 1]) > 18))
        if len(row) >= 6:
            sr = sorted(row)
            contrast_vals.append(sr[int(len(sr) * 0.92)] - sr[int(len(sr) * 0.08)])
    mean_t = sum(trans_vals) / max(1, len(trans_vals))
    mean_c = sum(contrast_vals) / max(1, len(contrast_vals)) if contrast_vals else 0.0
    return mean_t, mean_c


def split_tall_bands(
    bands: List[Tuple[int, int]],
    smooth_prof: List[float],
    w_bytes: bytes,
    work_w: int,
    min_line_height: int = 12,
    valley_ratio: float = 0.45,
    _depth: int = 0,
    _ref_med_h: Optional[float] = None,
    _ref_trans: Optional[float] = None,
) -> List[Tuple[int, int]]:
    """
    Bimodal Valley Line Splitter (v4.5):
    Splits merged multi-line bands ONLY when:
      1. The band is oversized (`>= 1.65 * med_h`) OR exhibits a very deep bimodal valley
         (`< 0.32 * min(peak_top, peak_bot)` — handles fragments where *every* band swallowed
         a pair of lines like T-S AS 103.157, making `med_h` itself a 2-line height!).
      2. Two distinct local ink peaks exist in the upper and lower halves separated by an
         interior valley strictly below `valley_ratio` (`< 45%`) of the lower peak.
      3. BOTH resulting halves carry genuine horizontal handwriting stroke transitions
         (rejecting tall `ל` ascenders, single decorative titles/headings, and dense niqqud!).
    """
    if not bands or _depth >= 3:
        return list(bands)

    px0 = int(work_w * 0.08)
    px1 = max(px0 + 8, int(work_w * 0.92))
    heights = sorted(max(1, y1 - y0) for y0, y1 in bands)
    med_h = _ref_med_h if _ref_med_h is not None else float(heights[len(heights) // 2])

    if _ref_trans is None:
        all_t = [_band_horizontal_transitions(y0, y1, w_bytes, work_w, px0, px1)[0] for y0, y1 in bands]
        all_t.sort()
        ref_trans = all_t[len(all_t) // 2] if all_t else 0.0
    else:
        ref_trans = _ref_trans

    out: List[Tuple[int, int]] = []
    min_half_h = max(min_line_height, 10)
    for y0, y1 in bands:
        bh = y1 - y0
        is_oversized = bh >= max(min_half_h * 2 + 2, int(round(med_h * 1.65)))
        # Allow deep-valley pair rescue when all bands merged (e.g. 4 pairs out of 8-9 lines)
        can_pair_rescue = (not is_oversized) and (bh >= max(min_half_h * 2 + 6, 30))
        if not is_oversized and not can_pair_rescue:
            out.append((y0, y1))
            continue

        # Search interior [22%..78%] of band for the lowest valley that separates two genuine peaks
        lo_y = max(y0 + min_half_h, y0 + int(round(bh * 0.22)))
        hi_y = min(y1 - min_half_h, y0 + int(round(bh * 0.78)))
        if hi_y <= lo_y:
            out.append((y0, y1))
            continue

        eff_valley_ratio = valley_ratio if is_oversized else min(valley_ratio, 0.32)
        best_vy = -1
        best_score = float("inf")
        for vy in range(lo_y, hi_y + 1):
            p_top = max(smooth_prof[y0:vy]) if vy > y0 else 0.0
            p_bot = max(smooth_prof[vy:y1]) if y1 > vy else 0.0
            min_pk = min(p_top, p_bot)
            if min_pk <= 2.0:
                continue
            v_ratio = smooth_prof[vy] / min_pk
            if v_ratio < eff_valley_ratio:
                # Prefer deepest valley; slight tie-break toward balanced halves
                balance_pen = abs((vy - y0) / float(bh) - 0.5) * 0.08
                sc = v_ratio + balance_pen
                if sc < best_score:
                    best_score = sc
                    best_vy = vy

        if best_vy < 0:
            out.append((y0, y1))
            continue

        # Stroke-transition guard on BOTH halves: rejects tall lamed ascenders & single headings
        t_top, c_top = _band_horizontal_transitions(y0, best_vy, w_bytes, work_w, px0, px1)
        t_bot, c_bot = _band_horizontal_transitions(best_vy, y1, w_bytes, work_w, px0, px1)
        min_pair_t = max(5.0, max(t_top, t_bot) * 0.42)
        min_global_t = max(5.0, ref_trans * 0.38) if ref_trans >= 8.0 else 4.0
        min_t_req = min(min_pair_t, max(min_global_t, 5.0))
        if (
            t_top < min_t_req
            or t_bot < min_t_req
            or min(t_top, t_bot) < max(4.0, max(t_top, t_bot) * 0.35)
            or c_top < 24.0
            or c_bot < 24.0
        ):
            out.append((y0, y1))
            continue

        # Tighten each split half around its active ink core so inter-line whitespace is clean
        val_floor = smooth_prof[best_vy] * 1.05
        top_end = best_vy
        while top_end > y0 + min_half_h and smooth_prof[top_end - 1] <= val_floor:
            top_end -= 1
        bot_start = best_vy
        while bot_start < y1 - min_half_h and smooth_prof[bot_start] <= val_floor:
            bot_start += 1

        sub_split = split_tall_bands(
            [(y0, top_end), (bot_start, y1)],
            smooth_prof,
            w_bytes,
            work_w,
            min_line_height=min_line_height,
            valley_ratio=valley_ratio,
            _depth=_depth + 1,
            _ref_med_h=min(med_h, (top_end - y0 + y1 - bot_start) * 0.5),
            _ref_trans=ref_trans,
        )
        out.extend(sub_split)

    out.sort(key=lambda b: b[0])
    return out


def _estimate_median_letter_height_cc(
    ink_im: Image.Image,
    max_cc_dim: int = 640,
) -> Tuple[float, int]:
    """
    Estimates area-weighted median Hebrew letter height `H_char` (in `ink_im` pixel units)
    from 4-connected ink components. Area-weighting prevents tiny Tiberian niqqud dots
    from pulling `H_char` down while discarding dust specks and giant stain blobs.
    Returns `(H_char_px, component_count)`.
    """
    sw, sh = ink_im.size
    cc_scale = min(1.0, float(max_cc_dim) / float(max(sw, sh, 1)))
    cw = max(24, int(round(sw * cc_scale)))
    ch = max(24, int(round(sh * cc_scale)))
    sm = ink_im.resize((cw, ch), Image.Resampling.BILINEAR) if cc_scale < 1.0 else ink_im
    sb = sm.tobytes()
    nz = [v for v in sb[:: max(1, len(sb) // 10000)] if v > 0]
    if len(nz) < 16:
        return max(10.0, sh * 0.025), 0
    nz.sort()
    thr = max(8, int(round(nz[int(0.55 * (len(nz) - 1))])))
    bin_b = bytes(1 if v >= thr else 0 for v in sb)

    visited = bytearray(cw * ch)
    comp_hw: List[Tuple[int, int]] = []  # (height, area)
    max_h = max(12, int(round(ch * 0.12)))
    max_w = max(20, int(round(cw * 0.35)))
    for start in range(cw * ch):
        if not bin_b[start] or visited[start]:
            continue
        visited[start] = 1
        q = deque([start])
        min_x = max_x = start % cw
        min_y = max_y = start // cw
        area = 0
        while q:
            cur = q.popleft()
            area += 1
            cx = cur % cw
            cy = cur // cw
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            if cx > 0:
                ni = cur - 1
                if bin_b[ni] and not visited[ni]:
                    visited[ni] = 1
                    q.append(ni)
            if cx + 1 < cw:
                ni = cur + 1
                if bin_b[ni] and not visited[ni]:
                    visited[ni] = 1
                    q.append(ni)
            if cy > 0:
                ni = cur - cw
                if bin_b[ni] and not visited[ni]:
                    visited[ni] = 1
                    q.append(ni)
            if cy + 1 < ch:
                ni = cur + cw
                if bin_b[ni] and not visited[ni]:
                    visited[ni] = 1
                    q.append(ni)
        bh = max_y - min_y + 1
        bw = max_x - min_x + 1
        if 3 <= bh <= max_h and 2 <= bw <= max_w and area >= 5:
            comp_hw.append((bh, area))

    if len(comp_hw) < 8:
        return max(10.0, sh * 0.025), len(comp_hw)

    comp_hw.sort(key=lambda item: item[0])
    total_w = sum(a for _h, a in comp_hw)
    half_w = total_w * 0.5
    acc = 0
    med_h_cc = float(comp_hw[len(comp_hw) // 2][0])
    for bh, area in comp_hw:
        acc += area
        if acc >= half_w:
            med_h_cc = float(bh)
            break
    inv = 1.0 / cc_scale
    return max(6.0, med_h_cc * inv), len(comp_hw)


def estimate_anchored_line_pitch(
    smooth_prof: List[float],
    h_char: float,
    active_span: Optional[Tuple[int, int]] = None,
    min_autocorr_peak: float = 0.25,
) -> Dict[str, Any]:
    """
    Estimates Hebrew line pitch `P` from normalized 1D autocorrelation strictly anchored
    to `[1.6 * H_char .. 3.5 * H_char]` (snapping harmonic multiples `P/2`, `P/3`, `2P`
    into range). Whenever the normalized autocorrelation peak falls below `min_autocorr_peak`
    (default `0.25`), returns `pitch=None, fallback=True` so callers fall back cleanly to
    median-height bimodal valley splitting without enforcing fake periodicity.
    """
    n = len(smooth_prof)
    y0, y1 = active_span if active_span is not None else (0, n)
    y0 = max(0, min(n, y0))
    y1 = max(y0, min(n, y1))
    seg = smooth_prof[y0:y1]
    m = len(seg)
    p_lo = max(8.0, 1.6 * h_char)
    p_hi = max(p_lo + 4.0, 3.5 * h_char)
    if m < int(p_lo * 2.2):
        return {
            "pitch": None,
            "raw_peak_lag": None,
            "autocorr_peak": 0.0,
            "harmonic_snapped": False,
            "fallback": True,
            "anchor_range": [round(p_lo, 2), round(p_hi, 2)],
        }

    mean_v = sum(seg) / float(m)
    zm = [v - mean_v for v in seg]
    var_sum = sum(v * v for v in zm)
    if var_sum <= 1e-9:
        return {
            "pitch": None,
            "raw_peak_lag": None,
            "autocorr_peak": 0.0,
            "harmonic_snapped": False,
            "fallback": True,
            "anchor_range": [round(p_lo, 2), round(p_hi, 2)],
        }

    lag_min = max(6, int(math.floor(h_char * 0.75)))
    lag_max = min(m // 2, int(math.ceil(h_char * 5.2)))
    if lag_max <= lag_min + 2:
        return {
            "pitch": None,
            "raw_peak_lag": None,
            "autocorr_peak": 0.0,
            "harmonic_snapped": False,
            "fallback": True,
            "anchor_range": [round(p_lo, 2), round(p_hi, 2)],
        }

    ac: Dict[int, float] = {}
    for lag in range(lag_min, lag_max + 1):
        # Unbiased overlap normalization keeps taller lags comparable on short 7-12 line fragments
        overlap = m - lag
        s = sum(zm[i] * zm[i + lag] for i in range(overlap))
        ac[lag] = (s / var_sum) * (float(m) / float(max(1, overlap)))

    # Search for local peaks across [lag_min+1 .. lag_max-1]
    peaks: List[Tuple[float, int]] = []
    for lag in range(lag_min + 1, lag_max):
        v = ac[lag]
        if v >= ac[lag - 1] and v >= ac[lag + 1] and v > 0.0:
            peaks.append((v, lag))
    if not peaks:
        return {
            "pitch": None,
            "raw_peak_lag": None,
            "autocorr_peak": 0.0,
            "harmonic_snapped": False,
            "fallback": True,
            "anchor_range": [round(p_lo, 2), round(p_hi, 2)],
        }

    peaks.sort(reverse=True)
    raw_val, raw_lag = peaks[0]
    snapped = False
    chosen_lag = raw_lag
    chosen_val = raw_val

    def _local_peak_near(target: float) -> Tuple[float, int]:
        rad = max(2, int(round(target * 0.12)))
        lo_l = max(lag_min, int(round(target)) - rad)
        hi_l = min(lag_max, int(round(target)) + rad)
        best_l = lo_l
        best_v = ac.get(lo_l, -1.0)
        for ll in range(lo_l, hi_l + 1):
            vv = ac.get(ll, -1.0)
            if vv > best_v:
                best_v = vv
                best_l = ll
        return best_v, best_l

    if not (p_lo <= chosen_lag <= p_hi):
        # Try harmonic snaps P/2, P/3, 2P into [1.6*H_char, 3.5*H_char]
        cands: List[Tuple[float, int]] = []
        for mult in (0.5, 1.0 / 3.0, 2.0):
            t_lag = raw_lag * mult
            if p_lo <= t_lag <= p_hi:
                cv, cl = _local_peak_near(t_lag)
                if p_lo <= cl <= p_hi:
                    cands.append((cv, cl))
        # Also include any direct local peak strictly inside [p_lo, p_hi]
        for pv, pl in peaks:
            if p_lo <= pl <= p_hi:
                cands.append((pv, pl))
                break
        if cands:
            cands.sort(reverse=True)
            chosen_val, chosen_lag = cands[0]
            snapped = True
    else:
        # Even when chosen_lag is inside [p_lo, p_hi], guard against locking onto 2P when P is also inside!
        half_t = chosen_lag * 0.5
        if p_lo <= half_t <= p_hi:
            hv, hl = _local_peak_near(half_t)
            if p_lo <= hl <= p_hi and hv >= max(min_autocorr_peak, chosen_val * 0.70):
                chosen_val, chosen_lag = hv, hl
                snapped = True

    if chosen_val < min_autocorr_peak or not (p_lo <= chosen_lag <= p_hi):
        return {
            "pitch": None,
            "raw_peak_lag": raw_lag,
            "autocorr_peak": round(chosen_val, 3),
            "harmonic_snapped": snapped,
            "fallback": True,
            "anchor_range": [round(p_lo, 2), round(p_hi, 2)],
        }

    return {
        "pitch": float(chosen_lag),
        "raw_peak_lag": raw_lag,
        "autocorr_peak": round(chosen_val, 3),
        "harmonic_snapped": snapped,
        "fallback": False,
        "anchor_range": [round(p_lo, 2), round(p_hi, 2)],
    }


def _smooth_1d(vals: List[float], radius: int, skip_flags: Optional[List[bool]] = None) -> List[float]:
    n = len(vals)
    if radius <= 0 or n == 0:
        return list(vals)
    out = [0.0] * n
    for i in range(n):
        if skip_flags is not None and skip_flags[i]:
            continue
        a = max(0, i - radius)
        b = min(n, i + radius + 1)
        s = 0.0
        c = 0
        for k in range(a, b):
            if skip_flags is None or not skip_flags[k]:
                s += vals[k]
                c += 1
        out[i] = (s / float(c)) if c > 0 else 0.0
    return out


def _is_giant_display_band(
    ink_bytes: Optional[bytes],
    sw: int,
    rx0: int,
    rx1: int,
    y0: int,
    y1: int,
    h_char: float,
    cut_y: Optional[int] = None,
) -> bool:
    """
    v4.7 Giant Display-Word Guard (`display_line`, e.g. Ashkenazi/Sephardi initial-word
    headers such as חסלת, ואתה, תנחומא in BSB Cod.hebr.5(1) f.72r):
    Inspects 4-connected ink components inside `[rx0, rx1) × [y0, y1)`.
    Returns True iff `>= 2` giant glyphs (`cc_h >= 1.65 * h_char`) account for `>= 35%`
    of the band's ink (and, when `cut_y` is supplied, those giant glyphs physically straddle
    `cut_y`, proving a horizontal split would slice through a single display word!).
    """
    if ink_bytes is None or h_char <= 2.0 or y1 <= y0 or rx1 <= rx0:
        return False
    zh = y1 - y0
    zw = rx1 - rx0
    if zh < int(round(h_char * 1.65)) or zw < 8:
        return False
    vis = bytearray(zw * zh)
    tot_ink = 0
    tall_cnt = 0
    tall_area = 0
    max_cc_h = 0
    tall_min_h = max(6, int(round(h_char * 1.65)))
    for y in range(zh):
        row_off = (y0 + y) * sw + rx0
        v_off = y * zw
        for x in range(zw):
            if ink_bytes[row_off + x] >= 26:
                tot_ink += 1
                if not vis[v_off + x]:
                    stack = [(x, y)]
                    vis[v_off + x] = 1
                    mny = mxy = y
                    area = 0
                    while stack:
                        px, py = stack.pop()
                        area += 1
                        if py < mny:
                            mny = py
                        if py > mxy:
                            mxy = py
                        if px > 0 and not vis[py * zw + px - 1] and ink_bytes[(y0 + py) * sw + rx0 + px - 1] >= 26:
                            vis[py * zw + px - 1] = 1
                            stack.append((px - 1, py))
                        if px + 1 < zw and not vis[py * zw + px + 1] and ink_bytes[(y0 + py) * sw + rx0 + px + 1] >= 26:
                            vis[py * zw + px + 1] = 1
                            stack.append((px + 1, py))
                        if py > 0 and not vis[(py - 1) * zw + px] and ink_bytes[(y0 + py - 1) * sw + rx0 + px] >= 26:
                            vis[(py - 1) * zw + px] = 1
                            stack.append((px, py - 1))
                        if py + 1 < zh and not vis[(py + 1) * zw + px] and ink_bytes[(y0 + py + 1) * sw + rx0 + px] >= 26:
                            vis[(py + 1) * zw + px] = 1
                            stack.append((px, py + 1))
                    cc_h = mxy - mny + 1
                    if area >= 6 and cc_h >= tall_min_h:
                        if cut_y is not None:
                            abs_y0 = y0 + mny
                            abs_y1 = y0 + mxy
                            if not (abs_y0 <= cut_y - 2 and abs_y1 >= cut_y + 2):
                                continue
                        tall_cnt += 1
                        tall_area += area
                        if cc_h > max_cc_h:
                            max_cc_h = cc_h
    if tot_ink < 12 or tall_cnt < 2:
        return False
    frac = tall_area / float(tot_ink)
    if cut_y is not None:
        return frac >= 0.35
    return frac >= 0.38 and max_cc_h >= int(round(h_char * 1.90))


def _extract_bands_pitch_aware(
    smooth: List[float],
    mask_cnt: List[int],
    min_row_mask: int,
    h_char: float,
    pitch: Optional[float],
    ac_peak: float,
    w_bytes: bytes,
    sw: int,
    rx0: int,
    rx1: int,
    min_line_h: int,
    ink_bytes: Optional[bytes] = None,
) -> List[Tuple[int, int]]:
    """
    Extracts line bands from a masked local-BG 1D row ink profile and splits merged
    multi-line bands using pitch-anchored valleys (or bimodal valley fallback when
    `pitch is None`), while refusing to slice through giant `display_line` glyphs.
    """
    sh = len(smooth)
    active_vals = sorted(smooth[y] for y in range(sh) if mask_cnt[y] >= min_row_mask)
    if len(active_vals) < max(8, min_line_h):
        return []
    baseline = active_vals[int(0.20 * (len(active_vals) - 1))]
    peak = active_vals[int(0.96 * (len(active_vals) - 1))]
    if peak - baseline < 1.8:
        return []
    thresh = baseline + (peak - baseline) * 0.18

    raw_bands: List[Tuple[int, int]] = []
    in_b = False
    b_start = 0
    eff_min_h = max(3, min(min_line_h, int(round(h_char * 0.42))))
    for y, val in enumerate(smooth):
        active = mask_cnt[y] >= min_row_mask and val >= thresh
        if active and not in_b:
            in_b = True
            b_start = y
        elif not active and in_b:
            in_b = False
            if y - b_start >= eff_min_h:
                raw_bands.append((b_start, y))
    if in_b and sh - b_start >= eff_min_h:
        raw_bands.append((b_start, sh))
    if not raw_bands:
        return []

    # v4.7 Hollow-Waist Giant Display-Word Rejoin:
    # In monumental square display words (e.g. חסלת, ואתה), thick roof & base bars separated
    # by slender vertical legs can dip below `thresh` in the 1D row profile and form two
    # adjacent raw bands. Rejoin any consecutive pair bridged by >= 2 giant 4-connected glyphs!
    if ink_bytes is not None and len(raw_bands) >= 2 and h_char > 2.0:
        max_waist_gap = max(4, int(round(h_char * 1.35)))
        max_disp_h = max(int(round(h_char * 8.0)), int(round((pitch if pitch else h_char * 2.2) * 4.5)))
        joined_raw: List[Tuple[int, int]] = [raw_bands[0]]
        for b0, b1 in raw_bands[1:]:
            a0, a1 = joined_raw[-1]
            if (b0 - a1) <= max_waist_gap and (b1 - a0) <= max_disp_h:
                waist_y = (a1 + b0) // 2
                if _is_giant_display_band(ink_bytes, sw, rx0, rx1, a0, b1, h_char, cut_y=waist_y):
                    joined_raw[-1] = (a0, b1)
                    continue
            joined_raw.append((b0, b1))
        raw_bands = joined_raw

    # Pitch-anchored iterative valley splitting
    def _split_rec(b_list: List[Tuple[int, int]], depth: int = 0) -> List[Tuple[int, int]]:
        if not b_list or depth >= 5:
            return b_list
        hs = sorted(max(1, y1 - y0) for y0, y1 in b_list)
        med_h = float(hs[len(hs) // 2])
        ref_p = pitch if pitch is not None else med_h
        min_half = max(eff_min_h, int(round(ref_p * 0.42)))
        split_trigger = int(round(pitch * 1.50)) if pitch is not None else max(min_half * 2 + 2, int(round(med_h * 1.65)))

        res: List[Tuple[int, int]] = []
        changed = False
        for y0, y1 in b_list:
            bh = y1 - y0
            is_big = bh >= max(min_half * 2 + 2, split_trigger)
            can_pair = (pitch is None) and (not is_big) and (bh >= max(min_half * 2 + 6, int(round(h_char * 2.8))))
            if not is_big and not can_pair:
                res.append((y0, y1))
                continue

            lo_y = max(y0 + min_half, y0 + int(round(bh * 0.16)))
            hi_y = min(y1 - min_half, y0 + int(round(bh * 0.84)))
            if hi_y <= lo_y:
                res.append((y0, y1))
                continue

            # Allow slightly higher valley ratio on strongly pitch-anchored multi-line blocks
            if pitch is not None and bh >= pitch * 1.85 and ac_peak >= 0.35:
                v_ceil = 0.78
            elif is_big:
                v_ceil = 0.56 if pitch is not None else 0.46
            else:
                v_ceil = 0.32

            best_vy = -1
            best_sc = float("inf")
            for vy in range(lo_y, hi_y + 1):
                p_top = max(smooth[y0:vy]) if vy > y0 else 0.0
                p_bot = max(smooth[vy:y1]) if y1 > vy else 0.0
                min_pk = min(p_top, p_bot)
                if min_pk <= 1.2:
                    continue
                vr = smooth[vy] / min_pk
                if vr < v_ceil:
                    # Slight preference for pitch-aligned cut positions when pitch is anchored
                    if pitch is not None and pitch > 4.0:
                        k_top = max(1.0, round((vy - y0) / pitch))
                        align_err = abs((vy - y0) - k_top * pitch) / pitch
                        sc = vr + align_err * 0.12
                    else:
                        sc = vr + abs((vy - y0) / float(bh) - 0.5) * 0.08
                    if sc < best_sc:
                        best_sc = sc
                        best_vy = vy

            if best_vy < 0:
                res.append((y0, y1))
                continue

            # Verify both halves carry genuine horizontal handwriting transitions inside [rx0, rx1]
            t_top, c_top = _band_horizontal_transitions(y0, best_vy, w_bytes, sw, rx0, rx1)
            t_bot, c_bot = _band_horizontal_transitions(best_vy, y1, w_bytes, sw, rx0, rx1)
            if min(t_top, t_bot) < max(2.5, max(t_top, t_bot) * 0.25) or min(c_top, c_bot) < 16.0:
                res.append((y0, y1))
                continue

            # v4.7 Giant Display-Word Guard: never slice through giant initial-word glyphs!
            if _is_giant_display_band(ink_bytes, sw, rx0, rx1, y0, y1, h_char, cut_y=best_vy):
                res.append((y0, y1))
                continue

            # Tighten around the valley floor
            v_fl = smooth[best_vy] * 1.06
            t_end = best_vy
            while t_end > y0 + eff_min_h and smooth[t_end - 1] <= v_fl:
                t_end -= 1
            b_st = best_vy
            while b_st < y1 - eff_min_h and smooth[b_st] <= v_fl:
                b_st += 1
            res.append((y0, t_end))
            res.append((b_st, y1))
            changed = True
        return _split_rec(res, depth + 1) if changed else res

    split_bands = _split_rec(raw_bands, 0)
    # Absorb tiny ascender/niqqud slivers (< 42% of median height) into nearest neighbor
    split_bands = merge_thin_bands(split_bands, min_height_ratio=0.42)
    return split_bands


def _measure_band_diagonality(
    ink_im: Image.Image,
    y0: int,
    y1: int,
    ax0: int,
    ax1: int,
    pitch_ref: float,
) -> Tuple[float, float]:
    """
    Measures whether a candidate horizontal band is actually steep diagonal/vertical
    marginalia (e.g. top margin of `T-S 13J13.3`) rather than a horizontal body line.
    Splits the band into up to 6 horizontal slices, evaluates each slice in a square
    context window across horizontal (`0±6deg`) vs steep (`|angle| >= 18deg`) orientations,
    and returns `(diagonal_ink_frac, dominant_steep_angle_deg)`.
    A main-body line merely grazed at one edge by marginalia yields `diagonal_ink_frac <= 0.30`
    and is NEVER rejected.
    """
    sw, sh = ink_im.size
    bh = max(1, y1 - y0)
    aw = max(1, ax1 - ax0)
    if aw < 24 or bh < 4:
        return 0.0, 0.0

    # Downscale ink_im once to <= 320px proxy for fast (<15ms total) rotation checks
    dscale = min(1.0, 320.0 / float(max(sw, sh, 1)))
    dw = max(24, int(round(sw * dscale)))
    dh = max(24, int(round(sh * dscale)))
    sm = ink_im.resize((dw, dh), Image.Resampling.BILINEAR) if dscale < 1.0 else ink_im

    dy0 = max(0, int(round(y0 * dscale)))
    dy1 = min(dh, max(dy0 + 2, int(round(y1 * dscale))))
    dx0 = max(0, int(round(ax0 * dscale)))
    dx1 = min(dw, max(dx0 + 8, int(round(ax1 * dscale))))
    daw = dx1 - dx0
    dbh = dy1 - dy0
    n_slices = min(6, max(2, daw // max(14, int(round(pitch_ref * dscale * 1.4)))))
    win_s = max(24, min(72, max(dbh * 2, int(round(pitch_ref * dscale * 2.4)))))
    diag = int(math.ceil(win_s * 1.42)) + 2
    sm_bytes = sm.tobytes()

    horiz_angles = (-6.0, 0.0, 6.0)
    steep_angles = (-85.0, -70.0, -55.0, -40.0, -25.0, -18.0, 18.0, 25.0, 40.0, 55.0, 70.0, 85.0, 90.0)

    def _row_e(im_sq: Image.Image, ang: float) -> float:
        rot = im_sq if abs(ang) < 1e-6 else im_sq.rotate(ang, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
        rb = rot.tobytes()
        sz = rot.width
        e = 0.0
        for yy in range(sz):
            rs = float(sum(rb[yy * sz : (yy + 1) * sz]))
            e += rs * rs
        return e

    total_mass = 0.0
    steep_mass = 0.0
    steep_ang_weights: List[Tuple[float, float]] = []
    cy = (dy0 + dy1) // 2

    for si in range(n_slices):
        sx0 = dx0 + int(round(si * daw / float(n_slices)))
        sx1 = dx0 + int(round((si + 1) * daw / float(n_slices)))
        if sx1 <= sx0 + 2:
            continue
        mass = 0
        for yy in range(dy0, dy1):
            off = yy * dw
            mass += sum(sm_bytes[off + sx0 : off + sx1])
        if mass < 60:
            continue
        total_mass += float(mass)

        cx = (sx0 + sx1) // 2
        wx0 = max(0, cx - win_s // 2)
        wx1 = min(dw, cx + win_s // 2)
        wy0 = max(0, cy - win_s // 2)
        wy1 = min(dh, cy + win_s // 2)
        patch = sm.crop((wx0, wy0, wx1, wy1))
        sq = Image.new("L", (diag, diag), 0)
        sq.paste(patch, ((diag - patch.width) // 2, (diag - patch.height) // 2))

        h_best = max(_row_e(sq, a) for a in horiz_angles)
        if h_best <= 1e-6:
            continue
        s_best_e = -1.0
        s_best_a = 0.0
        for a in steep_angles:
            ee = _row_e(sq, a)
            if ee > s_best_e:
                s_best_e = ee
                s_best_a = a
        if s_best_e >= h_best * 1.22:
            steep_mass += float(mass)
            steep_ang_weights.append((s_best_a, float(mass)))

    if total_mass <= 0.0:
        return 0.0, 0.0
    diag_frac = steep_mass / total_mass
    if not steep_ang_weights:
        return diag_frac, 0.0
    steep_ang_weights.sort(key=lambda item: item[0])
    half_m = steep_mass * 0.5
    acc = 0.0
    dom_ang = steep_ang_weights[len(steep_ang_weights) // 2][0]
    for a, w_m in steep_ang_weights:
        acc += w_m
        if acc >= half_m:
            dom_ang = a
            break
    return round(diag_frac, 3), round(dom_ang, 1)


def segment_lines(
    gray_col: Image.Image,
    min_line_height: int = 12,
    pad_ratio: float = 0.38,
    mask_small: Optional[Image.Image] = None,
    rgb_col: Optional[Image.Image] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> List[Tuple[int, int]]:
    """
    Fast `~1000px` Mask-Aware Local-BG Line Segmenter (v4.6, zero scipy):
    1. Builds a C-speed 2D `BoxBlur` local-background-subtracted ink map strictly inside the
       `1.2%`-eroded parchment mask (excluding residual blue tear fringes `B - R > 25`) and
       normalizes each row by its damped in-mask pixel count (never full-row percentile!).
    2. Estimates area-weighted median letter height `H_char` from in-mask connected ink
       components and anchors autocorrelation line pitch `P` to `[1.6..3.5] * H_char` via
       harmonic snapping (`P/2`, `P/3`, `2P`), falling back cleanly when peak `< 0.25`.
    3. Reconciles 2-3 vertical stripes within `±0.35 * P`, preserving single-stripe lines over
       masked parchment tears/holes without false conflicts and flagging genuine intact-parchment
       divergence for Kraken handoff (`segmentation_review_required: true`).
    4. Rescues short 1-3 word opening lines / headings via an 18% local horizontal window.
    5. Rejects ONLY steep diagonal/vertical marginal bands (`> 60%` diagonal ink AND `|angle| >= 18deg`)
       into `uncovered_regions/`, preserving horizontal body lines grazed at one edge.
    6. Applies generous ascender/descender padding (`>= 35%` top) for tall `ל` and final letters.
    """
    w, h = gray_col.size
    if w < 16 or h < 16:
        return [(0, h)]

    scale = min(1.0, 1000.0 / float(max(w, h)))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    sm_gray = gray_col.resize((sw, sh), Image.Resampling.BILINEAR) if scale < 1.0 else gray_col
    sm_gray_bytes = sm_gray.tobytes()

    # 1. Build 1.2%-inward-eroded valid parchment mask minus blue tear fringes (B - R > 25)
    has_mask = mask_small is not None
    if mask_small is not None:
        m_im = mask_small.convert("L").resize((sw, sh), Image.Resampling.NEAREST)
        m_im = m_im.point(lambda v: 255 if v >= 128 else 0)
        erode_r = max(2, min(10, int(round(min(sw, sh) * 0.012))))
        m_im = m_im.filter(ImageFilter.MinFilter(size=erode_r * 2 + 1))
        # Ensure at least some mask survives on very small synthetic masks
        if m_im.tobytes().count(255) < max(64, int(sw * sh * 0.02)):
            m_im = mask_small.convert("L").resize((sw, sh), Image.Resampling.NEAREST).point(lambda v: 255 if v >= 128 else 0)
    else:
        m_im = Image.new("L", (sw, sh), 255)

    if rgb_col is not None:
        sm_rgb = rgb_col.convert("RGB").resize((sw, sh), Image.Resampling.BILINEAR)
        r_ch, _g_ch, b_ch = sm_rgb.split()
        not_blue = ImageChops.subtract(b_ch, r_ch).point(lambda v: 0 if v > 25 else 255)
        m_im = ImageChops.darker(m_im, not_blue)

    m_bytes = m_im.tobytes()

    # 2. Fast C-speed 2D BoxBlur local-BG ink map strictly inside eroded mask
    blur_r = max(10, min(36, int(round(min(sw, sh) * 0.032))))
    bg_im = sm_gray.filter(ImageFilter.BoxBlur(radius=blur_r))
    diff_im = ImageChops.darker(ImageChops.subtract(bg_im, sm_gray), m_im)
    d_bytes = diff_im.tobytes()

    # Estimate noise floor strictly from in-mask pixels
    sample_step = max(1, (sw * sh) // 12000)
    in_mask_diffs = [d_bytes[i] for i in range(0, sw * sh, sample_step) if m_bytes[i] >= 128]
    if not in_mask_diffs:
        return [(0, h)]
    in_mask_diffs.sort()
    n_s = len(in_mask_diffs)
    d_p75 = float(in_mask_diffs[int(0.75 * (n_s - 1))])
    d_p98 = float(in_mask_diffs[int(0.98 * (n_s - 1))])
    if d_p98 < 8.0:
        return [(0, h)]
    px_noise_floor = max(6, min(28, int(round(max(d_p75 * 1.55 + 2.0, d_p98 * 0.22)))))
    ink_im = diff_im.point(lambda v, nf=px_noise_floor: (v - nf) if v > nf else 0)
    ink_bytes = ink_im.tobytes()

    # 3. Solid photography-bar row guard + active horizontal ink span inside mask
    row_is_solid_bar = [False] * sh
    x_pad_def = int(sw * 0.06) if not has_mask else 0
    for y in range(sh):
        full_row = sm_gray_bytes[y * sw : (y + 1) * sw]
        dark_frac = sum(1 for v in full_row if v < 85) / float(sw)
        if dark_frac > 0.62:
            transitions = sum(1 for x in range(sw - 1) if abs(full_row[x] - full_row[x + 1]) > 22)
            if transitions < max(6, int(sw * 0.035)):
                row_is_solid_bar[y] = True

    # Find active horizontal ink extent [ax0, ax1] (isolates text half on half-blank bifolia like T-S AS 110.281)
    col_mass = [0] * sw
    for y in range(sh):
        if row_is_solid_bar[y]:
            continue
        off = y * sw
        for x in range(x_pad_def, sw - x_pad_def):
            v = ink_bytes[off + x]
            if v:
                col_mass[x] += v
    max_cm = max(col_mass) if col_mass else 0
    if max_cm <= 0:
        return [(0, h)]
    cm_thr = max(12.0, max_cm * 0.08)
    act_cols = [x for x in range(x_pad_def, sw - x_pad_def) if col_mass[x] >= cm_thr]
    if act_cols and (act_cols[-1] - act_cols[0] + 1) >= max(24, int(sw * 0.14)):
        pad_ax = max(4, int(round(sw * 0.02)))
        ax0 = max(x_pad_def, act_cols[0] - pad_ax)
        ax1 = min(sw - x_pad_def, act_cols[-1] + 1 + pad_ax)
    else:
        ax0, ax1 = x_pad_def, max(x_pad_def + 8, sw - x_pad_def)
    act_w = max(1, ax1 - ax0)

    # 4. Connected-component H_char & damped in-mask row ink profile over [ax0, ax1]
    #    Anchor short-line rescue window width to physical 1-word Hebrew width (~2.8 * H_char, capped at 18% act_w)
    #    so short 1-word paragraph endings (e.g. "בלבד", "אמן", "טומנין") are never diluted by blank parchment.
    h_char_sm, cc_cnt = _estimate_median_letter_height_cc(ink_im)
    min_row_mask = max(6, int(round(act_w * 0.06)))
    damp_w = max(12.0, act_w * 0.22)
    win_w = max(12, min(act_w, int(round(act_w * 0.18)), max(12, int(round(h_char_sm * 2.8)))))
    prof = [0.0] * sh
    mask_cnt = [0] * sh
    local_win_prof = [0.0] * sh
    local_win_x = [ax0] * sh

    for y in range(sh):
        if row_is_solid_bar[y]:
            continue
        off = y * sw
        m_slice = m_bytes[off + ax0 : off + ax1]
        mc = m_slice.count(255)
        mask_cnt[y] = mc
        if mc < min_row_mask:
            continue
        i_slice = ink_bytes[off + ax0 : off + ax1]
        prof[y] = float(sum(i_slice)) / max(float(mc), damp_w)
        # O(act_w) sliding window for short opening & paragraph-ending line rescue
        cur_w = sum(i_slice[:win_w])
        best_w = cur_w
        best_lx = 0
        for lx in range(1, act_w - win_w + 1):
            cur_w += i_slice[lx + win_w - 1] - i_slice[lx - 1]
            if cur_w > best_w:
                best_w = cur_w
                best_lx = lx
        local_win_prof[y] = float(best_w) / float(win_w)
        local_win_x[y] = ax0 + best_lx

    # 5. Smooth profiles & estimate anchored autocorrelation pitch P
    r_sm = max(1, min(3, int(round(h_char_sm * 0.14))))
    smooth = _smooth_1d(prof, r_sm, skip_flags=row_is_solid_bar)
    smooth_local = _smooth_1d(local_win_prof, max(1, r_sm), skip_flags=row_is_solid_bar)

    active_ys = [y for y in range(sh) if mask_cnt[y] >= min_row_mask]
    active_span = (active_ys[0], active_ys[-1] + 1) if active_ys else (0, sh)
    pitch_info = estimate_anchored_line_pitch(smooth, h_char_sm, active_span=active_span, min_autocorr_peak=0.25)
    pitch_sm: Optional[float] = pitch_info["pitch"]
    ac_peak = float(pitch_info["autocorr_peak"])
    min_h_sm = max(3, int(round(min_line_height * scale)))

    # 6. Full-span pitch-aware band extraction
    full_bands = _extract_bands_pitch_aware(
        smooth,
        mask_cnt,
        min_row_mask,
        h_char_sm,
        pitch_sm,
        ac_peak,
        sm_gray_bytes,
        sw,
        ax0,
        ax1,
        min_h_sm,
        ink_bytes=ink_bytes,
    )

    # 7. Tear-aware 2-3 vertical stripe reconciliation (±0.35 * P) with blank-stripe guard & >= 0.55*P NMS
    stripe_disagreement = False
    stripe_counts: List[int] = []
    chosen_bands = list(full_bands)
    use_stripes = act_w >= max(64, int(sw * 0.22)) and (has_mask or len(full_bands) < 3)
    if use_stripes:
        k_stripes = 3 if act_w >= int(sw * 0.36) else 2
        if k_stripes == 3:
            s_fracs = [(0.0, 0.44), (0.28, 0.72), (0.56, 1.0)]
        else:
            s_fracs = [(0.0, 0.58), (0.42, 1.0)]
        stripe_bounds = [
            (ax0 + int(round(f0 * act_w)), max(ax0 + int(round(f0 * act_w)) + 16, ax0 + int(round(f1 * act_w))))
            for f0, f1 in s_fracs
        ]

        stripe_profs: List[List[float]] = []
        stripe_mcs: List[List[int]] = []
        stripe_min_ms: List[int] = []
        stripe_mask_fracs: List[List[float]] = []
        stripe_ink_sums: List[List[float]] = []
        stripe_p95s: List[float] = []
        for sx0, sx1 in stripe_bounds:
            stw = max(1, sx1 - sx0)
            st_min_m = max(4, int(round(stw * 0.10)))
            st_damp = max(8.0, stw * 0.25)
            st_prof = [0.0] * sh
            st_mc = [0] * sh
            st_mf = [0.0] * sh
            st_isum = [0.0] * sh
            for y in range(sh):
                if row_is_solid_bar[y]:
                    continue
                off = y * sw
                mc = m_bytes[off + sx0 : off + sx1].count(255)
                st_mc[y] = mc
                st_mf[y] = mc / float(stw)
                if mc >= st_min_m:
                    isum = float(sum(ink_bytes[off + sx0 : off + sx1]))
                    st_isum[y] = isum
                    st_prof[y] = isum / max(float(mc), st_damp)
            st_sm = _smooth_1d(st_prof, r_sm, skip_flags=row_is_solid_bar)
            act_st = sorted(st_sm[y] for y in range(sh) if st_mc[y] >= st_min_m)
            st_p95 = act_st[int(0.95 * (len(act_st) - 1))] if act_st else 0.0
            stripe_profs.append(st_sm)
            stripe_mcs.append(st_mc)
            stripe_min_ms.append(st_min_m)
            stripe_mask_fracs.append(st_mf)
            stripe_ink_sums.append(st_isum)
            stripe_p95s.append(st_p95)

        max_st_p95 = max(stripe_p95s) if stripe_p95s else 0.0
        stripe_bands_list: List[List[Tuple[int, int]]] = []
        stripe_band_stats: List[List[Tuple[int, int, float, float, float]]] = []  # (y0, y1, peak, trans, contrast)
        all_st_peaks: List[float] = []
        all_st_trans: List[float] = []

        for ki, (sx0, sx1) in enumerate(stripe_bounds):
            st_sm = stripe_profs[ki]
            st_mc = stripe_mcs[ki]
            st_min_m = stripe_min_ms[ki]
            # Blank-margin guard: skip stripes whose 95th-percentile ink density is < 28% of the text-bearing stripe
            if max_st_p95 > 0.0 and stripe_p95s[ki] < max_st_p95 * 0.28:
                stripe_bands_list.append([])
                stripe_band_stats.append([])
                stripe_counts.append(0)
                continue
            st_b = _extract_bands_pitch_aware(
                st_sm,
                st_mc,
                st_min_m,
                h_char_sm,
                pitch_sm,
                ac_peak,
                sm_gray_bytes,
                sw,
                sx0,
                sx1,
                min_h_sm,
                ink_bytes=ink_bytes,
            )
            # Filter out weak/smooth water-stain bumps inside this stripe (e.g. blank stained right half of bifolium)
            st_stats: List[Tuple[int, int, float, float, float]] = []
            for y0, y1 in st_b:
                pk = max(st_sm[y0:y1]) if y1 > y0 else 0.0
                mt, mc_v = _band_horizontal_transitions(y0, y1, sm_gray_bytes, sw, sx0, sx1)
                st_stats.append((y0, y1, pk, mt, mc_v))
            # Check whether this entire stripe is just smooth diffuse water stains (very low median transitions vs text)
            st_clean: List[Tuple[int, int]] = []
            st_clean_stats: List[Tuple[int, int, float, float, float]] = []
            if st_stats:
                pks_s = sorted(s[2] for s in st_stats)
                st_med_pk = pks_s[len(pks_s) // 2]
                min_pk_req = max(st_med_pk * 0.26, max_st_p95 * 0.20)
                for y0, y1, pk, mt, mc_v in st_stats:
                    if pk < min_pk_req:
                        continue
                    if mt < 2.2 or mc_v < 26.0:
                        continue
                    st_clean.append((y0, y1))
                    st_clean_stats.append((y0, y1, pk, mt, mc_v))
                    all_st_peaks.append(pk)
                    all_st_trans.append(mt)
            stripe_bands_list.append(st_clean)
            stripe_band_stats.append(st_clean_stats)
            stripe_counts.append(len(st_clean))

        all_st_peaks.sort()
        all_st_trans.sort()
        global_med_st_pk = all_st_peaks[len(all_st_peaks) // 2] if all_st_peaks else 1.0
        global_med_st_tr = all_st_trans[len(all_st_trans) // 2] if all_st_trans else 4.0

        # Reject an entire stripe if it is a diffuse stain-only outlier (very low median stroke transitions vs text stripes)
        if len(stripe_bands_list) >= 2 and global_med_st_tr >= 6.0:
            for ki in range(len(stripe_bands_list)):
                if not stripe_band_stats[ki]:
                    continue
                trs_k = sorted(s[3] for s in stripe_band_stats[ki])
                med_tr_k = trs_k[len(trs_k) // 2]
                if med_tr_k < max(3.5, global_med_st_tr * 0.42):
                    stripe_bands_list[ki] = []
                    stripe_band_stats[ki] = []
                    stripe_counts[ki] = 0

        # Reconcile stripe detections within ±0.35 * P (absorbing ~1deg residual skew)
        all_det: List[Tuple[float, int, int, int, float, float, float]] = []
        for ki, sstats in enumerate(stripe_band_stats):
            for y0, y1, pk, mt, mc_v in sstats:
                all_det.append(((y0 + y1) * 0.5, y0, y1, ki, pk, mt, mc_v))
        all_det.sort(key=lambda item: item[0])

        ref_p = pitch_sm if pitch_sm is not None else (
            float(sorted(y1 - y0 for _, y0, y1, _, _, _, _ in all_det)[len(all_det) // 2])
            if all_det
            else max(12.0, h_char_sm * 2.2)
        )
        match_tol = max(4.0, 0.35 * ref_p)

        clusters: List[List[Tuple[float, int, int, int, float, float, float]]] = []
        for det in all_det:
            if not clusters:
                clusters.append([det])
                continue
            last_c = clusters[-1]
            c_mean_y = sum(d[0] for d in last_c) / float(len(last_c))
            # Avoid merging two detections from the same stripe
            if abs(det[0] - c_mean_y) <= match_tol and all(d[3] != det[3] for d in last_c):
                last_c.append(det)
            else:
                clusters.append([det])

        # Score & gate clusters: multi-stripe clusters always kept; single-stripe clusters kept ONLY
        # over genuine parchment tears/holes OR when crisp & strong (never diffuse stains or faint pencil marks!)
        cand_rec: List[Tuple[int, int, int, float]] = []  # (y0, y1, support_cnt, ink_score)
        intact_conflicts = 0
        active_stripe_count = sum(1 for sb in stripe_bands_list if sb)
        for cl in clusters:
            sup_stripes = {d[3] for d in cl}
            y0s = sorted(d[1] for d in cl)
            y1s = sorted(d[2] for d in cl)
            my0 = y0s[len(y0s) // 2]
            my1 = y1s[len(y1s) // 2]
            cl_pk = max(d[4] for d in cl)
            cl_tr = max(d[5] for d in cl)
            cl_mc = max(d[6] for d in cl)
            if len(sup_stripes) >= 2:
                cand_rec.append((my0, my1, len(sup_stripes), cl_pk * len(sup_stripes)))
            else:
                ki_only = next(iter(sup_stripes))
                other_physically_torn = False
                other_intact_with_ink = 0
                span_h = max(1, my1 - my0)
                only_ink = sum(stripe_ink_sums[ki_only][my0:my1]) / float(span_h)
                for ko in range(len(stripe_bands_list)):
                    if ko == ki_only:
                        continue
                    avg_mf = sum(stripe_mask_fracs[ko][my0:my1]) / float(span_h)
                    avg_ink = sum(stripe_ink_sums[ko][my0:my1]) / float(span_h)
                    if avg_mf < 0.45:
                        other_physically_torn = True
                    elif avg_mf >= 0.55 and avg_ink >= max(25.0, only_ink * 0.45):
                        other_intact_with_ink += 1
                if active_stripe_count <= 1:
                    # Only 1 active text-bearing stripe exists on this fragment (e.g. half-blank leaf)
                    if cl_pk >= global_med_st_pk * 0.30 and cl_tr >= max(3.5, global_med_st_tr * 0.32):
                        cand_rec.append((my0, my1, 1, cl_pk))
                elif other_physically_torn:
                    # Genuine tear/hole in adjacent stripe -> keep silently if crisp real text (not blank torn corner!)
                    if cl_pk >= global_med_st_pk * 0.34 and cl_tr >= max(4.0, global_med_st_tr * 0.35) and cl_mc >= 34.0:
                        cand_rec.append((my0, my1, 1, cl_pk))
                else:
                    # Intact parchment in adjacent stripes with NO detection -> keep ONLY if very strong & crisp
                    if other_intact_with_ink > 0:
                        intact_conflicts += 1
                    if cl_pk >= global_med_st_pk * 0.58 and cl_tr >= max(6.0, global_med_st_tr * 0.52) and cl_mc >= 46.0:
                        cand_rec.append((my0, my1, 1, cl_pk))

        # Post-reconciliation minimum pitch NMS (>= 0.55 * eff_sep_p): eliminates shifted duplicate echoes
        # while bounding eff_sep_p by actual multi-stripe center spacing so an overestimated harmonic pitch
        # never drops real consensus lines!
        cand_rec.sort(key=lambda item: (item[0] + item[1]) * 0.5)
        multi_c = [(a + b) * 0.5 for a, b, sup, _sc in cand_rec if sup >= 2]
        eff_sep_p = ref_p
        if len(multi_c) >= 4:
            m_gaps = sorted(multi_c[i + 1] - multi_c[i] for i in range(len(multi_c) - 1) if (multi_c[i + 1] - multi_c[i]) > min_h_sm)
            if m_gaps:
                med_mg = m_gaps[len(m_gaps) // 2]
                eff_sep_p = min(ref_p, med_mg)
        min_sep = max(float(min_h_sm) * 1.35, 0.55 * eff_sep_p)
        nms_rec: List[Tuple[int, int, int, float]] = []
        for item in cand_rec:
            if not nms_rec:
                nms_rec.append(item)
                continue
            prev = nms_rec[-1]
            c_prev = (prev[0] + prev[1]) * 0.5
            c_cur = (item[0] + item[1]) * 0.5
            if (c_cur - c_prev) < min_sep:
                # Keep higher-support cluster; tie-break by stronger ink score
                if (item[2], item[3]) > (prev[2], prev[3]):
                    nms_rec[-1] = item
            else:
                nms_rec.append(item)
        reconciled = [(a, b) for a, b, _sup, _sc in nms_rec]

        # Check genuine pairwise divergence ONLY across intact-parchment shared y-zones of active text stripes
        for i in range(len(stripe_bands_list)):
            if not stripe_bands_list[i]:
                continue
            for j in range(i + 1, len(stripe_bands_list)):
                if not stripe_bands_list[j]:
                    continue
                shared_y = [
                    y
                    for y in range(sh)
                    if stripe_mask_fracs[i][y] >= 0.55
                    and stripe_mask_fracs[j][y] >= 0.55
                    and stripe_ink_sums[i][y] > 10.0
                    and stripe_ink_sums[j][y] > 10.0
                ]
                if len(shared_y) < int(ref_p * 3.0):
                    continue
                sy_lo, sy_hi = shared_y[0], shared_y[-1]
                ci_cnt = sum(1 for y0, y1 in stripe_bands_list[i] if sy_lo <= (y0 + y1) * 0.5 <= sy_hi)
                cj_cnt = sum(1 for y0, y1 in stripe_bands_list[j] if sy_lo <= (y0 + y1) * 0.5 <= sy_hi)
                if max(ci_cnt, cj_cnt) >= 5 and abs(ci_cnt - cj_cnt) >= max(3, int(round(0.24 * max(ci_cnt, cj_cnt)))):
                    stripe_disagreement = True

        if intact_conflicts >= max(3, int(round(0.28 * max(1, len(reconciled))))):
            stripe_disagreement = True

        # Prefer reconciled stripe bands on masked/torn fragments (or when full-width missed lines)
        if reconciled:
            if has_mask:
                chosen_bands = reconciled
            elif (not full_bands) or len(reconciled) > len(full_bands) + 1:
                chosen_bands = reconciled
            else:
                chosen_bands = full_bands

    if not chosen_bands:
        empty_reasons: List[str] = []
        if stripe_disagreement:
            empty_reasons.append("stripe_disagreement")
        if bool(pitch_info["fallback"]):
            empty_reasons.append("pitch_fallback")
        if ac_peak < 0.25:
            empty_reasons.append(f"low_autocorr_peak({ac_peak:.3f}<0.25)")
        empty_reasons.append("no_bands_detected")
        if diagnostics is not None:
            diagnostics.update(
                {
                    "h_char_px": round(h_char_sm / scale, 2),
                    "pitch_px": round(pitch_sm / scale, 2) if pitch_sm else None,
                    "autocorr_peak": ac_peak,
                    "pitch_fallback": bool(pitch_info["fallback"]),
                    "stripe_counts": stripe_counts,
                    "stripe_disagreement": stripe_disagreement,
                    "review_reasons": empty_reasons,
                    "segmentation_review_required": True,
                    "recommended_engine": "kraken",
                    "rejected_diagonal_bands": 0,
                    "display_line_indices": [],
                    "display_lines_count": 0,
                }
            )
        return [(0, h)]

    # 8. Filter residual edge-to-edge solid border lip artifacts (preserving torn fragment top/bottom lines!)
    clean_bands: List[Tuple[int, int]] = []
    b_stats: List[Tuple[int, int, float, float, float, bool]] = []
    edge_w = max(4, int(sw * 0.04))
    for y0, y1 in chosen_bands:
        bh = max(1, y1 - y0)
        s0 = y0 + bh // 4
        s1 = max(s0 + 1, y1 - bh // 4)
        mt, mc = _band_horizontal_transitions(y0, y1, sm_gray_bytes, sw, ax0, ax1)
        dark_f = 0.0
        int_d = 0.0
        left_d = 0.0
        right_d = 0.0
        n_r = max(1, min(sh, s1) - s0)
        for yy in range(s0, min(sh, s1)):
            frow = sm_gray_bytes[yy * sw : (yy + 1) * sw]
            irow = frow[ax0:ax1]
            dark_f += sum(1 for v in irow if v < 75) / float(max(1, len(irow)))
            int_d += 255.0 - (sum(irow) / float(max(1, len(irow))))
            left_d += 255.0 - (sum(frow[:edge_w]) / float(edge_w))
            right_d += 255.0 - (sum(frow[sw - edge_w :]) / float(edge_w))
        dark_f /= n_r
        int_d /= n_r
        left_d /= n_r
        right_d /= n_r
        e2e = (not has_mask) and int_d > 10.0 and left_d >= int_d * 0.62 and right_d >= int_d * 0.62
        b_stats.append((y0, y1, mt, dark_f, mc, e2e))

    all_t = sorted(st[2] for st in b_stats if st[3] <= 0.65)
    median_trans = all_t[len(all_t) // 2] if all_t else 0.0
    med_h_sm = float(sorted(st[1] - st[0] for st in b_stats)[len(b_stats) // 2])
    for y0, y1, mt, df, mc, e2e in b_stats:
        bh = y1 - y0
        if df > 0.68:
            continue
        near_tb = (y0 <= max(6, int(sh * 0.05))) or (y1 >= sh - max(6, int(sh * 0.05)))
        touch_ext = (y0 <= max(4, int(sh * 0.022))) or (y1 >= sh - max(4, int(sh * 0.022)))
        if near_tb and e2e and len(b_stats) >= 4:
            continue
        if (not has_mask) and touch_ext and bh < med_h_sm * 0.55 and len(b_stats) >= 4:
            continue
        if (not has_mask) and near_tb and median_trans >= 10.0 and mt < max(6.0, median_trans * 0.40):
            continue
        if median_trans >= 12.0 and mt < max(3.5, median_trans * 0.18) and mc < 48.0:
            continue
        clean_bands.append((y0, y1))
    if not clean_bands:
        clean_bands = chosen_bands

    # 8b. RTL Bottom-Left Catchword Handoff: in Hebrew manuscripts, a short paragraph ending
    # is right-aligned, whereas a catchword (שומר דף) sits isolated in the bottom-left corner
    # with intact BLANK (or merely water-stained) parchment to its right. Hand it off cleanly
    # to `detect_catchword_box`!
    if len(clean_bands) >= 5:
        mid_x = ax0 + int(round(act_w * 0.48))
        right_w = max(1, ax1 - mid_x)
        main_r_dens: List[float] = []
        for a, b in clean_bands[:-1]:
            if b <= a:
                continue
            rs = 0
            for yy in range(a, min(sh, b)):
                off = yy * sw
                rs += sum(ink_bytes[off + mid_x : off + ax1])
            main_r_dens.append(rs / float(max(1, min(sh, b) - a) * right_w))
        main_r_dens.sort()
        med_r_dens = main_r_dens[len(main_r_dens) // 2] if main_r_dens else 0.0

        ly0, ly1 = clean_bands[-1]
        r_mask_px = 0
        r_ink_sum = 0
        l_ink_sum = 0
        n_rows_cw = max(1, min(sh, ly1) - ly0)
        for yy in range(ly0, min(sh, ly1)):
            off = yy * sw
            r_mask_px += m_bytes[off + mid_x : off + ax1].count(255)
            r_ink_sum += sum(ink_bytes[off + mid_x : off + ax1])
            l_ink_sum += sum(ink_bytes[off + ax0 : off + mid_x])
        r_mask_frac = r_mask_px / float(n_rows_cw * right_w)
        last_r_dens = r_ink_sum / float(n_rows_cw * right_w)
        main_peaks = sorted(max(smooth[a:b]) for a, b in clean_bands[:-1] if b > a)
        med_pk = main_peaks[len(main_peaks) // 2] if main_peaks else 1.0
        last_pk = max(smooth[ly0:ly1]) if ly1 > ly0 else 0.0
        if (
            r_mask_frac >= 0.65
            and med_r_dens > 0.0
            and last_r_dens < med_r_dens * 0.25
            and last_pk < med_pk * 0.48
        ):
            clean_bands = clean_bands[:-1]

    # 9. Short 1-3 word opening-line / heading rescue (18% local horizontal window strictly inside mask)
    if clean_bands:
        post_hs = sorted(max(1, y1 - y0) for y0, y1 in clean_bands)
        post_med_h = float(post_hs[len(post_hs) // 2])
        ref_gap_p = pitch_sm if pitch_sm is not None else post_med_h
        b_lpeaks = sorted(max(smooth_local[y0:y1]) for y0, y1 in clean_bands if y1 > y0)
        ref_lp = b_lpeaks[len(b_lpeaks) // 2] if b_lpeaks else 0.0
        sl_act = sorted(smooth_local[y] for y in range(sh) if mask_cnt[y] >= min_row_mask)
        l_base = sl_act[int(0.25 * (len(sl_act) - 1))] if sl_act else 0.0
        l_thr = max(4.5, l_base + (ref_lp - l_base) * 0.40)

        if ref_lp >= max(7.0, l_base + 5.0):
            search_zones: List[Tuple[int, int]] = []
            top_safe = max(2, active_span[0])
            first_y0 = clean_bands[0][0]
            if first_y0 - top_safe >= max(min_h_sm, int(post_med_h * 0.55)):
                search_zones.append((top_safe, max(top_safe, first_y0 - 3)))
            for bi in range(len(clean_bands) - 1):
                gy0 = clean_bands[bi][1] + 3
                gy1 = clean_bands[bi + 1][0] - 3
                c0 = 0.5 * (clean_bands[bi][0] + clean_bands[bi][1])
                c1 = 0.5 * (clean_bands[bi + 1][0] + clean_bands[bi + 1][1])
                c2c = c1 - c0
                # Center-to-center distance >= 1.55*P identifies a skipped grid row (e.g. a short
                # paragraph-ending line like "בלבד" or section numeral), while edge-to-edge clear
                # whitespace >= 0.70*post_med_h ensures physical room without overlapping neighbors.
                if (
                    c2c >= ref_gap_p * 1.55
                    and (gy1 - gy0) >= max(min_h_sm + 3, int(round(post_med_h * 0.70)))
                ):
                    search_zones.append((gy0, gy1))

            rescued: List[Tuple[int, int]] = []
            min_sh_b = max(min_h_sm, int(round(post_med_h * 0.40)))
            max_sh_b = max(min_sh_b + 5, int(round(post_med_h * 2.2)))
            exp_wt = max(3.0, (win_w / float(act_w)) * median_trans * 0.35)
            # Bridge hollow interior dips between top roof and bottom base of square Hebrew letters
            # (e.g. ב/ד/ה/ח/מ/ת in 1-word endings like "בלבד"), strictly capped to single-line height.
            bridge_gap = max(3, min(22, int(round(h_char_sm * 0.55))))
            max_bridge_h = min(max_sh_b, max(min_sh_b + 4, int(round(max(post_med_h * 1.45, h_char_sm * 1.55)))))
            for zy0, zy1 in search_zones:
                raw_runs: List[Tuple[int, int]] = []
                in_s = False
                s_st = zy0
                for y in range(zy0, zy1):
                    active_s = mask_cnt[y] >= min_row_mask and smooth_local[y] >= l_thr
                    if active_s and not in_s:
                        in_s = True
                        s_st = y
                    elif not active_s and in_s:
                        in_s = False
                        raw_runs.append((s_st, y))
                if in_s:
                    raw_runs.append((s_st, zy1))

                # Merge runs separated only by hollow-letter roof-to-base dips (<= bridge_gap)
                merged_runs: List[Tuple[int, int]] = []
                for r0, r1 in raw_runs:
                    if merged_runs and (r0 - merged_runs[-1][1]) <= bridge_gap and (r1 - merged_runs[-1][0]) <= max_bridge_h:
                        merged_runs[-1] = (merged_runs[-1][0], r1)
                    else:
                        merged_runs.append((r0, r1))

                # Validate and keep pitch-separated rescued candidates (strongest peak wins within < 0.55*ref_gap_p)
                zone_cands: List[Tuple[int, int, float]] = []
                for r0, r1 in merged_runs:
                    sh_b = r1 - r0
                    if min_sh_b <= sh_b <= max_sh_b:
                        my = (r0 + r1) // 2
                        wx0 = max(ax0, local_win_x[my] - 4)
                        wx1 = min(ax1, local_win_x[my] + win_w + 4)
                        lt, lc = _band_horizontal_transitions(r0, r1, sm_gray_bytes, sw, wx0, wx1)
                        if lt >= exp_wt and lc >= 26.0:
                            pk_loc = max(smooth_local[r0:r1]) if r1 > r0 else 0.0
                            zone_cands.append((r0, r1, pk_loc))

                min_resc_sep = max(float(min_h_sm) * 1.35, 0.55 * ref_gap_p)
                kept_zone: List[Tuple[int, int, float]] = []
                for rc in zone_cands:
                    if not kept_zone:
                        kept_zone.append(rc)
                        continue
                    prev = kept_zone[-1]
                    if ((rc[0] + rc[1]) * 0.5 - (prev[0] + prev[1]) * 0.5) < min_resc_sep:
                        if rc[2] > prev[2]:
                            kept_zone[-1] = rc
                    else:
                        kept_zone.append(rc)
                rescued.extend((r0, r1) for r0, r1, _pk in kept_zone)
            if rescued:
                clean_bands = sorted(clean_bands + rescued, key=lambda b: b[0])

    # 10. Conservative Diagonal Marginalia Rejection (>60% diagonal ink AND |angle| >= 18deg)
    # Routes pure diagonal/vertical marginal blocks (e.g. top margin of T-S 13J13.3) out of
    # body lines so `detect_and_export_uncovered_regions` captures & auto-rotates them upright,
    # while keeping main-body lines merely grazed at one edge 100% intact!
    rejected_diag_count = 0
    if len(clean_bands) >= 5:
        pitch_for_diag = pitch_sm if pitch_sm is not None else med_h_sm
        kept_body: List[Tuple[int, int]] = []
        for y0, y1 in clean_bands:
            diag_frac, dom_ang = _measure_band_diagonality(ink_im, y0, y1, ax0, ax1, pitch_for_diag)
            if diag_frac > 0.60 and abs(dom_ang) >= 18.0:
                rejected_diag_count += 1
                continue
            kept_body.append((y0, y1))
        if len(kept_body) >= max(3, int(len(clean_bands) * 0.40)):
            clean_bands = kept_body

    # 10b. Tag giant initial-word headers as `display_line` (e.g. חסלת / ואתה / תנחומא)
    display_line_indices: List[int] = []
    if clean_bands and h_char_sm > 2.0:
        cb_hs = sorted(max(1, y1 - y0) for y0, y1 in clean_bands)
        cb_med_h = float(cb_hs[len(cb_hs) // 2])
        min_disp_h = max(cb_med_h * 1.38, h_char_sm * 1.95)
        for bi_idx, (y0, y1) in enumerate(clean_bands, start=1):
            if (y1 - y0) >= min_disp_h and _is_giant_display_band(
                ink_bytes, sw, ax0, ax1, y0, y1, h_char_sm, cut_y=None
            ):
                display_line_indices.append(bi_idx)

    # Scale bands back to full column coordinates & apply generous ascender/descender padding
    inv_s = 1.0 / scale
    full_unpadded = [
        (max(0, int(round(y0 * inv_s))), min(h, int(round(y1 * inv_s))))
        for y0, y1 in clean_bands
    ]
    avg_h = sum(max(1, y1 - y0) for y0, y1 in full_unpadded) / float(len(full_unpadded))
    pad_top = max(14, int(round(avg_h * max(pad_ratio, 0.35))))
    pad_bot = max(12, int(round(avg_h * max(0.32, pad_ratio * 0.90))))
    padded = [(max(0, y0 - pad_top), min(h, y1 + pad_bot)) for y0, y1 in full_unpadded]

    col_review_reasons: List[str] = []
    if stripe_disagreement:
        col_review_reasons.append("stripe_disagreement")
    if bool(pitch_info["fallback"]):
        col_review_reasons.append("pitch_fallback")
    if ac_peak < 0.25:
        col_review_reasons.append(f"low_autocorr_peak({ac_peak:.3f}<0.25)")
    col_needs_review = bool(col_review_reasons)

    if stripe_disagreement:
        print(
            f"WARNING [STRIPE-DISAGREEMENT]: Vertical stripes diverged on intact parchment "
            f"(stripe_counts={stripe_counts}, lines={len(padded)}). Emitting reconciled strips + "
            "flagging `segmentation_review_required=true` for Kraken handoff.",
            file=sys.stderr,
        )

    if diagnostics is not None:
        diagnostics.update(
            {
                "h_char_px": round(h_char_sm * inv_s, 2),
                "cc_count": cc_cnt,
                "pitch_px": round(pitch_sm * inv_s, 2) if pitch_sm else None,
                "autocorr_peak": ac_peak,
                "harmonic_snapped": bool(pitch_info["harmonic_snapped"]),
                "pitch_fallback": bool(pitch_info["fallback"]),
                "stripe_counts": stripe_counts,
                "stripe_disagreement": stripe_disagreement,
                "review_reasons": col_review_reasons,
                "segmentation_review_required": col_needs_review,
                "recommended_engine": "kraken" if col_needs_review else "strips",
                "rejected_diagonal_bands": rejected_diag_count,
                "display_line_indices": display_line_indices,
                "display_lines_count": len(display_line_indices),
            }
        )
    return padded


def _detect_complex_inset_frame(
    col_gray: Image.Image,
    tx0: int,
    tx1: int,
    mask_small: Optional[Image.Image] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """
    v4.7 Complex L-Frame / Wrapped-Inset Detector (e.g. Talmud with Mishnah inset such as
    BSB Cod.hebr.95 f.151r, or Rashi/Tosafot wrapping around a main text block):
    Scans 5 overlapping vertical windows (~28% height) inside trimmed `[tx0, tx1]`.
    Returns `(True, diag)` iff a window exhibits a clean internal vertical gutter inside
    `[0.12*w, 0.88*w]` where:
      - `>= 42%` of rows outside that window bridge continuously across the gutter (L-shape),
      - BOTH sides of the gutter carry dense ink (`>= 0.09`) and `>= 25` CCs, AND
      - The two sides have diverging script scale (`hc_ratio >= 1.30`) with near-zero/negative
        horizontal baseline correlation (`corr < 0.15`), proving full-width horizontal strips
        would splice two distinct texts together!
    """
    sub = col_gray.crop((max(0, tx0), 0, min(col_gray.width, tx1), col_gray.height))
    w, h = sub.size
    if w < 140 or h < 200:
        return False, {}
    sw = min(700, w)
    sc = sw / float(w)
    sh = max(64, int(round(h * sc)))
    g = sub.resize((sw, sh), Image.Resampling.BILINEAR)
    bg = g.filter(ImageFilter.BoxBlur(max(9, int(round(sw * 0.03)))))
    gb, bb = g.tobytes(), bg.tobytes()
    ink_b = bytes(max(0, bb[i] - gb[i]) for i in range(sw * sh))
    ink_im = Image.frombytes("L", (sw, sh), ink_b)

    if mask_small is not None and col_gray.width > 0:
        mw, mh = mask_small.size
        cm = mask_small.crop(
            (
                max(0, int(round(tx0 * mw / float(col_gray.width)))),
                0,
                min(mw, max(1, int(round(tx1 * mw / float(col_gray.width))))),
                mh,
            )
        )
        mb = cm.resize((sw, sh), Image.Resampling.NEAREST).tobytes()
    else:
        mb = bytes([255]) * (sw * sh)

    win_h = max(48, int(round(sh * 0.28)))
    step = max(20, int(round(sh * 0.14)))
    best_diag: Dict[str, Any] = {}
    for wy0 in range(0, max(1, sh - win_h + 1), step):
        wy1 = min(sh, wy0 + win_h)
        wh = wy1 - wy0
        if wh < 36:
            continue
        x_prof = [0.0] * sw
        x_m = [0.0] * sw
        for x in range(sw):
            si = 0
            sm = 0
            for y in range(wy0, wy1):
                idx = y * sw + x
                if mb[idx] >= 128:
                    sm += 1
                    if ink_b[idx] >= 22:
                        si += 1
            x_m[x] = sm / float(wh)
            x_prof[x] = (si / float(max(1, sm))) if sm >= wh * 0.70 else 0.0
        sm_x = _smooth_1d(x_prof, max(2, int(round(sw * 0.004))))
        pk_x = max(sm_x) if sm_x else 0.0
        if pk_x < 0.08:
            continue

        g_lo = int(sw * 0.12)
        g_hi = int(sw * 0.88)
        min_gw = max(6, int(round(sw * 0.015)))
        runs: List[Tuple[int, int]] = []
        in_r = False
        st = 0
        for x in range(g_lo, g_hi):
            is_low = (sm_x[x] <= pk_x * 0.18) and (x_m[x] >= 0.80)
            if is_low and not in_r:
                in_r = True
                st = x
            elif not is_low and in_r:
                in_r = False
                if x - st >= min_gw:
                    runs.append((st, x))
        if in_r and g_hi - st >= min_gw:
            runs.append((st, g_hi))

        for gl, gr in runs:
            lw = gl
            rw = sw - gr
            if lw < int(sw * 0.12) or rw < int(sw * 0.12):
                continue
            ld = sum(x_prof[:gl]) / float(lw)
            rd = sum(x_prof[gr:]) / float(rw)
            if min(ld, rd) < 0.09:
                continue
            l_hc, l_cc = _estimate_median_letter_height_cc(ink_im.crop((0, wy0, gl, wy1)))
            r_hc, r_cc = _estimate_median_letter_height_cc(ink_im.crop((gr, wy0, sw, wy1)))
            if min(l_cc, r_cc) < 25:
                continue
            hc_r = max(l_hc, r_hc) / max(1.0, min(l_hc, r_hc))

            lp = [sum(ink_b[y * sw : y * sw + gl]) / float(lw) for y in range(wy0, wy1)]
            rp = [sum(ink_b[y * sw + gr : y * sw + sw]) / float(rw) for y in range(wy0, wy1)]
            rad = max(1, int(round(min(l_hc, r_hc) * 0.15)))
            lps = _smooth_1d(lp, rad)
            rps = _smooth_1d(rp, rad)
            n = len(lps)
            ml = sum(lps) / float(n)
            mr = sum(rps) / float(n)
            num = sum((lps[i] - ml) * (rps[i] - mr) for i in range(n))
            dl = sum((lps[i] - ml) ** 2 for i in range(n)) ** 0.5
            dr = sum((rps[i] - mr) ** 2 for i in range(n)) ** 0.5
            corr = num / max(1e-6, dl * dr)

            out_y_cnt = 0
            out_ink = 0
            gw_req = max(1, int(round((gr - gl) * 0.12)))
            for y in range(sh):
                if wy0 <= y < wy1:
                    continue
                off = y * sw
                if sum(1 for x in range(gl, gr) if ink_b[off + x] >= 22) >= gw_req:
                    out_ink += 1
                out_y_cnt += 1
            bridge_frac = out_ink / float(max(1, out_y_cnt))

            diag = {
                "win_y_frac": [round(wy0 / float(sh), 2), round(wy1 / float(sh), 2)],
                "gutter_x_frac": [round(gl / float(sw), 2), round(gr / float(sw), 2)],
                "hc_ratio": round(hc_r, 2),
                "phase_corr": round(corr, 3),
                "bridge_frac": round(bridge_frac, 2),
            }
            if hc_r >= 1.30 and corr < 0.15 and bridge_frac >= 0.42:
                return True, diag
            if not best_diag or hc_r > best_diag.get("hc_ratio", 0.0):
                best_diag = diag
    return False, best_diag


def merge_thin_bands(
    bands: List[Tuple[int, int]],
    min_height_ratio: float = 0.55,
) -> List[Tuple[int, int]]:
    """
    Pure-logic filter: any band whose height is < `min_height_ratio` (default 55%) of the
    median band height (e.g., a 134px sliver of lamed ascenders + qof tails between lines 2 & 3)
    is absorbed into its closest adjacent line instead of being counted as a spurious extra line.
    """
    if len(bands) < 4:
        return list(bands)
    heights = sorted(max(1, y1 - y0) for y0, y1 in bands)
    med_h = float(heights[len(heights) // 2])
    min_h = med_h * min_height_ratio

    major: List[List[int]] = [[y0, y1] for y0, y1 in bands if (y1 - y0) >= min_h]
    thin: List[Tuple[int, int]] = [(y0, y1) for y0, y1 in bands if (y1 - y0) < min_h]
    if not major or not thin:
        return list(bands)

    for ty0, ty1 in thin:
        best_idx = -1
        best_gap = float("inf")
        for idx, (my0, my1) in enumerate(major):
            gap = max(0, ty0 - my1) if ty0 >= my1 else (max(0, my0 - ty1) if my0 >= ty1 else 0)
            if gap < best_gap:
                best_gap = gap
                best_idx = idx
        if best_idx >= 0 and best_gap <= med_h * 1.25:
            major[best_idx][0] = min(major[best_idx][0], ty0)
            major[best_idx][1] = max(major[best_idx][1], ty1)

    major.sort(key=lambda b: b[0])
    return [(b[0], b[1]) for b in major]


def _save_line_group(
    enhanced: Image.Image,
    cx0: int,
    cx1: int,
    bands: List[Tuple[int, int]],
    start_idx: int,
    end_idx: int,
    out_path: Path,
) -> None:
    gy0 = bands[start_idx][0]
    gy1 = bands[end_idx - 1][1]
    crop = enhanced.crop((cx0, gy0, cx1, gy1)).convert("RGB")
    gutter = 42
    canvas = Image.new("RGB", (crop.width + gutter, crop.height), (250, 248, 242))
    canvas.paste(crop, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for idx in range(start_idx, end_idx):
        by0, by1 = bands[idx]
        mid_y = max(2, ((by0 + by1) // 2) - gy0 - 6)
        draw.text((crop.width + 8, mid_y), f"{idx + 1}", fill=(200, 0, 0))
    canvas.save(out_path)


def _auto_orient_marginal_crop(crop_rgb: Image.Image) -> Tuple[Image.Image, float]:
    """
    Auto-orients vertical (±90deg) or diagonal (±15..75deg) marginalia crops so text lines
    run horizontally for HTR/Vision reading. Uses squared horizontal row-energy concentration
    (`sum(row_ink^2)`) on a zero-padded local-BG ink map across -90..+90deg (coarse-to-fine).
    """
    w, h = crop_rgb.size
    if w < 16 or h < 16:
        return crop_rgb, 0.0

    gray = crop_rgb.convert("L")
    scale = min(1.0, 200.0 / float(max(w, h)))
    sw = max(16, int(round(w * scale)))
    sh = max(16, int(round(h * scale)))
    sm = gray.resize((sw, sh), Image.Resampling.BILINEAR) if scale < 1.0 else gray
    bg = sm.filter(ImageFilter.BoxBlur(radius=max(4, min(14, min(sw, sh) // 6))))
    s_b = sm.tobytes()
    b_b = bg.tobytes()
    diffs = [max(0, bv - sv) for sv, bv in zip(s_b, b_b)]
    all_sorted = sorted(diffs)
    if not all_sorted:
        return crop_rgb, 0.0
    bg_p75 = all_sorted[int(0.75 * (len(all_sorted) - 1))]
    ink_p98 = all_sorted[int(0.98 * (len(all_sorted) - 1))]
    if ink_p98 < 12:
        return crop_rgb, 0.0
    thr = max(10, int(round(bg_p75 * 2.2 + 8)))
    thr = min(thr, max(10, int(round(ink_p98 * 0.50))))
    ink_bytes = bytes(min(255, (d - thr) * 3) if d > thr else 0 for d in diffs)
    if sum(1 for v in ink_bytes if v > 0) < 12:
        return crop_rgb, 0.0
    ink_sm = Image.frombytes("L", (sw, sh), ink_bytes)

    # Zero-pad into a square diagonal canvas so no rotated ink clips out of bounds
    diag = int(math.ceil(math.hypot(sw, sh))) + 4
    pad_im = Image.new("L", (diag, diag), 0)
    pad_im.paste(ink_sm, ((diag - sw) // 2, (diag - sh) // 2))

    def _row_energy(angle: float) -> float:
        rot = pad_im if abs(angle) < 1e-6 else pad_im.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0)
        rb = rot.tobytes()
        energy = 0.0
        for y in range(diag):
            rs = float(sum(rb[y * diag : (y + 1) * diag]))
            energy += rs * rs
        return energy

    score_0 = _row_energy(0.0)
    if score_0 <= 1e-6:
        return crop_rgb, 0.0

    best_angle = 0.0
    best_score = score_0
    for deg in range(-90, 91, 10):
        sc = _row_energy(float(deg))
        if sc > best_score:
            best_score = sc
            best_angle = float(deg)

    # Fine ±10deg sweep in 2deg steps around coarse winner
    fine_lo = max(-90, int(best_angle) - 10)
    fine_hi = min(90, int(best_angle) + 10)
    for deg in range(fine_lo, fine_hi + 1, 2):
        sc = _row_energy(float(deg))
        if sc > best_score:
            best_score = sc
            best_angle = float(deg)

    # Snap near-vertical angles cleanly to ±90deg
    if abs(best_angle - 90.0) <= 4.0:
        best_angle = 90.0
    elif abs(best_angle + 90.0) <= 4.0:
        best_angle = -90.0

    # Only rotate if clearly tilted (>= 6deg) and row-energy gain >= 18% over 0deg
    if abs(best_angle) < 6.0 or best_score < score_0 * 1.18:
        return crop_rgb, 0.0

    # Estimate warm paper fill from crop 75th percentile
    rgb_sm = crop_rgb.resize((sw, sh), Image.Resampling.BILINEAR).tobytes()
    rs = sorted(rgb_sm[0::3])
    gs = sorted(rgb_sm[1::3])
    bs = sorted(rgb_sm[2::3])
    idx75 = int(0.75 * (len(rs) - 1)) if rs else 0
    fill_rgb = (rs[idx75], gs[idx75], bs[idx75]) if rs else (238, 232, 218)

    oriented = crop_rgb.rotate(best_angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=fill_rgb)
    return oriented, round(best_angle, 1)


def detect_and_export_uncovered_regions(
    work_img: Image.Image,
    gray: Image.Image,
    covered_boxes: List[Tuple[int, int, int, int]],
    out_dir: Path,
    active_mask_small: Optional[Image.Image] = None,
    avg_line_h: float = 30.0,
) -> Dict[str, Any]:
    """
    2%-Eroded Uncovered-Ink & Auto-Oriented Marginalia Detector (v4.5):
    - Computes a local 2D BoxBlur background-subtracted ink map inside the parchment mask
      eroded inward by 2% of `min(w, h)` (excluding tear edges, binding shadows, and
      outer-edge pencil shelfmarks like `T-S AS 105.140`).
    - Subtracts all covered line-strip and catchword boxes.
    - Extracts connected ink clusters and rejects smooth water stains & dust specks via
      bidirectional stroke-transition density + ink fill ratio checks.
    - Tags each surviving uncovered text region by page position (`left`/`right`/`top`/`bottom`/`interior`),
      auto-rotates vertical/diagonal marginalia upright, exports `uncovered_regions/uncovered_XX_<pos>.png`
      + `uncovered_manifest.json`, and emits `WARNING [UNCOVERED-INK]` to stderr.
    """
    w, h = work_img.size
    if w < 120 or h < 120 or not covered_boxes:
        return {"total_regions": 0, "regions": [], "manifest_path": None}

    sw = min(w, 560)
    scale = sw / float(w)
    sh = max(32, int(round(h * scale)))
    sm = gray.resize((sw, sh), Image.Resampling.BILINEAR) if scale < 1.0 else gray
    bg = sm.filter(ImageFilter.BoxBlur(radius=max(8, min(28, sw // 26))))
    s_b = sm.tobytes()
    b_b = bg.tobytes()
    diffs = [max(0, bv - sv) for sv, bv in zip(s_b, b_b)]

    # Build 2%-inward-eroded valid interior mask
    erode_px = max(3, int(round(min(sw, sh) * 0.02)))
    if active_mask_small is not None:
        m_sm = active_mask_small.convert("L").resize((sw, sh), Image.Resampling.NEAREST)
        m_bytes = bytearray(255 if v >= 128 else 0 for v in m_sm.tobytes())
    else:
        m_bytes = bytearray([255] * (sw * sh))

    # Zero outer 2% frame border so full-page bypass also erodes 2% inward from edges
    for y in range(sh):
        off = y * sw
        if y < erode_px or y >= sh - erode_px:
            for x in range(sw):
                m_bytes[off + x] = 0
        else:
            for x in range(erode_px):
                m_bytes[off + x] = 0
                m_bytes[off + sw - 1 - x] = 0

    mask_im = Image.frombytes("L", (sw, sh), bytes(m_bytes))
    # Apply Pillow MinFilter(s) to erode irregular parchment tear boundaries inward by ~erode_px
    rem = erode_px
    while rem > 0:
        step_r = min(rem, 6)
        mask_im = mask_im.filter(ImageFilter.MinFilter(size=step_r * 2 + 1))
        rem -= step_r
    eroded_m = mask_im.tobytes()

    # Build covered mask + estimate covered text-block bounding box & reference ink darkness
    cov_flags = bytearray(sw * sh)
    cov_pad = max(3, int(round(avg_line_h * scale * 0.15)))
    tb_x0, tb_y0, tb_x1, tb_y1 = w, h, 0, 0
    for bx0, by0, bx1, by1 in covered_boxes:
        tb_x0 = min(tb_x0, bx0)
        tb_y0 = min(tb_y0, by0)
        tb_x1 = max(tb_x1, bx1)
        tb_y1 = max(tb_y1, by1)
        sx0 = max(0, int(math.floor(bx0 * scale)) - cov_pad)
        sy0 = max(0, int(math.floor(by0 * scale)) - cov_pad)
        sx1 = min(sw, int(math.ceil(bx1 * scale)) + cov_pad)
        sy1 = min(sh, int(math.ceil(by1 * scale)) + cov_pad)
        for y in range(sy0, sy1):
            off = y * sw
            for x in range(sx0, sx1):
                cov_flags[off + x] = 1

    # Estimate dynamic ink threshold from covered text ink & eroded parchment background
    cov_diffs: List[int] = []
    bg_diffs: List[int] = []
    step_s = max(1, (sw * sh) // 8000)
    for idx in range(0, sw * sh, step_s):
        if eroded_m[idx] < 128:
            continue
        d = diffs[idx]
        if cov_flags[idx]:
            if d > 0:
                cov_diffs.append(d)
        else:
            bg_diffs.append(d)
    bg_diffs.sort()
    cov_diffs.sort()
    bg_p85 = float(bg_diffs[int(0.85 * (len(bg_diffs) - 1))]) if bg_diffs else 3.0
    cov_p95 = float(cov_diffs[int(0.95 * (len(cov_diffs) - 1))]) if cov_diffs else 35.0
    ink_thr = max(14.0, bg_p85 * 2.5 + 7.0, cov_p95 * 0.34)
    if cov_p95 > 16.0:
        ink_thr = min(ink_thr, max(18.0, cov_p95 * 0.68))

    ink_bin = bytearray(sw * sh)
    uncovered_ink_total = 0
    for idx in range(sw * sh):
        if eroded_m[idx] >= 128 and not cov_flags[idx] and diffs[idx] >= ink_thr:
            ink_bin[idx] = 255
            uncovered_ink_total += 1

    scaled_lh = max(6.0, avg_line_h * scale)
    if uncovered_ink_total < max(20, int(round(scaled_lh * 1.4))):
        return {"total_regions": 0, "regions": [], "manifest_path": None}

    # Dilate uncovered ink slightly to group neighboring letters & adjacent marginal lines
    dil_r = max(3, min(8, int(round(scaled_lh * 0.42))))
    dil_im = Image.frombytes("L", (sw, sh), bytes(ink_bin)).filter(ImageFilter.MaxFilter(size=dil_r * 2 + 1))
    dil_b = dil_im.tobytes()

    visited = bytearray(sw * sh)
    raw_clusters: List[Tuple[int, int, int, int, int]] = []
    for y in range(sh):
        off = y * sw
        for x in range(sw):
            idx = off + x
            if dil_b[idx] < 128 or visited[idx]:
                continue
            q = deque([(x, y)])
            visited[idx] = 1
            x0_c, y0_c, x1_c, y1_c = x, y, x, y
            ink_cnt = 0
            while q:
                cx, cy = q.popleft()
                cidx = cy * sw + cx
                if ink_bin[cidx] >= 128:
                    ink_cnt += 1
                    if cx < x0_c:
                        x0_c = cx
                    if cx > x1_c:
                        x1_c = cx
                    if cy < y0_c:
                        y0_c = cy
                    if cy > y1_c:
                        y1_c = cy
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < sw and 0 <= ny < sh:
                        nidx = ny * sw + nx
                        if dil_b[nidx] >= 128 and not visited[nidx]:
                            visited[nidx] = 1
                            q.append((nx, ny))
            if ink_cnt > 0:
                raw_clusters.append((x0_c, y0_c, x1_c, y1_c, ink_cnt))

    # Filter out water stains, solid blobs & tiny dust specks via bidirectional stroke-transition check
    valid_clusters: List[Tuple[int, int, int, int, int]] = []
    edge_step_thr = max(8.0, ink_thr * 0.48)
    min_ink_px = max(20, int(round(scaled_lh * 1.4)))
    min_major_dim = max(12, int(round(scaled_lh * 0.85)))
    for cx0, cy0, cx1, cy1, ink_cnt in raw_clusters:
        bw = cx1 - cx0 + 1
        bh = cy1 - cy0 + 1
        if ink_cnt < min_ink_px or max(bw, bh) < min_major_dim or min(bw, bh) < 4:
            continue
        fill_ratio = ink_cnt / float(max(1, bw * bh))
        if fill_ratio > 0.78:
            # Solid dark smudge/tape/border bar, not handwriting strokes
            continue
        # Count bidirectional sharp ink-to-paper transitions inside cluster bbox (tracking H & V separately)
        h_trans = 0
        v_trans = 0
        for yy in range(cy0, cy1 + 1):
            roff = yy * sw
            for xx in range(cx0, cx1 + 1):
                v = diffs[roff + xx]
                if xx + 1 <= cx1 and abs(v - diffs[roff + xx + 1]) >= edge_step_thr:
                    h_trans += 1
                if yy + 1 <= cy1 and abs(v - diffs[(yy + 1) * sw + xx]) >= edge_step_thr:
                    v_trans += 1
        trans_cnt = h_trans + v_trans
        if trans_cnt < max(16, int(round(ink_cnt * 0.22))):
            # Smooth water stain / diffuse shadow blob lacking crisp pen strokes
            continue
        # Reject stacked empty book-page edges / binding leaf stripes along outer left/right margin:
        # parallel vertical lines have high horizontal transitions (`h_trans`) but very few vertical
        # breaks (`v_trans`), unlike genuine vertical Hebrew marginalia (letters break vertically!).
        near_lr_edge = (cx0 <= int(sw * 0.14)) or (cx1 >= int(sw * 0.86))
        if near_lr_edge and bh >= max(24, int(bw * 2.2)) and v_trans < h_trans * 0.38:
            continue
        near_tb_edge = (cy0 <= int(sh * 0.08)) or (cy1 >= int(sh * 0.92))
        if near_tb_edge and bw >= max(24, int(bh * 3.5)) and h_trans < v_trans * 0.30:
            continue
        valid_clusters.append((cx0, cy0, cx1, cy1, ink_cnt))

    if not valid_clusters:
        return {"total_regions": 0, "regions": [], "adjacent_page_regions": [], "manifest_path": None}

    # Sort top-to-bottom, right-to-left (RTL priority)
    valid_clusters.sort(key=lambda c: (c[1], -c[0]))

    inv = 1.0 / scale
    pad_px = max(12, int(round(avg_line_h * 0.40)))
    work_rgb = work_img.convert("RGB")
    regions_meta: List[Dict[str, Any]] = []
    adjacent_meta: List[Dict[str, Any]] = []
    u_dir = out_dir / "uncovered_regions"
    if active_mask_small is None:
        is_codex_page = True
    else:
        am_bytes = active_mask_small.tobytes()
        mask_cov = sum(1 for v in am_bytes if v >= 128) / float(max(1, len(am_bytes)))
        # Full codex scans with thin dark camera borders still cover >=65% of the frame,
        # unlike small Genizah fragments mounted on a wide blue/gray studio card.
        is_codex_page = mask_cov >= 0.65

    for cx0, cy0, cx1, cy1, ink_cnt in valid_clusters:
        ux0 = int(round(cx0 * inv))
        ux1 = int(round((cx1 + 1) * inv))
        fx0 = max(0, ux0 - pad_px)
        fy0 = max(0, int(round(cy0 * inv)) - pad_px)
        fx1 = min(w, ux1 + pad_px)
        fy1 = min(h, int(round((cy1 + 1) * inv)) + pad_px)
        if fx1 <= fx0 + 4 or fy1 <= fy0 + 4:
            continue

        # v4.7 Adjacent Facing-Page Classification (e.g. open-codex facing folio slivers on
        # Vat.ebr.30 left edge or BL Or 2211 right edge): flush against extreme outer left/right
        # photograph edge (<= 5.5% from frame edge), narrow (<= 14% width), and outside the
        # main text-block horizontal interior on a full-page codex scan.
        fw_reg = fx1 - fx0
        uw_reg = max(1, ux1 - ux0)
        is_adj_left = (
            is_codex_page
            and fx0 <= int(w * 0.055)
            and ux1 <= int(w * 0.16)
            and uw_reg <= int(w * 0.13)
            and ux1 <= tb_x0 + pad_px
        )
        is_adj_right = (
            is_codex_page
            and fx1 >= int(w * 0.945)
            and ux0 >= int(w * 0.84)
            and uw_reg <= int(w * 0.13)
            and ux0 >= tb_x1 - pad_px
        )
        if is_adj_left or is_adj_right:
            adj_side = "left" if is_adj_left else "right"
            adj_idx = len(adjacent_meta) + 1
            adjacent_meta.append(
                {
                    "id": f"adjacent_page_{adj_idx:02d}_{adj_side}",
                    "index": adj_idx,
                    "zone": "adjacent_page",
                    "side": adj_side,
                    "bbox": [fx0, fy0, fx1, fy1],
                    "ink_pixels_small": ink_cnt,
                    "area_px": fw_reg * (fy1 - fy0),
                }
            )
            continue

        rcx = (fx0 + fx1) * 0.5
        rcy = (fy0 + fy1) * 0.5
        if rcx < tb_x0 or rcx < w * 0.20:
            pos = "left"
        elif rcx > tb_x1 or rcx > w * 0.80:
            pos = "right"
        elif rcy < tb_y0 or rcy < h * 0.18:
            pos = "top"
        elif rcy > tb_y1 or rcy > h * 0.82:
            pos = "bottom"
        else:
            pos = "interior"

        idx = len(regions_meta) + 1
        u_dir.mkdir(parents=True, exist_ok=True)
        raw_crop = work_rgb.crop((fx0, fy0, fx1, fy1))
        oriented_crop, rot_deg = _auto_orient_marginal_crop(raw_crop)
        fname = f"uncovered_{idx:02d}_{pos}.png"
        oriented_crop.save(u_dir / fname)
        regions_meta.append(
            {
                "id": f"uncovered_{idx:02d}_{pos}",
                "index": idx,
                "file": fname,
                "position": pos,
                "bbox": [fx0, fy0, fx1, fy1],
                "rotation_deg": rot_deg,
                "ink_pixels_small": ink_cnt,
                "area_px": (fx1 - fx0) * (fy1 - fy0),
            }
        )

    if not regions_meta and not adjacent_meta:
        return {"total_regions": 0, "regions": [], "adjacent_page_regions": [], "manifest_path": None}

    manifest_rel: Optional[str] = None
    if regions_meta:
        manifest_path = u_dir / "uncovered_manifest.json"
        manifest_payload = {
            "total_regions": len(regions_meta),
            "regions": regions_meta,
            "adjacent_page_regions": adjacent_meta,
        }
        manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest_rel = str(manifest_path.relative_to(out_dir))
        pos_summary = ", ".join(f"{r['position']}({r['rotation_deg']:+.0f}deg)" for r in regions_meta[:6])
        print(
            f"WARNING [UNCOVERED-INK]: Detected {len(regions_meta)} uncovered text region(s) outside line strips "
            f"[{pos_summary}] -> exported to {u_dir.name}/uncovered_manifest.json",
            file=sys.stderr,
        )
    return {
        "total_regions": len(regions_meta),
        "regions": regions_meta,
        "adjacent_page_regions": adjacent_meta,
        "manifest_path": manifest_rel,
    }


def _save_png_fast(im: Image.Image, dest: Path) -> None:
    """Lossless PNG save with compress_level=1 on large scans (>= 8MP) to avoid multi-second zlib stalls."""
    if im.width * im.height >= 8_000_000:
        im.save(dest, compress_level=1)
    else:
        im.save(dest)


def process_single_image(
    in_path: Path,
    out_dir: Path,
    args: argparse.Namespace,
    _preloaded_img: Optional[Image.Image] = None,
    _preloaded_mask_small: Optional[Image.Image] = None,
    _is_subfragment: bool = False,
    _spread_offset: Tuple[int, int] = (0, 0),
    _orig_size_override: Optional[List[int]] = None,
) -> str:
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    if _preloaded_img is not None:
        img = _preloaded_img
    else:
        img = Image.open(in_path)
        img = ImageOps.exif_transpose(img)
    orig_size = list(_orig_size_override) if _orig_size_override else [img.width, img.height]

    notes: List[str] = []
    # v4.6 Opt-In Two-Page Microfilm Spread Splitting (--split-spread)
    if getattr(args, "split_spread", False) and not _is_subfragment:
        spread_info = split_microfilm_spread(img)
        if spread_info is not None:
            spread_dir = out_dir / "spread"
            spread_dir.mkdir(parents=True, exist_ok=True)
            sub_args = argparse.Namespace(**vars(args))
            sub_args.split_spread = False
            spread_pages_meta: List[Dict[str, Any]] = []
            agg_orig_boxes: List[Dict[str, Any]] = []
            agg_columns: List[Dict[str, Any]] = []
            total_lines_sp = 0
            total_cw_sp = 0
            retentions: List[float] = []
            is_gray_sp = False
            overviews_sp: List[Tuple[str, Image.Image]] = []
            for p_item in spread_info["pages"]:
                pi = int(p_item["index"])
                side = str(p_item["side"])
                px0, py0, px1, py1 = [int(v) for v in p_item["bbox"]]
                p_crop = img.crop((px0, py0, px1, py1))
                _save_png_fast(p_crop, spread_dir / f"spread_{side}.png")
                p_dir = spread_dir / f"page_{pi:02d}_{side}"
                sub_msg = process_single_image(
                    in_path,
                    p_dir,
                    sub_args,
                    _preloaded_img=p_crop,
                    _is_subfragment=False,
                    _spread_offset=(px0, py0),
                    _orig_size_override=orig_size,
                )
                sub_meta_p = p_dir / "prep_metadata.json"
                sub_meta = json.loads(sub_meta_p.read_text(encoding="utf-8")) if sub_meta_p.exists() else {}
                m_l = re.search(r"lines=(\d+)", sub_msg)
                m_c = re.search(r"catchwords=(\d+)", sub_msg)
                p_lines = int(m_l.group(1)) if m_l else len(sub_meta.get("original_image_line_boxes") or [])
                p_cw = int(m_c.group(1)) if m_c else 0
                total_lines_sp += p_lines
                total_cw_sp += p_cw
                if sub_meta.get("is_grayscale"):
                    is_gray_sp = True
                if isinstance(sub_meta.get("grayscale_ink_retention_pct"), (int, float)):
                    retentions.append(float(sub_meta["grayscale_ink_retention_pct"]))
                for ob in sub_meta.get("original_image_line_boxes") or []:
                    ob_copy = dict(ob)
                    ob_copy["spread_page"] = pi
                    ob_copy["spread_side"] = side
                    agg_orig_boxes.append(ob_copy)
                agg_columns.append(
                    {
                        "index": pi,
                        "side": side,
                        "bbox": [px0, py0, px1, py1],
                        "file": f"spread/spread_{side}.png",
                        "out_dir": str(p_dir.relative_to(out_dir)),
                        "lines_count": p_lines,
                        "deskew_angle": sub_meta.get("deskew_angle", 0.0),
                        "deskew_gain_pct": sub_meta.get("deskew_gain_pct", 0.0),
                    }
                )
                spread_pages_meta.append(
                    {
                        "index": pi,
                        "side": side,
                        "bbox": [px0, py0, px1, py1],
                        "out_dir": str(p_dir.relative_to(out_dir)),
                        "lines_count": p_lines,
                        "catchwords": p_cw,
                        "deskew_angle": sub_meta.get("deskew_angle", 0.0),
                        "deskew_gain_pct": sub_meta.get("deskew_gain_pct", 0.0),
                        "grayscale_ink_retention_pct": sub_meta.get("grayscale_ink_retention_pct"),
                    }
                )
                ov_p = p_dir / "07_lines_overview.png"
                if ov_p.exists():
                    with Image.open(ov_p) as oim:
                        ov_s = min(1.0, 1200.0 / max(1, oim.width, oim.height))
                        overviews_sp.append(
                            (
                                side,
                                oim.convert("RGB").resize(
                                    (max(16, int(round(oim.width * ov_s))), max(16, int(round(oim.height * ov_s)))),
                                    Image.Resampling.BILINEAR,
                                ),
                            )
                        )
            # Stitch combined visual overview (left page on left, right page on right) for quick inspection
            if overviews_sp:
                by_side = {s: im for s, im in overviews_sp}
                ordered_ov = [by_side[s] for s in ("left", "right") if s in by_side]
                if ordered_ov:
                    tot_w = sum(im.width for im in ordered_ov) + 12 * max(0, len(ordered_ov) - 1)
                    max_h = max(im.height for im in ordered_ov)
                    comb = Image.new("RGB", (tot_w, max_h), (240, 240, 240))
                    cur_x = 0
                    for im in ordered_ov:
                        comb.paste(im, (cur_x, 0))
                        cur_x += im.width + 12
                    comb.save(out_dir / "07_lines_overview.png")

            min_ret = round(min(retentions), 2) if retentions else (100.0 if is_gray_sp else None)
            top_meta = {
                "input": str(in_path),
                "orig_size": orig_size,
                "split_spread": True,
                "split_x": int(spread_info["split_x"]),
                "spread_pages": spread_pages_meta,
                "fragment_mask_mode": getattr(args, "fragment_mask", "auto"),
                "fragment_mask_applied": False,
                "is_grayscale": is_gray_sp,
                "grayscale_ink_retention_pct": min_ret,
                "fragments_count": len(spread_pages_meta),
                "rejected_labels_count": 0,
                "deskew_angle": spread_pages_meta[0]["deskew_angle"] if spread_pages_meta else 0.0,
                "deskew_gain_pct": spread_pages_meta[0]["deskew_gain_pct"] if spread_pages_meta else 0.0,
                "deskew_boundary_rejected": False,
                "columns": agg_columns,
                "original_image_line_boxes": agg_orig_boxes,
                "uncovered_regions_count": 0,
                "uncovered_manifest": None,
                "elapsed_ms": int(round((time.perf_counter() - t_start) * 1000.0)),
            }
            (out_dir / "prep_metadata.json").write_text(
                json.dumps(top_meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return (
                f"Done ({in_path.name}): split_spread=2pages(split_x={spread_info['split_x']}), "
                f"columns=2, lines={total_lines_sp}, catchwords={total_cw_sp}, out={out_dir}"
            )

    # Track exact coordinate transform chain from original image -> working space
    transform_chain: List[Dict[str, Any]] = []
    if _spread_offset != (0, 0):
        transform_chain.append(
            {
                "op": "crop",
                "dx": int(_spread_offset[0]),
                "dy": int(_spread_offset[1]),
                "stage": "split_spread",
            }
        )

    # v3.5 Low-Resolution Guard: warn prominently if image < 2500px (web preview vs full OPenn/IIIF master)
    max_dim = max(img.width, img.height)
    if not _is_subfragment and _spread_offset == (0, 0) and max_dim < 2500:
        print(
            f"WARNING [LOW-RES]: {in_path.name} is {img.width}x{img.height}px (< 2500px). "
            "Web-sized previews blur feathered/bled paper ink and small diacritics! "
            "Download the full master scan via `fetch_iiif.py` (OPenn `data/master/` or IIIF `full/full`) for maximum accuracy.",
            file=sys.stderr,
        )
        notes.append(f"LOW-RES-WARN={img.width}x{img.height}")

    # v4.5/v4.6 Step 1: Center-Relative Multi-Fragment Parchment Mask (BEFORE deskew!)
    fmask_mode = "off" if _is_subfragment else getattr(args, "fragment_mask", "auto")
    mask_info = detect_fragment_masks(img, mode=fmask_mode)
    active_mask_small: Optional[Image.Image] = _preloaded_mask_small
    fragment_mask_applied = bool(mask_info["applied"])
    grayscale_ink_retention_pct: Optional[float] = mask_info.get("grayscale_ink_retention_pct")
    fragments_meta: List[Dict[str, Any]] = []
    fragment_bbox: List[int] = [0, 0, img.width, img.height]

    if fragment_mask_applied:
        frags = mask_info["fragments"]
        fill_color = mask_info["fill_color"]
        if len(frags) >= 2:
            # Multi-fragment mount: isolate & independently deskew/process each parchment piece!
            for f_item in frags:
                fi = f_item["index"]
                f_dir = out_dir / "fragments" / f"frag_{fi:02d}"
                f_img, f_sub_mask = apply_fragment_mask(
                    img, f_item["mask_small"], fill_color, crop_bbox=f_item["bbox"]
                )
                process_single_image(
                    in_path,
                    f_dir,
                    args,
                    _preloaded_img=f_img,
                    _preloaded_mask_small=f_sub_mask,
                    _is_subfragment=True,
                    _spread_offset=(
                        int(_spread_offset[0]) + int(f_item["bbox"][0]),
                        int(_spread_offset[1]) + int(f_item["bbox"][1]),
                    ),
                    _orig_size_override=orig_size,
                )
                sub_meta_p = f_dir / "prep_metadata.json"
                sub_meta = json.loads(sub_meta_p.read_text(encoding="utf-8")) if sub_meta_p.exists() else {}
                fragments_meta.append(
                    {
                        "index": fi,
                        "bbox": list(f_item["bbox"]),
                        "area_frac": f_item["area_frac"],
                        "out_dir": str(f_dir.relative_to(out_dir)),
                        "deskew_angle": sub_meta.get("deskew_angle", 0.0),
                        "deskew_gain_pct": sub_meta.get("deskew_gain_pct", 0.0),
                    }
                )
            notes.append(f"fragments={len(frags)}(independent-deskew)")
        if mask_info["combined_mask_small"] is not None:
            fragment_bbox = list(mask_info["combined_bbox"])
            img, active_mask_small = apply_fragment_mask(
                img, mask_info["combined_mask_small"], fill_color, crop_bbox=mask_info["combined_bbox"]
            )
            if fragment_bbox[0] != 0 or fragment_bbox[1] != 0:
                transform_chain.append(
                    {
                        "op": "crop",
                        "dx": int(fragment_bbox[0]),
                        "dy": int(fragment_bbox[1]),
                        "stage": "fragment_mask",
                    }
                )
            notes.append(
                f"fragment_mask=applied(frags={len(frags)},labels_rejected={mask_info['rejected_labels_count']})"
            )

    # v4.5/v4.6 Step 2: Coarse-to-Fine ±10° Ink-Map Deskew (strictly inside parchment mask + interior 72%)
    skew_angle = 0.0
    deskew_gain_pct = 0.0
    deskew_boundary_rejected = False
    kraken_slope_deg: Optional[float] = None
    deskew_max = float(getattr(args, "deskew_max_angle", 10.0))
    deskew_min_gain = float(getattr(args, "deskew_min_gain", 2.0))
    if args.deskew:
        in_sz_deskew = [img.width, img.height]
        img, skew_angle, deskew_gain_pct, deskew_boundary_rejected = auto_deskew_detailed(
            img,
            max_angle=deskew_max,
            coarse_step=1.0,
            fine_step=0.25,
            min_gain_pct=deskew_min_gain,
            mask_small=active_mask_small,
        )
        if abs(skew_angle) >= 0.01:
            transform_chain.append(
                {
                    "op": "rotate",
                    "angle_deg": float(skew_angle),
                    "in_size": in_sz_deskew,
                    "out_size": [img.width, img.height],
                    "stage": "global_deskew",
                }
            )
            # v4.6 BUG FIX: Rotate mask with expand=True to stay pixel-aligned with img.rotate(..., expand=True)!
            if active_mask_small is not None:
                active_mask_small = active_mask_small.rotate(
                    skew_angle, resample=Image.Resampling.NEAREST, expand=True, fillcolor=0
                )
        notes.append(f"deskew_gain={deskew_gain_pct:+.1f}%")
        if deskew_boundary_rejected:
            notes.append("deskew_boundary_rejected=true")

        k_ref = getattr(args, "kraken_json", "") or getattr(args, "alto_polygons", "")
        if k_ref:
            kraken_slope_deg = estimate_kraken_baseline_slope_deg(Path(k_ref))
            if kraken_slope_deg is not None:
                notes.append(f"kraken_slope={kraken_slope_deg:+.2f}deg")
                if abs(skew_angle - kraken_slope_deg) > 2.5:
                    print(
                        f"WARNING [DESKEW-KRAKEN-DIVERGENCE]: Auto-deskew ({skew_angle:+.2f}deg) diverges "
                        f"from Kraken median baseline slope ({kraken_slope_deg:+.2f}deg) by > 2.5deg!",
                        file=sys.stderr,
                    )

    masked_deskewed_name: Optional[str] = None
    if fragment_mask_applied or _is_subfragment or args.deskew:
        masked_deskewed_name = "00_masked_deskewed.png"
        _save_png_fast(img, out_dir / masked_deskewed_name)

    # v3.3/v3.4/v3.5 BUG FIX: Run --crop-pct, --word-quad, and --crop-boxes WITHOUT silently aborting full-page steps!
    has_crop_ops = bool(args.crop_pct or args.word_quad or args.crop_boxes)
    has_full_page_flags = bool(
        args.lines
        or args.binarize
        or args.sauvola
        or args.bleed_through
        or args.channels
        or args.pca
        or args.margins
        or args.clahe
        or args.ink_mode != "auto"
    )

    if args.crop_pct:
        parts = [float(p.strip()) for p in args.crop_pct.split(",")]
        if len(parts) != 4:
            raise ValueError("--crop-pct requires 4 comma-separated percentages: X,Y,W,H")
        x0 = int(img.width * parts[0] / 100.0)
        y0 = int(img.height * parts[1] / 100.0)
        x1 = int(img.width * min(100.0, parts[0] + parts[2]) / 100.0)
        y1 = int(img.height * min(100.0, parts[1] + parts[3]) / 100.0)
        crop = img.crop((x0, y0, max(x0 + 4, x1), max(y0 + 4, y1)))
        zoom = crop.resize((int(crop.width * 2.5), int(crop.height * 2.5)), Image.Resampling.BICUBIC)
        zoom_enh, _ = enhance_image(zoom, args.ink_mode, use_clahe=args.clahe)
        zoom_path = out_dir / "crop_zoom_2.5x.png"
        zoom_enh.save(zoom_path)
        notes.append(f"crop={zoom_path.name}")

    if args.word_quad:
        qp = build_word_quad(img, args.word_quad, args.ink_mode, out_dir / "word_quad_3x.png")
        notes.append(f"word_quad={qp.name}")

    if args.crop_boxes:
        cropped_quads = batch_crop_word_quads(img, Path(args.crop_boxes), args.ink_mode, out_dir)
        notes.append(f"word_quads={len(cropped_quads)}")

    columns_meta: List[Dict[str, Any]] = []
    full_width_bands_meta: List[Dict[str, Any]] = []
    decoration_blocks_meta: List[List[int]] = []
    original_image_line_boxes: List[Dict[str, Any]] = []
    seg_diagnostics_all: List[Dict[str, Any]] = []
    review_reasons: List[str] = []
    segmentation_review_required = False
    recommended_engine = "strips"
    uncovered_res: Dict[str, Any] = {"total_regions": 0, "regions": [], "manifest_path": None}

    def _add_review_reason(reason: str) -> None:
        nonlocal segmentation_review_required, recommended_engine
        if reason not in review_reasons:
            review_reasons.append(reason)
        segmentation_review_required = True
        recommended_engine = "kraken"

    def _write_prep_metadata(border_trim_bbox: List[int], work_size: List[int]) -> None:
        meta = {
            "input": str(in_path),
            "orig_size": orig_size,
            "split_spread": False,
            "fragment_mask_mode": fmask_mode,
            "fragment_mask_applied": fragment_mask_applied or _is_subfragment,
            "is_grayscale": bool(mask_info["is_grayscale"]),
            "grayscale_ink_retention_pct": grayscale_ink_retention_pct,
            "fragments_count": len(mask_info["fragments"]) if fragment_mask_applied else 1,
            "rejected_labels_count": int(mask_info["rejected_labels_count"]),
            "fragment_bbox": fragment_bbox,
            "border_trim_bbox": border_trim_bbox,
            "deskew_angle": skew_angle,
            "deskew_gain_pct": deskew_gain_pct,
            "deskew_boundary_rejected": deskew_boundary_rejected,
            "kraken_slope_deg": kraken_slope_deg,
            "work_size": work_size,
            "transform_chain": transform_chain,
            "masked_deskewed_image": masked_deskewed_name,
            "columns": columns_meta,
            "full_width_bands": full_width_bands_meta,
            "decoration_blocks": decoration_blocks_meta,
            "original_image_line_boxes": original_image_line_boxes,
            "segmentation_diagnostics": seg_diagnostics_all,
            "review_reasons": review_reasons,
            "segmentation_review_required": segmentation_review_required,
            "recommended_engine": recommended_engine,
            "uncovered_regions_count": int(uncovered_res.get("total_regions", 0)),
            "uncovered_manifest": uncovered_res.get("manifest_path"),
            "adjacent_page_count": len(uncovered_res.get("adjacent_page_regions", [])),
            "adjacent_page_regions": uncovered_res.get("adjacent_page_regions", []),
            "fragments": fragments_meta,
            "elapsed_ms": int(round((time.perf_counter() - t_start) * 1000.0)),
        }
        (out_dir / "prep_metadata.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if has_crop_ops and not has_full_page_flags and not args.deskew:
        _write_prep_metadata([0, 0, img.width, img.height], [img.width, img.height])
        return (
            f"Done ({in_path.name}): {', '.join(notes)} "
            f"(standalone crop/quad mode; add --lines/--binarize/--channels/--pca/--margins to also process full page)"
        )

    # v3.5 Text-Block Border & Caption Bar Trimming (removes black camera borders / BL caption bars before segmentation)
    work_img = img
    work_mask_small = active_mask_small
    border_trim_bbox = [0, 0, img.width, img.height]
    if not args.no_trim_borders and (args.trim_borders or args.lines):
        bx0, by0, bx1, by1 = detect_text_block_bounds(img)
        if (bx0, by0, bx1, by1) != (0, 0, img.width, img.height):
            work_img = img.crop((bx0, by0, bx1, by1))
            border_trim_bbox = [bx0, by0, bx1, by1]
            if bx0 != 0 or by0 != 0:
                transform_chain.append(
                    {"op": "crop", "dx": int(bx0), "dy": int(by0), "stage": "border_trim"}
                )
            if work_mask_small is not None and img.width > 0 and img.height > 0:
                mw, mh = work_mask_small.size
                mx0 = max(0, int(round(bx0 * mw / float(img.width))))
                my0 = max(0, int(round(by0 * mh / float(img.height))))
                mx1 = min(mw, max(mx0 + 2, int(round(bx1 * mw / float(img.width)))))
                my1 = min(mh, max(my0 + 2, int(round(by1 * mh / float(img.height)))))
                work_mask_small = work_mask_small.crop((mx0, my0, mx1, my1))
            notes.append(f"trimmed_borders={work_img.width}x{work_img.height}")

    # v4.2/v4.3 Adaptive Background Normalization (auto-gated: 0ms overhead on evenly-lit pages,
    # sensitive enough on 7x7 grid to trigger automatically on water-stained parchment like Or. 2525)
    bg_mode = getattr(args, "bg_normalize", "auto")
    if bg_mode != "off":
        bg_std, bg_range = estimate_background_unevenness(work_img)
        should_norm = bg_mode == "on" or (bg_mode == "auto" and (bg_range >= 18.0 or bg_std >= 6.5))
        if should_norm:
            work_img = normalize_background(work_img)
            _save_png_fast(work_img, out_dir / "02b_bg_normalized.png")
            notes.append(f"bg_norm=applied(std={bg_std:.1f},range={bg_range:.0f})")
        else:
            notes.append(f"bg_norm=skipped(even,std={bg_std:.1f},range={bg_range:.0f})")

    # v4.2 Curved ALTO Polygon Line Cropping (when Kraken / sofer_mahir ALTO XML is supplied)
    alto_poly_arg = getattr(args, "alto_polygons", "")
    if alto_poly_arg:
        alto_p = Path(alto_poly_arg)
        if alto_p.exists():
            poly_res = extract_alto_polygon_lines(img, alto_p, out_dir, group_size=max(0, int(args.group_size)))
            notes.append(f"alto_polygons={poly_res['lines_extracted']}lines/{poly_res['groups_written']}groups")

    enhanced, gray = enhance_image(work_img, args.ink_mode, use_clahe=args.clahe)
    base_gray = gray
    _save_png_fast(enhanced, out_dir / "01_enhanced.png")
    _save_png_fast(gray, out_dir / "02_grayscale_highcontrast.png")

    if args.channels or args.ink_mode == "bled":
        extract_rgb_channels(work_img, out_dir)
        notes.append("channels=R/G/B/palimpsest")

    # Compute RGB PCA ONCE and share between channel export and best-bled-channel selection
    pca_comps: Optional[Tuple[Image.Image, Image.Image, Image.Image]] = None
    if args.pca or args.channels or args.ink_mode in ("faded", "bled"):
        pca_comps = compute_rgb_pca_components(work_img)
        extract_pca_channels(work_img, out_dir, pca_components=pca_comps)
        notes.append("pca=PC1/PC2/PC3")

    if args.ink_mode == "bled":
        best_ch_name, best_ch_im = select_best_bled_ink_channel(work_img, pca_components=pca_comps)
        _save_png_fast(best_ch_im, out_dir / "03_best_bled_channel.png")
        # Use the sharpest non-binarized channel for line segmentation & reading!
        gray = best_ch_im
        notes.append(f"best_bled_channel={best_ch_name}")

    if args.margins:
        extract_margins(enhanced, out_dir, margin_pct=args.margin_pct)
        notes.append(f"margins={args.margin_pct:.0f}%")

    if args.bleed_through:
        _save_png_fast(remove_bleed_through(work_img), out_dir / "05_bleed_cleaned.png")
        notes.append("bleed_cleaned=yes")

    if args.ink_mode == "red":
        _save_png_fast(extract_red_ink(work_img), out_dir / "04_red_ink.png")
        notes.append("red_ink=yes")

    # v3.5 Bled-Ink Guard: NEVER binarize feathered paper ink unless explicitly forced!
    if (args.binarize or args.sauvola) and not args.no_binarize:
        if args.ink_mode == "bled":
            print(
                "NOTICE: Skipping Sauvola binarization in `--ink-mode bled` (binarization turns feathered ink halos into blobs). "
                "Read from `03_best_bled_channel.png` and `channels/pca_pc2_primary_ink.png` instead.",
                file=sys.stderr,
            )
            notes.append("binarize=skipped(bled-ink)")
        else:
            method = "sauvola" if args.sauvola else args.binarize_method
            if method == "sauvola":
                _save_png_fast(sauvola_binarize(gray), out_dir / "06_binarized.png")
                notes.append("binarize=sauvola")
            else:
                _save_png_fast(adaptive_binarize(gray), out_dir / "06_binarized.png")
                notes.append("binarize=box")

    if args.lines:
        col_det = _detect_columns_detailed(gray, args.columns, mask_small=work_mask_small)
        cols = col_det["columns"]
        for dx0, dx1 in col_det.get("decoration_blocks_full", []):
            decoration_blocks_meta.append([int(dx0), 0, int(dx1), int(work_img.height)])

        # Always crop reading strips, line_groups/, and overview from sharp full-color `01_enhanced.png`
        # (even in `--ink-mode bled`, where `03_best_bled_channel.png` & PCA channels are saved separately
        # as auxiliary grayscale ink-separation files and used for segmentation without degrading strip clarity!)
        line_src = enhanced
        blue_full = ImageOps.autocontrast(work_img.convert("RGB").split()[2], cutoff=1)
        overview = line_src.copy()
        draw = ImageDraw.Draw(overview)
        total_lines = 0
        total_groups = 0
        catchwords_found = 0
        covered_boxes: List[Tuple[int, int, int, int]] = []
        all_band_heights: List[int] = []
        group_size = max(0, int(args.group_size))

        # v4.7 Pre-Column Full-Width Band Isolation (Masora Magna / colophon / bottom full-width lines)
        fw_gray = work_img.convert("L")
        fw_info = detect_full_width_bands(fw_gray, col_det, mask_small=work_mask_small)
        body_y0, body_y1 = fw_info["body_y_range"]
        fw_span_x0, fw_span_x1 = fw_info["span_x"]
        fw_all = [("top", b) for b in fw_info["top_bands"]] + [("bottom", b) for b in fw_info["bottom_bands"]]
        if fw_all:
            fw_dir = out_dir / "lines" / "full_width"
            if not args.skip_single_lines:
                fw_dir.mkdir(parents=True, exist_ok=True)
            for fi, (fw_pos, (fy0, fy1)) in enumerate(fw_all, start=1):
                fw_rel = f"lines/full_width/fw_{fi:02d}_{fw_pos}.png"
                if not args.skip_single_lines:
                    line_src.crop((fw_span_x0, fy0, fw_span_x1, fy1)).save(out_dir / fw_rel)
                o_fw = map_box_to_original_coords(
                    (fw_span_x0, fy0, fw_span_x1, fy1), transform_chain, (orig_size[0], orig_size[1])
                )
                full_width_bands_meta.append(
                    {
                        "index": fi,
                        "position": fw_pos,
                        "zone": "full_width",
                        "file": fw_rel,
                        "bbox": o_fw["bbox"],
                        "polygon": o_fw["polygon"],
                        "work_bbox": [int(fw_span_x0), int(fy0), int(fw_span_x1), int(fy1)],
                    }
                )
                draw.rectangle([fw_span_x0 + 2, fy0, fw_span_x1 - 2, fy1], outline=(0, 145, 165), width=3)
                draw.text((max(fw_span_x0 + 4, fw_span_x1 - 56), fy0 + 2), f"FW{fi}", fill=(0, 145, 165))
                covered_boxes.append((fw_span_x0, fy0, fw_span_x1, fy1))

        col_dir = out_dir / "columns"
        if len(cols) > 1:
            col_dir.mkdir(parents=True, exist_ok=True)
        col_text_widths: List[int] = []

        for ci, (cx0, cx1) in enumerate(cols, start=1):
            col_diag: Dict[str, Any] = {}
            col_deskew_ang = 0.0
            col_deskew_gain = 0.0
            col_deskew_brej = False
            col_local_chain: List[Dict[str, Any]] = []
            if len(cols) > 1:
                col_local_chain.append({"op": "crop", "dx": int(cx0), "dy": int(body_y0), "stage": f"column_{ci}"})
                col_rgb = work_img.crop((cx0, body_y0, cx1, body_y1))
                col_mask: Optional[Image.Image] = None
                if work_mask_small is not None and work_img.width > 0 and work_img.height > 0:
                    mw, mh = work_mask_small.size
                    mx0 = max(0, int(round(cx0 * mw / float(work_img.width))))
                    mx1 = min(mw, max(mx0 + 2, int(round(cx1 * mw / float(work_img.width)))))
                    my0 = max(0, int(round(body_y0 * mh / float(work_img.height))))
                    my1 = min(mh, max(my0 + 2, int(round(body_y1 * mh / float(work_img.height)))))
                    col_mask = work_mask_small.crop((mx0, my0, mx1, my1))

                # v4.6 Independent Per-Column Deskew on multi-column bifolia (e.g. T-S H 5.153)!
                if args.deskew:
                    col_in_sz = [col_rgb.width, col_rgb.height]
                    col_rgb, col_deskew_ang, col_deskew_gain, col_deskew_brej = auto_deskew_detailed(
                        col_rgb,
                        max_angle=deskew_max,
                        coarse_step=1.0,
                        fine_step=0.25,
                        min_gain_pct=deskew_min_gain,
                        mask_small=col_mask,
                    )
                    if abs(col_deskew_ang) >= 0.01:
                        col_local_chain.append(
                            {
                                "op": "rotate",
                                "angle_deg": float(col_deskew_ang),
                                "in_size": col_in_sz,
                                "out_size": [col_rgb.width, col_rgb.height],
                                "stage": f"col{ci}_deskew",
                            }
                        )
                        if col_mask is not None:
                            col_mask = col_mask.rotate(
                                col_deskew_ang, resample=Image.Resampling.NEAREST, expand=True, fillcolor=0
                            )

                col_file = col_dir / f"col{ci}.png"
                _save_png_fast(col_rgb, col_file)
                if abs(col_deskew_ang) >= 0.01:
                    col_enh, col_base_gray = enhance_image(col_rgb, args.ink_mode, use_clahe=args.clahe)
                    if args.ink_mode == "bled":
                        _, col_gray = select_best_bled_ink_channel(col_rgb)
                    else:
                        col_gray = col_base_gray
                    col_line_src = col_enh
                    col_blue = ImageOps.autocontrast(col_rgb.convert("RGB").split()[2], cutoff=1)
                else:
                    col_gray = gray.crop((cx0, body_y0, cx1, body_y1))
                    col_base_gray = base_gray.crop((cx0, body_y0, cx1, body_y1))
                    col_line_src = line_src.crop((cx0, body_y0, cx1, body_y1))
                    col_blue = blue_full.crop((cx0, body_y0, cx1, body_y1))
            else:
                col_rgb = work_img
                col_mask = work_mask_small
                col_gray = gray
                col_base_gray = base_gray
                col_line_src = line_src
                col_blue = blue_full

            col_full_chain = list(transform_chain) + col_local_chain
            # Use unsharpened optical grayscale for line segmentation (avoids UnsharpMask grain noise
            # injected by `--ink-mode faded` on mottled parchment), while keeping PCA/RGB best channel
            # for `--ink-mode bled` and full enhanced RGB for exported reading strips!
            seg_input_gray = col_gray if args.ink_mode == "bled" else col_rgb.convert("L")
            bands = segment_lines(
                seg_input_gray,
                pad_ratio=args.line_pad_ratio,
                mask_small=col_mask,
                rgb_col=col_rgb,
                diagnostics=col_diag,
            )
            col_diag["column"] = ci
            seg_diagnostics_all.append(col_diag)
            if col_diag.get("segmentation_review_required"):
                for rr in col_diag.get("review_reasons", ["segmentation_review"]):
                    _add_review_reason(f"col{ci}:{rr}" if len(cols) > 1 else rr)

            display_set = set(col_diag.get("display_line_indices", []))

            # v4.4/v4.7 Trim horizontal strip width to the clean text block (+ small margin) so
            # facing-page letters, paper clips, and marginal/inter-column Masora Parva never pollute HTR!
            tx0, tx1 = detect_horizontal_text_bounds(
                col_gray,
                bands,
                is_multi_col=(len(cols) > 1),
                is_fragment=bool(fragment_mask_applied),
            )
            col_text_widths.append(max(1, tx1 - tx0))

            # v4.7 Complex L-Frame / Wrapped-Inset Gate (e.g. Talmud with Mishnah inset)
            if len(cols) == 1:
                has_inset, inset_diag = _detect_complex_inset_frame(
                    seg_input_gray, tx0, tx1, mask_small=col_mask
                )
                if has_inset:
                    col_diag["inset_frame_diag"] = inset_diag
                    col_diag.setdefault("review_reasons", []).append("complex_inset_frame")
                    col_diag["segmentation_review_required"] = True
                    col_diag["recommended_engine"] = "kraken"
                    _add_review_reason("complex_inset_frame")
                    print(
                        f"WARNING [COMPLEX-INSET-FRAME]: Detected wrapped multi-zone layout "
                        f"({inset_diag}). Flagging `segmentation_review_required=true` -> Kraken.",
                        file=sys.stderr,
                    )
            sub_dir = out_dir / "lines" / (f"col{ci}" if len(cols) > 1 else "")
            if not args.skip_single_lines:
                sub_dir.mkdir(parents=True, exist_ok=True)
            seams: List[List[int]] = []
            if args.seam_lines and len(bands) > 1:
                crop_col_gray = col_gray.crop((tx0, 0, tx1, col_gray.height))
                col_w = tx1 - tx0
                seams.append([bands[0][0]] * col_w)
                for bi in range(len(bands) - 1):
                    mid_top = max(0, (bands[bi][0] + bands[bi][1]) // 2)
                    mid_bot = min(col_gray.height, (bands[bi + 1][0] + bands[bi + 1][1]) // 2)
                    strip = crop_col_gray.crop((0, mid_top, col_w, max(mid_top + 3, mid_bot)))
                    local_seam = _find_valley_seam(strip)
                    seams.append([mid_top + sy for sy in local_seam])
                seams.append([bands[-1][1]] * col_w)

            for li, (y0, y1) in enumerate(bands, start=1):
                if not args.skip_single_lines:
                    if seams:
                        ts, bs = seams[li - 1], seams[li]
                        sy0 = max(0, min(y0, min(ts)))
                        sy1 = min(col_gray.height, max(y1, max(bs)))
                        line_img = _crop_line_with_seams(col_line_src, tx0, tx1, sy0, sy1, ts, bs)
                    else:
                        line_img = col_line_src.crop((tx0, y0, tx1, y1))
                    line_img.save(sub_dir / f"line_{li:02d}.png")

                # Map box back to work_img space (for overview + uncovered ink) and original image space (for check-seg)
                if col_local_chain:
                    w_mapped = map_box_to_original_coords(
                        (tx0, y0, tx1, y1), col_local_chain, (work_img.width, work_img.height)
                    )
                    wx0, wy0, wx1, wy1 = w_mapped["bbox"]
                else:
                    wx0, wy0, wx1, wy1 = tx0, y0, tx1, y1
                o_mapped = map_box_to_original_coords(
                    (tx0, y0, tx1, y1), col_full_chain, (orig_size[0], orig_size[1])
                )
                is_disp = li in display_set
                original_image_line_boxes.append(
                    {
                        "column": ci,
                        "line": li,
                        "zone": "display_line" if is_disp else "body",
                        "bbox": o_mapped["bbox"],
                        "polygon": o_mapped["polygon"],
                        "work_bbox": [wx0, wy0, wx1, wy1],
                    }
                )
                if is_disp:
                    draw.rectangle([wx0 + 2, wy0, wx1 - 2, wy1], outline=(225, 130, 0), width=3)
                    draw.text((max(wx0 + 4, wx1 - 44), wy0 + 2), f"D{li}", fill=(225, 130, 0))
                else:
                    draw.rectangle([wx0 + 2, wy0, wx1 - 2, wy1], outline=(200, 30, 30), width=2)
                    draw.text((max(wx0 + 4, wx1 - 36), wy0 + 2), f"{li}", fill=(200, 0, 0))
                covered_boxes.append((wx0, wy0, wx1, wy1))
                all_band_heights.append(max(1, y1 - y0))
                total_lines += 1

            # v3.5/v4.4 Catchword (שומר דף) preservation below the last main line's unpadded ink
            # bottom, searched inside the clean horizontal text block `(tx0, tx1)` across the
            # primary channel AND Blue/base grayscale fallbacks (iron-gall brown ink can fade in ch_R!)
            if bands:
                padded_avg_h = sum(y1 - y0 for y0, y1 in bands) / len(bands)
                p_top_r = max(args.line_pad_ratio, 0.35)
                p_bot_r = max(0.32, args.line_pad_ratio * 0.90)
                est_core_h = max(12.0, padded_avg_h / (1.0 + p_top_r + p_bot_r))
                est_pad_bot = int(round(est_core_h * p_bot_r))
                last_core_bottom = max(bands[-1][0] + int(est_core_h * 0.5), bands[-1][1] - est_pad_bot)
                col_h_char = col_diag.get("h_char_px")
                # Scale bottom-margin catchword/quire-mark search window by actual line pitch (when available)
                # so wide-leading manuscripts (e.g. BSB Cod.hebr.342) don't truncate above the quire mark.
                cw_search_h = max(est_core_h, float(col_diag.get("pitch_px") or 0.0))
                cw = detect_catchword_box(
                    col_gray, last_core_bottom, cw_search_h, text_bounds=(tx0, tx1), h_char_px=col_h_char
                )
                if cw is None and col_base_gray is not col_gray:
                    cw = detect_catchword_box(
                        col_base_gray,
                        last_core_bottom,
                        cw_search_h,
                        text_bounds=(tx0, tx1),
                        h_char_px=col_h_char,
                    )
                if cw is None:
                    cw = detect_catchword_box(
                        col_blue,
                        last_core_bottom,
                        cw_search_h,
                        text_bounds=(tx0, tx1),
                        h_char_px=col_h_char,
                    )
                if cw:
                    cwx0, cwy0, cwx1, cwy1 = cw
                    cw_crop = col_line_src.crop((cwx0, cwy0, cwx1, cwy1))
                    cw_name = f"catchword_col{ci}.png" if len(cols) > 1 else "catchword.png"
                    cw_crop.save(out_dir / cw_name)
                    if col_local_chain:
                        wcwx0, wcwy0, wcwx1, wcwy1 = map_box_to_original_coords(
                            (cwx0, cwy0, cwx1, cwy1), col_local_chain, (work_img.width, work_img.height)
                        )["bbox"]
                    else:
                        wcwx0, wcwy0, wcwx1, wcwy1 = cwx0, cwy0, cwx1, cwy1
                    draw.rectangle([wcwx0, wcwy0, wcwx1, wcwy1], outline=(20, 128, 60), width=3)
                    draw.text((wcwx0 + 4, max(0, wcwy0 - 14)), "CW", fill=(20, 128, 60))
                    covered_boxes.append((wcwx0, wcwy0, wcwx1, wcwy1))
                    catchwords_found += 1

            if group_size > 0 and bands:
                grp_dir = out_dir / "line_groups" / (f"col{ci}" if len(cols) > 1 else "")
                grp_dir.mkdir(parents=True, exist_ok=True)
                for gi, start_i in enumerate(range(0, len(bands), group_size), start=1):
                    end_i = min(len(bands), start_i + group_size)
                    gname = f"group_{gi:02d}_L{start_i + 1:02d}-{end_i:02d}.png"
                    _save_line_group(col_line_src, tx0, tx1, bands, start_i, end_i, grp_dir / gname)
                    total_groups += 1

            if len(cols) == 1:
                col_side = "single"
            elif len(cols) == 2:
                col_side = "right" if ci == 1 else "left"
            elif len(cols) == 3:
                col_side = ("right", "center", "left")[ci - 1]
            else:
                col_side = f"col{ci}"

            columns_meta.append(
                {
                    "index": ci,
                    "side": col_side,
                    "bbox": [cx0, body_y0 if len(cols) > 1 else 0, cx1, body_y1 if len(cols) > 1 else work_img.height],
                    "text_width_px": max(1, tx1 - tx0),
                    "file": f"columns/col{ci}.png" if len(cols) > 1 else masked_deskewed_name,
                    "deskew_angle": col_deskew_ang,
                    "deskew_gain_pct": col_deskew_gain,
                    "deskew_boundary_rejected": col_deskew_brej,
                    "lines_count": len(bands),
                    "display_lines_count": len(display_set),
                    "transform_chain": col_full_chain,
                    "diagnostics": col_diag,
                }
            )

        # v4.7 Column Width Imbalance Gate (>= 1.70x trimmed text-block width -> likely merged double-column!)
        if len(cols) >= 2 and len(col_text_widths) >= 2:
            w_ratio = max(col_text_widths) / float(max(1, min(col_text_widths)))
            if w_ratio >= 1.70:
                _add_review_reason(f"column_width_imbalance({w_ratio:.2f}>=1.70)")
                print(
                    f"WARNING [COLUMN-WIDTH-IMBALANCE]: Trimmed column text widths diverge by "
                    f"{w_ratio:.2f}x ({col_text_widths}). Flagging `segmentation_review_required=true` -> Kraken.",
                    file=sys.stderr,
                )

        # v4.5 2%-Eroded Uncovered-Ink & Auto-Oriented Marginalia Detection
        uncovered_mode = getattr(args, "uncovered_ink", "auto")
        if uncovered_mode != "off" and covered_boxes:
            est_avg_h = (sum(all_band_heights) / float(len(all_band_heights))) if all_band_heights else 30.0
            uncovered_res = detect_and_export_uncovered_regions(
                work_img,
                gray,
                covered_boxes,
                out_dir,
                active_mask_small=work_mask_small,
                avg_line_h=max(14.0, est_avg_h * 0.60),
            )
            for reg in uncovered_res.get("regions", []):
                ux0, uy0, ux1, uy1 = reg["bbox"]
                draw.rectangle([ux0, uy0, ux1, uy1], outline=(150, 40, 190), width=3)
                draw.text((ux0 + 4, max(0, uy0 - 14)), f"U{reg['index']}({reg['position']})", fill=(150, 40, 190))
            for adj in uncovered_res.get("adjacent_page_regions", []):
                ax0, ay0, ax1, ay1 = adj["bbox"]
                draw.rectangle([ax0, ay0, ax1, ay1], outline=(90, 145, 165), width=2)
                draw.text((ax0 + 4, max(0, ay0 - 14)), f"ADJ-{adj['side'][0].upper()}", fill=(90, 145, 165))

        _save_png_fast(overview, out_dir / "07_lines_overview.png")
        u_cnt = int(uncovered_res.get("total_regions", 0))
        adj_cnt = len(uncovered_res.get("adjacent_page_regions", []))
        fw_cnt = len(full_width_bands_meta)
        notes.append(
            f"columns={len(cols)}, lines={total_lines}, groups={total_groups}, catchwords={catchwords_found}"
            + (f", full_width={fw_cnt}" if fw_cnt > 0 else "")
            + (f", uncovered={u_cnt}" if u_cnt > 0 else "")
            + (f", adjacent_page={adj_cnt}" if adj_cnt > 0 else "")
            + (", manual_review=kraken" if segmentation_review_required else "")
        )

    _write_prep_metadata(border_trim_bbox, [work_img.width, work_img.height])
    extra = (", " + ", ".join(notes)) if notes else ""
    return f"Done ({in_path.name}): deskew={skew_angle:.2f}deg{extra}, out={out_dir}"


def _worker_call(task: Tuple[Path, Path, argparse.Namespace]) -> str:
    return process_single_image(*task)


def main() -> None:
    ap = argparse.ArgumentParser(description="Cross-platform Manuscript Enhancement & Line Segmentation Lab (v4.7).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="Path to a single manuscript image (PNG/JPG/TIFF/WEBP).")
    src.add_argument("--input-dir", help="Directory of manuscript images to batch-process in parallel.")
    ap.add_argument("--out-dir", required=True, help="Output directory for enhanced images and line crops.")
    ap.add_argument(
        "--fragment-mask",
        choices=["auto", "on", "off"],
        default="auto",
        help="Center-relative parchment/mount masking (default `auto`: strips Genizah mounts, cardboard mats, yellow/white labels & microfilm black frames with safe full-page bypass).",
    )
    ap.add_argument(
        "--split-spread",
        action="store_true",
        help="Opt-in two-page microfilm spread splitter: detects central spine gutter on wide openings (W/H >= 1.28) and processes right/left pages independently in RTL order.",
    )
    ap.add_argument("--deskew", action="store_true", help="Auto-correct page rotation skew using coarse-to-fine masked ink-map projection (plus independent per-column deskew on 2-column bifolia).")
    ap.add_argument("--deskew-max-angle", type=float, default=10.0, help="Max ±angle in degrees for coarse-to-fine deskew search (default 10.0).")
    ap.add_argument("--deskew-min-gain", type=float, default=2.0, help="Min relative projection-variance gain (%%) over 0deg required to apply deskew (default 2.0).")
    ap.add_argument("--kraken-json", default="", help="Optional Kraken HTR JSON or ALTO-XML file to cross-check auto-deskew against median baseline slope.")
    ap.add_argument("--lines", action="store_true", help="Auto-segment lines (mask-aware, pitch-anchored, with border trimming & catchword detection).")
    ap.add_argument(
        "--uncovered-ink",
        choices=["auto", "on", "off"],
        default="auto",
        help="Detect uncovered text ink outside strips inside 2%%-eroded parchment mask and export auto-oriented marginalia crops (default `auto`).",
    )
    ap.add_argument("--trim-borders", action="store_true", help="Trim black camera borders/caption bars before processing (default ON with --lines).")
    ap.add_argument("--no-trim-borders", action="store_true", help="Disable automatic dark border/caption bar trimming.")
    ap.add_argument("--line-pad-ratio", type=float, default=0.38, help="Vertical ascender/descender padding ratio for line crops (default 0.38).")
    ap.add_argument("--group-size", type=int, default=5, help="Lines per numbered reading strip in line_groups/ (default 5; 0 disables).")
    ap.add_argument("--skip-single-lines", action="store_true", help="Skip saving individual lines/ PNGs (only save line_groups/ + overview).")
    ap.add_argument("--columns", choices=["auto", "1", "2", "3", "4"], default="auto", help="Column layout in RTL order (default `auto` detects 1..4 columns).")
    ap.add_argument("--ink-mode", choices=["auto", "black", "brown", "red", "faded", "bled"], default="auto", help="Use `bled` for feathered paper ink (skips Sauvola, selects crispest PCA/RGB channel).")
    ap.add_argument("--bg-normalize", choices=["auto", "on", "off"], default="auto", help="Adaptive illumination/stain flattening (default `auto`: skips clean pages with zero overhead, cleans uneven/stained folios).")
    ap.add_argument("--alto-polygons", default="", help="Optional Kraken/sofer_mahir ALTO-XML file to extract curved polygon-masked line crops (polygon_lines/ & polygon_groups/).")
    ap.add_argument("--clahe", action="store_true", help="Apply tile-based CLAHE local contrast equalization (ideal for water stains / uneven parchment).")
    ap.add_argument("--binarize", action="store_true", help="Generate adaptive binarized image (06_binarized.png; skipped in --ink-mode bled).")
    ap.add_argument("--no-binarize", action="store_true", help="Explicitly disable binarization even if --binarize/--sauvola is passed.")
    ap.add_argument("--sauvola", action="store_true", help="Shorthand for --binarize --binarize-method sauvola.")
    ap.add_argument("--binarize-method", choices=["sauvola", "box"], default="sauvola", help="Local thresholding method (default: sauvola).")
    ap.add_argument("--bleed-through", action="store_true", help="Generate verso bleed-through cleaned image (05_bleed_cleaned.png).")
    ap.add_argument("--channels", action="store_true", help="Export separated R, G, B, palimpsest diff, and RGB PCA channels (channels/).")
    ap.add_argument("--pca", action="store_true", help="Export RGB PCA PC1/PC2/PC3 orthogonal ink/undertext channels (ideal for Genizah/censored/bled ink).")
    ap.add_argument("--margins", action="store_true", help="Export outer right/left/top/bottom margin strips for glosses/Masorah (margins/).")
    ap.add_argument("--margin-pct", type=float, default=16.0, help="Margin strip width/height percentage for --margins (default 16).")
    ap.add_argument("--seam-lines", action="store_true", help="Use wavy valley-path seams when slicing individual lines (for crowded cursive).")
    ap.add_argument("--crop-pct", default="", help="Optional X,Y,W,H percentage crop magnified 2.5x (runs alongside any full-page flags).")
    ap.add_argument("--word-quad", default="", help="Optional X,Y,W,H percentage crop -> 4-view 3x diagnostic quad (runs alongside any full-page flags).")
    ap.add_argument("--crop-boxes", default="", help="Optional JSON file from triage_manuscript.py to batch-generate 3x diagnostic word quads.")
    ap.add_argument("--jobs", type=int, default=max(1, min(4, os.cpu_count() or 2)), help="Parallel workers for --input-dir.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.input:
        in_path = Path(args.input)
        if not in_path.exists():
            print(f"ERROR: Input image not found: {in_path}", file=sys.stderr)
            sys.exit(1)
        print(process_single_image(in_path, out_dir, args))
        return

    in_dir = Path(args.input_dir)
    if not in_dir.is_dir():
        print(f"ERROR: Input directory not found: {in_dir}", file=sys.stderr)
        sys.exit(1)
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
    images = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not images:
        print(f"ERROR: No images found in {in_dir}", file=sys.stderr)
        sys.exit(1)
    tasks = [(p, out_dir / p.stem, args) for p in images]
    if args.jobs <= 1 or len(tasks) == 1:
        for t in tasks:
            print(_worker_call(t))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            for msg in ex.map(_worker_call, tasks):
                print(msg)


if __name__ == "__main__":
    main()
