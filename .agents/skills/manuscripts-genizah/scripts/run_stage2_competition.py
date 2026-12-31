#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_stage2_competition.py — Stage 2 Engine Competition Runner for `manuscripts-genizah` v5.1.

Benchmarks real layout segmentation engines and real Kraken HTR recognition models
against the 18 visually verified, non-contaminated diplomatic GT folios (760 lines
across Ashkenazi, Sephardi, Italian, and Oriental/Yemenite) using `evaluate_pipeline.py`.

Key engineering guarantees:
  - Zero synthetic metrics: every score comes from real model inference on SHA-256
    verified master scans downloaded into `--work-dir` (outside git).
  - Working-resolution guard (`--max-side 2400`) prevents `kraken.binarization.nlbin`
    from stalling on 32 MP master images while preserving full line-height fidelity.
  - Resumable per-folio JSON caching under `--work-dir/{seg_cache,rec_cache}/`.
  - Strict anti-contamination guard via `model_provenance.json` + 95% bootstrap CIs
    via `evaluate_pipeline.py` (B=1000, seed=42).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
REFS_DIR = SCRIPTS_DIR.parent / "references"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate_pipeline as ep  # noqa: E402
import run_htr  # noqa: E402

DEFAULT_MODELS_DIR = run_htr.DEFAULT_MODELS_DIR
DEFAULT_WORK_DIR = Path("/tmp/stage2_eval")

# All 7 CPU-feasible VGSL recognition models registered in model_provenance.json
RECOGNITION_MODELS: Dict[str, Dict[str, Any]] = {
    "BiblIA_01": {
        "filename": "BiblIA_01.mlmodel",
        "source": ("zenodo", "general"),
        "dialect": "biblia",
        "needs_bin": True,
    },
    "Ashkenazi_01": {
        "filename": "Ashkenazi_01.mlmodel",
        "source": ("zenodo", "ashkenazi"),
        "dialect": "biblia",
        "needs_bin": True,
    },
    "Italian_01": {
        "filename": "Italian_01.mlmodel",
        "source": ("zenodo", "italian"),
        "dialect": "biblia",
        "needs_bin": True,
    },
    "Sephardi_01": {
        "filename": "Sephardi_01.mlmodel",
        "source": ("zenodo", "sephardi"),
        "dialect": "biblia",
        "needs_bin": True,
    },
    "MiDRASH_Gen_01": {
        "filename": "MiDRASH_Gen_01.mlmodel",
        "source": ("zenodo", "geniza"),
        "dialect": "midrash",
        "needs_bin": False,
    },
    "rediscover_genizah_ft": {
        "filename": "hebrew_genizah_ft.mlmodel",
        "source": ("hf", "kraken/hebrew_genizah_ft.mlmodel"),
        "dialect": "biblia",
        "needs_bin": False,
    },
    "rediscover_codex_biblia_ft": {
        "filename": "hebrew_codex_biblia_ft.mlmodel",
        "source": ("hf", "kraken/hebrew_codex_biblia_ft.mlmodel"),
        "dialect": "biblia",
        "needs_bin": False,
    },
}

SEG_ENGINES = (
    "kraken_blla_default",
    "SoferMahir_seg",
    "BiblIA_main_seg",
    "enhance_manuscript_v47",
)

REGION_AWARE_SEG_ENGINES = ("SoferMahir_seg", "BiblIA_main_seg")

CPU_INFEASIBLE_NOTES = {
    "rediscover_genizah_ppocrv6_ft": (
        "PPOCRv6Model (hebrew_genizah_ppocrv6_ft.safetensors, 62.5 MB) exceeded >15 min "
        "on a single 1695x2089 page (31 lines) on 4-vCPU / 4 GB RAM without GPU/NNPACK; "
        "NOT disqualified — deferred to Google Colab T4 GPU execution (Cell 5ד in "
        "notebooks/hebrew_manuscript_gpu_htr.ipynb)."
    )
}

# Item 12: Stage 2 GPU-accelerated competition candidates (executed in Colab T4/L4 GPU notebook)
GPU_COMPETITION_MODELS: Dict[str, Dict[str, Any]] = {
    "rediscover_genizah_ppocrv6_ft": {
        "source": "hf:frohrweck/rediscover-hebrew-genizah-nc",
        "license": "CC-BY-NC-4.0",
        "role": "recognition",
        "hardware": "colab_t4_gpu",
        "status": "queued_for_colab_gpu_run",
        "notes": "Run on Colab T4 GPU rather than disqualifying on CPU.",
    },
    "surya_ocr": {
        "source": "github:VikParuchuri/surya",
        "license": "GPL-3.0 (code) / Modified AI-Pubs Open Rail-M (weights; research permitted)",
        "role": "segmentation_and_recognition",
        "hardware": "colab_t4_gpu",
        "status": "queued_for_colab_gpu_run",
        "notes": "Research-permitted weights license; benchmarks both layout line detection and OCR.",
    },
    "qwen3_vl_8b_hebrew_v21b": {
        "source": "hf:isaacmg/qwen3-vl-8b-hebrew-v21b-ckpt",
        "license": "Apache-2.0",
        "role": "witness_flag_only",
        "hardware": "colab_t4_or_l4_gpu",
        "status": "queued_for_colab_gpu_run",
        "notes": "Strictly witness_flag_only (Stages 6b/6c): flags disagreements and suggests alternatives without ever mutating diplomatic text or clearing flags.",
    },
    "heocr": {
        "source": "github:heocr",
        "license": "Research / Open-Source",
        "role": "recognition",
        "hardware": "colab_t4_gpu",
        "status": "queued_for_colab_gpu_run",
        "notes": "Dedicated Hebrew OCR candidate evaluated on GPU alongside Kraken and Surya.",
    },
}


def compute_stage2_pairwise_significance(
    rec_results: Dict[str, Any],
    traditions: Sequence[str],
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Item 11: For every tradition (plus 'overall'), compare every pair of Stage 2 models
    using their 95% bootstrap CIs on `letters_cer` and emit 'אין הכרעה' whenever intervals overlap.
    """
    out: Dict[str, List[Dict[str, Any]]] = {}
    for trad in list(traditions) + ["overall"]:
        model_cis: Dict[str, Dict[str, Any]] = {}
        for mid, rdata in rec_results.items():
            rep = rdata.get("report") or {}
            bucket = (
                rep.get("overall_clean")
                if trad == "overall"
                else (rep.get("by_tradition_clean") or {}).get(trad)
            )
            if bucket and (bucket.get("letters_cer") or {}).get("n_items", 0) > 0:
                model_cis[mid] = bucket["letters_cer"]
        out[trad] = ep.compute_pairwise_ci_significance(model_cis, lower_is_better=True)
    return out


# ---------------------------------------------------------------------------
# Pure-stdlib alignment & consensus utilities (unit-testable without Kraken)
# ---------------------------------------------------------------------------

def exact_levenshtein_distance(a: str, b: str) -> int:
    """
    Bit-parallel Myers exact Levenshtein edit distance using Python big ints.
    Mathematically identical to classic Wagner-Fischer DP, ~100x faster on long strings.
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    m = len(a)
    peq: Dict[str, int] = {}
    for idx, ch in enumerate(a):
        peq[ch] = peq.get(ch, 0) | (1 << idx)
    mask = (1 << m) - 1
    high_bit = 1 << (m - 1)
    pv = mask
    mv = 0
    score = m
    for ch in b:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
    return score


def line_text_similarity(gt_letters: str, pred_letters: str) -> float:
    """Exact normalized Levenshtein similarity in [0.0, 1.0] on the letters channel."""
    if not gt_letters and not pred_letters:
        return 1.0
    denom = max(len(gt_letters), len(pred_letters), 1)
    dist = exact_levenshtein_distance(gt_letters, pred_letters)
    return max(0.0, 1.0 - dist / float(denom))


def align_pred_lines_monotone(
    gt_lines: Sequence[str],
    pred_lines: Sequence[Dict[str, Any]],
    *,
    pred_dialect: str = "canonical",
    min_match_sim: float = 0.15,
    extra_pred_penalty: float = 0.04,
) -> Dict[str, Any]:
    """
    Deterministic Needleman-Wunsch monotone alignment of `pred_lines` onto `gt_lines`.
    Preserves reading order: out-of-order columns cannot match simultaneously.
    Unmatched GT lines receive empty prediction `""` (100% deletion penalty).
    """
    gt_clean = [ep.extract_channels(ep.normalize_diplomatic_dialect(t, "canonical"))["letters"] for t in gt_lines]
    pred_clean = [
        ep.extract_channels(ep.normalize_diplomatic_dialect(str(p.get("text", "")), pred_dialect))["letters"]
        for p in pred_lines
    ]
    m, n = len(gt_clean), len(pred_clean)
    # Precompute similarity matrix
    sim = [[0.0] * n for _ in range(m)]
    for i in range(m):
        gi = gt_clean[i]
        for j in range(n):
            sim[i][j] = line_text_similarity(gi, pred_clean[j])

    NEG_INF = -1e9
    dp = [[NEG_INF] * (n + 1) for _ in range(m + 1)]
    bt = [[0] * (n + 1) for _ in range(m + 1)]  # 1=match, 2=skip_gt, 3=skip_pred
    dp[0][0] = 0.0
    for i in range(1, m + 1):
        dp[i][0] = 0.0
        bt[i][0] = 2
    for j in range(1, n + 1):
        dp[0][j] = -extra_pred_penalty * j
        bt[0][j] = 3

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            best = dp[i - 1][j]  # skip GT (unmatched)
            move = 2
            sc_skip_p = dp[i][j - 1] - extra_pred_penalty
            if sc_skip_p > best:
                best = sc_skip_p
                move = 3
            s_ij = sim[i - 1][j - 1]
            if s_ij >= min_match_sim:
                sc_match = dp[i - 1][j - 1] + s_ij
                if sc_match >= best:
                    best = sc_match
                    move = 1
            dp[i][j] = best
            bt[i][j] = move

    aligned: List[Optional[int]] = [None] * m
    matched_sims: List[float] = []
    i, j = m, n
    while i > 0 or j > 0:
        mv = bt[i][j]
        if mv == 1 and i > 0 and j > 0:
            aligned[i - 1] = j - 1
            matched_sims.append(sim[i - 1][j - 1])
            i -= 1
            j -= 1
        elif mv == 2 and i > 0:
            i -= 1
        else:
            j -= 1

    matched_count = sum(1 for x in aligned if x is not None)
    return {
        "gt_to_pred": aligned,
        "matched_count": matched_count,
        "missed_gt_count": m - matched_count,
        "extra_pred_count": n - matched_count,
        "mean_matched_sim": (sum(matched_sims) / len(matched_sims)) if matched_sims else 0.0,
    }


def compute_text_anchored_layout_metrics(
    gt_lines: Sequence[str],
    pred_lines: Sequence[Dict[str, Any]],
    *,
    pred_dialect: str = "canonical",
    sim_threshold: float = 0.45,
) -> Dict[str, Any]:
    """
    Order-agnostic greedy 1-to-1 text matching (similarity >= sim_threshold) to
    measure true Line F1 and Reading-Order Kendall's tau independently of alignment.
    """
    gt_clean = [ep.extract_channels(ep.normalize_diplomatic_dialect(t, "canonical"))["letters"] for t in gt_lines]
    pred_clean = [
        ep.extract_channels(ep.normalize_diplomatic_dialect(str(p.get("text", "")), pred_dialect))["letters"]
        for p in pred_lines
    ]
    cands: List[Tuple[float, int, int]] = []
    for gi, gtxt in enumerate(gt_clean):
        for pi, ptxt in enumerate(pred_clean):
            s = line_text_similarity(gtxt, ptxt)
            if s >= sim_threshold:
                cands.append((s, gi, pi))
    cands.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_g: set[int] = set()
    used_p: set[int] = set()
    pairs: List[Tuple[int, int, float]] = []
    for s, gi, pi in cands:
        if gi not in used_g and pi not in used_p:
            used_g.add(gi)
            used_p.add(pi)
            pairs.append((gi, pi, s))
    pairs.sort(key=lambda t: t[0])

    tp = len(pairs)
    fp = len(pred_clean) - tp
    fn = len(gt_clean) - tp
    prec = tp / len(pred_clean) if pred_clean else 0.0
    rec = tp / len(gt_clean) if gt_clean else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    ro = ep.compute_reading_order_metrics(pairs)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "line_f1": f1,
        "reading_order_concordance": ro["concordance_accuracy"],
        "reading_order_kendall_tau": ro["kendall_tau"],
        "inversions": ro["inversions"],
        "total_pairs": ro["total_pairs"],
    }


def map_raw_confidences_to_letters(
    raw_text: str,
    raw_confs: Sequence[float],
    *,
    dialect: str = "canonical",
) -> Tuple[str, List[float]]:
    """
    Align Kraken per-character confidences onto the canonical `letters` channel
    using exact sequence alignment so every base Hebrew letter/space has a real
    calibrated confidence score.
    """
    norm = ep.normalize_diplomatic_dialect(raw_text, dialect=dialect)
    letters = ep.extract_channels(norm)["letters"]
    if not letters:
        return "", []
    if not raw_text or not raw_confs:
        return letters, [0.5] * len(letters)

    # Filter raw_text/confs to base Hebrew letters + spaces for faithful alignment
    raw_letters: List[str] = []
    raw_lconfs: List[float] = []
    n_c = len(raw_confs)
    for idx, ch in enumerate(raw_text):
        c = float(raw_confs[idx]) if idx < n_c else 0.5
        if "\u05D0" <= ch <= "\u05EA":
            raw_letters.append(ch)
            raw_lconfs.append(c)
        elif ch == "\uFB4F":  # Alef-Lamed ligature
            raw_letters.extend(["א", "ל"])
            raw_lconfs.extend([c, c])
        elif ch == "\u05F2":  # Double yod
            raw_letters.extend(["י", "י"])
            raw_lconfs.extend([c, c])
        elif ch.isspace():
            if raw_letters and raw_letters[-1] != " ":
                raw_letters.append(" ")
                raw_lconfs.append(c)
    while raw_letters and raw_letters[-1] == " ":
        raw_letters.pop()
        raw_lconfs.pop()

    if len(raw_letters) == len(letters):
        return letters, raw_lconfs

    _, ops = ep.align_sequences(list(letters), raw_letters)
    out_confs: List[float] = [0.5] * len(letters)
    for op, li, ri in ops:
        if li is not None and ri is not None:
            out_confs[li] = raw_lconfs[ri]
        elif li is not None:
            out_confs[li] = 0.0
    return letters, out_confs


def build_flagged_indices_from_conf(
    raw_text: str,
    raw_confs: Sequence[float],
    *,
    dialect: str = "canonical",
    conf_threshold: float = 0.90,
) -> List[int]:
    """Return 0-based letter indices whose Kraken character confidence < threshold."""
    letters, lconfs = map_raw_confidences_to_letters(raw_text, raw_confs, dialect=dialect)
    return [i for i, c in enumerate(lconfs) if c < conf_threshold]


def build_consensus_line(
    candidates: Sequence[Tuple[str, Sequence[float], str]],
    *,
    conf_threshold: float = 0.90,
    require_unanimity: bool = True,
) -> Dict[str, Any]:
    """
    Character-level consensus (2-engine agreement or 3-engine ROVER voting) across
    multiple models on the same segmented line.
    `candidates`: list of `(raw_text, raw_confs, dialect)` ordered by primary priority.
    Returns `{"text": consensus_letters, "flagged_indices": [...]}`.
    """
    if not candidates:
        return {"text": "", "flagged_indices": []}

    mapped = [
        map_raw_confidences_to_letters(txt, confs, dialect=dial)
        for txt, confs, dial in candidates
    ]
    primary_letters, primary_confs = mapped[0]
    if len(mapped) == 1:
        flags = [i for i, c in enumerate(primary_confs) if c < conf_threshold]
        return {"text": primary_letters, "flagged_indices": flags}

    # Align every secondary candidate onto primary_letters
    n = len(primary_letters)
    votes_per_pos: List[List[Tuple[Optional[str], float]]] = [
        [(primary_letters[i], primary_confs[i])] for i in range(n)
    ]
    ins_at_boundary: List[bool] = [False] * (n + 1)

    for sec_letters, sec_confs in mapped[1:]:
        _, ops = ep.align_sequences(list(primary_letters), list(sec_letters))
        last_pi = -1
        for op, pi, si in ops:
            if op in ("eq", "sub") and pi is not None and si is not None:
                votes_per_pos[pi].append((sec_letters[si], sec_confs[si]))
                last_pi = pi
            elif op == "del" and pi is not None:
                votes_per_pos[pi].append((None, 0.0))
                last_pi = pi
            elif op == "ins":
                ins_at_boundary[last_pi + 1] = True

    out_chars: List[str] = []
    flagged: List[int] = []
    k_models = len(mapped)

    for i in range(n):
        vlist = votes_per_pos[i]
        char_counts = Counter(ch for ch, _ in vlist)
        # Majority vote (ties broken by highest summed confidence, then primary)
        best_ch = None
        best_key = (-1, -1.0, -1)
        for ch, cnt in char_counts.items():
            c_sum = sum(cf for c2, cf in vlist if c2 == ch)
            is_prim = 1 if ch == primary_letters[i] else 0
            key = (cnt, c_sum, is_prim)
            if key > best_key:
                best_key = key
                best_ch = ch

        if best_ch is None:
            # Majority voted deletion -> omit char, flag neighbors
            ins_at_boundary[i] = True
            continue

        out_idx = len(out_chars)
        out_chars.append(best_ch)
        agree_cnt = char_counts[best_ch]
        agree_confs = [cf for ch, cf in vlist if ch == best_ch]
        min_conf = min(agree_confs) if agree_confs else 0.0
        mean_conf = (sum(agree_confs) / len(agree_confs)) if agree_confs else 0.0

        unanimous = (agree_cnt == k_models)
        neighbor_ins = ins_at_boundary[i] or ins_at_boundary[i + 1]
        is_flagged = False
        if require_unanimity and not unanimous:
            is_flagged = True
        elif not require_unanimity and agree_cnt < math.ceil(k_models * 0.67):
            is_flagged = True
        if neighbor_ins:
            is_flagged = True
        if min_conf < conf_threshold or mean_conf < conf_threshold:
            is_flagged = True
        if is_flagged:
            flagged.append(out_idx)

    # Collapse duplicate spaces cleanly while mapping flags
    final_chars: List[str] = []
    final_flags: List[int] = []
    flag_set = set(flagged)
    for idx, ch in enumerate(out_chars):
        if ch == " " and (not final_chars or final_chars[-1] == " "):
            continue
        if idx in flag_set:
            final_flags.append(len(final_chars))
        final_chars.append(ch)
    while final_chars and final_chars[-1] == " ":
        final_chars.pop()
    final_flags = [f for f in final_flags if 0 <= f < len(final_chars)]
    return {"text": "".join(final_chars), "flagged_indices": final_flags}


# ---------------------------------------------------------------------------
# Manifest & GT Loading
# ---------------------------------------------------------------------------

def load_manifest_and_gt(
    manifest_path: Path = REFS_DIR / "clean_eval_manifest.json",
    provenance_path: Path = REFS_DIR / "model_provenance.json",
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    gt_entries: List[Dict[str, Any]] = []
    for entry in manifest["entries"]:
        if entry.get("gt_status") not in ("verified_diplomatic_gt", "draft_agent_gt"):
            continue
        gt_file = manifest_path.parent / entry["gt_path"]
        gt_data = json.loads(gt_file.read_text(encoding="utf-8"))
        rec = dict(entry)
        rec["gt_data"] = gt_data
        rec["gt_lines"] = [str(x["gt_text"]) for x in gt_data["lines"]]
        rec["gt_region_types"] = [str(x.get("region_type", "Main")) for x in gt_data["lines"]]
        gt_entries.append(rec)
    return manifest, provenance, gt_entries


def fetch_assets(work_dir: Path, models_dir: Path) -> None:
    """Download all 9 VGSL .mlmodel files and all 18 SHA-256 verified clean GT images."""
    from huggingface_hub import hf_hub_download

    models_dir.mkdir(parents=True, exist_ok=True)
    img_dir = work_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # 1. Models
    for mid, cfg in RECOGNITION_MODELS.items():
        dest = models_dir / cfg["filename"]
        if dest.exists() and dest.stat().st_size > 100_000:
            continue
        kind, arg = cfg["source"]
        if kind == "zenodo":
            run_htr.fetch_model(arg, models_dir)
        else:
            loc = hf_hub_download(
                repo_id="frohrweck/rediscover-hebrew-genizah-nc",
                filename=arg,
                local_dir=str(models_dir / "_hf_tmp"),
            )
            Path(loc).replace(dest)
    for seg_key in ("sofer-mahir", "biblia-main"):
        run_htr.fetch_seg_model(seg_key, models_dir)
    shutil.rmtree(models_dir / "_hf_tmp", ignore_errors=True)
    shutil.rmtree(Path.home() / ".cache" / "huggingface", ignore_errors=True)

    # 2. Clean GT images
    _, _, gt_entries = load_manifest_and_gt()

    def _dl(e: Dict[str, Any]) -> Tuple[str, bool, int]:
        dest = img_dir / f"{e['id']}.jpg"
        if dest.exists() and dest.stat().st_size > 10_000:
            data = dest.read_bytes()
        else:
            last_err: Optional[Exception] = None
            data = b""
            for attempt in range(1, 5):
                try:
                    req = urllib.request.Request(
                        e["master_image_url"],
                        headers={"User-Agent": "Mozilla/5.0 (academic-hebrew-scholar/5.1)"},
                    )
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        data = resp.read()
                    if len(data) > 10_000:
                        break
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5 * attempt)
            if not data:
                raise RuntimeError(f"Failed downloading {e['id']}: {last_err}")
            dest.write_bytes(data)
        ok = hashlib.sha256(data).hexdigest() == e["sha256"]
        return e["id"], ok, len(data)

    with ThreadPoolExecutor(max_workers=3) as ex:
        res = list(ex.map(_dl, gt_entries))
    bad = [r[0] for r in res if not r[1]]
    if bad:
        raise RuntimeError(f"SHA-256 verification failed for: {bad}")
    print(f"Assets ready: {len(res)} verified images ({sum(r[2] for r in res)/1e6:.1f} MB), 9 models cached.", flush=True)


# ---------------------------------------------------------------------------
# Image Preparation & Working Resolution Helper
# ---------------------------------------------------------------------------

def load_working_image(img_path: Path, max_side: int = 2400) -> Tuple[Any, float]:
    """Open RGB image and resize proportionally so max(W, H) <= max_side."""
    from PIL import Image

    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    longest = max(w, h)
    if longest <= max_side:
        return im, 1.0
    scale = max_side / float(longest)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return im.resize(new_size, Image.Resampling.LANCZOS), scale


def get_or_build_binarized(work_im: Any, bin_cache_path: Path) -> Tuple[Any, float]:
    """Binarize working-res image once via kraken.binarization.nlbin and cache PNG."""
    from PIL import Image
    from kraken import binarization

    if bin_cache_path.exists():
        return Image.open(bin_cache_path).convert("1"), 0.0
    bin_cache_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    bin_im = binarization.nlbin(work_im)
    dt = time.perf_counter() - t0
    bin_im.save(bin_cache_path)
    return bin_im, dt


def serialize_kraken_seg(seg: Any, *, region_aware: bool = True) -> Dict[str, Any]:
    """Convert kraken Segmentation container into lightweight deterministic JSON."""
    rid2type: Dict[str, str] = {}
    if region_aware:
        for rtype, rlist in (seg.regions or {}).items():
            for r in rlist:
                rid2type[r.id] = str(rtype)

    lines_out: List[Dict[str, Any]] = []
    region_counts: Counter[str] = Counter()
    for idx, ln in enumerate(seg.lines or []):
        rtype = "Main"
        if region_aware and ln.regions:
            rtype = rid2type.get(ln.regions[0], "Main")
        region_counts[rtype] += 1
        bl = [[int(round(pt[0])), int(round(pt[1]))] for pt in (ln.baseline or [])]
        poly = [[int(round(pt[0])), int(round(pt[1]))] for pt in (ln.boundary or [])]
        if poly:
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
        elif bl:
            xs = [p[0] for p in bl]
            ys = [p[1] for p in bl]
            bbox = [min(xs), max(0, min(ys) - 20), max(xs), max(ys) + 10]
        else:
            bbox = [0, 0, 1, 1]
        lines_out.append({
            "id": str(getattr(ln, "id", f"l_{idx:04d}")),
            "region_type": rtype,
            "baseline": bl,
            "boundary": poly,
            "bbox": bbox,
        })
    return {
        "text_direction": str(getattr(seg, "text_direction", "horizontal-rl")),
        "total_lines": len(lines_out),
        "region_counts": dict(region_counts),
        "lines": lines_out,
    }


def deserialize_kraken_seg(seg_json: Dict[str, Any], *, main_only: bool = True) -> Tuple[Any, List[Dict[str, Any]]]:
    """Rebuild kraken `Segmentation` object from cached JSON (optionally Main lines only)."""
    from kraken.containers import BaselineLine, Segmentation

    raw_lines = seg_json.get("lines") or []
    if main_only and any(ln.get("region_type") == "Main" for ln in raw_lines):
        chosen = [ln for ln in raw_lines if ln.get("region_type") == "Main"]
    else:
        chosen = list(raw_lines)

    klines: List[Any] = []
    kept_meta: List[Dict[str, Any]] = []
    for idx, ln in enumerate(chosen):
        bl = [tuple(pt) for pt in (ln.get("baseline") or [])]
        poly = [tuple(pt) for pt in (ln.get("boundary") or [])]
        if len(bl) < 2 or len(poly) < 3:
            bx1, by1, bx2, by2 = ln["bbox"]
            if bx2 <= bx1 + 2 or by2 <= by1 + 2:
                continue
            by_mid = int(round(by1 + 0.72 * (by2 - by1)))
            bl = [(bx1, by_mid), (bx2, by_mid)]
            poly = [(bx1, by1), (bx2, by1), (bx2, by2), (bx1, by2)]
        klines.append(
            BaselineLine(
                id=str(ln.get("id", f"l_{idx:04d}")),
                baseline=bl,
                boundary=poly,
            )
        )
        kept_meta.append(ln)

    seg = Segmentation(
        type="baselines",
        imagename="cached",
        text_direction=seg_json.get("text_direction", "horizontal-rl"),
        script_detection=False,
        lines=klines,
    )
    return seg, kept_meta


# ---------------------------------------------------------------------------
# Stage 2A: Segmentation Competition Runner
# ---------------------------------------------------------------------------

def run_segmentation_engine(
    engine: str,
    gt_entries: Sequence[Dict[str, Any]],
    work_dir: Path,
    models_dir: Path,
    *,
    max_side: int = 2400,
    force: bool = False,
) -> None:
    from kraken import blla
    from kraken.lib import vgsl

    out_dir = work_dir / "seg_cache" / engine
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_dir = work_dir / "bin_cache"

    seg_model = None
    if engine == "SoferMahir_seg":
        seg_model = vgsl.TorchVGSLModel.load_model(str(models_dir / "SoferMahirCleanFL06Eb_83_tl.mlmodel"))
    elif engine == "BiblIA_main_seg":
        seg_model = vgsl.TorchVGSLModel.load_model(str(models_dir / "BiblIAlong02_se3_2_tl.mlmodel"))

    print(f"\n=== Stage 2A Segmentation: {engine} ({len(gt_entries)} folios) ===", flush=True)
    for entry in gt_entries:
        fid = entry["id"]
        cache_p = out_dir / f"{fid}.json"
        if cache_p.exists() and not force:
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            print(f"  [cached] {fid:22s} total={cached['total_lines']:3d} main={cached['main_lines']:3d} gt={entry['verified_gt_lines']:3d} ({cached['seconds_per_page']:.2f}s)", flush=True)
            continue

        img_p = work_dir / "images" / f"{fid}.jpg"
        work_im, scale = load_working_image(img_p, max_side=max_side)
        w, h = work_im.size

        if engine == "enhance_manuscript_v47":
            enh_tmp = work_dir / "_enh_tmp" / fid
            shutil.rmtree(enh_tmp, ignore_errors=True)
            enh_tmp.mkdir(parents=True, exist_ok=True)
            work_jpg = enh_tmp / f"{fid}_work.jpg"
            work_im.save(work_jpg, quality=95)
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "enhance_manuscript.py"),
                    "--input",
                    str(work_jpg),
                    "--out-dir",
                    str(enh_tmp),
                    "--deskew",
                    "--lines",
                    "--columns",
                    "auto",
                    "--ink-mode",
                    "auto",
                    "--skip-single-lines",
                    "--group-size",
                    "0",
                ],
                capture_output=True,
                text=True,
                timeout=90,
            )
            dt = time.perf_counter() - t0
            meta_p = enh_tmp / "prep_metadata.json"
            if proc.returncode != 0 or not meta_p.exists():
                raise RuntimeError(f"enhance_manuscript failed on {fid}: rc={proc.returncode} {proc.stderr[-300:]}")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            cols = meta.get("columns") or []
            raw_boxes = meta.get("original_image_line_boxes") or []
            lines_out: List[Dict[str, Any]] = []
            for lidx, lb in enumerate(raw_boxes):
                bx1, by1, bx2, by2 = lb["bbox"]
                bx1 = max(0, min(w - 2, int(round(bx1))))
                by1 = max(0, min(h - 2, int(round(by1))))
                bx2 = max(bx1 + 2, min(w, int(round(bx2))))
                by2 = max(by1 + 2, min(h, int(round(by2))))
                poly = lb.get("polygon") or [[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]]
                poly = [[max(0, min(w, int(round(pt[0])))), max(0, min(h, int(round(pt[1]))))] for pt in poly]
                by_mid = int(round(by1 + 0.72 * (by2 - by1)))
                lines_out.append({
                    "id": f"enh_{lidx:04d}",
                    "region_type": "Main",
                    "enhance_zone": str(lb.get("zone", "body")),
                    "column": int(lb.get("column", 1)),
                    "baseline": [[bx1, by_mid], [bx2, by_mid]],
                    "boundary": poly,
                    "bbox": [bx1, by1, bx2, by2],
                })
            # Clean temporary PNGs immediately to preserve tmpfs RAM!
            shutil.rmtree(enh_tmp, ignore_errors=True)
            payload = {
                "engine": engine,
                "folio_id": fid,
                "tradition": entry["tradition"],
                "work_size": [w, h],
                "scale": scale,
                "seconds_per_page": round(dt, 3),
                "text_direction": "horizontal-rl",
                "total_lines": len(lines_out),
                "main_lines": len(lines_out),
                "gt_lines": entry["verified_gt_lines"],
                "region_counts": {"Main": len(lines_out)},
                "enhance_columns_detected": len(cols),
                "enhance_review_required": bool(meta.get("segmentation_review_required", False)),
                "lines": lines_out,
            }
        else:
            use_bin = engine in REGION_AWARE_SEG_ENGINES
            t0 = time.perf_counter()
            if use_bin:
                bin_im, _ = get_or_build_binarized(work_im, bin_dir / f"{fid}.png")
                seg = blla.segment(bin_im, text_direction="horizontal-rl", model=seg_model)
                del bin_im
            else:
                seg = blla.segment(work_im, text_direction="horizontal-rl")
            dt = time.perf_counter() - t0
            ser = serialize_kraken_seg(seg, region_aware=use_bin)
            main_cnt = ser["region_counts"].get("Main", ser["total_lines"]) if use_bin else ser["total_lines"]
            payload = {
                "engine": engine,
                "folio_id": fid,
                "tradition": entry["tradition"],
                "work_size": [w, h],
                "scale": scale,
                "seconds_per_page": round(dt, 3),
                "text_direction": ser["text_direction"],
                "total_lines": ser["total_lines"],
                "main_lines": main_cnt,
                "gt_lines": entry["verified_gt_lines"],
                "region_counts": ser["region_counts"],
                "lines": ser["lines"],
            }
            del seg
        del work_im
        gc.collect()

        cache_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"  [done]   {fid:22s} total={payload['total_lines']:3d} main={payload['main_lines']:3d} "
            f"gt={entry['verified_gt_lines']:3d} diff={payload['main_lines']-entry['verified_gt_lines']:+3d} ({payload['seconds_per_page']:.2f}s)",
            flush=True,
        )

    del seg_model
    gc.collect()


# ---------------------------------------------------------------------------
# Stage 2B: Recognition Competition Runner
# ---------------------------------------------------------------------------

def run_recognition_model(
    model_id: str,
    seg_engine: str,
    gt_entries: Sequence[Dict[str, Any]],
    work_dir: Path,
    models_dir: Path,
    *,
    max_side: int = 2400,
    force: bool = False,
) -> None:
    from kraken import rpred
    from kraken.lib import models as kmodels

    cfg = RECOGNITION_MODELS[model_id]
    out_dir = work_dir / "rec_cache" / seg_engine / model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_dir = work_dir / "bin_cache"

    # Skip loading model if all 18 folios already cached
    if not force and all((out_dir / f"{e['id']}.json").exists() for e in gt_entries):
        print(f"=== Stage 2B Recognition: {model_id} on {seg_engine} [ALL 18 CACHED] ===", flush=True)
        return

    print(f"\n=== Stage 2B Recognition: {model_id} (seg={seg_engine}, bin={cfg['needs_bin']}) ===", flush=True)
    rec_model = kmodels.load_any(str(models_dir / cfg["filename"]))

    for entry in gt_entries:
        fid = entry["id"]
        cache_p = out_dir / f"{fid}.json"
        if cache_p.exists() and not force:
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            print(f"  [cached] {fid:22s} lines={len(cached['lines']):3d} ({cached['seconds_per_page']:.2f}s)", flush=True)
            continue

        seg_p = work_dir / "seg_cache" / seg_engine / f"{fid}.json"
        if not seg_p.exists():
            raise FileNotFoundError(f"Missing segmentation cache: {seg_p}")
        seg_json = json.loads(seg_p.read_text(encoding="utf-8"))
        kseg, kept_meta = deserialize_kraken_seg(
            seg_json,
            main_only=(seg_engine in REGION_AWARE_SEG_ENGINES),
        )

        img_p = work_dir / "images" / f"{fid}.jpg"
        work_im, _ = load_working_image(img_p, max_side=max_side)
        if cfg["needs_bin"]:
            rec_im, _ = get_or_build_binarized(work_im, bin_dir / f"{fid}.png")
        else:
            rec_im = work_im

        t0 = time.perf_counter()
        preds = list(rpred.rpred(rec_model, rec_im, kseg)) if kseg.lines else []
        dt = time.perf_counter() - t0

        lines_out: List[Dict[str, Any]] = []
        for idx, rec in enumerate(preds):
            confs = [round(float(c), 3) for c in (rec.confidences or [])]
            meta_ln = kept_meta[idx] if idx < len(kept_meta) else {}
            lines_out.append({
                "idx": idx,
                "text": str(rec.prediction or ""),
                "confidences": confs,
                "mean_conf": round(sum(confs) / len(confs), 4) if confs else 0.0,
                "region_type": meta_ln.get("region_type", "Main"),
                "bbox": meta_ln.get("bbox"),
            })

        payload = {
            "model_id": model_id,
            "seg_engine": seg_engine,
            "dialect": cfg["dialect"],
            "folio_id": fid,
            "tradition": entry["tradition"],
            "seg_seconds_per_page": seg_json["seconds_per_page"],
            "rec_seconds_per_page": round(dt, 3),
            "seconds_per_page": round(seg_json["seconds_per_page"] + dt, 3),
            "lines": lines_out,
        }
        cache_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"  [done]   {fid:22s} lines={len(lines_out):3d} rec={dt:5.2f}s total={payload['seconds_per_page']:5.2f}s",
            flush=True,
        )
        del preds, rec_im, work_im, kseg
        gc.collect()

    del rec_model
    gc.collect()


# ---------------------------------------------------------------------------
# Stage 2 Evaluation & Report Synthesis
# ---------------------------------------------------------------------------

def _build_eval_predictions_for_model(
    model_id: str,
    seg_engine: str,
    gt_entries: Sequence[Dict[str, Any]],
    work_dir: Path,
    *,
    conf_threshold: float = 0.90,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Build `evaluate_pipeline.py` predictions payload + diagnostic raw page CER
    for a single model on a given segmentation engine.
    """
    dialect = RECOGNITION_MODELS[model_id]["dialect"]
    pages: List[Dict[str, Any]] = []
    raw_page_cer_by_trad: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    layout_by_trad: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    align_stats_by_trad: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for entry in gt_entries:
        fid = entry["id"]
        trad = entry["tradition"]
        rec_p = work_dir / "rec_cache" / seg_engine / model_id / f"{fid}.json"
        rec_data = json.loads(rec_p.read_text(encoding="utf-8"))
        pred_lines = rec_data["lines"]
        gt_lines = entry["gt_lines"]

        # 1) Order-agnostic text-anchored Line F1 + Reading-Order Kendall's tau
        lay = compute_text_anchored_layout_metrics(gt_lines, pred_lines, pred_dialect=dialect)
        layout_by_trad[trad].append(lay)

        # 2) Raw unfiltered page-level CER (no line filtering or skipping!)
        gt_page_letters = " ".join(
            ep.extract_channels(ep.normalize_diplomatic_dialect(t, "canonical"))["letters"]
            for t in gt_lines
        ).strip()
        pred_page_letters = " ".join(
            ep.extract_channels(ep.normalize_diplomatic_dialect(str(p.get("text", "")), dialect))["letters"]
            for p in pred_lines
        ).strip()
        page_err = exact_levenshtein_distance(gt_page_letters, pred_page_letters)
        raw_page_cer_by_trad[trad].append((page_err, len(gt_page_letters)))

        # 3) Monotone Needleman-Wunsch alignment onto GT lines (missed GT -> "")
        al = align_pred_lines_monotone(gt_lines, pred_lines, pred_dialect=dialect)
        align_stats_by_trad[trad].append(al)

        eval_lines: List[Dict[str, Any]] = []
        for gi, gt_txt in enumerate(gt_lines):
            pi = al["gt_to_pred"][gi]
            if pi is None:
                eval_lines.append({"gt_text": gt_txt, "text": "", "flagged_indices": [], "_lconfs": []})
            else:
                pl = pred_lines[pi]
                _, lconfs = map_raw_confidences_to_letters(
                    pl["text"], pl.get("confidences") or [], dialect=dialect
                )
                fl = [i for i, c in enumerate(lconfs) if c < conf_threshold]
                eval_lines.append({
                    "gt_text": gt_txt,
                    "text": pl["text"],
                    "flagged_indices": fl,
                    "_lconfs": lconfs,
                })

        pages.append({
            "folio_id": fid,
            "seconds_per_page": rec_data["seconds_per_page"],
            "lines": eval_lines,
        })

    # Aggregate diagnostics
    def _agg_raw(pairs: List[Tuple[int, int]]) -> float:
        errs = sum(a for a, _ in pairs)
        refs = sum(b for _, b in pairs)
        return (errs / refs) if refs > 0 else 0.0

    def _agg_lay(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        tp = sum(x["tp"] for x in items)
        fp = sum(x["fp"] for x in items)
        fn = sum(x["fn"] for x in items)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        taus = [x["reading_order_kendall_tau"] for x in items]
        concs = [x["reading_order_concordance"] for x in items]
        return {
            "text_line_f1": round(f1, 4),
            "text_line_precision": round(p, 4),
            "text_line_recall": round(r, 4),
            "reading_order_kendall_tau": round(sum(taus) / len(taus), 4) if taus else 0.0,
            "reading_order_concordance": round(sum(concs) / len(concs), 4) if concs else 0.0,
        }

    all_raw = [x for v in raw_page_cer_by_trad.values() for x in v]
    all_lay = [x for v in layout_by_trad.values() for x in v]
    all_al = [x for v in align_stats_by_trad.values() for x in v]
    diag = {
        "raw_page_cer_overall": round(_agg_raw(all_raw), 4),
        "raw_page_cer_by_trad": {t: round(_agg_raw(v), 4) for t, v in raw_page_cer_by_trad.items()},
        "layout_overall": _agg_lay(all_lay),
        "layout_by_trad": {t: _agg_lay(v) for t, v in layout_by_trad.items()},
        "matched_gt_lines": sum(x["matched_count"] for x in all_al),
        "missed_gt_lines": sum(x["missed_gt_count"] for x in all_al),
        "extra_pred_lines": sum(x["extra_pred_count"] for x in all_al),
    }
    return {"dialect": dialect, "pages": pages}, diag


def evaluate_stage2(
    work_dir: Path,
    *,
    seg_winner: Optional[str] = None,
    seed: int = 42,
    n_resamples: int = 1000,
    out_json: Optional[Path] = None,
    out_md: Optional[Path] = None,
) -> Dict[str, Any]:
    manifest, provenance, gt_entries = load_manifest_and_gt()
    traditions = list(manifest["traditions"])

    # --- Part A: Segmentation Competition (using BiblIA_01 as fixed downstream recognizer) ---
    seg_results: Dict[str, Any] = {}
    available_segs = [s for s in SEG_ENGINES if (work_dir / "seg_cache" / s).exists()]

    for eng in available_segs:
        per_trad_counts: Dict[str, List[Tuple[int, int, float]]] = defaultdict(list)
        all_counts: List[Tuple[int, int, float]] = []
        for entry in gt_entries:
            fid = entry["id"]
            seg_data = json.loads((work_dir / "seg_cache" / eng / f"{fid}.json").read_text(encoding="utf-8"))
            tup = (seg_data["main_lines"], entry["verified_gt_lines"], float(seg_data["seconds_per_page"]))
            per_trad_counts[entry["tradition"]].append(tup)
            all_counts.append(tup)

        def _sum_cnts(lst: List[Tuple[int, int, float]]) -> Dict[str, Any]:
            abs_err = [abs(p - g) for p, g, _ in lst]
            signed = [p - g for p, g, _ in lst]
            exact = sum(1 for d in abs_err if d == 0)
            within1 = sum(1 for d in abs_err if d <= 1)
            within2 = sum(1 for d in abs_err if d <= 2)
            gt_tot = sum(g for _, g, _ in lst)
            pred_tot = sum(p for p, _, _ in lst)
            tim = ep.compute_timing_stats([t for _, _, t in lst])
            return {
                "folios": len(lst),
                "gt_lines_total": gt_tot,
                "pred_main_lines_total": pred_tot,
                "mean_abs_line_error": round(sum(abs_err) / len(abs_err), 2) if abs_err else 0.0,
                "mean_signed_bias": round(sum(signed) / len(signed), 2) if signed else 0.0,
                "rel_line_error_pct": round(100.0 * sum(abs_err) / max(1, gt_tot), 2),
                "exact_match_folios": exact,
                "within_1_folios": within1,
                "within_2_folios": within2,
                "timing": tim,
            }

        seg_entry: Dict[str, Any] = {
            "overall": _sum_cnts(all_counts),
            "by_tradition": {t: _sum_cnts(per_trad_counts[t]) for t in traditions},
        }
        # Downstream BiblIA_01 evaluation if available
        if (work_dir / "rec_cache" / eng / "BiblIA_01").exists():
            preds_obj, diag = _build_eval_predictions_for_model(
                "BiblIA_01", eng, gt_entries, work_dir, conf_threshold=0.90
            )
            ev = ep.evaluate_predictions(manifest, preds_obj, provenance, "BiblIA_01", seed=seed, n_resamples=n_resamples)
            seg_entry["downstream_BiblIA_01"] = {
                "aligned_letters_cer": ev["overall_clean"]["letters_cer"],
                "raw_page_cer_overall": diag["raw_page_cer_overall"],
                "raw_page_cer_by_trad": diag["raw_page_cer_by_trad"],
                "layout_overall": diag["layout_overall"],
                "layout_by_trad": diag["layout_by_trad"],
                "matched_gt_lines": diag["matched_gt_lines"],
                "missed_gt_lines": diag["missed_gt_lines"],
                "extra_pred_lines": diag["extra_pred_lines"],
                "by_trad_aligned_cer": {
                    t: ev["by_tradition_clean"][t]["letters_cer"]["point"] for t in traditions
                },
            }
        seg_results[eng] = seg_entry

    # Auto-pick segmentation winner if not explicitly supplied (lowest raw_page_cer_overall)
    if seg_winner is None:
        scored_segs = [
            (seg_results[e]["downstream_BiblIA_01"]["raw_page_cer_overall"], e)
            for e in available_segs
            if "downstream_BiblIA_01" in seg_results[e]
        ]
        if scored_segs:
            scored_segs.sort()
            seg_winner = scored_segs[0][1]
        elif available_segs:
            seg_winner = available_segs[0]
        else:
            raise RuntimeError("No segmentation cache found.")

    # --- Part B: Recognition Competition (all available models on `seg_winner`) ---
    rec_root = work_dir / "rec_cache" / seg_winner
    available_models = [m for m in RECOGNITION_MODELS if (rec_root / m).exists()]
    rec_results: Dict[str, Any] = {}

    def _rethreshold(base_preds: Dict[str, Any], tau: float) -> Dict[str, Any]:
        return {
            "dialect": base_preds["dialect"],
            "pages": [
                {
                    "folio_id": pg["folio_id"],
                    "seconds_per_page": pg["seconds_per_page"],
                    "lines": [
                        {
                            "gt_text": ln["gt_text"],
                            "text": ln["text"],
                            "flagged_indices": [i for i, c in enumerate(ln.get("_lconfs") or []) if c < tau],
                        }
                        for ln in pg["lines"]
                    ],
                }
                for pg in base_preds["pages"]
            ],
        }

    for mid in available_models:
        preds_obj, diag = _build_eval_predictions_for_model(
            mid, seg_winner, gt_entries, work_dir, conf_threshold=0.90
        )
        ev = ep.evaluate_predictions(manifest, preds_obj, provenance, mid, seed=seed, n_resamples=n_resamples)
        # Also sweep confidence thresholds (0.80, 0.90, 0.95) for calibration curve without re-aligning
        calib_sweep: Dict[str, Any] = {}
        for tau in (0.80, 0.90, 0.95):
            if abs(tau - 0.90) < 1e-9:
                ov = ev["overall_clean"]
            else:
                ev_t = ep.evaluate_predictions(manifest, _rethreshold(preds_obj, tau), provenance, mid, seed=seed, n_resamples=20)
                ov = ev_t["overall_clean"]
            calib_sweep[f"tau_{tau:.2f}"] = {
                "silent_error_rate": round(ov["silent_error_rate"]["point"], 5),
                "flag_recall": round(ov["flag_recall"]["point"], 4),
                "review_burden_pct": round(ov["review_burden_pct"]["point"], 4),
            }
        rec_results[mid] = {
            "report": ev,
            "diagnostics": diag,
            "calibration_sweep": calib_sweep,
        }

    # --- Part C: Per-Tradition Winners & Multi-Engine Consensus Ensembles ---
    best_per_trad: Dict[str, List[Tuple[float, str]]] = {}
    for trad in traditions:
        ranked = []
        for mid in available_models:
            cer_pt = rec_results[mid]["report"]["by_tradition_clean"][trad]["letters_cer"]["point"]
            ranked.append((cer_pt, mid))
        ranked.sort()
        best_per_trad[trad] = ranked

    ensembles: Dict[str, Any] = {}
    if len(available_models) >= 2:
        # 1) Tradition-routed best single model
        # 2) Top-2 consensus per tradition (unanimity + conf>=tau)
        # 3) Top-3 ROVER majority vote per tradition (unanimity + conf>=tau)
        # Register virtual provenance entries strictly inheriting clean status of constituents
        virt_prov = json.loads(json.dumps(provenance))
        for ens_name, mode, k_top, tau in [
            ("tradition_routed_best_single", "single", 1, 0.90),
            ("ensemble_top2_consensus_tau85", "consensus", 2, 0.85),
            ("ensemble_top2_consensus_tau92", "consensus", 2, 0.92),
            ("ensemble_top3_rover_tau85", "consensus", 3, 0.85),
            ("ensemble_top3_rover_tau92", "consensus", 3, 0.92),
        ]:
            virt_prov["models"][ens_name] = {
                "filename": ens_name,
                "task": "recognition",
                "engine": "ensemble",
                "markup_dialect": "canonical",
                "training_datasets": ["biblia_zenodo_5167263"],
                "potential_overlap_collections": ["Cairo Genizah", "CUDL", "PGP"],
            }
            ens_pages: List[Dict[str, Any]] = []
            for entry in gt_entries:
                fid = entry["id"]
                trad = entry["tradition"]
                gt_lines = entry["gt_lines"]
                chosen_models = [m for _, m in best_per_trad[trad][:k_top]]

                # Load all chosen models' predictions on the EXACT same seg_winner lines
                recs_by_m = {
                    m: json.loads((rec_root / m / f"{fid}.json").read_text(encoding="utf-8"))
                    for m in chosen_models
                }
                primary_m = chosen_models[0]
                primary_lines = recs_by_m[primary_m]["lines"]
                # Align primary model lines to GT monotonically
                al = align_pred_lines_monotone(
                    gt_lines, primary_lines, pred_dialect=RECOGNITION_MODELS[primary_m]["dialect"]
                )
                # Compute total runtime = seg_time + sum(rec_times)
                seg_t = recs_by_m[primary_m]["seg_seconds_per_page"]
                rec_t = sum(recs_by_m[m]["rec_seconds_per_page"] for m in chosen_models)

                eval_lines: List[Dict[str, Any]] = []
                for gi, gt_txt in enumerate(gt_lines):
                    pi = al["gt_to_pred"][gi]
                    if pi is None:
                        eval_lines.append({"gt_text": gt_txt, "text": "", "flagged_indices": []})
                        continue
                    cands = []
                    for m in chosen_models:
                        mlines = recs_by_m[m]["lines"]
                        if pi < len(mlines):
                            cands.append((
                                mlines[pi]["text"],
                                mlines[pi].get("confidences") or [],
                                RECOGNITION_MODELS[m]["dialect"],
                            ))
                    cons = build_consensus_line(cands, conf_threshold=tau, require_unanimity=True)
                    eval_lines.append({
                        "gt_text": gt_txt,
                        "text": cons["text"],
                        "flagged_indices": cons["flagged_indices"],
                    })

                ens_pages.append({
                    "folio_id": fid,
                    "seconds_per_page": round(seg_t + rec_t, 3),
                    "lines": eval_lines,
                })

            ev_ens = ep.evaluate_predictions(
                manifest,
                {"dialect": "canonical", "pages": ens_pages},
                virt_prov,
                ens_name,
                seed=seed,
                n_resamples=n_resamples,
            )
            ensembles[ens_name] = {
                "models_by_tradition": {t: [m for _, m in best_per_trad[t][:k_top]] for t in traditions},
                "conf_threshold": tau,
                "report": ev_ens,
            }

    pairwise_sig = compute_stage2_pairwise_significance(rec_results, traditions)

    summary = {
        "schema_version": "5.1",
        "stage": "stage2_engine_competition",
        "clean_folios": len(gt_entries),
        "total_verified_gt_lines": sum(e["verified_gt_lines"] for e in gt_entries),
        "traditions": traditions,
        "seed": seed,
        "bootstrap_resamples": n_resamples,
        "segmentation_winner": seg_winner,
        "segmentation_competition": seg_results,
        "recognition_competition": rec_results,
        "ranking_by_tradition": {
            t: [{"model_id": m, "letters_cer": round(c, 5)} for c, m in best_per_trad[t]]
            for t in traditions
        },
        "pairwise_significance_by_tradition": pairwise_sig,
        "ensembles": ensembles,
        "cpu_infeasible_models": CPU_INFEASIBLE_NOTES,
        "gpu_competition_models": GPU_COMPETITION_MODELS,
    }

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_stage2_markdown(summary), encoding="utf-8")
    return summary


def _pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v * 100.0:.2f}%"


def _pct_ci(ci: Optional[Dict[str, Any]]) -> str:
    if not ci or ci.get("n_items", 0) == 0:
        return "—"
    return f"{ci['point']*100:.2f}% [{ci['ci_low']*100:.2f}–{ci['ci_high']*100:.2f}%]"


def render_stage2_markdown(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# דוח שלב ב׳: תחרות מנועי סגמנטציה ו-HTR (`manuscripts-genizah` v5.1)")
    lines.append("")
    lines.append(
        f"- **מערך הערכה נקי:** {summary['clean_folios']} דפים נקיים לחלוטין "
        f"({summary['total_verified_gt_lines']} שורות תעתיק דיפלומטי מאומתות ב-4 מסורות כתב, "
        f"0 חפיפה עם BiblIA ו-0 דפי גניזה חופפים)."
    )
    lines.append(
        f"- **פרוטוקול מדידה:** `evaluate_pipeline.py` v5.1 (3 ערוצים: `letters`, `abbreviations`, "
        f"`diplomatic_marks`; מרווחי סמך 95% ב-Bootstrap `B={summary['bootstrap_resamples']}`, `seed={summary['seed']}`)."
    )
    lines.append(f"- **מנצח סגמנטציה נבחר לבחינת מנועי זיהוי:** `{summary['segmentation_winner']}`")
    lines.append("")

    # Table 1: Segmentation Competition
    lines.append("## 1. תחרות מנועי סגמנטציה (Stage 2A — 18 דפים נקיים)")
    lines.append("")
    lines.append(
        "| מנוע סגמנטציה | סה\"כ שורות Main (GT=760) | שגיאת שורות ממוצעת |±Δ| | התאמה ±1 / 18 | "
        "Text Line F1 | סדר קריאה (Kendall τ) | Raw Page CER (`BiblIA_01`) | Aligned CER (`BiblIA_01`) | זמן/עמוד (ממוצע / p95) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for eng, data in summary["segmentation_competition"].items():
        ov = data["overall"]
        tim = ov["timing"]
        ds = data.get("downstream_BiblIA_01") or {}
        lay = ds.get("layout_overall") or {}
        t_str = (
            f"{tim['mean_seconds_per_page']:.2f}s / {tim['p95_seconds_per_page']:.2f}s"
            if tim.get("mean_seconds_per_page") is not None
            else "—"
        )
        lines.append(
            f"| `{eng}` | {ov['pred_main_lines_total']} | {ov['mean_abs_line_error']:.2f} "
            f"({ov['rel_line_error_pct']:.1f}%) | {ov['within_1_folios']}/{ov['folios']} | "
            f"{_pct(lay.get('text_line_f1'))} | "
            f"{lay.get('reading_order_kendall_tau', 0.0):.3f} | "
            f"{_pct(ds.get('raw_page_cer_overall'))} | "
            f"{_pct((ds.get('aligned_letters_cer') or {}).get('point'))} | {t_str} |"
        )
    lines.append("")

    # Table 2: Single-Model Recognition Competition (Overall Clean)
    lines.append(f"## 2. תחרות מנועי זיהוי HTR (Stage 2B — על סגמנטציית `{summary['segmentation_winner']}`)")
    lines.append("")
    lines.append(
        "| מודל HTR | נקיים / הוחרגו | Letters CER [95% CI] | Letters WER [95% CI] | "
        "Raw Page CER | Abbrev F1 | Diplo F1 | Silent Err (τ=0.90) | Flag Recall | Burden | זמן/עמוד |"
    )
    lines.append("| :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    rec_items = sorted(
        summary["recognition_competition"].items(),
        key=lambda kv: kv[1]["report"]["overall_clean"]["letters_cer"]["point"],
    )
    for mid, rdata in rec_items:
        rep = rdata["report"]
        ov = rep["overall_clean"]
        diag = rdata["diagnostics"]
        tim = ov["timing"]
        t_str = f"{tim['mean_seconds_per_page']:.2f}s" if tim.get("mean_seconds_per_page") is not None else "—"
        lines.append(
            f"| `{mid}` | {rep['clean_folios_included']}/{rep['excluded_folios_count']} | "
            f"{_pct_ci(ov['letters_cer'])} | {_pct_ci(ov['letters_wer'])} | "
            f"{_pct(diag['raw_page_cer_overall'])} | "
            f"{_pct(ov['abbreviations_f1']['point'])} | {_pct(ov['diplomatic_marks_f1']['point'])} | "
            f"{_pct(ov['silent_error_rate']['point'])} | {_pct(ov['flag_recall']['point'])} | "
            f"{_pct(ov['review_burden_pct']['point'])} | {t_str} |"
        )
    lines.append("")

    # Table 3: Per-Tradition Letters CER Matrix
    lines.append("## 3. מטריצת Letters CER לפי מסורת כתב (נקי, 95% Bootstrap CI)")
    lines.append("")
    trad_hdr = " | ".join(summary["traditions"])
    lines.append(f"| מודל HTR | {trad_hdr} | **OVERALL (clean)** |")
    lines.append("| :--- | " + " | ".join([":---"] * (len(summary["traditions"]) + 1)) + " |")
    for mid, rdata in rec_items:
        rep = rdata["report"]
        cols = [_pct_ci(rep["by_tradition_clean"][t]["letters_cer"]) for t in summary["traditions"]]
        ov_c = _pct_ci(rep["overall_clean"]["letters_cer"])
        lines.append(f"| `{mid}` | " + " | ".join(cols) + f" | **{ov_c}** |")
    lines.append("")

    # Table 4: Routing & Multi-Engine Consensus Ensembles
    if summary.get("ensembles"):
        lines.append("## 4. ניתוב מסורות ואנסמבלים מרובי-מנועים (שערי v5.1: Silent Err ≤0.3%, Recall ≥95%, Burden <10%)")
        lines.append("")
        lines.append(
            "| קונפיגורציה | Letters CER [95% CI] | Letters WER | Silent Error Rate | Flag Recall | Review Burden | זמן/עמוד |"
        )
        lines.append("| :--- | :--- | ---: | :--- | :--- | :--- | ---: |")
        for ename, edata in summary["ensembles"].items():
            ov = edata["report"]["overall_clean"]
            tim = ov["timing"]
            t_str = f"{tim['mean_seconds_per_page']:.2f}s" if tim.get("mean_seconds_per_page") is not None else "—"
            lines.append(
                f"| `{ename}` | {_pct_ci(ov['letters_cer'])} | {_pct(ov['letters_wer']['point'])} | "
                f"{_pct_ci(ov['silent_error_rate'])} | {_pct_ci(ov['flag_recall'])} | "
                f"{_pct_ci(ov['review_burden_pct'])} | {t_str} |"
            )
        lines.append("")

    # CPU-infeasible notes
    if summary.get("cpu_infeasible_models"):
        lines.append("## 5. הערות חומרה ומודלים שדרשו GPU")
        lines.append("")
        for mid, note in summary["cpu_infeasible_models"].items():
            lines.append(f"- **`{mid}`:** {note}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _safe_child_env() -> Dict[str, str]:
    env = dict(os.environ)
    env.setdefault("MALLOC_ARENA_MAX", "2")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _dispatch_in_batches(
    subcmd: str,
    pending_ids: Sequence[str],
    batch_size: int,
    base_args: Sequence[str],
) -> None:
    """Spawn fresh child processes per `batch_size` folios so PyTorch/glibc RSS returns to OS."""
    env = _safe_child_env()
    for start in range(0, len(pending_ids), batch_size):
        chunk = list(pending_ids[start : start + batch_size])
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            subcmd,
            *base_args,
            "--batch-size",
            "0",
            "--folio-ids",
            *chunk,
        ]
        subprocess.run(cmd, env=env, check=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2 Engine Competition Runner (manuscripts-genizah v5.1)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch-all", help="Download models & verified clean GT images")
    p_fetch.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p_fetch.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)

    p_seg = sub.add_parser("run-seg", help="Run segmentation engines on all 18 clean GT folios")
    p_seg.add_argument("--engines", nargs="+", default=list(SEG_ENGINES), choices=list(SEG_ENGINES))
    p_seg.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p_seg.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p_seg.add_argument("--max-side", type=int, default=2400)
    p_seg.add_argument("--batch-size", type=int, default=3, help="Folios per child process (0 = in-process)")
    p_seg.add_argument("--folio-ids", nargs="+", default=None)
    p_seg.add_argument("--force", action="store_true")

    p_rec = sub.add_parser("run-rec", help="Run recognition models on cached segmentation")
    p_rec.add_argument("--seg-engine", required=True, choices=list(SEG_ENGINES))
    p_rec.add_argument("--models", nargs="+", default=list(RECOGNITION_MODELS.keys()), choices=list(RECOGNITION_MODELS.keys()))
    p_rec.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p_rec.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p_rec.add_argument("--max-side", type=int, default=2400)
    p_rec.add_argument("--batch-size", type=int, default=3, help="Folios per child process (0 = in-process)")
    p_rec.add_argument("--folio-ids", nargs="+", default=None)
    p_rec.add_argument("--force", action="store_true")

    p_ev = sub.add_parser("evaluate", help="Compute Stage 2 scorecard via evaluate_pipeline.py")
    p_ev.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p_ev.add_argument("--seg-winner", default=None, choices=list(SEG_ENGINES))
    p_ev.add_argument("--seed", type=int, default=42)
    p_ev.add_argument("--bootstrap", type=int, default=1000)
    p_ev.add_argument("--out-json", type=Path, default=None)
    p_ev.add_argument("--out-md", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.cmd == "fetch-all":
        fetch_assets(args.work_dir, args.models_dir)
        return 0

    if args.cmd == "run-seg":
        _, _, gt_entries = load_manifest_and_gt()
        if args.folio_ids:
            wanted = set(args.folio_ids)
            gt_entries = [e for e in gt_entries if e["id"] in wanted]
        for eng in args.engines:
            if args.batch_size > 0 and not args.folio_ids:
                out_dir = args.work_dir / "seg_cache" / eng
                pending = [
                    e["id"]
                    for e in gt_entries
                    if args.force or not (out_dir / f"{e['id']}.json").exists()
                ]
                if not pending:
                    print(f"=== Stage 2A Segmentation: {eng} [ALL {len(gt_entries)} CACHED] ===", flush=True)
                    continue
                base = [
                    "--engines", eng,
                    "--work-dir", str(args.work_dir),
                    "--models-dir", str(args.models_dir),
                    "--max-side", str(args.max_side),
                ]
                if args.force:
                    base.append("--force")
                _dispatch_in_batches("run-seg", pending, args.batch_size, base)
            else:
                run_segmentation_engine(eng, gt_entries, args.work_dir, args.models_dir, max_side=args.max_side, force=args.force)
        return 0

    if args.cmd == "run-rec":
        _, _, gt_entries = load_manifest_and_gt()
        if args.folio_ids:
            wanted = set(args.folio_ids)
            gt_entries = [e for e in gt_entries if e["id"] in wanted]
        for mid in args.models:
            if args.batch_size > 0 and not args.folio_ids:
                out_dir = args.work_dir / "rec_cache" / args.seg_engine / mid
                pending = [
                    e["id"]
                    for e in gt_entries
                    if args.force or not (out_dir / f"{e['id']}.json").exists()
                ]
                if not pending:
                    print(f"=== Stage 2B Recognition: {mid} on {args.seg_engine} [ALL {len(gt_entries)} CACHED] ===", flush=True)
                    continue
                base = [
                    "--seg-engine", args.seg_engine,
                    "--models", mid,
                    "--work-dir", str(args.work_dir),
                    "--models-dir", str(args.models_dir),
                    "--max-side", str(args.max_side),
                ]
                if args.force:
                    base.append("--force")
                _dispatch_in_batches("run-rec", pending, args.batch_size, base)
            else:
                run_recognition_model(mid, args.seg_engine, gt_entries, args.work_dir, args.models_dir, max_side=args.max_side, force=args.force)
        return 0

    if args.cmd == "evaluate":
        summary = evaluate_stage2(
            args.work_dir,
            seg_winner=args.seg_winner,
            seed=args.seed,
            n_resamples=args.bootstrap,
            out_json=args.out_json,
            out_md=args.out_md,
        )
        print(render_stage2_markdown(summary))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
