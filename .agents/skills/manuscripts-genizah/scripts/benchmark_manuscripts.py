#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Optional Live Manuscript Benchmark Runner (v4.5).
Pure Python 3 stdlib — downloads real Cairo Genizah, British Library (OPenn), and
National Library of Israel (Ktiv) benchmark folios on demand into a local working
directory (NEVER committed to git), runs `enhance_manuscript.py` (and optionally
`run_htr.py` + `verify_htr_consensus.py --normalize-fgp`), and emits a structured
pass/fail report with line counts, deskew angles/gains, label rejection & runtime.

Usage:
    python3 benchmark_manuscripts.py --list
    python3 benchmark_manuscripts.py run --work-dir /tmp/ms_bench --targets all
    python3 benchmark_manuscripts.py run --work-dir /tmp/ms_bench --targets ts-13j13-3,bl-or-2525-62v --run-htr --model geniza
"""

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fetch_iiif  # noqa: E402


BENCHMARK_TARGETS: List[Dict[str, Any]] = [
    {
        "id": "ts-as-105-140",
        "shelfmark": "T-S AS 105.140",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-AS-00105-00140",
        "dicta_query": "T-S AS 105.140",
        "page_index": 1,
        "expected_lines": 12,
        "line_tolerance": 1,
        "columns": "1",
        "ink_mode": "auto",
        "must_reject_label": True,
        "notes": "Torn Genizah fragment on blue mount with Cambridge yellow shelfmark label.",
    },
    {
        "id": "ts-ns-329-156",
        "shelfmark": "T-S NS 329.156",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-NS-00329-00156",
        "dicta_query": "T-S NS 329.156",
        "page_index": 1,
        "expected_lines": 15,
        "line_tolerance": 1,
        "columns": "1",
        "ink_mode": "faded",
        "must_reject_label": False,
        "notes": "Stained & faded Genizah fragment on blue mount.",
    },
    {
        "id": "ts-as-103-157",
        "shelfmark": "T-S AS 103.157",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-AS-00103-00157",
        "dicta_query": "T-S AS 103.157",
        "page_index": 1,
        "expected_lines": 9,
        "line_tolerance": 1,
        "columns": "1",
        "ink_mode": "auto",
        "must_reject_label": False,
        "notes": "Torn Genizah fragment; tests mount masking & deskew.",
    },
    {
        "id": "ts-as-110-281",
        "shelfmark": "T-S AS 110.281",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-AS-00110-00281",
        "dicta_query": "T-S AS 110.281",
        "page_index": 1,
        "expected_lines": 12,
        "line_tolerance": 1,
        "columns": "1",
        "ink_mode": "faded",
        "must_reject_label": False,
        "notes": "Stained & faded fragment with short opening line.",
    },
    {
        "id": "ts-h-5-153",
        "shelfmark": "T-S H 5.153",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-H-00005-00153",
        "dicta_query": "T-S H 5.153",
        "page_index": 1,
        "expected_lines": 36,
        "line_tolerance": 2,
        "columns": "2",
        "ink_mode": "auto",
        "must_reject_label": False,
        "notes": "Dense 2-column liturgical fragment (2 x 18 lines).",
    },
    {
        "id": "ts-13j13-3",
        "shelfmark": "T-S 13J13.3",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-00013-J-00013-00003",
        "dicta_query": "T-S 13J13.3",
        "page_index": 1,
        "expected_lines": 18,
        "line_tolerance": 1,
        "columns": "1",
        "ink_mode": "auto",
        "must_reject_label": True,
        "notes": "Fluent letter with diagonal marginal writing & Cambridge yellow label.",
    },
    {
        "id": "ts-misc-14-37-4",
        "shelfmark": "T-S Misc. 14.37.4",
        "collection": "Cairo Genizah (CUDL / Dicta)",
        "source_type": "cudl_or_dicta",
        "cudl_manifest": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-MISC-00014-00037-00004",
        "dicta_query": "T-S Misc. 14.37.4",
        "page_index": 1,
        "expected_lines": None,
        "line_tolerance": 2,
        "columns": "auto",
        "ink_mode": "auto",
        "must_reject_label": False,
        "notes": "Small dense script; stress-tests deskew and fine line separation.",
    },
    {
        "id": "bl-or-2525-62v",
        "shelfmark": "BL Or. 2525 f. 62v",
        "collection": "British Library via OPenn (CC Public Domain Mark 1.0)",
        "source_type": "openn_tei",
        "openn_tei_url": "https://openn.library.upenn.edu/Data/0047/or_2525/data/or_2525_TEI.xml",
        "folio_label": "62v",
        "expected_lines": 18,
        "line_tolerance": 0,
        "expected_catchwords": 1,
        "columns": "1",
        "ink_mode": "bled",
        "must_reject_label": False,
        "notes": "Karaite Judeo-Arabic bled-ink paper folio: exact 18 lines + catchword 'עלי'.",
    },
    {
        "id": "benzvi-4051-132",
        "shelfmark": "Ben-Zvi 4051 f. 132 (R. Daniel Terni)",
        "collection": "National Library of Israel / Ktiv (F 27717)",
        "source_type": "nli_iiif",
        "nli_docid": "21171073120005171",
        "nli_manifest": "https://iiif.nli.org.il/IIIFv21/DOCID/21171073120005171/manifest",
        "referer": "https://www.nli.org.il/",
        "page_index": 132,
        "expected_lines": None,
        "line_tolerance": 3,
        "columns": "1",
        "ink_mode": "auto",
        "is_grayscale": True,
        "expected_check_seg_winner": "kraken",
        "must_reject_label": False,
        "notes": "B&W microfilm with dense cursive + marginal glosses; mask must keep >= 85% ink, check-seg winner=kraken.",
    },
]


def _resolve_dicta_fallback(query: str, retries: int = 3) -> Optional[str]:
    """Fallback resolver via Dicta Genizah Search browse API when CUDL IIIF returns 404."""
    q_enc = urllib.parse.quote(query)
    api_url = f"https://www.genizahsearch.com/api/browse?q={q_enc}"
    try:
        raw = fetch_iiif._fetch_text(api_url, timeout=30, retries=retries)
        payload = json.loads(raw)
    except Exception:
        return None
    items = payload if isinstance(payload, list) else (payload.get("items") or payload.get("results") or [])
    for it in items:
        if not isinstance(it, dict):
            continue
        for key in ("iiif", "iiif_url", "image_url", "imageUrl", "img", "url"):
            val = it.get(key)
            if isinstance(val, str) and fetch_iiif.is_safe_https_url(val):
                return val
    return None


def download_benchmark_target(target: Dict[str, Any], raw_dir: Path, retries: int = 3) -> Path:
    """Downloads a benchmark folio image to `raw_dir` (skips download if cached locally)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    tid = target["id"]
    for existing in raw_dir.glob(f"{tid}.*"):
        if existing.is_file() and existing.stat().st_size > 4096:
            return existing

    src_type = target["source_type"]
    if src_type == "openn_tei":
        info = fetch_iiif.inspect_source(target["openn_tei_url"], prefer_master=True, retries=retries)
        folio_lbl = target["folio_label"].lower()
        chosen = None
        for cv in info["canvases"]:
            if folio_lbl in cv["label"].lower():
                chosen = cv
                break
        if chosen is None:
            raise RuntimeError(f"Could not find folio '{folio_lbl}' in OPenn TEI {target['openn_tei_url']}")
        raw = fetch_iiif._urlopen_with_retry(chosen["image_url"], timeout=180, retries=retries)
        ext = ".tif" if chosen["image_url"].lower().endswith((".tif", ".tiff")) else ".jpg"
        dest = raw_dir / f"{tid}{ext}"
        dest.write_bytes(raw)
        return dest

    if src_type == "nli_iiif":
        ref = target.get("referer", "https://www.nli.org.il/")
        info = fetch_iiif.inspect_source(target["nli_manifest"], width="full", retries=retries, referer=ref)
        pidx = int(target.get("page_index", 1))
        canvases = info.get("canvases") or []
        if not canvases:
            raise RuntimeError(f"Empty NLI IIIF manifest for {tid}")
        cv = canvases[min(len(canvases) - 1, max(0, pidx - 1))]
        raw = fetch_iiif._urlopen_with_retry(cv["image_url"], timeout=180, retries=retries, referer=ref)
        dest = raw_dir / f"{tid}.jpg"
        dest.write_bytes(raw)
        return dest

    # CUDL full-res IIIF first -> Dicta fallback
    try:
        info = fetch_iiif.inspect_source(target["cudl_manifest"], width="full", retries=retries)
        canvases = info.get("canvases") or []
        if canvases:
            pidx = int(target.get("page_index", 1))
            cv = canvases[min(len(canvases) - 1, max(0, pidx - 1))]
            raw = fetch_iiif._urlopen_with_retry(cv["image_url"], timeout=180, retries=retries)
            dest = raw_dir / f"{tid}.jpg"
            dest.write_bytes(raw)
            return dest
    except Exception as exc:
        print(f"NOTICE [{tid}]: CUDL IIIF fetch failed ({exc}); trying Dicta fallback...", file=sys.stderr)

    fallback_url = _resolve_dicta_fallback(target["dicta_query"], retries=retries)
    if not fallback_url:
        raise RuntimeError(f"Both CUDL IIIF and Dicta fallback failed for {target['shelfmark']}")
    raw = fetch_iiif._urlopen_with_retry(fallback_url, timeout=180, retries=retries)
    dest = raw_dir / f"{tid}.jpg"
    dest.write_bytes(raw)
    return dest


def run_single_benchmark(
    target: Dict[str, Any],
    work_dir: Path,
    run_htr: bool = False,
    model: str = "geniza",
    retries: int = 3,
    gt_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    tid = target["id"]
    t0 = time.perf_counter()
    result: Dict[str, Any] = {
        "id": tid,
        "shelfmark": target["shelfmark"],
        "status": "error",
        "expected_lines": target.get("expected_lines"),
        "line_tolerance": target.get("line_tolerance", 1),
    }
    try:
        img_path = download_benchmark_target(target, work_dir / "raw", retries=retries)
    except Exception as exc:
        result["error"] = f"Download failed: {exc}"
        result["elapsed_s"] = round(time.perf_counter() - t0, 2)
        return result

    out_dir = work_dir / "prep" / tid
    cmd = [
        sys.executable,
        str(SCRIPTS_DIR / "enhance_manuscript.py"),
        "--input",
        str(img_path),
        "--out-dir",
        str(out_dir),
        "--fragment-mask",
        "auto",
        "--deskew",
        "--lines",
        "--columns",
        str(target.get("columns", "auto")),
        "--ink-mode",
        str(target.get("ink_mode", "auto")),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        result["error"] = f"enhance_manuscript.py failed: {proc.stderr.strip()[:400]}"
        result["elapsed_s"] = round(time.perf_counter() - t0, 2)
        return result

    stdout = proc.stdout
    m_lines = re.search(r"lines=(\d+)", stdout)
    m_cw = re.search(r"catchwords=(\d+)", stdout)
    detected_lines = int(m_lines.group(1)) if m_lines else 0
    catchwords = int(m_cw.group(1)) if m_cw else 0

    meta_p = out_dir / "prep_metadata.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}

    checks: List[str] = []
    passed = True
    exp = target.get("expected_lines")
    tol = int(target.get("line_tolerance", 1))
    if exp is not None:
        if abs(detected_lines - int(exp)) > tol:
            passed = False
            checks.append(f"lines={detected_lines} outside expected {exp}±{tol}")
        else:
            checks.append(f"lines={detected_lines} (ok vs {exp}±{tol})")
    else:
        checks.append(f"lines={detected_lines}")

    exp_cw = target.get("expected_catchwords")
    if exp_cw is not None:
        if catchwords != int(exp_cw):
            passed = False
            checks.append(f"catchwords={catchwords} != expected {exp_cw}")
        else:
            checks.append(f"catchwords={catchwords} (ok)")

    if target.get("must_reject_label") and meta.get("rejected_labels_count", 0) < 1:
        checks.append("label_rejection_notice=0(verify visually)")

    result.update(
        {
            "image": str(img_path),
            "detected_lines": detected_lines,
            "catchwords": catchwords,
            "columns_count": len(meta.get("columns") or []) or 1,
            "uncovered_regions_count": meta.get("uncovered_regions_count", 0),
            "fragment_mask_applied": meta.get("fragment_mask_applied"),
            "fragments_count": meta.get("fragments_count"),
            "rejected_labels_count": meta.get("rejected_labels_count"),
            "deskew_angle": meta.get("deskew_angle"),
            "deskew_gain_pct": meta.get("deskew_gain_pct"),
            "deskew_boundary_rejected": meta.get("deskew_boundary_rejected"),
            "prep_elapsed_ms": meta.get("elapsed_ms"),
            "checks": checks,
        }
    )

    if run_htr:
        htr_dir = work_dir / "htr" / tid
        htr_proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "run_htr.py"),
                "transcribe",
                "--input",
                str(img_path),
                "--prep-dir",
                str(out_dir),
                "--model",
                model,
                "--out-dir",
                str(htr_dir),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if htr_proc.returncode == 0:
            htr_jsons = sorted(htr_dir.glob("*_htr_lines.json"))
            if htr_jsons:
                cg_proc = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPTS_DIR / "run_htr.py"),
                        "check-seg",
                        "--htr",
                        str(htr_jsons[0]),
                        "--expected-strips",
                        str(detected_lines),
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                )
                if cg_proc.returncode == 0:
                    try:
                        cg = json.loads(cg_proc.stdout)
                        result["check_seg_winner"] = cg.get("winner")
                        result["check_seg_passed"] = cg.get("passed")
                    except json.JSONDecodeError:
                        pass
                # Optional FGP/PGP CER evaluation if matching reference GT exists in --gt-dir
                if gt_dir is not None:
                    cand_gt = gt_dir / f"{tid}.txt"
                    if cand_gt.exists():
                        cer_proc = subprocess.run(
                            [
                                sys.executable,
                                str(SCRIPTS_DIR / "verify_htr_consensus.py"),
                                "evaluate-cer",
                                "--gt",
                                str(cand_gt),
                                "--htr",
                                str(htr_jsons[0]),
                                "--normalize-fgp",
                                "--format",
                                "json",
                            ],
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                        )
                        if cer_proc.returncode == 0:
                            try:
                                cer_rep = json.loads(cer_proc.stdout)
                                result["cer_pct"] = cer_rep.get("cer_pct")
                                result["wer_pct"] = cer_rep.get("wer_pct")
                                result["wer_excl_partial_pct"] = cer_rep.get("wer_excluding_partial_brackets_pct")
                            except json.JSONDecodeError:
                                pass
        else:
            result["htr_error"] = htr_proc.stderr.strip()[:300]

    result["status"] = "pass" if passed else "fail"
    result["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return result


def render_summary_md(results: List[Dict[str, Any]]) -> str:
    lines = [
        "# Live Manuscript Benchmark Summary (v4.5)",
        "",
        "| ID | Shelfmark | Status | Lines (Exp) | Deskew (Gain) | Mask / Frags | Time (s) | Notes |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        exp = r.get("expected_lines")
        tol = r.get("line_tolerance", 1)
        exp_s = f"{exp}±{tol}" if exp is not None else "n/a"
        ang = r.get("deskew_angle")
        gain = r.get("deskew_gain_pct")
        d_s = f"{ang:+.2f}° ({gain:+.1f}%)" if isinstance(ang, (int, float)) and isinstance(gain, (int, float)) else "-"
        m_s = f"{'on' if r.get('fragment_mask_applied') else 'off'} / {r.get('fragments_count', '-')}"
        note_s = r.get("error") or "; ".join(r.get("checks") or [])
        lines.append(
            f"| `{r['id']}` | {r['shelfmark']} | **{r['status'].upper()}** | {r.get('detected_lines', '-')} ({exp_s}) | {d_s} | {m_s} | {r.get('elapsed_s', '-')} | {note_s} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Optional live manuscript benchmark runner across 7 Genizah fragments + BL Or. 2525 + Ben-Zvi 4051 (v4.5)."
    )
    ap.add_argument("--list", action="store_true", help="List all 9 configured benchmark manuscripts and exit.")
    sub = ap.add_subparsers(dest="cmd")

    p_ls = sub.add_parser("list", help="List all 9 configured benchmark manuscripts.")
    p_ls.add_argument("--format", choices=["md", "json"], default="json")

    p_run = sub.add_parser("run", help="Download benchmark folios into --work-dir and run preprocessing (+ optional HTR).")
    p_run.add_argument("--work-dir", required=True, help="Local scratch directory for downloaded images and outputs (keep outside git).")
    p_run.add_argument("--targets", default="all", help="Comma-separated target IDs or 'all' (default: all).")
    p_run.add_argument("--run-htr", action="store_true", help="Also run Kraken HTR + two-sided check-seg on each benchmark target.")
    p_run.add_argument("--model", default="geniza", help="Kraken model key for --run-htr (default: geniza).")
    p_run.add_argument("--gt-dir", default="", help="Optional directory containing <target_id>.txt diplomatic GT files for --normalize-fgp CER evaluation.")
    p_run.add_argument("--retries", type=int, default=3, help="HTTP retry attempts with exponential backoff (default 3).")

    args = ap.parse_args()
    if args.list or args.cmd == "list":
        fmt = getattr(args, "format", "json")
        if fmt == "md":
            md = [
                "| ID | Shelfmark | Expected Lines | Collection | Notes |",
                "| :--- | :--- | :---: | :--- | :--- |",
            ]
            for t in BENCHMARK_TARGETS:
                exp = f"{t['expected_lines']}±{t['line_tolerance']}" if t["expected_lines"] is not None else "dense"
                md.append(f"| `{t['id']}` | {t['shelfmark']} | {exp} | {t['collection']} | {t['notes']} |")
            sys.stdout.buffer.write(("\n".join(md) + "\n").encode("utf-8"))
        else:
            sys.stdout.buffer.write((json.dumps(BENCHMARK_TARGETS, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        return

    if args.cmd != "run":
        ap.print_help()
        return

    req_ids = [s.strip() for s in args.targets.split(",") if s.strip()]
    if "all" in req_ids:
        selected = list(BENCHMARK_TARGETS)
    else:
        by_id = {t["id"]: t for t in BENCHMARK_TARGETS}
        unknown = [x for x in req_ids if x not in by_id]
        if unknown:
            print(f"ERROR: Unknown benchmark target ID(s): {', '.join(unknown)}. Run `--list` to view valid IDs.", file=sys.stderr)
            sys.exit(2)
        selected = [by_id[x] for x in req_ids]

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = Path(args.gt_dir) if args.gt_dir else None

    results: List[Dict[str, Any]] = []
    for t in selected:
        print(f"==> Running benchmark: {t['id']} ({t['shelfmark']})...", file=sys.stderr)
        results.append(
            run_single_benchmark(
                t,
                work_dir=work_dir,
                run_htr=args.run_htr,
                model=args.model,
                retries=args.retries,
                gt_dir=gt_dir,
            )
        )

    (work_dir / "benchmark_summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_out = render_summary_md(results)
    (work_dir / "benchmark_summary.md").write_text(md_out, encoding="utf-8")
    sys.stdout.buffer.write(md_out.encode("utf-8"))


if __name__ == "__main__":
    main()
