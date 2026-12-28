#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Full-Resolution IIIF v2/v3 & OPenn (British Library / Penn / Genizah) Manuscript Fetcher (v3.5).
Pure Python 3 stdlib — zero external dependencies.

Key v3.5 upgrades:
  1. Native OPenn (`openn.library.upenn.edu`) support: parses OPenn TEI XML (`*_TEI.xml`)
     and directory pages (covering all British Library Hebrew/Karaite manuscripts, CAJS
     Genizah, JTS, etc.), automatically selecting full-resolution `master/` scans
     (typically 4500x6000px) instead of downscaled `web/` previews (~1358px).
  2. Automatic OPenn web-URL upgrader: if passed a `data/web/..._web.jpg` URL, warns
     loudly and resolves the corresponding `data/master/` full-res URL.
  3. Full-resolution IIIF default (`--width full`): downloads `/full/full/0/default.jpg`
     (or `/full/max/0/default.jpg`) by default instead of downscaled thumbnails.
  4. Built-in Low-Resolution Guard (`< 2500px`): inspects JPEG, PNG, and TIFF headers in
     pure Python stdlib and warns prominently whenever a downloaded folio is < 2500px.

Usage:
    python3 fetch_iiif.py inspect --manifest "https://openn.library.upenn.edu/Data/0023/bl_or_2524/data/bl_or_2524_TEI.xml"
    python3 fetch_iiif.py download --manifest "<IIIF_OR_OPENN_URL>" --out-dir folios/ --pages 1-5
    python3 fetch_iiif.py check-res --image folio_01.jpg
"""

import argparse
import http.client
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

USER_AGENT = "academic-hebrew-scholar/3.5 (IIIF-OPenn-FullRes-Fetcher)"
MIN_RECOMMENDED_PX = 2500


def is_safe_https_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "https":
        return False
    host = (parsed.hostname or "").lower()
    if not host or host in ("localhost", "0.0.0.0", "::1") or host.endswith((".local", ".internal")):
        return False
    if re.match(r"^(127\.|10\.|192\.168\.|169\.254\.|172\.(1[6-9]|2\d|3[01])\.)", host):
        return False
    return True


def is_openn_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url.strip()).hostname or "").lower()
    return host == "openn.library.upenn.edu" or host.endswith(".openn.library.upenn.edu")


def default_referer_for_url(url: str) -> Optional[str]:
    """
    Returns required institutional HTTP Referer header for hosts that enforce it
    (notably National Library of Israel / Ktiv `nli.org.il` IIIF endpoints).
    """
    host = (urllib.parse.urlparse(url.strip()).hostname or "").lower()
    if host == "nli.org.il" or host.endswith(".nli.org.il"):
        return "https://www.nli.org.il/"
    return None


def build_request_headers(url: str, referer: str = "") -> Dict[str, str]:
    headers: Dict[str, str] = {"User-Agent": USER_AGENT, "Connection": "close"}
    eff_ref = referer.strip() if referer and referer.strip() else (default_referer_for_url(url) or "")
    if eff_ref:
        headers["Referer"] = eff_ref
    return headers


def upgrade_openn_web_url_to_master(url: str) -> Tuple[str, bool]:
    """
    Upgrades an OPenn downscaled web preview URL (e.g. `.../data/web/0001_0001_web.jpg`)
    to its full-resolution archival master URL (`.../data/master/0001_0001.tif`).
    Returns (url, was_upgraded).
    """
    if not is_openn_url(url):
        return url, False
    m = re.match(r"^(https://openn\.library\.upenn\.edu/.*?)/web/([^/]+?)_web\.(?:jpg|jpeg|png)$", url, re.IGNORECASE)
    if m:
        return f"{m.group(1)}/master/{m.group(2)}.tif", True
    m2 = re.match(r"^(https://openn\.library\.upenn\.edu/.*?)/thumb/([^/]+?)_thumb\.(?:jpg|jpeg|png)$", url, re.IGNORECASE)
    if m2:
        return f"{m2.group(1)}/master/{m2.group(2)}.tif", True
    return url, False


def _parse_px(raw: Optional[str]) -> int:
    if not raw:
        return 0
    m = re.search(r"(\d+)", str(raw))
    return int(m.group(1)) if m else 0


def parse_openn_tei_xml(xml_text: str, tei_url: str, prefer_master: bool = True) -> Dict[str, Any]:
    """
    Parses an OPenn TEI XML manifest (`*_TEI.xml`) and extracts every folio surface with
    both `master` (full-res ~4500-6000px TIFF) and `web` (~1358px JPEG) image URLs + dimensions.
    """
    root = ET.fromstring(xml_text)
    ns_uri = root.tag.split("}")[0].strip("{") if "}" in root.tag else ""
    ns = {"t": ns_uri} if ns_uri else {}
    q = (lambda tag: f"t:{tag}") if ns else (lambda tag: tag)

    title_el = root.find(f".//{q('titleStmt')}/{q('title')}", ns)
    title = "".join(title_el.itertext()).strip() if title_el is not None else "OPenn Manuscript"
    base_dir = tei_url.rsplit("/", 1)[0] + "/"

    canvases: List[Dict[str, Any]] = []
    for idx, surf in enumerate(root.findall(f".//{q('surface')}", ns), start=1):
        label = surf.attrib.get("n") or surf.attrib.get("{http://www.w3.org/XML/1998/namespace}id") or f"folio_{idx:03d}"
        master_url = ""
        master_w = master_h = 0
        web_url = ""
        web_w = web_h = 0
        for gr in surf.findall(f"./{q('graphic')}", ns):
            rel = (gr.attrib.get("url") or "").strip()
            if not rel:
                continue
            full = urllib.parse.urljoin(base_dir, rel)
            w = _parse_px(gr.attrib.get("width"))
            h = _parse_px(gr.attrib.get("height"))
            if "master/" in rel.lower() or rel.lower().endswith((".tif", ".tiff")):
                master_url, master_w, master_h = full, w, h
            elif "web/" in rel.lower() or "_web." in rel.lower():
                web_url, web_w, web_h = full, w, h
            elif not web_url:
                web_url, web_w, web_h = full, w, h

        chosen_url = (master_url if (prefer_master and master_url) else (web_url or master_url))
        chosen_w = master_w if chosen_url == master_url else web_w
        chosen_h = master_h if chosen_url == master_url else web_h
        if chosen_url:
            canvases.append(
                {
                    "index": idx,
                    "label": str(label).strip(),
                    "image_url": chosen_url,
                    "master_url": master_url,
                    "web_url": web_url,
                    "width": chosen_w,
                    "height": chosen_h,
                    "tier": "master" if chosen_url == master_url else "web",
                }
            )
    return {
        "source": "openn-tei",
        "title": title,
        "total_pages": len(canvases),
        "canvases": canvases,
    }


def _extract_label(val: Any) -> str:
    if not val:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, list) and val:
        return _extract_label(val[0])
    if isinstance(val, dict):
        if isinstance(val.get("@value"), str):
            return val["@value"]
        for lang in ("he", "en", "none"):
            if isinstance(val.get(lang), list) and val[lang]:
                return str(val[lang][0])
        for v in val.values():
            if isinstance(v, list) and v:
                return str(v[0])
    return ""


def parse_iiif_manifest(manifest: Dict[str, Any], width: str = "full") -> Dict[str, Any]:
    """Parses IIIF Presentation API v2 or v3 manifest, requesting full resolution by default."""
    size_seg = "full" if width in ("full", "max", "") else f"{width},"
    canvases: List[Dict[str, Any]] = []

    if isinstance(manifest.get("sequences"), list) and manifest["sequences"]:
        raw_canvases = manifest["sequences"][0].get("canvases") or []
        for i, cv in enumerate(raw_canvases, start=1):
            imgs = cv.get("images") or []
            res = (imgs[0].get("resource") if imgs else {}) or {}
            svc = res.get("service") or {}
            if isinstance(svc, list):
                svc = svc[0] if svc else {}
            svc_id = str(svc.get("@id") or svc.get("id") or "")
            img_url = f"{svc_id.rstrip('/')}/full/{size_seg}/0/default.jpg" if svc_id else str(res.get("@id") or res.get("id") or "")
            if img_url:
                canvases.append(
                    {
                        "index": i,
                        "label": _extract_label(cv.get("label")) or f"folio_{i:03d}",
                        "image_url": img_url,
                        "width": int(cv.get("width") or res.get("width") or 0),
                        "height": int(cv.get("height") or res.get("height") or 0),
                        "tier": "full" if size_seg == "full" else f"w{width}",
                    }
                )
    elif isinstance(manifest.get("items"), list):
        for i, cv in enumerate(manifest["items"], start=1):
            pages = cv.get("items") or []
            annos = (pages[0].get("items") if pages else []) or []
            body = annos[0].get("body") if annos else {}
            if isinstance(body, list):
                body = body[0] if body else {}
            svc = body.get("service") if isinstance(body, dict) else {}
            if isinstance(svc, list):
                svc = svc[0] if svc else {}
            svc_id = str((svc or {}).get("id") or (svc or {}).get("@id") or "")
            v3_size = "max" if size_seg == "full" else size_seg
            img_url = f"{svc_id.rstrip('/')}/full/{v3_size}/0/default.jpg" if svc_id else str((body or {}).get("id") or "")
            if img_url:
                canvases.append(
                    {
                        "index": i,
                        "label": _extract_label(cv.get("label")) or f"folio_{i:03d}",
                        "image_url": img_url,
                        "width": int(cv.get("width") or (body or {}).get("width") or 0),
                        "height": int(cv.get("height") or (body or {}).get("height") or 0),
                        "tier": "full" if size_seg == "full" else f"w{width}",
                    }
                )
    return {
        "source": "iiif",
        "title": _extract_label(manifest.get("label")) or "IIIF Manuscript",
        "total_pages": len(canvases),
        "canvases": canvases,
    }


def inspect_image_dimensions(path: Path) -> Tuple[int, int]:
    """
    Pure-Python stdlib image dimension reader for PNG, JPEG, and TIFF files.
    Enables `< 2500px` resolution checks even in minimal containers without Pillow.
    """
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            return im.width, im.height
    except Exception:
        pass

    data = path.read_bytes()
    # PNG: signature + IHDR
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h)
    # JPEG: walk SOI -> SOFn markers
    if len(data) >= 4 and data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                h, w = struct.unpack(">HH", data[i + 5 : i + 9])
                return int(w), int(h)
            if i + 4 >= len(data):
                break
            seg_len = struct.unpack(">H", data[i + 2 : i + 4])[0]
            if seg_len < 2:
                break
            i += 2 + seg_len
    # TIFF: little-endian (II) or big-endian (MM) first IFD tags 256 (ImageWidth) & 257 (ImageLength)
    if len(data) >= 16 and data[:4] in (b"II*\x00", b"MM\x00*"):
        endian = "<" if data[:2] == b"II" else ">"
        ifd_off = struct.unpack(endian + "I", data[4:8])[0]
        if ifd_off + 2 < len(data):
            num_entries = struct.unpack(endian + "H", data[ifd_off : ifd_off + 2])[0]
            w = h = 0
            for e in range(num_entries):
                pos = ifd_off + 2 + e * 12
                if pos + 12 > len(data):
                    break
                tag, typ, _cnt = struct.unpack(endian + "HHI", data[pos : pos + 8])
                if tag in (256, 257):
                    val = struct.unpack(endian + ("H" if typ == 3 else "I"), data[pos + 8 : pos + (10 if typ == 3 else 12)])[0]
                    if tag == 256:
                        w = int(val)
                    else:
                        h = int(val)
            if w and h:
                return w, h
    return 0, 0


def check_resolution_warning(path: Path, min_px: int = MIN_RECOMMENDED_PX) -> Optional[str]:
    w, h = inspect_image_dimensions(path)
    if max(w, h) > 0 and max(w, h) < min_px:
        return (
            f"WARNING [LOW-RES]: {path.name} is {w}x{h}px (< {min_px}px). "
            "Use OPenn `master/` or IIIF `full/full` for sharp strokes on feathered paper manuscripts!"
        )
    return None


def parse_page_range(spec: str, total: int) -> List[int]:
    if not spec or spec.strip().lower() == "all":
        return list(range(1, total + 1))
    pages: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            pages.extend(range(max(1, int(a)), min(total, int(b)) + 1))
        elif part.isdigit():
            p = int(part)
            if 1 <= p <= total:
                pages.append(p)
    return sorted(set(pages))


def _urlopen_with_retry(
    url: str,
    timeout: int = 120,
    retries: int = 3,
    backoff_base: float = 1.5,
    referer: str = "",
) -> bytes:
    """Fetches a safe HTTPS URL with automatic retries, exponential backoff & institutional Referer."""
    if not is_safe_https_url(url):
        raise ValueError(f"Blocked non-HTTPS or private URL: {url}")
    last_err: Optional[Exception] = None
    attempts = max(1, retries + 1)
    headers = build_request_headers(url, referer=referer)
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            # Retry only on transient rate-limit / server errors (429, 5xx)
            if e.code not in (429, 500, 502, 503, 504) or attempt == attempts:
                raise
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as e:
            last_err = e
            if attempt == attempts:
                raise
        delay = backoff_base * (2 ** (attempt - 1))
        print(
            f"NOTICE [RETRY {attempt}/{retries}]: transient network error fetching {url} ({last_err}); retrying in {delay:.1f}s...",
            file=sys.stderr,
        )
        time.sleep(delay)
    raise RuntimeError(f"Failed to fetch {url}: {last_err}")


def _fetch_text(url: str, timeout: int = 30, retries: int = 3, referer: str = "") -> str:
    return _urlopen_with_retry(url, timeout=timeout, retries=retries, referer=referer).decode("utf-8", errors="replace")


def inspect_source(
    url: str,
    width: str = "full",
    prefer_master: bool = True,
    retries: int = 3,
    referer: str = "",
) -> Dict[str, Any]:
    upgraded_url, was_web = upgrade_openn_web_url_to_master(url)
    if was_web:
        print(
            f"NOTICE [OPenn]: Upgraded low-res `web/` URL to archival `master/` URL:\n  {upgraded_url}",
            file=sys.stderr,
        )
        return {
            "source": "openn-direct-master",
            "title": Path(urllib.parse.urlparse(upgraded_url).path).stem,
            "total_pages": 1,
            "canvases": [{"index": 1, "label": "folio_001", "image_url": upgraded_url, "width": 0, "height": 0, "tier": "master"}],
        }

    if is_openn_url(url):
        if url.lower().endswith(".xml"):
            return parse_openn_tei_xml(_fetch_text(url, retries=retries, referer=referer), url, prefer_master=prefer_master)
        # OPenn manuscript directory page -> locate *_TEI.xml automatically
        html = _fetch_text(url, retries=retries, referer=referer)
        m = re.search(r'href="([^"]*_TEI\.xml)"', html, re.IGNORECASE)
        if m:
            tei_url = urllib.parse.urljoin(url if url.endswith("/") else url + "/", m.group(1))
            return parse_openn_tei_xml(_fetch_text(tei_url, retries=retries, referer=referer), tei_url, prefer_master=prefer_master)
        # Fallback: direct data/ subpage
        data_url = urllib.parse.urljoin(url if url.endswith("/") else url + "/", "data/")
        html2 = _fetch_text(data_url, retries=retries, referer=referer)
        m2 = re.search(r'href="([^"]*_TEI\.xml)"', html2, re.IGNORECASE)
        if m2:
            tei_url = urllib.parse.urljoin(data_url, m2.group(1))
            return parse_openn_tei_xml(_fetch_text(tei_url, retries=retries, referer=referer), tei_url, prefer_master=prefer_master)
        raise RuntimeError(f"Could not locate OPenn *_TEI.xml manifest under {url}")

    manifest = json.loads(_fetch_text(url, retries=retries, referer=referer))
    return parse_iiif_manifest(manifest, width=width)


def _download_one(item: Tuple[Dict[str, Any], Path, int, str]) -> str:
    cv, out_dir, retries, referer = item
    url = cv["image_url"]
    if not is_safe_https_url(url):
        raise ValueError(f"Blocked unsafe image URL: {url}")
    ext = ".tif" if url.lower().endswith((".tif", ".tiff")) else ".jpg"
    safe_lbl = re.sub(r"[^0-9A-Za-z_\-]+", "_", cv["label"]).strip("_") or f"p{cv['index']:03d}"
    dest = out_dir / f"{cv['index']:03d}_{safe_lbl}{ext}"
    tmp_part = out_dir / f".{dest.name}.part"
    raw = _urlopen_with_retry(url, timeout=120, retries=retries, referer=referer)
    tmp_part.write_bytes(raw)
    tmp_part.replace(dest)
    w, h = inspect_image_dimensions(dest)
    warn = check_resolution_warning(dest)
    if warn:
        print(warn, file=sys.stderr)
    return f"Saved {dest.name} ({w}x{h}px, tier={cv.get('tier', 'full')})"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Full-Resolution IIIF v2/v3 & OPenn (BL/Penn/Genizah/NLI) Manuscript Fetcher (v4.5)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect an IIIF manifest or OPenn manuscript/TEI URL.")
    p_ins.add_argument("--manifest", "--url", dest="manifest", required=True, help="HTTPS IIIF manifest URL or OPenn manuscript/TEI URL.")
    p_ins.add_argument("--width", default="full", help="IIIF width ('full' default for max accuracy, or integer px).")
    p_ins.add_argument("--web-preview", action="store_true", help="For OPenn, inspect web/ preview instead of master/ (NOT recommended).")
    p_ins.add_argument("--retries", type=int, default=3, help="Retry attempts on transient connection resets (default 3).")
    p_ins.add_argument("--referer", default="", help="Optional HTTP Referer header (auto-set to https://www.nli.org.il/ for nli.org.il URLs).")

    p_dl = sub.add_parser("download", help="Download full-resolution manuscript folios with automatic retries from IIIF or OPenn.")
    p_dl.add_argument("--manifest", "--url", dest="manifest", required=True, help="HTTPS IIIF manifest URL or OPenn manuscript/TEI URL.")
    p_dl.add_argument("--out-dir", required=True, help="Output directory for downloaded folios.")
    p_dl.add_argument("--pages", default="1-5", help="Page range (e.g. '1-5', '1,3,12-15', or 'all').")
    p_dl.add_argument("--width", default="full", help="IIIF target width (default 'full' — never downscale unless requested).")
    p_dl.add_argument("--web-preview", action="store_true", help="For OPenn, download web/ instead of full-res master/ (NOT recommended).")
    p_dl.add_argument("--jobs", type=int, default=0, help="Parallel download threads (default: 1 for OPenn large master TIFFs, 3 for IIIF).")
    p_dl.add_argument("--retries", type=int, default=3, help="Retry attempts with exponential backoff on connection reset (default 3).")
    p_dl.add_argument("--referer", default="", help="Optional HTTP Referer header (auto-set to https://www.nli.org.il/ for nli.org.il URLs).")

    p_chk = sub.add_parser("check-res", help="Check a local manuscript image against the 2500px minimum resolution guard.")
    p_chk.add_argument("--image", required=True, help="Path to local JPG/PNG/TIFF manuscript image.")

    args = ap.parse_args()
    if args.cmd == "check-res":
        p = Path(args.image)
        w, h = inspect_image_dimensions(p)
        warn = check_resolution_warning(p)
        print(f"{p.name}: {w}x{h}px ({'LOW-RES WARNING' if warn else 'OK >= 2500px'})")
        if warn:
            print(warn, file=sys.stderr)
        return

    info = inspect_source(
        args.manifest,
        width=args.width,
        prefer_master=not args.web_preview,
        retries=args.retries,
        referer=getattr(args, "referer", ""),
    )
    if args.cmd == "inspect":
        sys.stdout.buffer.write((json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected_idx = set(parse_page_range(args.pages, info["total_pages"]))
    referer = getattr(args, "referer", "")
    targets = [(cv, out_dir, args.retries, referer) for cv in info["canvases"] if cv["index"] in selected_idx]
    if not targets:
        print("ERROR: No matching pages found for the requested --pages range.", file=sys.stderr)
        sys.exit(1)

    # OPenn drops aggressive parallel connections on large 40-80MB master TIFFs -> default to 1 worker for OPenn, 3 for IIIF
    default_jobs = 1 if is_openn_url(args.manifest) else 3
    workers = max(1, min(6, args.jobs if args.jobs > 0 else default_jobs))
    if workers == 1:
        for item in targets:
            print(_download_one(item))
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for msg in ex.map(_download_one, targets):
                print(msg)


if __name__ == "__main__":
    main()
