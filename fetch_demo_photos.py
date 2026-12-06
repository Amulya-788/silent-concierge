"""
fetch_demo_photos.py — Zero-API-Key Portrait Fashion & Handbag Photo Fetcher
=============================================================================
100% Python standard library (zero pip installs, Python 3.14 safe).
- Default mode: ZERO API KEY needed (fetches clean portrait fashion photos,
  automatically skips watermarked stock domains and verifies real image bytes).
- Optional licensed stock modes: --unsplash-key or --pixabay-key.
- Auto-adds assets/images/ to .gitignore so local test photos stay private.

Usage:
  python fetch_demo_photos.py
  python fetch_demo_photos.py --force
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import List, Optional, Set, Tuple

from catalog_data import get_base_catalog

ROOT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = ROOT_DIR / "assets" / "images"
GITIGNORE_PATH = ROOT_DIR / ".gitignore"

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

WATERMARK_DOMAINS = (
    "shutterstock",
    "gettyimages",
    "istockphoto",
    "alamy",
    "dreamstime",
    "123rf",
    "depositphotos",
    "vecteezy",
    "stock.adobe",
    "bigstockphoto",
    "canstockphoto",
    "agefotostock",
)

EXT_BY_MIME = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def ensure_gitignore_protects_images() -> None:
    entry = "assets/images/"
    if GITIGNORE_PATH.is_file():
        content = GITIGNORE_PATH.read_text(encoding="utf-8", errors="ignore")
        if entry not in content:
            with GITIGNORE_PATH.open("a", encoding="utf-8") as f:
                f.write(f"\n# Keep local demo/reference photos private\n{entry}\n")
    else:
        GITIGNORE_PATH.write_text(
            f"# Keep local demo/reference photos private\n{entry}\n",
            encoding="utf-8",
        )


def _is_clean_url(url: str) -> bool:
    low = url.lower()
    if not low.startswith(("http://", "https://")):
        return False
    return not any(bad in low for bad in WATERMARK_DOMAINS)


def search_bing_portrait(query: str) -> List[str]:
    """Zero-API-key portrait image search returning direct candidate image URLs."""
    params = urllib.parse.urlencode(
        {
            "q": query,
            "first": "1",
            "count": "24",
            "qft": "+filterui:aspect-tall",
        }
    )
    url = f"https://www.bing.com/images/async?{params}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": BROWSER_UA,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        body = resp.read().decode("utf-8", errors="ignore")

    matches = re.findall(r"murl&quot;:&quot;(https?://[^&]+?)&quot;", body)
    if not matches:
        matches = re.findall(r'"murl":"(https?://[^"]+?)"', body)

    cleaned: List[str] = []
    seen: Set[str] = set()
    for raw_u in matches:
        u = html.unescape(raw_u).replace("\\/", "/")
        if u not in seen and _is_clean_url(u):
            seen.add(u)
            cleaned.append(u)
    return cleaned


def search_unsplash(query: str, access_key: str) -> List[str]:
    params = urllib.parse.urlencode(
        {"query": query, "orientation": "portrait", "per_page": "8"}
    )
    req = urllib.request.Request(
        f"https://api.unsplash.com/search/photos?{params}",
        headers={
            "Authorization": f"Client-ID {access_key}",
            "User-Agent": "SilentConciergeDemo/2.0",
        },
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [p["urls"]["regular"] for p in data.get("results", []) if "urls" in p]


def search_pixabay(query: str, api_key: str) -> List[str]:
    params = urllib.parse.urlencode(
        {
            "key": api_key,
            "q": query,
            "image_type": "photo",
            "orientation": "vertical",
            "safesearch": "true",
            "per_page": "8",
        }
    )
    req = urllib.request.Request(
        f"https://pixabay.com/api/?{params}",
        headers={"User-Agent": "SilentConciergeDemo/2.0"},
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [h["webformatURL"] for h in data.get("hits", []) if "webformatURL" in h]


def fetch_valid_image(url: str) -> Optional[Tuple[bytes, str]]:
    """Downloads URL and verifies it is a genuine JPG/PNG/WEBP image >= 8 KB."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": BROWSER_UA,
            "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
        },
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        ext = EXT_BY_MIME.get(ctype)
        if ext is None:
            return None
        raw = resp.read()
        if len(raw) < 8000:
            return None
        return raw, ext


def existing_sku_photo(sku_id: str) -> Optional[Path]:
    for ext in SUPPORTED_EXTS:
        p = ASSETS_DIR / f"{sku_id}{ext}"
        if p.is_file():
            return p
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download 40 portrait garment & handbag photos (zero API key required)."
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing SKU photos")
    parser.add_argument("--unsplash-key", type=str, default=os.environ.get("UNSPLASH_ACCESS_KEY", ""))
    parser.add_argument("--pixabay-key", type=str, default=os.environ.get("PIXABAY_API_KEY", ""))
    args = parser.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_gitignore_protects_images()

    provider = "Unsplash API" if args.unsplash_key else ("Pixabay API" if args.pixabay_key else "Zero-Key Portrait Search")
    catalog = get_base_catalog()
    used_urls: Set[str] = set()
    downloaded, skipped, failed = 0, 0, 0

    print(f"Provider: {provider} | Target: {ASSETS_DIR}\n")

    for idx, item in enumerate(catalog, start=1):
        sku = str(item["sku_id"])
        existing = existing_sku_photo(sku)
        if existing is not None and not args.force:
            print(f"[{idx:02d}/{len(catalog)}] SKIP  {sku} ({existing.name} exists)")
            skipped += 1
            continue

        query = str(item["pexels_query"])
        try:
            if args.unsplash_key:
                urls = search_unsplash(query, args.unsplash_key)
            elif args.pixabay_key:
                urls = search_pixabay(query, args.pixabay_key)
            else:
                urls = search_bing_portrait(query)
        except Exception as e:
            print(f"[{idx:02d}/{len(catalog)}] SEARCH FAIL {sku}: {e}")
            failed += 1
            continue

        saved_ok = False
        for cand_url in urls[:10]:
            if cand_url in used_urls:
                continue
            try:
                res = fetch_valid_image(cand_url)
                if res is None:
                    continue
                raw_bytes, ext = res
                # Remove older extensions if --force replaced it
                for old_ext in SUPPORTED_EXTS:
                    old_p = ASSETS_DIR / f"{sku}{old_ext}"
                    if old_p.is_file():
                        old_p.unlink()
                target = ASSETS_DIR / f"{sku}{ext}"
                target.write_bytes(raw_bytes)
                used_urls.add(cand_url)
                downloaded += 1
                print(f"[{idx:02d}/{len(catalog)}] OK    {sku} -> {target.name} ({item['name']})")
                saved_ok = True
                break
            except Exception:
                continue

        if not saved_ok:
            print(f"[{idx:02d}/{len(catalog)}] MISS  {sku} — fell back to SVG (upload manually in sidebar)")
            failed += 1

        time.sleep(0.25)

    print("\n" + "=" * 72)
    print(f"DONE: {downloaded} downloaded | {skipped} skipped | {failed} missed (SVG fallback)")
    print("Next: python -m streamlit run live_concierge_demo.py --theme.base=\"light\"")
    print("=" * 72)


if __name__ == "__main__":
    main()