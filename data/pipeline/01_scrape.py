"""
Step 01: Incremental Sketchfab Collection Scraper.

Fetches models from a Sketchfab collection URL, downloads thumbnails,
and merges into the existing sketchfab_collection.json.
Models already present (matched by thumbnail UID) are skipped.

Tokens are read from .env (SKETCHFAB_API_KEY).

Usage:
    python 01_scrape.py --url https://sketchfab.com/.../collections/furniture-xxx --max 50
"""
import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

DATA_DIR = Path(__file__).resolve().parent.parent
THUMBNAILS_DIR = DATA_DIR / "thumbnails"
DB_DIR = DATA_DIR / "db"
COLLECTION_FILE = DB_DIR / "sketchfab_collection.json"


def setup_dirs():
    THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)
    DB_DIR.mkdir(parents=True, exist_ok=True)


def extract_collection_uid(url: str) -> str:
    """
    Extract collection UID from various Sketchfab URL formats:
      - https://sketchfab.com/USER/collections/NAME-UID
      - https://skfb.ly/xxxxx (short link → follow redirect)
      - Direct UID string
    """
    # Already a raw UID (32 hex chars)
    if re.match(r"^[a-f0-9]{32}$", url.strip()):
        return url.strip()

    # Standard URL: last segment after hyphen or last path segment
    # e.g., https://sketchfab.com/alexwerndesign/collections/furniture-af21af0547c442729486f2a20257d8ee
    match = re.search(r"[/-]([a-f0-9]{32})(?:[/?#]|$)", url)
    if match:
        return match.group(1)

    # Try resolving short URL
    if "skfb.ly" in url:
        try:
            resp = requests.head(url, allow_redirects=True, timeout=10)
            return extract_collection_uid(resp.url)
        except Exception:
            pass

    raise ValueError(
        f"Cannot extract collection UID from URL: {url}\n"
        "Expected format: https://sketchfab.com/USER/collections/NAME-<32-char-hex-uid>"
    )


def pick_thumbnail(thumbnails_data: dict) -> dict | None:
    images = thumbnails_data.get("images", [])
    if not images:
        return None
    sorted_imgs = sorted(images, key=lambda x: x.get("width", 0), reverse=True)
    chosen = sorted_imgs[1] if len(sorted_imgs) >= 2 else sorted_imgs[0]
    return {
        "url": chosen.get("url", ""),
        "width": chosen.get("width", 0),
        "height": chosen.get("height", 0),
    }


def filter_model(raw: dict) -> dict:
    thumb_info = pick_thumbnail(raw.get("thumbnails", {}))
    return {
        "name": raw.get("name", ""),
        "description": raw.get("description", ""),
        "tags": [t["name"] for t in raw.get("tags", []) if isinstance(t, dict)],
        "categories": [c["name"] for c in raw.get("categories", []) if isinstance(c, dict)],
        "thumbnail": thumb_info,
        "viewer_url": raw.get("viewerUrl", ""),
        "thumbnail_local_path": None,
        "_uid": raw.get("uid", ""),
    }


def download_thumbnail(model: dict, uid: str) -> str | None:
    thumb = model.get("thumbnail")
    if not thumb or not thumb.get("url"):
        return None
    local_path = THUMBNAILS_DIR / f"{uid}.jpg"
    if local_path.exists():
        return str(local_path)
    try:
        resp = requests.get(thumb["url"], timeout=30)
        resp.raise_for_status()
        local_path.write_bytes(resp.content)
        return str(local_path)
    except Exception as e:
        print(f"  Warning: thumbnail download failed for {uid}: {e}")
        return None


def load_existing_collection() -> dict:
    if COLLECTION_FILE.exists():
        with open(COLLECTION_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"collection_name": "", "total_models": 0, "models": []}


def get_existing_uids(collection_data: dict) -> set[str]:
    uids = set()
    for m in collection_data.get("models", []):
        thumb = m.get("thumbnail_local_path")
        if thumb:
            uids.add(Path(thumb).stem)
    return uids


def scrape_new_models(
    collection_uid: str,
    headers: dict,
    existing_uids: set[str],
    max_new: int = 0,
) -> tuple[list[dict], int]:
    """
    Stream pages from Sketchfab API, skip known UIDs, and collect
    exactly `max_new` truly NEW models (or all if max_new=0).

    Returns: (new_models_list, skipped_count)
    """
    new_models = []
    skipped = 0
    api_url = f"https://api.sketchfab.com/v3/collections/{collection_uid}/models"
    params = {"count": 24}
    page = 0

    while api_url:
        page += 1
        resp = requests.get(api_url, headers=headers, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        print(f"  Page {page}: {len(results)} models fetched from API")

        for raw in results:
            uid = raw.get("uid", "")

            # Skip if already in DB
            if uid in existing_uids:
                skipped += 1
                continue

            # Process this new model
            model = filter_model(raw)
            thumb_path = download_thumbnail(model, uid)
            model["thumbnail_local_path"] = thumb_path
            del model["_uid"]

            new_models.append(model)
            existing_uids.add(uid)  # prevent duplicates within same run
            print(f"    + [{len(new_models)}{f'/{max_new}' if max_new else ''}] {model['name'][:50]}")

            # Check if we've reached the target
            if max_new > 0 and len(new_models) >= max_new:
                print(f"  Reached target of {max_new} new models.")
                return new_models, skipped

            time.sleep(0.3)

        # Move to next page
        api_url = data.get("next")
        params = {}
        if api_url:
            time.sleep(0.5)

    return new_models, skipped


def main(collection_url: str | None = None, max_models: int = 0) -> list[str]:
    """
    Args:
        collection_url: Sketchfab collection URL or UID
        max_models: Guarantee exactly this many NEW models added (0 = all available)
    Returns:
        List of new model UIDs added
    """
    setup_dirs()

    token = os.getenv("SKETCHFAB_API_KEY")
    if not token:
        print("ERROR: SKETCHFAB_API_KEY not found in .env")
        return []

    headers = {"Authorization": f"Token {token}"}

    if not collection_url:
        print("ERROR: No collection URL provided. Use --url")
        return []

    try:
        collection_uid = extract_collection_uid(collection_url)
    except ValueError as e:
        print(f"ERROR: {e}")
        return []

    print(f"[01_scrape] Collection UID: {collection_uid}")
    print(f"[01_scrape] Target: {max_models if max_models > 0 else 'ALL'} new models")

    # 1. Load existing data
    existing = load_existing_collection()
    existing_uids = get_existing_uids(existing)
    print(f"[01_scrape] Existing models in DB: {len(existing_uids)}")

    # 2. Stream pages and collect exactly max_models NEW models
    print(f"[01_scrape] Scraping...")
    new_models, skipped = scrape_new_models(
        collection_uid, headers, existing_uids, max_new=max_models
    )

    # 3. Merge into collection
    existing_models = existing.get("models", [])
    existing_models.extend(new_models)

    merged = {
        "collection_name": existing.get("collection_name", "Furniture"),
        "collection_url": collection_url,
        "total_models": len(existing_models),
        "scraped_at": datetime.now().isoformat(),
        "models": existing_models,
    }

    with open(COLLECTION_FILE, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    new_uids = []
    for m in new_models:
        thumb = m.get("thumbnail_local_path")
        if thumb:
            new_uids.append(Path(thumb).stem)

    print(f"[01_scrape] Result: +{len(new_models)} new, {skipped} skipped")
    print(f"[01_scrape] Total models in collection: {len(existing_models)}")

    return new_uids


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Incremental Sketchfab scraper")
    parser.add_argument("--url", type=str, required=True,
                        help="Sketchfab collection URL")
    parser.add_argument("--max", type=int, default=0,
                        help="Max number of NEW models to add (0 = all)")
    args = parser.parse_args()
    main(collection_url=args.url, max_models=args.max)
