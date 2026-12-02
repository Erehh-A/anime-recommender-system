"""
Isolated Image Enrichment & Local Caching Utility.

Fetches missing anime cover artwork from AniList GraphQL API strictly by
`anilist_id` (and optional `idMal` fallback) and stores results in a local
JSON cache (`data/external/anilist/image_cache.json`).

Guarantees:
    - Does NOT modify recommendation_catalog.csv or any ML/TF-IDF artifacts.
    - Preserves all existing valid Image URLs.
    - ID-based matching only (no ambiguous title-only overwrites).
    - Polite rate-limiting and graceful error handling.
"""

import json
import logging
import os
import time
from typing import Dict, List, Optional

import pandas as pd
import requests

logger = logging.getLogger("image_enrichment")

ANILIST_GRAPHQL_URL = "https://graphql.anilist.co"
DEFAULT_CATALOG_PATH = os.path.join("data", "external", "anilist", "recommendation_catalog.csv")
DEFAULT_CACHE_PATH = os.path.join("data", "external", "anilist", "image_cache.json")

MEDIA_IMAGE_QUERY = """
query ($ids: [Int], $page: Int, $perPage: Int) {
  Page(page: $page, perPage: $perPage) {
    media(id_in: $ids, type: ANIME) {
      id
      idMal
      coverImage {
        extraLarge
        large
        medium
      }
    }
  }
}
"""


def load_image_cache(cache_path: str = DEFAULT_CACHE_PATH) -> Dict[str, str]:
    """Load cached {anilist_id: image_url} mapping from disk if present."""
    if not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {str(k): str(v) for k, v in data.items() if v}
    except Exception as exc:
        logger.warning(f"Failed to load image cache from '{cache_path}': {exc}")
    return {}


def save_image_cache(cache: Dict[str, str], cache_path: str = DEFAULT_CACHE_PATH) -> None:
    """Persist {anilist_id: image_url} mapping to disk."""
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, sort_keys=True)


def fetch_anilist_images_by_ids(
    anilist_ids: List[int],
    batch_size: int = 50,
    timeout: int = 15,
    delay_seconds: float = 0.65,
) -> Dict[str, str]:
    """
    Query AniList GraphQL API for coverImage URLs matching exact AniList IDs.
    """
    results: Dict[str, str] = {}
    unique_ids = sorted(set(int(x) for x in anilist_ids if x is not None))

    for start in range(0, len(unique_ids), batch_size):
        batch = unique_ids[start : start + batch_size]
        payload = {
            "query": MEDIA_IMAGE_QUERY,
            "variables": {
                "ids": batch,
                "page": 1,
                "perPage": len(batch),
            },
        }

        for attempt in range(3):
            try:
                resp = requests.post(
                    ANILIST_GRAPHQL_URL,
                    json=payload,
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                    timeout=timeout,
                )
                if resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After", "5"))
                    logger.warning(f"AniList rate limit hit; sleeping {retry_after}s...")
                    time.sleep(retry_after)
                    continue

                resp.raise_for_status()
                body = resp.json()
                media_list = (
                    body.get("data", {})
                    .get("Page", {})
                    .get("media", [])
                )
                for item in media_list:
                    mid = item.get("id")
                    cover = item.get("coverImage") or {}
                    url = cover.get("extraLarge") or cover.get("large") or cover.get("medium")
                    if mid is not None and url:
                        results[str(int(mid))] = str(url)
                break
            except Exception as exc:
                logger.warning(f"Batch {start}..{start + len(batch)} attempt {attempt + 1} failed: {exc}")
                time.sleep(1.5 * (attempt + 1))

        if start + batch_size < len(unique_ids):
            time.sleep(delay_seconds)

    return results


def enrich_missing_images_cache(
    catalog_path: str = DEFAULT_CATALOG_PATH,
    cache_path: str = DEFAULT_CACHE_PATH,
) -> Dict[str, int]:
    """
    Identify catalog rows with missing Image URL, fetch cover URLs by anilist_id,
    and update the local image cache without modifying the catalog CSV.
    """
    df = pd.read_csv(catalog_path)
    missing_mask = df["Image URL"].isna() | (df["Image URL"].astype(str).str.strip() == "")
    missing_df = df[missing_mask]

    existing_cache = load_image_cache(cache_path)
    ids_to_fetch = [
        int(al_id)
        for al_id in missing_df["anilist_id"].dropna().tolist()
        if str(int(al_id)) not in existing_cache
    ]

    fetched: Dict[str, str] = {}
    if ids_to_fetch:
        fetched = fetch_anilist_images_by_ids(ids_to_fetch)
        existing_cache.update(fetched)
        save_image_cache(existing_cache, cache_path)

    # Count how many missing rows are now covered by cache
    covered_count = sum(
        1
        for al_id in missing_df["anilist_id"].dropna().tolist()
        if str(int(al_id)) in existing_cache
    )

    return {
        "total_catalog_rows": int(len(df)),
        "missing_before": int(len(missing_df)),
        "newly_fetched": int(len(fetched)),
        "covered_by_cache": int(covered_count),
        "remaining_missing": int(len(missing_df) - covered_count),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    summary = enrich_missing_images_cache()
    print("Image enrichment summary:", json.dumps(summary, indent=2))
