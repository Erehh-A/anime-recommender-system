"""
AniList GraphQL API Client for the Anime Recommender System.

Provides reusable functions for querying AniList's public GraphQL API,
with persistent disk caching, rate-limit awareness, and retry logic.

Usage:
    from src.data.anilist_client import execute_query, fetch_anime_by_mal_id, fetch_anime_batch_by_mal_ids

AniList API Documentation: https://docs.anilist.co
"""

import hashlib
import json
import logging
import os
import time
from typing import Any, Optional

import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_URL = "https://graphql.anilist.co"

# Default cache directory: <project_root>/data/cache/anilist/
# Resolved relative to this file so imports from any working directory work.
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_MODULE_DIR, "..", ".."))
DEFAULT_CACHE_DIR = os.path.join(_PROJECT_ROOT, "data", "cache", "anilist")

# AniList allows 30 requests per minute.
# A 2.1s pause between uncached requests → ≈28.5 req/min (safe margin).
DEFAULT_DELAY = 2.1
DEFAULT_TIMEOUT = 15
DEFAULT_MAX_RETRIES = 3

_REQUEST_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
    "User-Agent": "AnimeRecommenderSystem/1.0 (Educational ML Project; rate-limited)",
}

# Module-level logger
logger = logging.getLogger("anilist_client")

# ---------------------------------------------------------------------------
# Core query executor
# ---------------------------------------------------------------------------


def execute_query(
    query: str,
    variables: Optional[dict] = None,
    *,
    use_cache: bool = True,
    cache_dir: str = DEFAULT_CACHE_DIR,
    max_retries: int = DEFAULT_MAX_RETRIES,
    delay: float = DEFAULT_DELAY,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict:
    """
    Execute a GraphQL query against the AniList API.

    Features:
        - Persistent disk cache keyed on (query + variables).
        - Conservative rate-limit spacing (≥2.1 s between uncached requests).
        - Respects ``Retry-After`` and ``X-RateLimit-Remaining`` response headers.
        - Bounded exponential backoff on transient failures.
        - Separate handling of HTTP errors vs. GraphQL-level errors.

    Args:
        query:       GraphQL query string.
        variables:   Optional dict of GraphQL variables.
        use_cache:   If True, check and write to the disk cache.
        cache_dir:   Directory for cached JSON responses.
        max_retries: Maximum retry attempts for transient failures.
        delay:       Seconds to sleep before each uncached network request.
        timeout:     HTTP request timeout in seconds.

    Returns:
        The ``"data"`` dict from the AniList JSON response.

    Raises:
        requests.HTTPError:  On non-retryable HTTP errors (4xx except 429).
        ValueError:          On GraphQL-level errors returned by the API.
        requests.ConnectionError / Timeout: After all retries are exhausted.
    """
    # --- 1. Cache lookup ---------------------------------------------------
    os.makedirs(cache_dir, exist_ok=True)
    cache_key = _make_cache_key(query, variables)
    cache_path = os.path.join(cache_dir, f"{cache_key}.json")

    if use_cache and os.path.exists(cache_path):
        logger.debug("Cache HIT: %s", cache_path)
        with open(cache_path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    # --- 2. Build payload --------------------------------------------------
    payload: dict[str, Any] = {"query": query}
    if variables:
        payload["variables"] = variables

    # --- 3. Request loop with retries --------------------------------------
    last_error: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            # Rate-limit pause (only for live network requests)
            time.sleep(delay)

            response = requests.post(
                API_URL,
                json=payload,
                headers=_REQUEST_HEADERS,
                timeout=timeout,
            )

            # -- Rate-limit header inspection --
            remaining = response.headers.get("X-RateLimit-Remaining")
            if remaining is not None and int(remaining) <= 2:
                logger.info(
                    "Rate-limit nearly exhausted (%s remaining). Pausing 2.5 s...",
                    remaining,
                )
                time.sleep(2.5)

            # -- HTTP 429: Too Many Requests (transient → retry) --
            if response.status_code == 429:
                retry_after = _parse_retry_after(response)
                logger.warning(
                    "HTTP 429 — rate limit hit. Backing off %d s (attempt %d/%d).",
                    retry_after,
                    attempt,
                    max_retries,
                )
                time.sleep(retry_after)
                continue

            # -- HTTP 5xx: Server error (transient → retry) --
            if response.status_code >= 500:
                logger.warning(
                    "HTTP %d server error (attempt %d/%d).",
                    response.status_code,
                    attempt,
                    max_retries,
                )
                raise requests.exceptions.ConnectionError(
                    f"HTTP {response.status_code}: {response.reason}"
                )

            # -- HTTP 4xx (except 429): Client error (permanent → fail immediately) --
            # This covers 400 Bad Request from malformed GraphQL, 403 Forbidden, etc.
            response.raise_for_status()

            result = response.json()

            # -- GraphQL-level errors (permanent → fail immediately, do not retry) --
            if "errors" in result:
                messages = [e.get("message", "Unknown") for e in result["errors"]]
                raise ValueError(f"GraphQL errors: {'; '.join(messages)}")

            data = result.get("data", {})

            # -- Save to cache --
            if use_cache:
                with open(cache_path, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, ensure_ascii=False, indent=2)
                logger.debug("Cache WRITE: %s", cache_path)

            return data

        except requests.exceptions.HTTPError:
            # Non-retryable HTTP client errors (4xx except 429, already handled above).
            # Re-raise immediately without retrying.
            raise

        except ValueError:
            # GraphQL validation / semantic errors. These are permanent and
            # will not resolve on retry. Re-raise immediately.
            raise

        except requests.exceptions.RequestException as err:
            # Transient network errors (ConnectionError, Timeout, 5xx raised above).
            # These are worth retrying.
            last_error = err
            if attempt == max_retries:
                break
            backoff = 2 ** attempt
            logger.warning(
                "Attempt %d/%d failed (%s). Retrying in %d s...",
                attempt,
                max_retries,
                err,
                backoff,
            )
            time.sleep(backoff)

    # All retries exhausted (only reached for transient RequestException errors)
    logger.error(
        "Request failed after %d attempts. Last error: %s", max_retries, last_error
    )
    raise last_error  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Convenience query functions
# ---------------------------------------------------------------------------

# Shared field fragment used by the convenience helpers below.
_MEDIA_FIELDS = """
    id
    idMal
    title {
        romaji
        english
        native
    }
    format
    status
    episodes
    averageScore
    genres
    description(asHtml: false)
    startDate {
        year
        month
        day
    }
    coverImage {
        large
        extraLarge
    }
    studios {
        nodes {
            name
            isAnimationStudio
        }
    }
    siteUrl
"""


def fetch_anime_by_mal_id(mal_id: int, **kwargs) -> Optional[dict]:
    """
    Fetch a single anime by its MyAnimeList ID.

    Args:
        mal_id: The MyAnimeList numeric ID (e.g. 1 for Cowboy Bebop).
        **kwargs: Forwarded to ``execute_query`` (cache, delay, etc.).

    Returns:
        The ``Media`` dict if found, or ``None`` if AniList has no match.
    """
    query = (
        "query ($malId: Int) {"
        "  Media(idMal: $malId, type: ANIME) {"
        f"    {_MEDIA_FIELDS}"
        "  }"
        "}"
    )
    data = execute_query(query, {"malId": mal_id}, **kwargs)
    return data.get("Media")


def fetch_anime_batch_by_mal_ids(
    mal_ids: list[int],
    per_page: int = 50,
    **kwargs,
) -> list[dict]:
    """
    Fetch multiple anime in a single paginated request using ``idMal_in``.

    AniList's Page media filter supports ``idMal_in`` accepting up to
    10,000 IDs.  This function paginates through all matching results.

    Args:
        mal_ids:  List of MyAnimeList IDs to look up.
        per_page: Items per page (max 50 per AniList docs).
        **kwargs: Forwarded to ``execute_query``.

    Returns:
        List of ``Media`` dicts for every matched anime.
        IDs with no AniList counterpart are silently omitted.
    """
    query = (
        "query ($page: Int, $perPage: Int, $malIds: [Int]) {"
        "  Page(page: $page, perPage: $perPage) {"
        "    pageInfo { currentPage hasNextPage }"
        "    media(idMal_in: $malIds, type: ANIME) {"
        f"      {_MEDIA_FIELDS}"
        "    }"
        "  }"
        "}"
    )

    all_results: list[dict] = []
    page = 1

    while True:
        variables = {"page": page, "perPage": min(per_page, 50), "malIds": mal_ids}
        data = execute_query(query, variables, **kwargs)

        page_data = data.get("Page", {})
        media_list = page_data.get("media", [])
        all_results.extend(media_list)

        page_info = page_data.get("pageInfo", {})
        if not page_info.get("hasNextPage", False):
            break
        page += 1

    return all_results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _make_cache_key(query: str, variables: Optional[dict]) -> str:
    """Create an MD5 hash from the query string and serialised variables."""
    raw = query + json.dumps(variables or {}, sort_keys=True)
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


def _parse_retry_after(response: requests.Response) -> int:
    """
    Extract the back-off duration from rate-limit response headers.

    Checks ``Retry-After`` first, then ``X-RateLimit-Reset`` (epoch seconds).
    Falls back to 15 seconds if neither header is usable.
    """
    retry_after = response.headers.get("Retry-After")
    if retry_after is not None:
        try:
            return max(int(retry_after), 1)
        except ValueError:
            pass

    reset_epoch = response.headers.get("X-RateLimit-Reset")
    if reset_epoch is not None:
        try:
            wait = int(reset_epoch) - int(time.time())
            return max(wait, 1)
        except ValueError:
            pass

    return 15  # conservative fallback
