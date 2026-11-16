"""
AniList Anime Data Fetcher for the Anime Recommender System.

Provides high-level data-fetching functions to discover anime across three key
operational categories using the underlying AniList GraphQL client:
    1. Currently airing anime (status: RELEASING)
    2. Upcoming anime (status: NOT_YET_RELEASED)
    3. Recently released anime (previous 12 calendar months)

Reuses `src.data.anilist_client.execute_query` for network calls, persistent
disk caching, rate-limiting, and error handling.

Usage:
    from src.data.anilist_fetcher import (
        fetch_airing_anime,
        fetch_upcoming_anime,
        fetch_recent_anime,
        fetch_all_discovery_categories,
        records_to_dataframe,
    )
"""

import logging
from datetime import datetime
from typing import Any, Optional, Union

import pandas as pd
from dateutil.relativedelta import relativedelta

from src.data.anilist_client import execute_query

# Module-level logger
logger = logging.getLogger("anilist_fetcher")

# ---------------------------------------------------------------------------
# GraphQL Query Definition
# ---------------------------------------------------------------------------

DISCOVERY_QUERY = """
query (
    $page: Int,
    $perPage: Int,
    $status: MediaStatus,
    $status_in: [MediaStatus],
    $startDate_greater: FuzzyDateInt
) {
    Page(page: $page, perPage: $perPage) {
        pageInfo {
            currentPage
            hasNextPage
            total
            lastPage
        }
        media(
            status: $status,
            status_in: $status_in,
            startDate_greater: $startDate_greater,
            type: ANIME,
            sort: POPULARITY_DESC
        ) {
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
            startDate {
                year
                month
                day
            }
            description(asHtml: false)
            siteUrl
        }
    }
}
"""

# Maximum records allowed per page by AniList GraphQL API
MAX_PER_PAGE = 50


# ---------------------------------------------------------------------------
# Core Pagination Helper
# ---------------------------------------------------------------------------


def _fetch_paged_media(
    category_name: str,
    filter_variables: dict[str, Any],
    max_pages: Optional[int] = None,
    per_page: int = MAX_PER_PAGE,
    **client_kwargs: Any,
) -> list[dict[str, Any]]:
    """
    Fetch paginated anime records for a category from AniList.

    Handles pagination cleanly using ``Page(page: $page, perPage: $perPage)``
    and ``pageInfo.hasNextPage``. Stops when no more pages exist or when
    ``max_pages`` is reached.

    Args:
        category_name:    Human-readable label for tracking (e.g. "Releasing").
        filter_variables: GraphQL variables for filtering (status, dates, etc.).
        max_pages:        Maximum number of pages to fetch. If None, fetches
                          unrestrictedly until hasNextPage is False.
        per_page:         Records per page (clamped between 1 and 50).
        **client_kwargs:  Forwarded to ``execute_query`` (cache, delay, timeout).

    Returns:
        List of raw media dictionaries, each tagged with its source category.
    """
    safe_per_page = min(max(1, per_page), MAX_PER_PAGE)
    collected_records: list[dict[str, Any]] = []
    current_page = 1

    scope_desc = f"up to {max_pages} pages" if max_pages is not None else "all available pages"
    logger.info(
        "Starting discovery for '%s' (%s, %d per page)...",
        category_name,
        scope_desc,
        safe_per_page,
    )

    while True:
        if max_pages is not None and current_page > max_pages:
            logger.info(
                "Reached max_pages limit (%d) for '%s'. (Bounded sample: %d records).",
                max_pages,
                category_name,
                len(collected_records),
            )
            break

        variables: dict[str, Any] = {
            "page": current_page,
            "perPage": safe_per_page,
            **filter_variables,
        }

        data = execute_query(DISCOVERY_QUERY, variables=variables, **client_kwargs)

        page_data = data.get("Page", {})
        page_info = page_data.get("pageInfo", {})
        media_list = page_data.get("media", [])

        if not media_list:
            logger.info("Empty media list returned on page %d for '%s'. Stopping.", current_page, category_name)
            break

        # Tag each record with its discovery category
        for item in media_list:
            item_copy = dict(item)
            item_copy["discovery_category"] = category_name
            collected_records.append(item_copy)

        logger.debug(
            "Page %d for '%s': fetched %d records (total: %d).",
            current_page,
            category_name,
            len(media_list),
            len(collected_records),
        )

        has_next = page_info.get("hasNextPage", False)
        if not has_next:
            logger.info(
                "AniList reports no further pages for '%s'. Reached end of catalog at page %d (%d records).",
                category_name,
                current_page,
                len(collected_records),
            )
            break

        current_page += 1

    return collected_records


# ---------------------------------------------------------------------------
# Category-Specific Fetchers
# ---------------------------------------------------------------------------


def fetch_airing_anime(
    max_pages: Optional[int] = None,
    per_page: int = MAX_PER_PAGE,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """
    Fetch currently airing anime from AniList (status: RELEASING).

    Sorted by popularity descending.

    Args:
        max_pages: Maximum pages to retrieve. None for unrestricted.
        per_page:  Items per page (max 50).
        **kwargs:  Forwarded to ``execute_query`` (use_cache, delay, timeout).

    Returns:
        List of anime media dictionaries tagged with discovery_category='Releasing'.
    """
    return _fetch_paged_media(
        category_name="Releasing",
        filter_variables={"status": "RELEASING"},
        max_pages=max_pages,
        per_page=per_page,
        **kwargs,
    )


def fetch_upcoming_anime(
    max_pages: Optional[int] = None,
    per_page: int = MAX_PER_PAGE,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """
    Fetch upcoming anime from AniList (status: NOT_YET_RELEASED).

    Includes anime with unconfirmed release dates, missing episode counts,
    and missing scores. Sorted by popularity descending.

    Args:
        max_pages: Maximum pages to retrieve. None for unrestricted.
        per_page:  Items per page (max 50).
        **kwargs:  Forwarded to ``execute_query`` (use_cache, delay, timeout).

    Returns:
        List of anime media dictionaries tagged with discovery_category='Upcoming'.
    """
    return _fetch_paged_media(
        category_name="Upcoming",
        filter_variables={"status": "NOT_YET_RELEASED"},
        max_pages=max_pages,
        per_page=per_page,
        **kwargs,
    )


def fetch_recent_anime(
    max_pages: Optional[int] = None,
    per_page: int = MAX_PER_PAGE,
    months: int = 12,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """
    Fetch anime released within the previous calendar months (default: 12).

    Calculates the cutoff date dynamically using ``relativedelta`` to properly
    handle leap years and variable month lengths. Includes anime with status
    FINISHED or RELEASING that started broadcasting on or after the cutoff.

    Args:
        max_pages: Maximum pages to retrieve. None for unrestricted.
        per_page:  Items per page (max 50).
        months:    Window in calendar months (default 12).
        **kwargs:  Forwarded to ``execute_query`` (use_cache, delay, timeout).

    Returns:
        List of anime media dictionaries tagged with discovery_category='Recent'.
    """
    cutoff_date = datetime.now() - relativedelta(months=months)
    date_int_cutoff = int(cutoff_date.strftime("%Y%m%d"))

    logger.debug(
        "Recent anime cutoff: %s (FuzzyDateInt: %d)",
        cutoff_date.strftime("%Y-%m-%d"),
        date_int_cutoff,
    )

    return _fetch_paged_media(
        category_name="Recent",
        filter_variables={
            "startDate_greater": date_int_cutoff,
            "status_in": ["FINISHED", "RELEASING"],
        },
        max_pages=max_pages,
        per_page=per_page,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Deduplication & Data Conversion
# ---------------------------------------------------------------------------


def deduplicate_anime_records(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Deduplicate anime records using AniList ID and MyAnimeList ID.

    Rules:
        1. Primary Key: AniList ID (`id`). If already seen, the record is dropped.
        2. Secondary Key: MyAnimeList ID (`idMal`). If non-null and already seen,
           the record is dropped.
        3. Missing IDs: Records with `idMal is None` are NEVER matched against
           other records with `idMal is None`. Missing IDs are not treated as equal.

    Args:
        records: Raw list of media dictionaries (may contain duplicates).

    Returns:
        A tuple of (unique_records, summary_stats_dict).
    """
    seen_anilist_ids: set[int] = set()
    seen_mal_ids: set[int] = set()

    unique_records: list[dict[str, Any]] = []
    duplicates_removed = 0
    dup_by_anilist = 0
    dup_by_mal = 0

    for item in records:
        al_id = item.get("id")
        mal_id = item.get("idMal")

        # Primary check: AniList ID
        if al_id is not None and al_id in seen_anilist_ids:
            duplicates_removed += 1
            dup_by_anilist += 1
            continue

        # Secondary check: MyAnimeList ID (only when non-null)
        if mal_id is not None and mal_id in seen_mal_ids:
            duplicates_removed += 1
            dup_by_mal += 1
            continue

        # Record is unique: register IDs
        if al_id is not None:
            seen_anilist_ids.add(al_id)
        if mal_id is not None:
            seen_mal_ids.add(mal_id)

        unique_records.append(item)

    summary: dict[str, Any] = {
        "total_raw": len(records),
        "duplicates_removed": duplicates_removed,
        "dup_by_anilist_id": dup_by_anilist,
        "dup_by_mal_id": dup_by_mal,
        "unique_count": len(unique_records),
    }

    logger.info(
        "Deduplication: %d raw -> %d unique (%d duplicates removed: %d by AniList ID, %d by MAL ID).",
        len(records),
        len(unique_records),
        duplicates_removed,
        dup_by_anilist,
        dup_by_mal,
    )

    return unique_records, summary


def records_to_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Convert a list of raw AniList media dictionaries into a flattened DataFrame.

    Preserves AniList ID, MAL ID, titles in all scripts, format, status, episodes,
    scores, genres, start date components, category source, siteUrl, and descriptions.
    Missing fields remain null/NaN without dropping rows.

    Args:
        records: List of media dictionaries.

    Returns:
        Flattened ``pd.DataFrame``.
    """
    flattened_rows = []

    for item in records:
        title_obj = item.get("title") or {}
        start_date = item.get("startDate") or {}
        genres_list = item.get("genres") or []

        flattened_rows.append({
            "id": item.get("id"),
            "idMal": item.get("idMal"),
            "title_romaji": title_obj.get("romaji"),
            "title_english": title_obj.get("english"),
            "title_native": title_obj.get("native"),
            "format": item.get("format"),
            "status": item.get("status"),
            "episodes": item.get("episodes"),
            "averageScore": item.get("averageScore"),
            "genres": ", ".join(genres_list) if isinstance(genres_list, list) else str(genres_list),
            "start_year": start_date.get("year"),
            "start_month": start_date.get("month"),
            "start_day": start_date.get("day"),
            "category_source": item.get("discovery_category"),
            "siteUrl": item.get("siteUrl"),
            "description": item.get("description"),
        })

    return pd.DataFrame(flattened_rows)


# ---------------------------------------------------------------------------
# High-Level Unified Orchestration
# ---------------------------------------------------------------------------


def fetch_all_discovery_categories(
    max_pages_per_category: Optional[int] = None,
    per_page: int = MAX_PER_PAGE,
    months: int = 12,
    as_dataframe: bool = False,
    **kwargs: Any,
) -> tuple[Union[list[dict[str, Any]], pd.DataFrame], dict[str, Any]]:
    """
    Fetch, combine, and deduplicate anime from all three discovery categories:
        1. Currently Airing (status: RELEASING)
        2. Upcoming (status: NOT_YET_RELEASED)
        3. Recent (released within previous calendar months)

    Args:
        max_pages_per_category: Maximum pages to fetch per category.
                                Set to None for complete pagination.
        per_page:               Records per page (max 50).
        months:                 Calendar months cutoff for recent anime (default 12).
        as_dataframe:           If True, returns a pandas DataFrame; otherwise
                                returns a list of dictionaries.
        **kwargs:               Forwarded to ``execute_query`` (cache, delay, etc.).

    Returns:
        A tuple of ``(records_or_df, summary_dict)`` where summary_dict reports:
            - category_counts: Raw count per category
            - total_raw: Sum of raw records
            - duplicates_removed: Duplicates eliminated
            - dup_by_anilist_id: Duplicates matched on AniList ID
            - dup_by_mal_id: Duplicates matched on MAL ID
            - unique_count: Final count of unique anime
            - is_bounded_sample: True if max_pages_per_category was set
            - max_pages_per_category: The parameter value used
    """
    logger.info("Executing unified discovery across Airing, Upcoming, and Recent...")

    airing = fetch_airing_anime(max_pages=max_pages_per_category, per_page=per_page, **kwargs)
    upcoming = fetch_upcoming_anime(max_pages=max_pages_per_category, per_page=per_page, **kwargs)
    recent = fetch_recent_anime(max_pages=max_pages_per_category, per_page=per_page, months=months, **kwargs)

    raw_combined = airing + upcoming + recent
    category_counts = {
        "Releasing": len(airing),
        "Upcoming": len(upcoming),
        "Recent": len(recent),
    }

    unique_records, dedup_summary = deduplicate_anime_records(raw_combined)

    full_summary: dict[str, Any] = {
        "category_counts": category_counts,
        **dedup_summary,
        "is_bounded_sample": max_pages_per_category is not None,
        "max_pages_per_category": max_pages_per_category,
    }

    if max_pages_per_category is not None:
        logger.info(
            "Discovery complete (Bounded sample: max %d pages per category). Unique anime: %d.",
            max_pages_per_category,
            len(unique_records),
        )
    else:
        logger.info(
            "Discovery complete (Full catalog fetch). Unique anime: %d.",
            len(unique_records),
        )

    if as_dataframe:
        df = records_to_dataframe(unique_records)
        return df, full_summary

    return unique_records, full_summary
