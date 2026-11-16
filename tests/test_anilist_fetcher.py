"""
Test suite for src.data.anilist_fetcher

Validates:
  1. fetch_airing_anime (releasing filter, pagination bounds).
  2. fetch_upcoming_anime (not yet released filter, retains unknown dates).
  3. fetch_recent_anime (dynamic 12-month cutoff date calculation).
  4. Pagination engine (stops on hasNextPage=False, respects max_pages, handles empty results).
  5. Deduplication logic:
     - Primary key: AniList ID
     - Secondary key: non-null MAL ID
     - Safe handling of missing MAL IDs (idMal=None records are never treated as duplicate matches)
  6. records_to_dataframe conversion (preserves fields, nulls, and structures).
  7. fetch_all_discovery_categories (combines categories, reports accurate counts).
  8. Transparent reuse of client kwargs (caching, delay, timeout).

Run from project root:
    python tests/test_anilist_fetcher.py
"""

import logging
import os
import sys
from datetime import datetime
from unittest.mock import MagicMock, call, patch

import pandas as pd
from dateutil.relativedelta import relativedelta

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.data.anilist_fetcher import (
    deduplicate_anime_records,
    fetch_airing_anime,
    fetch_all_discovery_categories,
    fetch_recent_anime,
    fetch_upcoming_anime,
    records_to_dataframe,
)

# Configure logging for test output
logging.basicConfig(level=logging.INFO, format="%(name)s — %(levelname)s — %(message)s")

passed = 0
failed = 0


def report(name: str, success: bool, detail: str = "") -> None:
    global passed, failed
    if success:
        passed += 1
        print(f"  ✓ PASSED — {name}")
    else:
        failed += 1
        print(f"  ✗ FAILED — {name}: {detail}")


# ---------------------------------------------------------------------------
# Test Fixtures & Mock Helpers
# ---------------------------------------------------------------------------


def _sample_media_item(
    al_id: int,
    mal_id: int | None = None,
    title: str = "Test Anime",
    status: str = "RELEASING",
    score: int | None = 85,
    episodes: int | None = 12,
) -> dict:
    return {
        "id": al_id,
        "idMal": mal_id,
        "title": {
            "romaji": title,
            "english": f"{title} (EN)",
            "native": f"{title} (JP)",
        },
        "format": "TV",
        "status": status,
        "episodes": episodes,
        "averageScore": score,
        "genres": ["Action", "Sci-Fi"],
        "startDate": {"year": 2026, "month": 1, "day": 10},
        "description": "A description of the test anime.",
        "siteUrl": f"https://anilist.co/anime/{al_id}",
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_fetch_airing_anime_pagination_and_query() -> None:
    """Test 1: fetch_airing_anime queries status=RELEASING and respects max_pages."""
    print("\n" + "=" * 70)
    print("TEST 1: fetch_airing_anime — query params & pagination limit")
    print("=" * 70)

    # Mock 2 pages of responses
    page1 = {
        "Page": {
            "pageInfo": {"currentPage": 1, "hasNextPage": True, "total": 100},
            "media": [_sample_media_item(1, 1, "Airing 1")],
        }
    }
    page2 = {
        "Page": {
            "pageInfo": {"currentPage": 2, "hasNextPage": True, "total": 100},
            "media": [_sample_media_item(2, 2, "Airing 2")],
        }
    }

    with patch("src.data.anilist_fetcher.execute_query", side_effect=[page1, page2]) as mock_exec:
        records = fetch_airing_anime(max_pages=2, per_page=50)

        report("Returns 2 records across 2 pages", len(records) == 2)
        report("execute_query called twice", mock_exec.call_count == 2)

        # Inspect variables passed to execute_query
        first_call_vars = mock_exec.call_args_list[0].kwargs.get("variables", {})
        report("status == 'RELEASING'", first_call_vars.get("status") == "RELEASING")
        report("page == 1 in first call", first_call_vars.get("page") == 1)

        second_call_vars = mock_exec.call_args_list[1].kwargs.get("variables", {})
        report("page == 2 in second call", second_call_vars.get("page") == 2)

        report("Tags discovery_category='Releasing'", records[0].get("discovery_category") == "Releasing")


def test_fetch_upcoming_anime_handles_unknown_metadata() -> None:
    """Test 2: fetch_upcoming_anime retains items with missing scores, dates, episodes."""
    print("\n" + "=" * 70)
    print("TEST 2: fetch_upcoming_anime — retains null/TBA metadata")
    print("=" * 70)

    upcoming_item = _sample_media_item(100, None, "Upcoming Mystery", status="NOT_YET_RELEASED", score=None, episodes=None)
    upcoming_item["startDate"] = {"year": None, "month": None, "day": None}

    mock_resp = {
        "Page": {
            "pageInfo": {"currentPage": 1, "hasNextPage": False, "total": 1},
            "media": [upcoming_item],
        }
    }

    with patch("src.data.anilist_fetcher.execute_query", return_value=mock_resp) as mock_exec:
        records = fetch_upcoming_anime(max_pages=1)

        report("Returns 1 upcoming record", len(records) == 1)
        report("status == 'NOT_YET_RELEASED'", records[0]["status"] == "NOT_YET_RELEASED")
        report("episodes is None preserved", records[0]["episodes"] is None)
        report("averageScore is None preserved", records[0]["averageScore"] is None)
        report("idMal is None preserved", records[0]["idMal"] is None)

        vars_passed = mock_exec.call_args.kwargs.get("variables", {})
        report("filter status == 'NOT_YET_RELEASED'", vars_passed.get("status") == "NOT_YET_RELEASED")


def test_fetch_recent_anime_date_calculation() -> None:
    """Test 3: fetch_recent_anime computes dynamic cutoff with relativedelta."""
    print("\n" + "=" * 70)
    print("TEST 3: fetch_recent_anime — dynamic 12-month calendar cutoff")
    print("=" * 70)

    mock_resp = {
        "Page": {
            "pageInfo": {"currentPage": 1, "hasNextPage": False, "total": 1},
            "media": [_sample_media_item(200, 200, "Recent Hit", status="FINISHED")],
        }
    }

    with patch("src.data.anilist_fetcher.execute_query", return_value=mock_resp) as mock_exec:
        records = fetch_recent_anime(months=12, max_pages=1)

        report("Returns 1 recent record", len(records) == 1)
        vars_passed = mock_exec.call_args.kwargs.get("variables", {})

        expected_cutoff = int((datetime.now() - relativedelta(months=12)).strftime("%Y%m%d"))
        actual_cutoff = vars_passed.get("startDate_greater")

        report(
            f"startDate_greater matches expected ({actual_cutoff} == {expected_cutoff})",
            actual_cutoff == expected_cutoff,
            f"Expected {expected_cutoff}, got {actual_cutoff}",
        )
        report(
            "status_in contains FINISHED and RELEASING",
            vars_passed.get("status_in") == ["FINISHED", "RELEASING"],
        )


def test_pagination_stops_on_has_next_page_false() -> None:
    """Test 4: Pagination cleanly stops when hasNextPage is False."""
    print("\n" + "=" * 70)
    print("TEST 4: Pagination — stops cleanly when hasNextPage is False")
    print("=" * 70)

    # Page 1 has hasNextPage=False even though max_pages=10
    mock_resp = {
        "Page": {
            "pageInfo": {"currentPage": 1, "hasNextPage": False, "total": 1},
            "media": [_sample_media_item(10, 10, "Only Item")],
        }
    }

    with patch("src.data.anilist_fetcher.execute_query", return_value=mock_resp) as mock_exec:
        records = fetch_airing_anime(max_pages=10)

        report("Stops at page 1 (1 record returned)", len(records) == 1)
        report("execute_query called only once", mock_exec.call_count == 1)


def test_empty_api_results_handled() -> None:
    """Test 5: Empty media list from API does not crash."""
    print("\n" + "=" * 70)
    print("TEST 5: Empty API response — handled gracefully")
    print("=" * 70)

    mock_resp = {
        "Page": {
            "pageInfo": {"currentPage": 1, "hasNextPage": False, "total": 0},
            "media": [],
        }
    }

    with patch("src.data.anilist_fetcher.execute_query", return_value=mock_resp):
        records = fetch_upcoming_anime(max_pages=2)
        report("Returns empty list", records == [])


def test_deduplication_logic() -> None:
    """Test 6: Deduplication by AniList ID and MAL ID; missing IDs never match."""
    print("\n" + "=" * 70)
    print("TEST 6: Deduplication — AniList ID & MAL ID matching rules")
    print("=" * 70)

    raw_records = [
        # 1. Unique item
        _sample_media_item(1, 101, "Anime A"),
        # 2. Duplicate by AniList ID (same al_id=1, different mal_id)
        _sample_media_item(1, 999, "Anime A (Dupe AL ID)"),
        # 3. Duplicate by MAL ID (different al_id=2, same mal_id=101)
        _sample_media_item(2, 101, "Anime A (Dupe MAL ID)"),
        # 4. Item with missing MAL ID (None)
        _sample_media_item(3, None, "Upcoming X"),
        # 5. ANOTHER item with missing MAL ID (None) -> MUST NOT be treated as duplicate of #4!
        _sample_media_item(4, None, "Upcoming Y"),
        # 6. Duplicate of #4 by AniList ID
        _sample_media_item(3, None, "Upcoming X (Dupe AL ID)"),
    ]

    unique, summary = deduplicate_anime_records(raw_records)

    report("Total raw is 6", summary["total_raw"] == 6)
    report("Duplicates removed is 3", summary["duplicates_removed"] == 3)
    report("Unique count is 3", summary["unique_count"] == 3)
    report("Deduplicated list length is 3", len(unique) == 3)

    unique_al_ids = [r["id"] for r in unique]
    report(
        "Expected unique AniList IDs [1, 3, 4] present",
        sorted(unique_al_ids) == [1, 3, 4],
        f"Got {unique_al_ids}",
    )

    # Verify #4 and #5 both survived even though both have idMal=None
    items_with_none_mal = [r for r in unique if r["idMal"] is None]
    report(
        "Both records with idMal=None were preserved",
        len(items_with_none_mal) == 2,
        f"Expected 2, got {len(items_with_none_mal)}",
    )


def test_records_to_dataframe() -> None:
    """Test 7: Conversion of media dictionaries to flattened pandas DataFrame."""
    print("\n" + "=" * 70)
    print("TEST 7: records_to_dataframe — flattening and null preservation")
    print("=" * 70)

    sample_records = [
        _sample_media_item(1, 10, "Bebop"),
        _sample_media_item(2, None, "No MAL Score", score=None, episodes=None),
    ]
    sample_records[0]["discovery_category"] = "Releasing"
    sample_records[1]["discovery_category"] = "Upcoming"

    df = records_to_dataframe(sample_records)

    report("Returns pandas DataFrame", isinstance(df, pd.DataFrame))
    report("DataFrame row count == 2", len(df) == 2)
    report("Columns include 'id', 'idMal', 'title_romaji'", all(c in df.columns for c in ["id", "idMal", "title_romaji"]))
    report("Preserves None as NaN for idMal in row 1", pd.isna(df.loc[1, "idMal"]))
    report("Preserves None as NaN for averageScore in row 1", pd.isna(df.loc[1, "averageScore"]))
    report("Preserves None as NaN for episodes in row 1", pd.isna(df.loc[1, "episodes"]))
    report("Formats genres as comma-separated string", df.loc[0, "genres"] == "Action, Sci-Fi")
    report("Preserves category_source", df.loc[0, "category_source"] == "Releasing")


def test_fetch_all_discovery_categories_orchestration() -> None:
    """Test 8: fetch_all_discovery_categories combines, deduplicates, and reports."""
    print("\n" + "=" * 70)
    print("TEST 8: fetch_all_discovery_categories — full orchestration")
    print("=" * 70)

    # Mock return values for each category
    # Airing returns item 1 & 2
    mock_airing = [_sample_media_item(1, 10, "Airing 1"), _sample_media_item(2, 20, "Airing 2")]
    # Upcoming returns item 3 & 4
    mock_upcoming = [_sample_media_item(3, None, "Upcoming 1"), _sample_media_item(4, 40, "Upcoming 2")]
    # Recent returns item 1 (dupe with Airing!) & item 5
    mock_recent = [_sample_media_item(1, 10, "Airing 1 (Dupe)"), _sample_media_item(5, 50, "Recent 1")]

    with patch("src.data.anilist_fetcher.fetch_airing_anime", return_value=mock_airing), \
         patch("src.data.anilist_fetcher.fetch_upcoming_anime", return_value=mock_upcoming), \
         patch("src.data.anilist_fetcher.fetch_recent_anime", return_value=mock_recent):

        # Test as dictionaries
        records, summary = fetch_all_discovery_categories(max_pages_per_category=2)

        report("Total raw is 6", summary["total_raw"] == 6)
        report("Duplicates removed is 1 (item 1 overlap)", summary["duplicates_removed"] == 1)
        report("Final unique count is 5", summary["unique_count"] == 5)
        report("Unique records list length is 5", len(records) == 5)
        report("is_bounded_sample is True", summary["is_bounded_sample"] is True)
        report("max_pages_per_category is 2", summary["max_pages_per_category"] == 2)
        report(
            "Category counts recorded",
            summary["category_counts"] == {"Releasing": 2, "Upcoming": 2, "Recent": 2},
        )

        # Test with as_dataframe=True
        df, df_summary = fetch_all_discovery_categories(max_pages_per_category=2, as_dataframe=True)
        report("as_dataframe=True returns DataFrame", isinstance(df, pd.DataFrame))
        report("DataFrame row count matches unique_count", len(df) == 5)


def test_kwargs_forwarded_to_client() -> None:
    """Test 9: Transparent forwarding of client kwargs (use_cache, delay, etc.)."""
    print("\n" + "=" * 70)
    print("TEST 9: Kwargs forwarded to execute_query")
    print("=" * 70)

    mock_resp = {
        "Page": {
            "pageInfo": {"currentPage": 1, "hasNextPage": False, "total": 1},
            "media": [_sample_media_item(1, 1, "Kwargs Anime")],
        }
    }

    with patch("src.data.anilist_fetcher.execute_query", return_value=mock_resp) as mock_exec:
        fetch_airing_anime(max_pages=1, use_cache=False, delay=5.0, timeout=20.0)

        kwargs_passed = mock_exec.call_args.kwargs
        report("use_cache=False passed", kwargs_passed.get("use_cache") is False)
        report("delay=5.0 passed", kwargs_passed.get("delay") == 5.0)
        report("timeout=20.0 passed", kwargs_passed.get("timeout") == 20.0)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("AniList Fetcher Test Suite — Phase 6.2.2")
    print("=" * 70)

    test_fetch_airing_anime_pagination_and_query()
    test_fetch_upcoming_anime_handles_unknown_metadata()
    test_fetch_recent_anime_date_calculation()
    test_pagination_stops_on_has_next_page_false()
    test_empty_api_results_handled()
    test_deduplication_logic()
    test_records_to_dataframe()
    test_fetch_all_discovery_categories_orchestration()
    test_kwargs_forwarded_to_client()

    print("\n" + "=" * 70)
    print(f"RESULTS: {passed} passed, {failed} failed")
    if failed == 0:
        print("ALL TESTS PASSED")
    print("=" * 70)

    sys.exit(1 if failed > 0 else 0)
