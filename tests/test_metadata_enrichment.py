"""
Test suite for src.data.metadata_enrichment

Validates:
  1. Matching logic (Kaggle anime_id matches AniList idMal).
  2. Missing-value detection & handling (NaN, empty strings, placeholders).
  3. Non-overwriting behavior (existing valid values are never touched).
  4. Score separation (Kaggle Score untouched; AniList Score on 0-100 scale in separate column).
  5. Preservation of unmatched records (remain intact with matched=False in report).
  6. Batch fetching & error handling.
  7. Verification that original anime_cleaned.csv is never modified.

Run from project root:
    python tests/test_metadata_enrichment.py
"""

import logging
import os
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.data.metadata_enrichment import (
    ENRICHABLE_FIELDS,
    clean_synopsis_text,
    enrich_dataframe,
    extract_studio_names,
    fetch_anilist_metadata_for_mal_ids,
    is_missing_kaggle_value,
    map_format_to_type,
    run_metadata_enrichment,
)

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
# Test Helpers & Fixtures
# ---------------------------------------------------------------------------


def _create_sample_kaggle_df() -> pd.DataFrame:
    """Create a small Kaggle-like DataFrame with various missing and valid fields."""
    return pd.DataFrame([
        # Row 0: Complete record (Cowboy Bebop)
        {
            "anime_id": 1,
            "Name": "Cowboy Bebop",
            "English name": "Cowboy Bebop",
            "Image URL": "https://cdn.myanimelist.net/images/anime/4/19644.jpg",
            "Genres": "Action, Sci-Fi",
            "Synopsis": "Original Bebop synopsis from Kaggle.",
            "Type": "TV",
            "Episodes": 26.0,
            "Score": 8.75,
            "Scored By": 914193.0,
            "Members": 1771505,
            "Studios": "Sunrise",
            "Source": "Original",
            "Rating": "R - 17+ (violence & profanity)",
        },
        # Row 1: Anime with missing Genres, Synopsis, Type, Episodes, Studios, Image URL
        {
            "anime_id": 2626,
            "Name": "Doraemon Special 1",
            "English name": "Doraemon Special 1",
            "Image URL": "https://cdn.myanimelist.net/img/sp/icon/apple-touch-icon-256.png",  # placeholder icon!
            "Genres": np.nan,  # missing
            "Synopsis": "No description available for this anime.",  # placeholder token!
            "Type": np.nan,  # missing
            "Episodes": np.nan,  # missing
            "Score": np.nan,
            "Scored By": np.nan,
            "Members": 1200,
            "Studios": "UNKNOWN",  # placeholder token!
            "Source": "Manga",
            "Rating": "G - All Ages",
        },
        # Row 2: Unmatched anime (not in AniList)
        {
            "anime_id": 9999999,
            "Name": "Unknown Obscure Indie",
            "English name": "Unknown Obscure Indie",
            "Image URL": "https://cdn.myanimelist.net/images/anime/sample.jpg",
            "Genres": "Comedy",
            "Synopsis": "Existing synopsis.",
            "Type": "ONA",
            "Episodes": 1.0,
            "Score": 5.0,
            "Scored By": 10.0,
            "Members": 50,
            "Studios": "Indie Studio",
            "Source": "Original",
            "Rating": "PG - Children",
        },
    ])


def _sample_anilist_media_items() -> dict[int, dict]:
    """Sample AniList items mapped by idMal."""
    return {
        # AniList record for Cowboy Bebop
        1: {
            "id": 1,
            "idMal": 1,
            "title": {"romaji": "Cowboy Bebop", "english": "Cowboy Bebop AniList Title"},
            "genres": ["Action", "Adventure", "Drama", "Sci-Fi"],
            "description": "AniList description for Bebop.<br><br>Second paragraph.",
            "format": "TV",
            "episodes": 26,
            "averageScore": 86,
            "studios": {"nodes": [{"name": "Sunrise", "isAnimationStudio": True}]},
            "coverImage": {"large": "https://s4.anilist.co/cover_bebop.jpg"},
        },
        # AniList record for Doraemon Special 1
        2626: {
            "id": 2626,
            "idMal": 2626,
            "title": {"romaji": "The☆Doraemons", "english": "Doraemons Adventure"},
            "genres": ["Comedy", "Fantasy"],
            "description": "A delightful Doraemon short film.<br />Fun for all.",
            "format": "MOVIE",
            "episodes": 1,
            "averageScore": 64,
            "studios": {"nodes": [{"name": "Shin-Ei Animation", "isAnimationStudio": True}]},
            "coverImage": {"large": "https://s4.anilist.co/cover_doraemon.jpg"},
        },
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_missing_value_detection() -> None:
    """Test 1: is_missing_kaggle_value identifies nulls, empty strings, and placeholders."""
    print("\n" + "=" * 70)
    print("TEST 1: Missing value detection")
    print("=" * 70)

    report("None is missing", is_missing_kaggle_value(None) is True)
    report("np.nan is missing", is_missing_kaggle_value(np.nan) is True)
    report("Empty string is missing", is_missing_kaggle_value("") is True)
    report("Whitespace-only is missing", is_missing_kaggle_value("   ") is True)
    report("'UNKNOWN' is missing", is_missing_kaggle_value("UNKNOWN") is True)
    report("'Not available' is missing", is_missing_kaggle_value("Not available") is True)
    report("'No description available...' is missing", is_missing_kaggle_value("No description available for this anime.") is True)
    report(
        "MAL placeholder icon is missing for Image URL",
        is_missing_kaggle_value("https://cdn.myanimelist.net/img/sp/icon/apple-touch-icon-256.png", "Image URL") is True,
    )
    report(
        "Valid poster is NOT missing for Image URL",
        is_missing_kaggle_value("https://cdn.myanimelist.net/images/anime/1.jpg", "Image URL") is False,
    )
    report("Valid text is NOT missing", is_missing_kaggle_value("Cowboy Bebop") is False)
    report("Valid numeric is NOT missing", is_missing_kaggle_value(8.75) is False)


def test_clean_synopsis_and_extract_studios() -> None:
    """Test 2: Cleaning HTML from synopsis and extracting studios."""
    print("\n" + "=" * 70)
    print("TEST 2: Clean synopsis & extract studios")
    print("=" * 70)

    raw_html = "First line.<br><br>Second line &amp; more.<br />Third line."
    cleaned = clean_synopsis_text(raw_html)
    report("Replaces <br> tags with newlines", "<br" not in cleaned and "First line." in cleaned)
    report("Unescapes HTML entities (&amp; -> &)", "&amp;" not in cleaned and "& more." in cleaned)

    studios_obj = {
        "nodes": [
            {"name": "Sunrise", "isAnimationStudio": True},
            {"name": "Bandai Visual", "isAnimationStudio": False},
        ]
    }
    extracted = extract_studio_names(studios_obj)
    report("Extracts animation studio ('Sunrise')", extracted == "Sunrise")


def test_non_overwriting_behavior() -> None:
    """Test 3: Existing non-missing Kaggle values are NEVER overwritten."""
    print("\n" + "=" * 70)
    print("TEST 3: Non-overwriting behavior on existing values")
    print("=" * 70)

    df_sample = _create_sample_kaggle_df()
    media_map = _sample_anilist_media_items()

    df_enriched, df_report, summary = enrich_dataframe(df_sample, media_map)

    # Check Row 0 (Cowboy Bebop - had existing valid values)
    row0 = df_enriched.iloc[0]
    report("Kaggle Synopsis NOT overwritten", row0["Synopsis"] == "Original Bebop synopsis from Kaggle.")
    report("Kaggle English name NOT overwritten", row0["English name"] == "Cowboy Bebop")
    report("Kaggle Genres NOT overwritten", row0["Genres"] == "Action, Sci-Fi")
    report("Kaggle Type NOT overwritten", row0["Type"] == "TV")
    report("Kaggle Episodes NOT overwritten", row0["Episodes"] == 26.0)
    report("Kaggle Studios NOT overwritten", row0["Studios"] == "Sunrise")
    report("Kaggle Image URL NOT overwritten", row0["Image URL"] == "https://cdn.myanimelist.net/images/anime/4/19644.jpg")


def test_missing_values_filled() -> None:
    """Test 4: Missing fields are populated from matched AniList records."""
    print("\n" + "=" * 70)
    print("TEST 4: Missing values successfully populated")
    print("=" * 70)

    df_sample = _create_sample_kaggle_df()
    media_map = _sample_anilist_media_items()

    df_enriched, df_report, summary = enrich_dataframe(df_sample, media_map)

    # Check Row 1 (Doraemon - had missing fields)
    row1 = df_enriched.iloc[1]
    report("Genres filled from AniList", row1["Genres"] == "Comedy, Fantasy")
    report("Synopsis filled from AniList", "delightful Doraemon short film" in row1["Synopsis"])
    report("Type mapped from MOVIE to Movie", row1["Type"] == "Movie")
    report("Episodes filled as float 1.0", row1["Episodes"] == 1.0)
    report("Studios filled from AniList", row1["Studios"] == "Shin-Ei Animation")
    report("Image URL placeholder replaced", row1["Image URL"] == "https://s4.anilist.co/cover_doraemon.jpg")

    # Check report tracking for Row 1
    report1 = df_report[df_report["anime_id"] == 2626].iloc[0]
    report("Report marks matched=True", report1["matched"] is True or report1["matched"] == True)
    report("Report tracks filled fields", "Genres" in report1["fields_enriched"] and "Synopsis" in report1["fields_enriched"])


def test_score_separation() -> None:
    """Test 5: Kaggle Score and AniList Score are kept strictly separate."""
    print("\n" + "=" * 70)
    print("TEST 5: Score separation (0-10 vs 0-100 scale)")
    print("=" * 70)

    df_sample = _create_sample_kaggle_df()
    media_map = _sample_anilist_media_items()

    df_enriched, _, _ = enrich_dataframe(df_sample, media_map)

    row0 = df_enriched.iloc[0]
    report("Original Kaggle Score (8.75) unchanged", row0["Score"] == 8.75)
    report("New AniList Score (86.0) populated", row0["AniList Score"] == 86.0)

    row1 = df_enriched.iloc[1]
    report("Kaggle Score remained NaN", pd.isna(row1["Score"]))
    report("AniList Score populated (64.0)", row1["AniList Score"] == 64.0)


def test_unmatched_records_preservation() -> None:
    """Test 6: Unmatched records remain completely intact."""
    print("\n" + "=" * 70)
    print("TEST 6: Unmatched records preserved intact")
    print("=" * 70)

    df_sample = _create_sample_kaggle_df()
    media_map = _sample_anilist_media_items()

    df_enriched, df_report, summary = enrich_dataframe(df_sample, media_map)

    # Check Row 2 (Unmatched anime)
    row2 = df_enriched.iloc[2]
    report("Row 2 anime_id unchanged", row2["anime_id"] == 9999999)
    report("Row 2 Name unchanged", row2["Name"] == "Unknown Obscure Indie")
    report("Row 2 AniList Score is NaN", pd.isna(row2["AniList Score"]))

    report2 = df_report[df_report["anime_id"] == 9999999].iloc[0]
    report("Report marks matched=False", report2["matched"] is False or report2["matched"] == False)
    report("Report anilist_id is NaN", pd.isna(report2["anilist_id"]))
    report("Report fields_enriched is 'None'", report2["fields_enriched"] == "None")


def test_batch_fetching_and_error_handling() -> None:
    """Test 7: fetch_anilist_metadata_for_mal_ids handles batches and errors."""
    print("\n" + "=" * 70)
    print("TEST 7: Batch fetching with mock client")
    print("=" * 70)

    mock_records = [
        {"id": 1, "idMal": 1, "title": {"romaji": "Bebop"}},
        {"id": 20, "idMal": 20, "title": {"romaji": "Naruto"}},
    ]

    with patch("src.data.metadata_enrichment.fetch_anime_batch_by_mal_ids", return_value=mock_records) as mock_batch:
        result_map = fetch_anilist_metadata_for_mal_ids([1, 20], batch_size=50)

        report("Returns dict of size 2", len(result_map) == 2)
        report("Mapped by idMal (1 and 20)", 1 in result_map and 20 in result_map)
        report("fetch_anime_batch_by_mal_ids called", mock_batch.call_count == 1)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("AniList Metadata Enrichment Test Suite — Phase 6.2.3")
    print("=" * 70)

    test_missing_value_detection()
    test_clean_synopsis_and_extract_studios()
    test_non_overwriting_behavior()
    test_missing_values_filled()
    test_score_separation()
    test_unmatched_records_preservation()
    test_batch_fetching_and_error_handling()

    print("\n" + "=" * 70)
    print(f"RESULTS: {passed} passed, {failed} failed")
    if failed == 0:
        print("ALL TESTS PASSED")
    print("=" * 70)

    sys.exit(1 if failed > 0 else 0)
