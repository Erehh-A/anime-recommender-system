"""
Test suite for src.data.catalog_builder.

Validates Phase 6.2.4 requirements:
  1. Kaggle record preservation (existing records & metadata remain intact).
  2. MAL ID matching (discovery record matching Kaggle anime_id attaches metadata without duplicating).
  3. AniList-only records with missing MAL IDs (idMal=None preserved with anime_id=NaN; no fabricated IDs).
  4. Deduplication by AniList ID (duplicate discovery IDs are rejected).
  5. No title-only matching (same title with different or missing MAL ID is never merged).
  6. Null identifier handling (multiple records with idMal=None are never merged based on nulls).
  7. Schema consistency (exact 18 columns in specified order).
  8. Music and Rx - Hentai filtering (excluded from recommendation catalog).
  9. Unknown ratings preservation (PG-13, G, R-17+, Unknown, NaN are preserved).
  10. Upcoming anime with missing metadata (retained without scores/episodes/synopsis).
  11. Build report accuracy (reconciliation of all metrics).
  12. Original source files remain unchanged (anime_cleaned.csv & anime_enriched.csv untouched).

Run:
    python tests/test_catalog_builder.py
"""

import copy
import logging
import os
import sys
import unittest
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.data.catalog_builder import (
    UNIFIED_SCHEMA_COLUMNS,
    build_unified_catalog,
    convert_anilist_record_to_unified,
    filter_catalog_records,
    merge_discovery_into_kaggle,
)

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
# Fixtures
# ---------------------------------------------------------------------------


def make_sample_kaggle_df() -> pd.DataFrame:
    """Create a controlled 5-row Kaggle DataFrame matching UNIFIED_SCHEMA_COLUMNS."""
    rows = [
        {
            "anime_id": 1.0,
            "anilist_id": 1.0,
            "Name": "Cowboy Bebop",
            "English name": "Cowboy Bebop",
            "Image URL": "https://cdn.myanimelist.net/images/anime/4/19644.jpg",
            "Genres": "Action, Sci-Fi",
            "Synopsis": "In the year 2071, humanity has colonized the solar system.",
            "Type": "TV",
            "Episodes": 26.0,
            "Score": 8.75,
            "AniList Score": 86.0,
            "Scored By": 914193.0,
            "Members": 1771505.0,
            "Studios": "Sunrise",
            "Source": "Original",
            "Rating": "R - 17+ (violence & profanity)",
            "discovery_category": np.nan,
            "data_source": "kaggle+anilist",
        },
        {
            "anime_id": 5.0,
            "anilist_id": np.nan,
            "Name": "Cowboy Bebop: Tengoku no Tobira",
            "English name": "Cowboy Bebop: The Movie",
            "Image URL": "https://cdn.myanimelist.net/images/anime/1439/93480.jpg",
            "Genres": "Action, Sci-Fi",
            "Synopsis": "Another day, another bounty in the metropolis of Alba City.",
            "Type": "Movie",
            "Episodes": 1.0,
            "Score": 8.38,
            "AniList Score": np.nan,
            "Scored By": 206884.0,
            "Members": 360268.0,
            "Studios": "Bones",
            "Source": "Original",
            "Rating": "R - 17+ (violence & profanity)",
            "discovery_category": np.nan,
            "data_source": "kaggle",
        },
        {
            "anime_id": 6.0,
            "anilist_id": np.nan,
            "Name": "Trigun",
            "English name": "Trigun",
            "Image URL": "https://cdn.myanimelist.net/images/anime/7/20310.jpg",
            "Genres": "Action, Adventure, Sci-Fi",
            "Synopsis": "Vash the Stampede is a wanted man with a $$60 billion bounty.",
            "Type": "TV",
            "Episodes": 26.0,
            "Score": 8.21,
            "AniList Score": np.nan,
            "Scored By": 356432.0,
            "Members": 727252.0,
            "Studios": "Madhouse",
            "Source": "Manga",
            "Rating": "PG-13 - Teens 13 or older",
            "discovery_category": np.nan,
            "data_source": "kaggle",
        },
        {
            "anime_id": 100.0,
            "anilist_id": np.nan,
            "Name": "Music Clip Anime",
            "English name": "Music Clip Anime",
            "Image URL": "https://example.com/music.jpg",
            "Genres": "Music",
            "Synopsis": "Animated music video.",
            "Type": "Music",
            "Episodes": 1.0,
            "Score": 6.50,
            "AniList Score": np.nan,
            "Scored By": 500.0,
            "Members": 1200.0,
            "Studios": "Test Studio",
            "Source": "Original",
            "Rating": "G - All Ages",
            "discovery_category": np.nan,
            "data_source": "kaggle",
        },
        {
            "anime_id": 200.0,
            "anilist_id": np.nan,
            "Name": "Adult OVA",
            "English name": "Adult OVA",
            "Image URL": "https://example.com/adult.jpg",
            "Genres": "Hentai",
            "Synopsis": "Adult OVA series.",
            "Type": "OVA",
            "Episodes": 2.0,
            "Score": 6.00,
            "AniList Score": np.nan,
            "Scored By": 800.0,
            "Members": 2500.0,
            "Studios": "Adult Studio",
            "Source": "Visual novel",
            "Rating": "Rx - Hentai",
            "discovery_category": np.nan,
            "data_source": "kaggle",
        },
    ]
    return pd.DataFrame(rows)[UNIFIED_SCHEMA_COLUMNS]


def make_sample_discovery_records() -> list[dict]:
    """Create sample AniList discovery records for controlled testing."""
    return [
        # Record 1: Matches Kaggle anime_id=5 (Cowboy Bebop Movie)
        {
            "id": 5,
            "idMal": 5,
            "title": {"romaji": "Cowboy Bebop: Tengoku no Tobira", "english": "Cowboy Bebop: The Movie"},
            "format": "MOVIE",
            "status": "FINISHED",
            "episodes": 1,
            "averageScore": 82,
            "genres": ["Action", "Sci-Fi"],
            "description": "Another day, another bounty in Alba City.",
            "discovery_category": "Recent",
        },
        # Record 2: New anime with valid MAL ID not in Kaggle (e.g. 2024 anime)
        {
            "id": 16498,
            "idMal": 54321,
            "title": {"romaji": "Sousou no Frieren", "english": "Frieren: Beyond Journey's End"},
            "format": "TV",
            "status": "RELEASING",
            "episodes": 28,
            "averageScore": 91,
            "genres": ["Adventure", "Drama", "Fantasy"],
            "description": "The adventure is over but life goes on for an elf mage.",
            "discovery_category": "Releasing",
        },
        # Record 3: New AniList-only anime without MAL ID (idMal is None)
        {
            "id": 99901,
            "idMal": None,
            "title": {"romaji": "Indie Original Animation", "english": None},
            "format": "ONA",
            "status": "NOT_YET_RELEASED",
            "episodes": None,
            "averageScore": None,
            "genres": ["Mystery"],
            "description": None,
            "discovery_category": "Upcoming",
        },
        # Record 4: Duplicate of Record 3 (same AniList ID)
        {
            "id": 99901,
            "idMal": None,
            "title": {"romaji": "Indie Original Animation Duplicate", "english": None},
            "format": "ONA",
            "status": "NOT_YET_RELEASED",
            "episodes": None,
            "averageScore": None,
            "genres": ["Mystery"],
            "description": None,
            "discovery_category": "Upcoming",
        },
        # Record 5: Same title as Kaggle anime_id=6 ("Trigun") but DIFFERENT MAL ID (no title-only matching)
        {
            "id": 77701,
            "idMal": 99999,
            "title": {"romaji": "Trigun", "english": "Trigun"},
            "format": "TV",
            "status": "FINISHED",
            "episodes": 12,
            "averageScore": 75,
            "genres": ["Action", "Sci-Fi"],
            "description": "A different remake or adaptation.",
            "discovery_category": "Recent",
        },
        # Record 6: Another record with idMal=None but different AniList ID (should NOT be merged with Record 3)
        {
            "id": 99902,
            "idMal": None,
            "title": {"romaji": "Another Indie Short", "english": "Another Indie Short"},
            "format": "SPECIAL",
            "status": "FINISHED",
            "episodes": 1,
            "averageScore": 70,
            "genres": ["Comedy"],
            "description": "Short comedy animation.",
            "discovery_category": "Recent",
        },
        # Record 7: Discovery record with format MUSIC (should be filtered out)
        {
            "id": 88801,
            "idMal": 88801,
            "title": {"romaji": "AniList Music MV", "english": "AniList Music MV"},
            "format": "MUSIC",
            "status": "FINISHED",
            "episodes": 1,
            "averageScore": 60,
            "genres": ["Music"],
            "description": "Music video.",
            "discovery_category": "Recent",
        },
        # Record 8: Discovery record with isAdult=True (should be filtered out)
        {
            "id": 88802,
            "idMal": 88802,
            "title": {"romaji": "Adult AniList Hentai", "english": None},
            "format": "OVA",
            "status": "FINISHED",
            "episodes": 1,
            "averageScore": 55,
            "genres": ["Hentai"],
            "isAdult": True,
            "description": "Adult content.",
            "discovery_category": "Recent",
        },
    ]


# ---------------------------------------------------------------------------
# Test Functions
# ---------------------------------------------------------------------------


def test_kaggle_record_preservation():
    print("\n" + "=" * 70)
    print("TEST 1: Kaggle Record Preservation")
    print("=" * 70)

    kaggle_df = make_sample_kaggle_df()
    discovery = [
        {
            "id": 5,
            "idMal": 5,
            "title": {"romaji": "DIFFERENT TITLE SHOULD NOT OVERWRITE"},
            "format": "TV",
            "status": "FINISHED",
            "episodes": 999,
            "averageScore": 82,
            "discovery_category": "Recent",
        }
    ]

    combined, stats = merge_discovery_into_kaggle(kaggle_df, discovery)

    row5 = combined[combined["anime_id"] == 5.0].iloc[0]
    report("Kaggle row count preserved (5 rows)", len(combined) == 5, f"got {len(combined)}")
    report("Kaggle Name NOT overwritten", row5["Name"] == "Cowboy Bebop: Tengoku no Tobira", f"got {row5['Name']}")
    report("Kaggle Type NOT overwritten", row5["Type"] == "Movie", f"got {row5['Type']}")
    report("Kaggle Episodes NOT overwritten", row5["Episodes"] == 1.0, f"got {row5['Episodes']}")
    report("Kaggle Score NOT overwritten", row5["Score"] == 8.38, f"got {row5['Score']}")
    report("Kaggle Studios NOT overwritten", row5["Studios"] == "Bones", f"got {row5['Studios']}")


def test_mal_id_matching():
    print("\n" + "=" * 70)
    print("TEST 2: MAL ID Matching & Provenance Enrichment")
    print("=" * 70)

    kaggle_df = make_sample_kaggle_df()
    discovery = [
        {
            "id": 505,
            "idMal": 5,
            "title": {"romaji": "Cowboy Bebop: Tengoku no Tobira"},
            "format": "MOVIE",
            "status": "FINISHED",
            "episodes": 1,
            "averageScore": 82,
            "discovery_category": "Recent",
        }
    ]

    combined, stats = merge_discovery_into_kaggle(kaggle_df, discovery)
    row5 = combined[combined["anime_id"] == 5.0].iloc[0]

    report("Did not append duplicate row (5 rows total)", len(combined) == 5, f"got {len(combined)}")
    report("Records matched to Kaggle is 1", stats["records_matched_to_kaggle"] == 1, f"got {stats['records_matched_to_kaggle']}")
    report("Kaggle anilist_id updated to 505", row5["anilist_id"] == 505.0, f"got {row5['anilist_id']}")
    report("Kaggle discovery_category updated to Recent", row5["discovery_category"] == "Recent", f"got {row5['discovery_category']}")
    report("Kaggle data_source set to kaggle+anilist", row5["data_source"] == "kaggle+anilist", f"got {row5['data_source']}")
    report("Kaggle AniList Score populated (82.0)", row5["AniList Score"] == 82.0, f"got {row5['AniList Score']}")


def test_anilist_only_records_missing_mal_id():
    print("\n" + "=" * 70)
    print("TEST 3: AniList-only Records with Missing MAL IDs")
    print("=" * 70)

    kaggle_df = make_sample_kaggle_df()
    discovery = [
        {
            "id": 99901,
            "idMal": None,
            "title": {"romaji": "Indie Original Animation", "english": None},
            "format": "ONA",
            "status": "NOT_YET_RELEASED",
            "episodes": None,
            "averageScore": None,
            "genres": ["Mystery"],
            "discovery_category": "Upcoming",
        }
    ]

    combined, stats = merge_discovery_into_kaggle(kaggle_df, discovery)
    new_row = combined[combined["anilist_id"] == 99901.0].iloc[0]

    report("Row added to catalog (6 rows total)", len(combined) == 6, f"got {len(combined)}")
    report("New record count is 1", stats["new_anilist_only_records_added"] == 1, f"got {stats['new_anilist_only_records_added']}")
    report("anime_id is NaN (not fabricated)", pd.isna(new_row["anime_id"]), f"got {new_row['anime_id']}")
    report("data_source is 'anilist'", new_row["data_source"] == "anilist", f"got {new_row['data_source']}")
    report("discovery_category is 'Upcoming'", new_row["discovery_category"] == "Upcoming", f"got {new_row['discovery_category']}")
    report("Score is NaN (unavailable Kaggle score)", pd.isna(new_row["Score"]), f"got {new_row['Score']}")


def test_deduplication_by_anilist_id():
    print("\n" + "=" * 70)
    print("TEST 4: Deduplication by AniList ID")
    print("=" * 70)

    kaggle_df = make_sample_kaggle_df()
    discovery = [
        {
            "id": 99901,
            "idMal": None,
            "title": {"romaji": "Original Copy 1"},
            "discovery_category": "Upcoming",
        },
        {
            "id": 99901,
            "idMal": None,
            "title": {"romaji": "Duplicate Copy 2"},
            "discovery_category": "Upcoming",
        },
    ]

    combined, stats = merge_discovery_into_kaggle(kaggle_df, discovery)

    report("Duplicates prevented count is 1", stats["duplicates_prevented"] == 1, f"got {stats['duplicates_prevented']}")
    report("dup_by_anilist_id is 1", stats["dup_by_anilist_id"] == 1, f"got {stats['dup_by_anilist_id']}")
    report("Only 1 new row added (total 6 rows)", len(combined) == 6, f"got {len(combined)}")


def test_no_title_only_matching():
    print("\n" + "=" * 70)
    print("TEST 5: No Title-Only Matching")
    print("=" * 70)

    kaggle_df = make_sample_kaggle_df()
    # "Trigun" exists in Kaggle with anime_id=6
    # This discovery record has title "Trigun" but idMal=99999
    discovery = [
        {
            "id": 77701,
            "idMal": 99999,
            "title": {"romaji": "Trigun", "english": "Trigun"},
            "format": "TV",
            "discovery_category": "Recent",
        }
    ]

    combined, stats = merge_discovery_into_kaggle(kaggle_df, discovery)

    # Kaggle Trigun (anime_id=6) must be untouched
    orig_trigun = combined[combined["anime_id"] == 6.0].iloc[0]
    report("Original Trigun anime_id=6 preserved", orig_trigun["Name"] == "Trigun")
    report("Original Trigun anilist_id NOT set to 77701", pd.isna(orig_trigun["anilist_id"]))

    # New Trigun must exist as separate record with anime_id=99999
    new_trigun = combined[combined["anime_id"] == 99999.0].iloc[0]
    report("New Trigun added as separate row (anime_id=99999)", new_trigun["anilist_id"] == 77701.0)
    report("Records matched to Kaggle is 0", stats["records_matched_to_kaggle"] == 0)


def test_null_identifier_handling():
    print("\n" + "=" * 70)
    print("TEST 6: Null Identifier Handling (Missing IDs Not Merged)")
    print("=" * 70)

    kaggle_df = make_sample_kaggle_df()
    discovery = [
        {
            "id": 10001,
            "idMal": None,
            "title": {"romaji": "Indie 1"},
            "discovery_category": "Upcoming",
        },
        {
            "id": 10002,
            "idMal": None,
            "title": {"romaji": "Indie 2"},
            "discovery_category": "Upcoming",
        },
    ]

    combined, stats = merge_discovery_into_kaggle(kaggle_df, discovery)

    report("Both records added (total 7 rows)", len(combined) == 7, f"got {len(combined)}")
    report("New records added is 2", stats["new_anilist_only_records_added"] == 2)
    report("Duplicates prevented is 0", stats["duplicates_prevented"] == 0)
    report("Both have distinct anilist_ids [10001, 10002]", set(combined["anilist_id"].dropna()).issuperset({10001.0, 10002.0}))


def test_schema_consistency():
    print("\n" + "=" * 70)
    print("TEST 7: Schema Consistency")
    print("=" * 70)

    kaggle_df = make_sample_kaggle_df()
    discovery = make_sample_discovery_records()

    combined, stats = merge_discovery_into_kaggle(kaggle_df, discovery)
    filtered, f_stats = filter_catalog_records(combined)

    report("Columns match UNIFIED_SCHEMA_COLUMNS exactly", list(filtered.columns) == UNIFIED_SCHEMA_COLUMNS)
    report("Column count is exactly 18", len(filtered.columns) == 18)


def test_music_and_rx_hentai_filtering():
    print("\n" + "=" * 70)
    print("TEST 8: Music & Rx - Hentai Filtering")
    print("=" * 70)

    kaggle_df = make_sample_kaggle_df()
    discovery = make_sample_discovery_records()

    combined, _ = merge_discovery_into_kaggle(kaggle_df, discovery)
    filtered, stats = filter_catalog_records(combined)

    # Check that no Music records remain
    has_music = (filtered["Type"].fillna("").str.lower() == "music").any()
    report("No Type = Music records in filtered catalog", not has_music)

    # Check that no Rx - Hentai records remain
    has_hentai = (filtered["Rating"].fillna("").str.lower() == "rx - hentai").any()
    report("No Rating = Rx - Hentai records in filtered catalog", not has_hentai)

    # Check stats accounting
    report("stats['excluded_music'] >= 2 (Kaggle music + AniList music)", stats["excluded_music"] >= 2, f"got {stats['excluded_music']}")
    report("stats['excluded_rx_hentai'] >= 2 (Kaggle hentai + AniList hentai)", stats["excluded_rx_hentai"] >= 2, f"got {stats['excluded_rx_hentai']}")
    report("total_records_excluded matches sum", stats["total_records_excluded"] == stats["excluded_music"] + stats["excluded_rx_hentai"])


def test_unknown_ratings_preservation():
    print("\n" + "=" * 70)
    print("TEST 9: Unknown Ratings & Safe Non-Hentai Ratings Preservation")
    print("=" * 70)

    test_df = pd.DataFrame([
        {"Type": "TV", "Rating": "PG-13 - Teens 13 or older"},
        {"Type": "TV", "Rating": "G - All Ages"},
        {"Type": "Movie", "Rating": "PG - Children"},
        {"Type": "TV", "Rating": "R - 17+ (violence & profanity)"},
        {"Type": "OVA", "Rating": "R+ - Mild Nudity"},
        {"Type": "ONA", "Rating": "Unknown"},
        {"Type": "Special", "Rating": None},
        {"Type": "TV", "Rating": np.nan},
        {"Type": "Music", "Rating": "G - All Ages"},  # Should be filtered by Music
        {"Type": "OVA", "Rating": "Rx - Hentai"},     # Should be filtered by Hentai
    ])

    filtered, stats = filter_catalog_records(test_df)

    report("Kept exactly 8 safe rating rows (excluded 2)", len(filtered) == 8, f"got {len(filtered)}")
    report("PG-13 preserved", (filtered["Rating"] == "PG-13 - Teens 13 or older").any())
    report("G preserved", (filtered["Rating"] == "G - All Ages").any())
    report("PG preserved", (filtered["Rating"] == "PG - Children").any())
    report("R - 17+ preserved", (filtered["Rating"] == "R - 17+ (violence & profanity)").any())
    report("R+ preserved", (filtered["Rating"] == "R+ - Mild Nudity").any())
    report("Unknown preserved", (filtered["Rating"] == "Unknown").any())
    report("NaN/None preserved", filtered["Rating"].isna().sum() == 2)


def test_upcoming_anime_with_missing_metadata():
    print("\n" + "=" * 70)
    print("TEST 10: Upcoming Anime with Missing Metadata Retained")
    print("=" * 70)

    upcoming_record = {
        "id": 999999,
        "idMal": None,
        "title": {"romaji": "TBA Upcoming Project", "english": None},
        "format": "TV",
        "status": "NOT_YET_RELEASED",
        "episodes": None,
        "averageScore": None,
        "genres": None,
        "description": None,
        "discovery_category": "Upcoming",
    }

    converted = convert_anilist_record_to_unified(upcoming_record)
    df_candidate = pd.DataFrame([converted])
    filtered, _ = filter_catalog_records(df_candidate)

    report("Upcoming record with missing metadata NOT filtered out", len(filtered) == 1)
    row = filtered.iloc[0]
    report("Name preserved", row["Name"] == "TBA Upcoming Project")
    report("Score is NaN", pd.isna(row["Score"]))
    report("Episodes is NaN", pd.isna(row["Episodes"]))
    report("Synopsis is NaN", pd.isna(row["Synopsis"]))
    report("discovery_category is Upcoming", row["discovery_category"] == "Upcoming")


def test_build_report_accuracy():
    print("\n" + "=" * 70)
    print("TEST 11: Build Report Reconciliation Accuracy")
    print("=" * 70)

    kaggle_df = make_sample_kaggle_df()
    discovery = make_sample_discovery_records()

    # Run in-memory build
    with patch("src.data.catalog_builder.os.path.exists", return_value=True), \
         patch("src.data.catalog_builder.pd.read_csv") as mock_read_csv:
        mock_read_csv.return_value = kaggle_df
        catalog_df, report_df = build_unified_catalog(
            kaggle_enriched_path="dummy_enriched.csv",
            enrichment_report_path="dummy_report.csv",
            output_catalog_path="",  # do not write to disk
            output_report_path="",
            discovery_records=discovery,
            fetch_discovery=False,
            apply_filters=True,
        )

    metrics = dict(zip(report_df["metric"], report_df["value"]))

    k_loaded = metrics["kaggle_records_loaded"]
    new_added = metrics["new_anilist_only_records_added"]
    candidate_size = metrics["candidate_records_before_filter"]
    excluded = metrics["total_records_excluded"]
    final_rows = metrics["final_catalog_row_count"]

    report("Kaggle records loaded matches input (5)", k_loaded == 5)
    report("Candidate pool equals k_loaded + new_added", candidate_size == k_loaded + new_added)
    report("Final rows equals candidate_size - excluded", final_rows == candidate_size - excluded)
    report("Final rows matches len(catalog_df)", final_rows == len(catalog_df))

    # Check sum of data source matches final_rows
    ds_sum = (
        metrics["data_source_kaggle"]
        + metrics["data_source_kaggle_plus_anilist"]
        + metrics["data_source_anilist"]
    )
    report("Data source counts sum equals final catalog rows", ds_sum == final_rows, f"{ds_sum} vs {final_rows}")


def test_original_source_files_remain_unchanged():
    print("\n" + "=" * 70)
    print("TEST 12: Source Files Remain Unchanged")
    print("=" * 70)

    cleaned_path = "data/processed/anime_cleaned.csv"
    enriched_path = "data/external/anilist/anime_enriched.csv"

    if os.path.exists(cleaned_path):
        mtime_cleaned_before = os.path.getmtime(cleaned_path)
    else:
        mtime_cleaned_before = None

    if os.path.exists(enriched_path):
        mtime_enriched_before = os.path.getmtime(enriched_path)
    else:
        mtime_enriched_before = None

    # Execute build with small mocked sample
    kaggle_df = make_sample_kaggle_df()
    discovery = make_sample_discovery_records()

    with patch("src.data.catalog_builder.os.path.exists", return_value=True), \
         patch("src.data.catalog_builder.pd.read_csv") as mock_read_csv:
        mock_read_csv.return_value = kaggle_df
        build_unified_catalog(
            kaggle_enriched_path="dummy_enriched.csv",
            enrichment_report_path="dummy_report.csv",
            output_catalog_path="",
            output_report_path="",
            discovery_records=discovery,
            fetch_discovery=False,
        )

    if mtime_cleaned_before is not None:
        mtime_cleaned_after = os.path.getmtime(cleaned_path)
        report("anime_cleaned.csv mtime completely unchanged", mtime_cleaned_before == mtime_cleaned_after)

    if mtime_enriched_before is not None:
        mtime_enriched_after = os.path.getmtime(enriched_path)
        report("anime_enriched.csv mtime completely unchanged", mtime_enriched_before == mtime_enriched_after)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("Unified Anime Catalog Builder Test Suite — Phase 6.2.4")
    print("=" * 70)

    test_kaggle_record_preservation()
    test_mal_id_matching()
    test_anilist_only_records_missing_mal_id()
    test_deduplication_by_anilist_id()
    test_no_title_only_matching()
    test_null_identifier_handling()
    test_schema_consistency()
    test_music_and_rx_hentai_filtering()
    test_unknown_ratings_preservation()
    test_upcoming_anime_with_missing_metadata()
    test_build_report_accuracy()
    test_original_source_files_remain_unchanged()

    print("\n" + "=" * 70)
    print(f"RESULTS: {passed} passed, {failed} failed")
    if failed == 0:
        print("ALL TESTS PASSED")
        print("=" * 70)
        sys.exit(0)
    else:
        print("SOME TESTS FAILED")
        print("=" * 70)
        sys.exit(1)
