"""
Test suite for Phase 7.1 — Recommendation Catalog Preparation.

Validates:
  1. Adult filtering by rating ('Rx - Hentai') and standalone genre tag ('Hentai').
  2. Case-insensitive Hentai detection ('hentai', 'HENTAI', 'Hentai').
  3. No accidental substring matches ('Hentaiship', 'Nonhentai').
  4. Music exclusion ('Type = Music').
  5. Missing metadata preservation (titles with missing score/episodes/synopsis retained).
  6. Zero-vector record preservation (zero-vector records NOT deleted).
  7. Text normalization (HTML stripping, whitespace normalization, delimiter cleanup).
  8. Score separation (Kaggle Score 1-10 vs AniList Score 0-100 preserved).
  9. Schema and provenance preservation (all 18 columns preserved + combined_text).
  10. Original source catalog immutability (unified_anime_catalog.csv untouched).

Run:
    python tests/test_recommendation_preparation.py
"""

import os
import sys
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.data.recommendation_preparation import (
    filter_and_harden_catalog,
    is_standalone_hentai_genre,
    clean_genres_for_modeling,
    normalize_recommendation_text,
    analyze_zero_vectors_and_fallbacks,
    prepare_recommendation_catalog,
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


def test_hentai_detection_and_no_substring_matches():
    print("\n" + "=" * 70)
    print("TEST 1: Standalone Hentai Detection & Substring Safety")
    print("=" * 70)

    # Valid positive cases
    report("Matches 'Hentai'", is_standalone_hentai_genre("Hentai") is True)
    report("Matches 'hentai'", is_standalone_hentai_genre("hentai") is True)
    report("Matches 'HENTAI'", is_standalone_hentai_genre("HENTAI") is True)
    report("Matches comma list 'Action, Hentai, Sci-Fi'", is_standalone_hentai_genre("Action, Hentai, Sci-Fi") is True)
    report("Matches comma list with whitespace 'Drama , hentai , Fantasy'", is_standalone_hentai_genre("Drama , hentai , Fantasy") is True)
    report("Matches list of genres ['Action', 'Hentai']", is_standalone_hentai_genre(["Action", "Hentai"]) is True)

    # Valid negative cases (no accidental substring match)
    report("Rejects 'Hentaiship'", is_standalone_hentai_genre("Hentaiship") is False)
    report("Rejects 'Nonhentai'", is_standalone_hentai_genre("Nonhentai") is False)
    report("Rejects 'Action, Hentaiship, Drama'", is_standalone_hentai_genre("Action, Hentaiship, Drama") is False)
    report("Rejects empty string", is_standalone_hentai_genre("") is False)
    report("Rejects whitespace-only", is_standalone_hentai_genre("   ") is False)
    report("Rejects None", is_standalone_hentai_genre(None) is False)
    report("Rejects np.nan", is_standalone_hentai_genre(np.nan) is False)


def test_filtering_music_and_adult():
    print("\n" + "=" * 70)
    print("TEST 2: Hardened Filtering (Music, Rx-Hentai, Standalone Genre)")
    print("=" * 70)

    df_sample = pd.DataFrame([
        {"Name": "Valid Anime", "Type": "TV", "Rating": "PG-13", "Genres": "Action, Comedy"},
        {"Name": "Music Anime", "Type": "Music", "Rating": "G", "Genres": "Music"},
        {"Name": "Rx-Hentai Anime", "Type": "OVA", "Rating": "Rx - Hentai", "Genres": "Drama"},
        {"Name": "Genre Hentai Anime", "Type": "OVA", "Rating": "R+ - Mild Nudity", "Genres": "Comedy, Hentai"},
        {"Name": "Substring Safe Anime", "Type": "TV", "Rating": "PG-13", "Genres": "Hentaiship, Drama"},
    ])

    filtered, stats = filter_and_harden_catalog(df_sample)

    report("Final eligible count is 2", len(filtered) == 2, f"got {len(filtered)}")
    report("Music exclusions is 1", stats["music_exclusions"] == 1, f"got {stats['music_exclusions']}")
    report("Rx-Hentai exclusions is 1", stats["rx_hentai_exclusions"] == 1, f"got {stats['rx_hentai_exclusions']}")
    report("Additional genre-based Hentai exclusions is 1", stats["additional_genre_hentai_exclusions"] == 1, f"got {stats['additional_genre_hentai_exclusions']}")
    report("Total records excluded is 3", stats["total_records_excluded"] == 3)
    
    surviving_names = set(filtered["Name"].tolist())
    report("Valid Anime preserved", "Valid Anime" in surviving_names)
    report("Substring Safe Anime preserved", "Substring Safe Anime" in surviving_names)
    report("Genre Hentai Anime excluded", "Genre Hentai Anime" not in surviving_names)


def test_text_normalization():
    print("\n" + "=" * 70)
    print("TEST 3: Recommendation Text Preparation & Normalization")
    print("=" * 70)

    # Case 1: HTML stripping & entity unescaping
    genres = "Action, Sci-Fi"
    synopsis = "Humanity has colonized space.<br><br>Bounties await &amp; danger lurks!"
    text = normalize_recommendation_text(genres, synopsis)
    report("HTML <br> tags stripped", "<br>" not in text)
    report("HTML entity &amp; unescaped to &", "&" in text and "&amp;" not in text)
    report("Preserves both genres and synopsis tokens", "Action, Sci-Fi" in text and "Bounties await" in text)

    # Case 2: Whitespace normalization
    raw_syn = "  Lots   of    irregular \n\n whitespace \t here.  "
    norm = normalize_recommendation_text("Action", raw_syn)
    report("Collapses whitespace to single space", "Lots of irregular whitespace here." in norm)
    report("No leading/trailing whitespace", norm == norm.strip())

    # Case 3: Missing inputs handled safely
    report("Both None returns empty string", normalize_recommendation_text(None, None) == "")
    report("Both NaN returns empty string", normalize_recommendation_text(np.nan, np.nan) == "")
    report("Genres only returns genres string", normalize_recommendation_text("Comedy", np.nan) == "Comedy")
    report("Synopsis only returns synopsis string", normalize_recommendation_text(np.nan, "Good anime.") == "Good anime.")


def test_zero_vector_and_fallback_analysis():
    print("\n" + "=" * 70)
    print("TEST 4: Zero-Vector Categorization & Fallback Availability")
    print("=" * 70)

    df_test = pd.DataFrame([
        # Row 0: Normal usable record
        {"Genres": "Action, Sci-Fi", "Synopsis": "Bebop space bounty hunters.", "Score": 8.75, "AniList Score": 86.0, "Members": 100000.0, "Type": "TV", "Studios": "Sunrise"},
        # Row 1: Cat 1 zero-vector (both missing)
        {"Genres": np.nan, "Synopsis": np.nan, "Score": np.nan, "AniList Score": np.nan, "Members": 500.0, "Type": "TV", "Studios": np.nan},
        # Row 2: Cat 3 zero-vector (only English stop words)
        {"Genres": np.nan, "Synopsis": "Of it and the.", "Score": np.nan, "AniList Score": np.nan, "Members": 250.0, "Type": "Movie", "Studios": "Studio A"},
    ])

    comb = df_test.apply(lambda r: normalize_recommendation_text(r["Genres"], r["Synopsis"]), axis=1)
    analysis = analyze_zero_vectors_and_fallbacks(df_test, comb)

    report("Nonzero vector count is 1", analysis["nonzero_vector_records"] == 1)
    report("Zero vector count is 2", analysis["zero_vector_records"] == 2)
    report("Category 1 count is 1", analysis["zero_vector_category_1_both_missing"] == 1)
    report("Category 3 count is 1", analysis["zero_vector_category_3_stop_words_or_oov"] == 1)
    report("Zero-vectors have Members fallback (2/2)", analysis["zero_vector_fallback_has_members"] == 2)
    report("Zero-vectors have Type fallback (2/2)", analysis["zero_vector_fallback_has_type"] == 2)


def test_schema_and_score_separation():
    print("\n" + "=" * 70)
    print("TEST 5: Schema, Provenance & Score Separation")
    print("=" * 70)

    cat_path = "data/external/anilist/unified_anime_catalog.csv"
    if os.path.exists(cat_path):
        clean_df, report_df = prepare_recommendation_catalog(
            input_catalog_path=cat_path,
            output_catalog_path="",
            output_report_path="",
        )

        # Check column retention
        report("All 18 original columns retained", all(col in clean_df.columns for col in [
            "anime_id", "anilist_id", "Name", "English name", "Image URL", "Genres",
            "Synopsis", "Type", "Episodes", "Score", "AniList Score", "Scored By",
            "Members", "Studios", "Source", "Rating", "discovery_category", "data_source"
        ]))
        report("'combined_text' column added", "combined_text" in clean_df.columns)

        # Score separation: Kaggle vs AniList
        k_score = clean_df["Score"].dropna()
        al_score = clean_df["AniList Score"].dropna()
        report("Kaggle score max <= 10.0", k_score.max() <= 10.0)
        report("AniList score max <= 100.0 and > 10.0", al_score.max() <= 100.0 and al_score.max() > 10.0)
        report("Scores remain in separate columns", clean_df["Score"] is not clean_df["AniList Score"])

        # Check total count
        report("Excluded exactly 13 Hentai genre records (20,979 final)", len(clean_df) == 20979)
        report("No standalone Hentai in Genres remaining", clean_df["Genres"].apply(is_standalone_hentai_genre).sum() == 0)


def test_award_winning_genre_removal():
    print("\n" + "=" * 70)
    print("TEST 7: Standalone 'Award Winning' Genre Removal (Phase 7.3.1)")
    print("=" * 70)

    # 1. Exact standalone removal
    g1 = clean_genres_for_modeling("Action, Award Winning, Sci-Fi")
    report("Exact removal from 'Action, Award Winning, Sci-Fi'", g1 == "Action, Sci-Fi", f"got '{g1}'")

    # 2. Case-insensitive matching
    g2 = clean_genres_for_modeling("Drama, award winning, Fantasy")
    report("Matches lowercase 'award winning'", g2 == "Drama, Fantasy", f"got '{g2}'")
    g3 = clean_genres_for_modeling("AWARD WINNING, Comedy")
    report("Matches uppercase 'AWARD WINNING'", g3 == "Comedy", f"got '{g3}'")

    # 3. Only 'Award Winning' returns empty string
    g4 = clean_genres_for_modeling("Award Winning")
    report("Standalone single 'Award Winning' returns empty string", g4 == "", f"got '{g4}'")
    g5 = clean_genres_for_modeling("  award winning  ")
    report("Whitespace-padded 'award winning' returns empty string", g5 == "", f"got '{g5}'")

    # 4. List format support
    g6 = clean_genres_for_modeling(["Action", "Award Winning", "Sci-Fi"])
    report("List of genres removes 'Award Winning'", g6 == "Action, Sci-Fi", f"got '{g6}'")

    # 5. Missing and malformed values
    report("None returns empty string", clean_genres_for_modeling(None) == "")
    report("NaN returns empty string", clean_genres_for_modeling(np.nan) == "")
    report("Empty string returns empty string", clean_genres_for_modeling("") == "")
    report("Whitespace string returns empty string", clean_genres_for_modeling("   ") == "")

    # 6. Legitimate synopsis occurrences of award-related words preserved
    syn = "An award-winning director created this winning piece that won an award."
    norm_text = normalize_recommendation_text("Action, Award Winning, Sci-Fi", syn)
    report("Removes Award Winning from genres in combined_text", "Award Winning" not in norm_text)
    report("Preserves Action and Sci-Fi in combined_text", "Action, Sci-Fi" in norm_text)
    report("Preserves 'award-winning' in synopsis", "award-winning director" in norm_text)
    report("Preserves 'winning' in synopsis", "winning piece" in norm_text)
    report("Preserves 'won an award' in synopsis", "won an award" in norm_text)

    # 7. Non-standalone genre safety (does not delete if part of another phrase)
    g7 = clean_genres_for_modeling("Award Winning Animation, Action")
    report("Preserves non-standalone 'Award Winning Animation'", g7 == "Award Winning Animation, Action", f"got '{g7}'")

    # 8. Recommendation catalog verification
    cat = pd.read_csv("data/external/anilist/recommendation_catalog.csv")
    has_aw_genre = cat["Genres"].fillna("").apply(
        lambda g: "award winning" in [t.strip().lower() for t in str(g).split(",") if t.strip()]
    )
    report("Original Genres metadata still retains Award Winning (241 titles)", has_aw_genre.sum() == 241)

    # Check that Cowboy Bebop combined_text does not contain 'Award Winning'
    cb = cat[cat["anime_id"] == 1].iloc[0]
    report("Cowboy Bebop combined_text excludes 'Award Winning'", "Award Winning" not in cb["combined_text"])
    report("Cowboy Bebop combined_text begins with 'Action, Sci-Fi'", cb["combined_text"].startswith("Action, Sci-Fi"))


def test_source_file_immutability():
    print("\n" + "=" * 70)
    print("TEST 6: Source File Immutability")
    print("=" * 70)

    unified_path = "data/external/anilist/unified_anime_catalog.csv"
    if os.path.exists(unified_path):
        mtime_before = os.path.getmtime(unified_path)

        # Run preparation
        prepare_recommendation_catalog(
            input_catalog_path=unified_path,
            output_catalog_path="",
            output_report_path="",
        )

        mtime_after = os.path.getmtime(unified_path)
        report("unified_anime_catalog.csv mtime completely unchanged", mtime_before == mtime_after)


if __name__ == "__main__":
    print("=" * 70)
    print("Recommendation Catalog Preparation Test Suite — Phase 7.1")
    print("=" * 70)

    test_hentai_detection_and_no_substring_matches()
    test_filtering_music_and_adult()
    test_text_normalization()
    test_zero_vector_and_fallback_analysis()
    test_schema_and_score_separation()
    test_award_winning_genre_removal()
    test_source_file_immutability()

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
