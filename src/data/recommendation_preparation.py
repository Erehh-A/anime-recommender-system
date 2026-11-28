"""
Recommendation Catalog Preparation Module for Anime Recommender System.

Phase 7.1 — Prepares a recommendation-ready anime catalog from the unified catalog
by addressing data-quality findings from Phase 6.2.5 without modifying original datasets:
    1. Hardens adult-content filtering:
       - Excludes `Rating = Rx - Hentai`
       - Excludes records containing standalone `Hentai` in `Genres` (case-insensitive, word boundary)
       - Excludes `Type = Music`
    2. Prepares and normalizes recommendation text:
       - Cleaned `Genres + Synopsis` with HTML stripping and whitespace normalization
       - Preserves meaningful tokens without fabricating metadata
    3. Analyzes and classifies zero-vector records:
       - Category 1: Missing both Genres and Synopsis
       - Category 2: Text exists but becomes empty after preprocessing
       - Category 3: Text exists but contains only stop words / out-of-vocabulary terms
       - Preserves zero-vector records in the catalog
       - Documents available fallback metadata (Genres, Popularity/Members, Score)
    4. Outputs:
       - `data/external/anilist/recommendation_catalog.csv`
       - `data/external/anilist/recommendation_preparation_report.csv`

Guarantees:
    - Never modifies `data/external/anilist/unified_anime_catalog.csv` or prior datasets.
    - Preserves Kaggle Score (1-10) and AniList Score (0-100) strictly separate.
    - Retains all eligible records including zero-vector records.
"""

import os
import re
import sys
from typing import Any, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.metadata_enrichment import clean_synopsis_text

# Default Paths
DEFAULT_INPUT_CATALOG_PATH = "data/external/anilist/unified_anime_catalog.csv"
DEFAULT_OUTPUT_CATALOG_PATH = "data/external/anilist/recommendation_catalog.csv"
DEFAULT_OUTPUT_REPORT_PATH = "data/external/anilist/recommendation_preparation_report.csv"

# Standalone Hentai regex (word boundary, case-insensitive)
HENTAI_WORD_REGEX = re.compile(r"(?i)\bhentai\b")


def is_standalone_hentai_genre(genre_val: Any) -> bool:
    """
    Check if a genre value contains the standalone 'Hentai' tag.

    Uses both comma-token splitting and word boundary regex to avoid
    accidentally matching words that contain 'hentai' as a substring.

    Args:
        genre_val: String or list or null of genres.

    Returns:
        True if standalone 'Hentai' is present, False otherwise.
    """
    if genre_val is None:
        return False

    if isinstance(genre_val, list):
        return any(str(g).strip().lower() == "hentai" for g in genre_val)

    if pd.isna(genre_val):
        return False

    genre_str = str(genre_val).strip()
    if not genre_str:
        return False

    # Check comma-separated tokens
    tokens = [t.strip().lower() for t in genre_str.split(",") if t.strip()]
    if "hentai" in tokens:
        return True

    # Word boundary regex check
    return bool(HENTAI_WORD_REGEX.search(genre_str))


def clean_genres_for_modeling(genres: Any) -> str:
    """
    Clean genre string for recommendation modeling by removing standalone 'Award Winning'.

    Rules:
        - Parse genre tags as comma-separated tokens.
        - Remove only the exact standalone 'Award Winning' tag (case-insensitive).
        - Preserve all other genres in their original casing and order.
        - Delimiters and whitespace stripped and normalized.
        - Missing, null, or empty genres safely return empty string "".

    Args:
        genres: Raw genres string, list, or NaN.

    Returns:
        Cleaned comma-separated genre string, or empty string.
    """
    if genres is None:
        return ""

    if isinstance(genres, list):
        tokens = [str(g).strip() for g in genres if str(g).strip()]
    else:
        if pd.isna(genres):
            return ""
        genre_str = str(genres).strip()
        if not genre_str:
            return ""
        tokens = [t.strip() for t in genre_str.split(",") if t.strip()]

    filtered_tokens = [t for t in tokens if t.lower() != "award winning"]
    return ", ".join(filtered_tokens)


def normalize_recommendation_text(genres: Any, synopsis: Any) -> str:
    """
    Prepare and normalize modeling text from Genres and Synopsis.

    Rules:
        - Standalone 'Award Winning' genre tag excluded from genres (case-insensitive).
        - Synopsis HTML tags removed and entities unescaped.
        - Legitimate occurrences of words like 'award' or 'winning' in synopsis preserved.
        - Missing values treated safely as empty strings.
        - Delimiters and multiple whitespace collapsed to a single space.
        - Leading and trailing whitespace stripped.

    Args:
        genres: Raw genres string or NaN.
        synopsis: Raw synopsis string or NaN.

    Returns:
        Clean, normalized combined text string.
    """
    # Clean synopsis
    syn_clean = ""
    if synopsis is not None and not pd.isna(synopsis):
        raw_syn = str(synopsis).strip()
        if raw_syn:
            syn_clean = clean_synopsis_text(raw_syn)

    # Clean genres (excluding standalone Award Winning)
    gen_clean = clean_genres_for_modeling(genres)

    # Combine
    if gen_clean and syn_clean:
        combined = f"{gen_clean} {syn_clean}"
    elif gen_clean:
        combined = gen_clean
    elif syn_clean:
        combined = syn_clean
    else:
        combined = ""

    # Normalize whitespace
    normalized = re.sub(r"\s+", " ", combined).strip()
    return normalized


def filter_and_harden_catalog(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Apply hardened catalog filtering rules:
        1. Exclude `Type = Music` (case-insensitive).
        2. Exclude `Rating = Rx - Hentai` (case-insensitive).
        3. Exclude records where `Genres` contains standalone `Hentai` tag.

    Args:
        df: Input DataFrame (e.g. from unified_anime_catalog.csv).

    Returns:
        Tuple of (filtered_df, exclusion_stats_dict).
    """
    # Rule 1: Type == Music
    is_music = df["Type"].fillna("").astype(str).str.strip().str.lower() == "music"

    # Rule 2: Rating == Rx - Hentai
    is_rx_hentai = df["Rating"].fillna("").astype(str).str.strip().str.lower() == "rx - hentai"

    # Rule 3: Standalone Hentai in Genres
    is_genre_hentai = df["Genres"].apply(is_standalone_hentai_genre)

    # De-duplicate reasons:
    # 1. Music exclusions
    music_excl = is_music
    # 2. Rx-Hentai exclusions (that aren't already music)
    rx_hentai_excl = is_rx_hentai & ~music_excl
    # 3. Additional genre-based Hentai exclusions (not already caught by Rx-Hentai or Music)
    genre_hentai_excl = is_genre_hentai & ~rx_hentai_excl & ~music_excl

    total_exclude_mask = is_music | is_rx_hentai | is_genre_hentai
    filtered_df = df.loc[~total_exclude_mask].copy().reset_index(drop=True)

    stats = {
        "original_catalog_count": len(df),
        "music_exclusions": int(music_excl.sum()),
        "rx_hentai_exclusions": int(rx_hentai_excl.sum()),
        "additional_genre_hentai_exclusions": int(genre_hentai_excl.sum()),
        "total_records_excluded": int(total_exclude_mask.sum()),
        "final_eligible_catalog_count": len(filtered_df),
    }

    return filtered_df, stats


def analyze_zero_vectors_and_fallbacks(
    df: pd.DataFrame,
    combined_series: pd.Series,
) -> dict[str, Any]:
    """
    Analyze TF-IDF vectorization and classify zero-vector records.

    Categories:
        - Category 1: Missing both Genres and Synopsis (empty text).
        - Category 2: Text exists but becomes empty after preprocessing.
        - Category 3: Text exists but contains only stop words or OOV terms.

    Also calculates fallback metadata availability for all zero-vector records.

    Args:
        df: Cleaned catalog DataFrame.
        combined_series: Prepared combined text series.

    Returns:
        Dictionary with zero-vector breakdown and fallback metadata statistics.
    """
    # Simulate TF-IDF configuration from experiments
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
    tfidf_matrix = tfidf.fit_transform(combined_series)

    # Row non-zero counts
    row_nnz = np.diff(tfidf_matrix.indptr)
    nonzero_mask = row_nnz > 0
    zero_mask = row_nnz == 0

    nonzero_count = int(nonzero_mask.sum())
    zero_count = int(zero_mask.sum())

    # Text presence
    g_missing = df["Genres"].isna()
    s_missing = df["Synopsis"].isna()
    both_missing = g_missing & s_missing

    is_empty_text = combined_series.str.len() == 0

    # Categorization
    cat1_mask = both_missing
    cat2_mask = (~both_missing) & is_empty_text
    cat3_mask = (~is_empty_text) & zero_mask

    cat1_count = int(cat1_mask.sum())
    cat2_count = int(cat2_mask.sum())
    cat3_count = int(cat3_mask.sum())

    # Fallback analysis on zero-vector records
    zv_df = df.loc[zero_mask]
    zv_has_genres = int(zv_df["Genres"].notna().sum())
    zv_has_synopsis = int(zv_df["Synopsis"].notna().sum())
    zv_has_kaggle_score = int(zv_df["Score"].notna().sum())
    zv_has_anilist_score = int(zv_df["AniList Score"].notna().sum())
    zv_has_members = int(zv_df["Members"].notna().sum())
    zv_has_type = int(zv_df["Type"].notna().sum())
    zv_has_studios = int(zv_df["Studios"].notna().sum())

    # Fallback analysis across entire catalog
    cat_has_genres = int(df["Genres"].notna().sum())
    cat_has_synopsis = int(df["Synopsis"].notna().sum())
    cat_has_kaggle_score = int(df["Score"].notna().sum())
    cat_has_anilist_score = int(df["AniList Score"].notna().sum())
    cat_has_members = int(df["Members"].notna().sum())

    return {
        "nonzero_vector_records": nonzero_count,
        "zero_vector_records": zero_count,
        "usable_percentage": (nonzero_count / len(df)) * 100.0 if len(df) > 0 else 0.0,
        "zero_vector_category_1_both_missing": cat1_count,
        "zero_vector_category_2_empty_after_prep": cat2_count,
        "zero_vector_category_3_stop_words_or_oov": cat3_count,
        "zero_vector_fallback_has_genres": zv_has_genres,
        "zero_vector_fallback_has_synopsis": zv_has_synopsis,
        "zero_vector_fallback_has_kaggle_score": zv_has_kaggle_score,
        "zero_vector_fallback_has_anilist_score": zv_has_anilist_score,
        "zero_vector_fallback_has_members": zv_has_members,
        "zero_vector_fallback_has_type": zv_has_type,
        "zero_vector_fallback_has_studios": zv_has_studios,
        "catalog_fallback_has_genres": cat_has_genres,
        "catalog_fallback_has_synopsis": cat_has_synopsis,
        "catalog_fallback_has_kaggle_score": cat_has_kaggle_score,
        "catalog_fallback_has_anilist_score": cat_has_anilist_score,
        "catalog_fallback_has_members": cat_has_members,
    }


def prepare_recommendation_catalog(
    input_catalog_path: str = DEFAULT_INPUT_CATALOG_PATH,
    output_catalog_path: str = DEFAULT_OUTPUT_CATALOG_PATH,
    output_report_path: str = DEFAULT_OUTPUT_REPORT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Execute the Phase 7.1 catalog preparation pipeline.

    Steps:
        1. Load `unified_anime_catalog.csv` (20,992 records).
        2. Apply hardened adult filtering (excluding 13 standalone Hentai genre records).
        3. Prepare and normalize recommendation text (`combined_text`).
        4. Analyze zero-vector categories and document fallback strategy inputs.
        5. Save `recommendation_catalog.csv` and `recommendation_preparation_report.csv`.

    Args:
        input_catalog_path: Path to source `unified_anime_catalog.csv`.
        output_catalog_path: Destination path for `recommendation_catalog.csv`.
        output_report_path: Destination path for `recommendation_preparation_report.csv`.

    Returns:
        Tuple of (prepared_catalog_df, preparation_report_df).
    """
    if not os.path.exists(input_catalog_path):
        raise FileNotFoundError(f"Source catalog not found: '{input_catalog_path}'")

    raw_df = pd.read_csv(input_catalog_path)
    original_count = len(raw_df)

    # Step 1: Harden filtering
    clean_df, filter_stats = filter_and_harden_catalog(raw_df)

    # Step 2: Prepare recommendation text
    has_aw_genre = clean_df["Genres"].apply(
        lambda g: "award winning" in [t.strip().lower() for t in str(g).split(",") if t.strip()] if pd.notna(g) else False
    )
    aw_removed_count = int(has_aw_genre.sum())

    combined_text_series = clean_df.apply(
        lambda row: normalize_recommendation_text(row.get("Genres"), row.get("Synopsis")),
        axis=1,
    )
    clean_df["combined_text"] = combined_text_series

    # Step 3: Analyze zero-vectors and fallback inputs
    analysis = analyze_zero_vectors_and_fallbacks(clean_df, combined_text_series)

    # Step 4: Breakdown by data_source and discovery_category
    ds_counts = clean_df["data_source"].value_counts().to_dict()
    cat_counts = {
        "Releasing": int(clean_df["discovery_category"].fillna("").str.contains("Releasing").sum()),
        "Upcoming": int(clean_df["discovery_category"].fillna("").str.contains("Upcoming").sum()),
        "Recent": int(clean_df["discovery_category"].fillna("").str.contains("Recent").sum()),
        "None (Kaggle Catalog)": int(clean_df["discovery_category"].isna().sum()),
    }

    # Step 5: Construct detailed preparation report
    report_rows = [
        {"metric": "original_unified_catalog_count", "value": original_count, "description": "Records loaded from unified_anime_catalog.csv"},
        {"metric": "music_exclusions", "value": filter_stats["music_exclusions"], "description": "Records excluded due to Type=Music"},
        {"metric": "rx_hentai_exclusions", "value": filter_stats["rx_hentai_exclusions"], "description": "Records excluded due to Rating=Rx - Hentai"},
        {"metric": "additional_genre_hentai_exclusions", "value": filter_stats["additional_genre_hentai_exclusions"], "description": "Additional records excluded due to standalone Hentai in Genres"},
        {"metric": "total_records_excluded", "value": filter_stats["total_records_excluded"], "description": "Total records excluded in Phase 7.1"},
        {"metric": "final_eligible_catalog_count", "value": filter_stats["final_eligible_catalog_count"], "description": "Eligible recommendation candidate records"},
        {"metric": "award_winning_genre_tags_removed", "value": aw_removed_count, "description": "Records with standalone 'Award Winning' removed from modeling text"},
        {"metric": "missing_genres_count", "value": int(clean_df["Genres"].isna().sum()), "description": "Eligible records with missing Genres"},
        {"metric": "missing_synopsis_count", "value": int(clean_df["Synopsis"].isna().sum()), "description": "Eligible records with missing Synopsis"},
        {"metric": "both_genres_and_synopsis_missing", "value": int((clean_df["Genres"].isna() & clean_df["Synopsis"].isna()).sum()), "description": "Eligible records with both Genres and Synopsis missing"},
        {"metric": "tfidf_nonzero_vector_records", "value": analysis["nonzero_vector_records"], "description": "Records producing non-zero TF-IDF vectors"},
        {"metric": "tfidf_zero_vector_records", "value": analysis["zero_vector_records"], "description": "Records producing zero TF-IDF vectors (preserved in catalog)"},
        {"metric": "usable_catalog_percentage", "value": f"{analysis['usable_percentage']:.2f}%", "description": "Percentage of catalog with non-zero TF-IDF vectors"},
        {"metric": "zero_vector_cat_1_both_missing", "value": analysis["zero_vector_category_1_both_missing"], "description": "Zero-vectors: missing both Genres and Synopsis"},
        {"metric": "zero_vector_cat_2_empty_after_prep", "value": analysis["zero_vector_category_2_empty_after_prep"], "description": "Zero-vectors: text became empty after preprocessing"},
        {"metric": "zero_vector_cat_3_stop_words_or_oov", "value": analysis["zero_vector_category_3_stop_words_or_oov"], "description": "Zero-vectors: text contains only stop words / OOV terms"},
        {"metric": "zero_vector_fallback_has_members", "value": analysis["zero_vector_fallback_has_members"], "description": "Zero-vector records with Members (popularity) metadata available"},
        {"metric": "zero_vector_fallback_has_type", "value": analysis["zero_vector_fallback_has_type"], "description": "Zero-vector records with Type metadata available"},
        {"metric": "zero_vector_fallback_has_kaggle_score", "value": analysis["zero_vector_fallback_has_kaggle_score"], "description": "Zero-vector records with Kaggle Score available"},
        {"metric": "zero_vector_fallback_has_anilist_score", "value": analysis["zero_vector_fallback_has_anilist_score"], "description": "Zero-vector records with AniList Score available"},
        {"metric": "catalog_fallback_has_genres", "value": analysis["catalog_fallback_has_genres"], "description": "Catalog records with Genres available for genre-based fallback"},
        {"metric": "catalog_fallback_has_kaggle_score", "value": analysis["catalog_fallback_has_kaggle_score"], "description": "Catalog records with Kaggle Score available"},
        {"metric": "catalog_fallback_has_anilist_score", "value": analysis["catalog_fallback_has_anilist_score"], "description": "Catalog records with AniList Score available"},
        {"metric": "catalog_fallback_has_members", "value": analysis["catalog_fallback_has_members"], "description": "Catalog records with Members available"},
        {"metric": "data_source_kaggle", "value": ds_counts.get("kaggle", 0), "description": "Eligible records from Kaggle"},
        {"metric": "data_source_kaggle_plus_anilist", "value": ds_counts.get("kaggle+anilist", 0), "description": "Eligible records from Kaggle enriched via AniList"},
        {"metric": "data_source_anilist", "value": ds_counts.get("anilist", 0), "description": "Eligible records newly discovered from AniList"},
        {"metric": "discovery_category_releasing", "value": cat_counts["Releasing"], "description": "Currently airing anime"},
        {"metric": "discovery_category_upcoming", "value": cat_counts["Upcoming"], "description": "Upcoming anime"},
        {"metric": "discovery_category_recent", "value": cat_counts["Recent"], "description": "Recently released anime (past 12 calendar months)"},
        {"metric": "discovery_category_none", "value": cat_counts["None (Kaggle Catalog)"], "description": "Standard Kaggle catalog entries"},
    ]

    report_df = pd.DataFrame(report_rows)

    # Step 6: Persist output files
    if output_catalog_path:
        os.makedirs(os.path.dirname(output_catalog_path), exist_ok=True)
        clean_df.to_csv(output_catalog_path, index=False)

    if output_report_path:
        os.makedirs(os.path.dirname(output_report_path), exist_ok=True)
        report_df.to_csv(output_report_path, index=False)

    return clean_df, report_df


if __name__ == "__main__":
    print("Executing Recommendation Catalog Preparation Pipeline (Phase 7.1)...")
    catalog, report = prepare_recommendation_catalog()
    print(f"\nPreparation complete: {len(catalog):,} records preserved in catalog.")
    print("\n--- Preparation Report ---")
    print(report.to_string(index=False))
