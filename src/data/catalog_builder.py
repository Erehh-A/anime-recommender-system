"""
Unified Anime Catalog Builder for the Anime Recommender System.

Combines the authoritative enriched Kaggle dataset (`data/external/anilist/anime_enriched.csv`)
with AniList discovery records (Recent, Releasing, Upcoming) into a single unified catalog:
    - Output catalog: `data/external/anilist/unified_anime_catalog.csv`
    - Build report:   `data/external/anilist/catalog_build_report.csv`

Core Guarantees:
    1. Kaggle Baseline Preservation:
       - Uses `anime_enriched.csv` as the authoritative Kaggle dataset.
       - Every existing Kaggle record and metadata field is preserved.
       - Does NOT modify `anime_cleaned.csv` or `anime_enriched.csv`.
       - Keeps Kaggle `Score` (1-10) and `AniList Score` (0-100) strictly separate.
    2. AniList Discovery Integration:
       - Bounded or complete fetching across Airing, Upcoming, and Recent anime.
       - Maps AniList records to Kaggle records ONLY using MAL ID (`idMal` <-> `anime_id`).
       - Never matches records by title alone.
       - Discovery records matching existing Kaggle records enrich provenance without duplicating rows.
       - Discovery records without a MAL ID are retained as separate AniList-only records,
         deduplicating strictly by AniList ID (`id`).
       - Never merges records with missing identifiers based on null values.
       - Never fabricates MAL IDs for AniList-only records (missing MAL ID remains null/NaN).
    3. Unified Schema (18 columns):
       ['anime_id', 'anilist_id', 'Name', 'English name', 'Image URL', 'Genres',
        'Synopsis', 'Type', 'Episodes', 'Score', 'AniList Score', 'Scored By',
        'Members', 'Studios', 'Source', 'Rating', 'discovery_category', 'data_source']
    4. Recommendation Catalog Filtering:
       - Excludes `Type = Music` records.
       - Excludes `Rx - Hentai` records (including AniList adult content / Hentai genre).
       - Preserves all other ratings, including unknown / null ratings.
       - Preserves upcoming anime and records with missing scores, synopsis, or episode counts.
    5. Build Report Provenance:
       - Reconciles every input, matched, added, prevented, excluded, and final count.

Usage:
    from src.data.catalog_builder import build_unified_catalog

    catalog_df, report_df = build_unified_catalog(max_pages_per_category=2)
"""

import html
import logging
import os
import re
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from src.data.anilist_fetcher import (
    MAX_PER_PAGE,
    deduplicate_anime_records,
    fetch_airing_anime,
    fetch_all_discovery_categories,
    fetch_recent_anime,
    fetch_upcoming_anime,
)
from src.data.metadata_enrichment import (
    FORMAT_TO_KAGGLE_TYPE,
    clean_synopsis_text,
    extract_studio_names,
    map_format_to_type,
)

logger = logging.getLogger("catalog_builder")

# ---------------------------------------------------------------------------
# Constants & Unified Schema
# ---------------------------------------------------------------------------

DEFAULT_KAGGLE_ENRICHED_PATH = "data/external/anilist/anime_enriched.csv"
DEFAULT_ENRICHMENT_REPORT_PATH = "data/external/anilist/enrichment_report.csv"
DEFAULT_OUTPUT_CATALOG_PATH = "data/external/anilist/unified_anime_catalog.csv"
DEFAULT_OUTPUT_REPORT_PATH = "data/external/anilist/catalog_build_report.csv"

UNIFIED_SCHEMA_COLUMNS = [
    "anime_id",
    "anilist_id",
    "Name",
    "English name",
    "Image URL",
    "Genres",
    "Synopsis",
    "Type",
    "Episodes",
    "Score",
    "AniList Score",
    "Scored By",
    "Members",
    "Studios",
    "Source",
    "Rating",
    "discovery_category",
    "data_source",
]


# ---------------------------------------------------------------------------
# Record Conversion & Formatting
# ---------------------------------------------------------------------------


def convert_anilist_record_to_unified(record: dict[str, Any]) -> dict[str, Any]:
    """
    Convert a raw AniList media dictionary into a single unified catalog row dict.

    Field mapping:
        - anime_id:           idMal (real integer or np.nan; NEVER fabricated)
        - anilist_id:         id (AniList integer ID)
        - Name:               romaji title, fallback to english, fallback to native
        - English name:       english title (or np.nan if missing)
        - Image URL:          coverImage.extraLarge or coverImage.large (or np.nan)
        - Genres:             comma-separated genres string (or np.nan)
        - Synopsis:           cleaned HTML-free description (or np.nan)
        - Type:               format mapped via FORMAT_TO_KAGGLE_TYPE (or np.nan)
        - Episodes:           episodes float (or np.nan)
        - Score:              np.nan (unavailable Kaggle MAL score)
        - AniList Score:      averageScore float 0-100 (or np.nan)
        - Scored By:          np.nan (unavailable Kaggle MAL metric)
        - Members:            np.nan (unavailable Kaggle MAL metric)
        - Studios:            extracted studio names (or np.nan)
        - Source:             source string (or np.nan)
        - Rating:             'Rx - Hentai' if adult/hentai, else np.nan
        - discovery_category: discovery_category or category_source (or np.nan)
        - data_source:        'anilist'

    Args:
        record: Raw or partially flattened AniList media dictionary.

    Returns:
        Dictionary conforming to UNIFIED_SCHEMA_COLUMNS.
    """
    # MAL ID (real ID only, never fabricated)
    mal_id_val = record.get("idMal")
    anime_id = float(mal_id_val) if (mal_id_val is not None and not pd.isna(mal_id_val)) else np.nan

    # AniList ID
    al_id_val = record.get("id")
    anilist_id = float(al_id_val) if (al_id_val is not None and not pd.isna(al_id_val)) else np.nan

    # Title resolution
    title_obj = record.get("title")
    if isinstance(title_obj, dict):
        romaji = title_obj.get("romaji")
        english = title_obj.get("english")
        native = title_obj.get("native")
        name = romaji or english or native or "Unknown"
        english_name = english if english else np.nan
    elif isinstance(title_obj, str):
        name = title_obj
        english_name = record.get("title_english") or np.nan
    else:
        name = record.get("Name") or record.get("title_romaji") or "Unknown"
        english_name = record.get("English name") or record.get("title_english") or np.nan

    # Image URL
    cover = record.get("coverImage")
    image_url = np.nan
    if isinstance(cover, dict):
        image_url = cover.get("extraLarge") or cover.get("large") or np.nan
    elif isinstance(record.get("Image URL"), str):
        image_url = record.get("Image URL")

    # Genres
    raw_genres = record.get("genres")
    if isinstance(raw_genres, list):
        genres = ", ".join(raw_genres) if raw_genres else np.nan
    elif isinstance(raw_genres, str) and raw_genres.strip():
        genres = raw_genres.strip()
    else:
        genres = np.nan

    # Synopsis (clean HTML)
    raw_desc = record.get("description") or record.get("Synopsis")
    synopsis = clean_synopsis_text(raw_desc) if raw_desc else np.nan

    # Type / Format
    raw_format = record.get("format") or record.get("Type")
    type_val = map_format_to_type(raw_format) if raw_format else np.nan

    # Episodes
    ep_val = record.get("episodes") or record.get("Episodes")
    episodes = float(ep_val) if (ep_val is not None and not pd.isna(ep_val)) else np.nan

    # AniList Score (0-100 scale)
    avg_score = record.get("averageScore") or record.get("AniList Score")
    anilist_score = float(avg_score) if (avg_score is not None and not pd.isna(avg_score)) else np.nan

    # Studios
    raw_studios = record.get("studios")
    if isinstance(raw_studios, dict):
        studios = extract_studio_names(raw_studios)
    elif isinstance(record.get("Studios"), str):
        studios = record.get("Studios")
    else:
        studios = np.nan

    # Rating & Adult detection
    is_adult = record.get("isAdult") is True
    has_hentai_genre = bool(
        raw_genres
        and any(str(g).strip().lower() == "hentai" for g in (raw_genres if isinstance(raw_genres, list) else [raw_genres]))
    )
    raw_rating = str(record.get("Rating") or "").strip()
    if is_adult or has_hentai_genre or raw_rating.lower() == "rx - hentai":
        rating = "Rx - Hentai"
    elif raw_rating:
        rating = raw_rating
    else:
        rating = np.nan

    # Discovery Category & Data Source
    cat = (
        record.get("discovery_category")
        or record.get("category_source")
        or np.nan
    )

    return {
        "anime_id": anime_id,
        "anilist_id": anilist_id,
        "Name": name,
        "English name": english_name,
        "Image URL": image_url,
        "Genres": genres,
        "Synopsis": synopsis,
        "Type": type_val,
        "Episodes": episodes,
        "Score": np.nan,  # Unavailable Kaggle MAL score
        "AniList Score": anilist_score,
        "Scored By": np.nan,
        "Members": np.nan,
        "Studios": studios,
        "Source": record.get("source") or np.nan,
        "Rating": rating,
        "discovery_category": cat,
        "data_source": "anilist",
    }


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def filter_catalog_records(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Apply catalog recommendation exclusion rules:
        1. Exclude `Type = Music` (case-insensitive).
        2. Exclude `Rx - Hentai` records (from Kaggle Rating or AniList adult classification).
        3. Preserve all other ratings (PG-13, G, PG, R-17+, R+, unknown, NaN).
        4. Preserve records with missing scores, synopsis, episode counts, or release dates.
        5. Preserve upcoming anime.

    Args:
        df: DataFrame containing catalog candidates.

    Returns:
        A tuple of (filtered_df, filter_stats_dict) where filter_stats_dict contains:
            - excluded_music: Count of records excluded due to Type == 'Music'
            - excluded_rx_hentai: Count of records excluded due to Rating == 'Rx - Hentai'
            - total_records_excluded: Total records excluded
    """
    # Rule 1: Type == Music
    is_music = df["Type"].fillna("").astype(str).str.strip().str.lower() == "music"

    # Rule 2: Rating == Rx - Hentai
    is_hentai = df["Rating"].fillna("").astype(str).str.strip().str.lower() == "rx - hentai"

    # Check overlaps (music and hentai simultaneously)
    both = is_music & is_hentai

    music_only = is_music & ~both
    hentai_only = is_hentai & ~both

    # Detailed accounting
    count_music = int(is_music.sum())
    count_hentai = int(is_hentai.sum())
    count_both = int(both.sum())

    # Total excluded mask
    exclude_mask = is_music | is_hentai
    total_excluded = int(exclude_mask.sum())

    filtered_df = df.loc[~exclude_mask].copy().reset_index(drop=True)

    filter_stats = {
        "excluded_music": count_music,
        "excluded_rx_hentai": count_hentai,
        "excluded_both_music_and_hentai": count_both,
        "total_records_excluded": total_excluded,
    }

    logger.info(
        "Catalog filtering: excluded %d records (%d Music, %d Rx - Hentai, %d Both). Remaining: %d",
        total_excluded,
        count_music,
        count_hentai,
        count_both,
        len(filtered_df),
    )

    return filtered_df, filter_stats


# ---------------------------------------------------------------------------
# Deduplication & Catalog Merging
# ---------------------------------------------------------------------------


def merge_discovery_into_kaggle(
    kaggle_df: pd.DataFrame,
    discovery_records: list[dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Merge AniList discovery records into the authoritative Kaggle dataset.

    Matching & Deduplication Rules:
        1. Match AniList discovery records to existing Kaggle records using
           MAL ID (`idMal` <-> `anime_id`) ONLY.
        2. Never match records by title alone.
        3. If a discovery record matches a Kaggle record:
           - Do NOT append a duplicate row.
           - Do NOT overwrite existing Kaggle metadata.
           - Retain discovery category/provenance (update anilist_id, discovery_category,
             mark data_source='kaggle+anilist', populate AniList Score if Kaggle's was NaN).
           - Register AniList ID to prevent future duplicate AniList-only records.
        4. If a discovery record has no MAL ID (`idMal is None`):
           - Retain as a separate AniList-only record.
           - Deduplicate strictly by AniList ID (`id`).
           - Never merge records with missing identifiers based only on null values.
           - Set `anime_id = np.nan` (NEVER fabricate MAL IDs).
        5. If a discovery record has a MAL ID not present in Kaggle:
           - Retain as a separate AniList-only record with its genuine MAL ID.
           - Deduplicate by AniList ID and MAL ID.
        6. Ensure the candidate catalog has no duplicate Kaggle IDs or AniList IDs.

    Args:
        kaggle_df:         DataFrame of authoritative Kaggle records (conforming to UNIFIED_SCHEMA_COLUMNS).
        discovery_records: Raw list of AniList discovery media dictionaries.

    Returns:
        A tuple of (combined_candidate_df, merge_stats_dict).
    """
    df_result = kaggle_df.copy()
    # Ensure object dtype for text columns to prevent pandas incompatible dtype warnings
    df_result["discovery_category"] = df_result["discovery_category"].astype(object)
    df_result["data_source"] = df_result["data_source"].astype(object)

    # Fast lookup for existing Kaggle MAL IDs: mal_id (int) -> row_index
    valid_mal_series = df_result["anime_id"].dropna().astype(int)
    kaggle_mal_to_idx = dict(zip(valid_mal_series, valid_mal_series.index))

    # Seen ID registries
    seen_anilist_ids: set[int] = set()
    for al_id in df_result["anilist_id"].dropna():
        try:
            seen_anilist_ids.add(int(al_id))
        except (ValueError, TypeError):
            pass

    seen_discovery_mal_ids: set[int] = set()
    matched_kaggle_mal_ids: set[int] = set()

    records_matched_to_kaggle = 0
    new_anilist_only_records_added = 0
    duplicates_prevented = 0
    dup_by_anilist_id = 0
    dup_by_mal_id = 0

    new_rows: list[dict[str, Any]] = []

    for item in discovery_records:
        al_id = item.get("id")
        mal_id = item.get("idMal")
        cat = item.get("discovery_category") or item.get("category_source")

        # Normalize IDs
        al_id_int = int(al_id) if (al_id is not None and not pd.isna(al_id)) else None
        mal_id_int = int(mal_id) if (mal_id is not None and not pd.isna(mal_id)) else None

        # Check 1: Does this discovery record match an existing Kaggle anime by MAL ID?
        if mal_id_int is not None and mal_id_int in kaggle_mal_to_idx:
            idx = kaggle_mal_to_idx[mal_id_int]

            # If this Kaggle anime was ALREADY matched by an earlier discovery record in this run:
            if mal_id_int in matched_kaggle_mal_ids:
                cur_cat = df_result.at[idx, "discovery_category"]
                if cat:
                    if pd.isna(cur_cat) or not cur_cat:
                        df_result.at[idx, "discovery_category"] = str(cat)
                    elif str(cat) not in str(cur_cat):
                        df_result.at[idx, "discovery_category"] = f"{cur_cat}, {cat}"
                duplicates_prevented += 1
                dup_by_mal_id += 1
                continue

            matched_kaggle_mal_ids.add(mal_id_int)

            # Update provenance on existing Kaggle record without overwriting metadata
            if pd.isna(df_result.at[idx, "anilist_id"]) and al_id_int is not None:
                df_result.at[idx, "anilist_id"] = float(al_id_int)

            cur_cat = df_result.at[idx, "discovery_category"]
            if cat:
                if pd.isna(cur_cat) or not cur_cat:
                    df_result.at[idx, "discovery_category"] = str(cat)
                elif str(cat) not in str(cur_cat):
                    df_result.at[idx, "discovery_category"] = f"{cur_cat}, {cat}"

            df_result.at[idx, "data_source"] = "kaggle+anilist"

            # Populate AniList score if missing in Kaggle record
            if pd.isna(df_result.at[idx, "AniList Score"]) and item.get("averageScore") is not None:
                df_result.at[idx, "AniList Score"] = float(item["averageScore"])

            if al_id_int is not None:
                seen_anilist_ids.add(al_id_int)

            records_matched_to_kaggle += 1
            continue

        # Check 2: AniList ID already seen (in Kaggle or previous discovery record)
        if al_id_int is not None and al_id_int in seen_anilist_ids:
            duplicates_prevented += 1
            dup_by_anilist_id += 1
            continue

        # Check 3: MAL ID present, but not in Kaggle (new discovery anime with MAL ID)
        if mal_id_int is not None:
            if mal_id_int in seen_discovery_mal_ids:
                duplicates_prevented += 1
                dup_by_mal_id += 1
                continue

            seen_discovery_mal_ids.add(mal_id_int)
            if al_id_int is not None:
                seen_anilist_ids.add(al_id_int)

            new_record = convert_anilist_record_to_unified(item)
            new_record["anime_id"] = float(mal_id_int)
            new_record["data_source"] = "anilist"
            new_rows.append(new_record)
            new_anilist_only_records_added += 1
            continue

        # Check 4: No MAL ID (AniList-only record)
        # Retain as separate record, deduplicating strictly by AniList ID.
        # idMal is None is NEVER matched against other records with idMal is None.
        if al_id_int is not None:
            seen_anilist_ids.add(al_id_int)

        new_record = convert_anilist_record_to_unified(item)
        new_record["anime_id"] = np.nan  # Do not fabricate MAL IDs
        new_record["data_source"] = "anilist"
        new_rows.append(new_record)
        new_anilist_only_records_added += 1

    # Combine Kaggle DataFrame with new AniList discovery rows
    if new_rows:
        new_df = pd.DataFrame(new_rows)[UNIFIED_SCHEMA_COLUMNS]
        combined_df = pd.concat([df_result, new_df], ignore_index=True)
    else:
        combined_df = df_result

    merge_stats = {
        "anilist_discovery_fetched": len(discovery_records),
        "records_matched_to_kaggle": records_matched_to_kaggle,
        "new_anilist_only_records_added": new_anilist_only_records_added,
        "duplicates_prevented": duplicates_prevented,
        "dup_by_anilist_id": dup_by_anilist_id,
        "dup_by_mal_id": dup_by_mal_id,
        "candidate_pool_size": len(combined_df),
    }

    logger.info(
        "Discovery merge: %d fetched -> %d matched to Kaggle, %d added as new, %d duplicates prevented.",
        len(discovery_records),
        records_matched_to_kaggle,
        new_anilist_only_records_added,
        duplicates_prevented,
    )

    return combined_df, merge_stats


# ---------------------------------------------------------------------------
# High-Level Catalog Orchestration
# ---------------------------------------------------------------------------


def build_unified_catalog(
    kaggle_enriched_path: str = DEFAULT_KAGGLE_ENRICHED_PATH,
    enrichment_report_path: str = DEFAULT_ENRICHMENT_REPORT_PATH,
    output_catalog_path: str = DEFAULT_OUTPUT_CATALOG_PATH,
    output_report_path: str = DEFAULT_OUTPUT_REPORT_PATH,
    discovery_records: Optional[list[dict[str, Any]]] = None,
    max_pages_per_category: Optional[int] = None,
    fetch_discovery: bool = True,
    apply_filters: bool = True,
    **fetch_kwargs: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the unified anime catalog from Kaggle enriched data and AniList discovery.

    Pipeline Steps:
        1. Load `anime_enriched.csv` (24,905 authoritative records).
        2. Merge initial `anilist_id` from `enrichment_report.csv` where matched=True.
        3. Format Kaggle DataFrame into UNIFIED_SCHEMA_COLUMNS.
        4. Obtain AniList discovery records (Recent, Releasing, Upcoming) either from
           the provided `discovery_records` parameter or via `fetch_all_discovery_categories`.
        5. Match discovery records to Kaggle by MAL ID only, preventing duplicates.
        6. Append new AniList-only records (with missing MAL IDs kept as null).
        7. Apply catalog filters: exclude `Type = Music` and `Rating = Rx - Hentai`.
        8. Build comprehensive reconciliation report and persist output CSVs.

    Args:
        kaggle_enriched_path:   Path to `anime_enriched.csv`.
        enrichment_report_path: Path to `enrichment_report.csv`.
        output_catalog_path:    Destination path for `unified_anime_catalog.csv`.
        output_report_path:     Destination path for `catalog_build_report.csv`.
        discovery_records:      Optional list of pre-fetched or mock AniList media dicts.
        max_pages_per_category: Maximum pages to fetch per category if fetching live.
        fetch_discovery:        Whether to fetch discovery records when discovery_records is None.
        apply_filters:          Whether to apply Music and Rx - Hentai exclusion filters.
        **fetch_kwargs:         Forwarded to `fetch_all_discovery_categories`.

    Returns:
        A tuple of (unified_catalog_df, build_report_df).
    """
    logger.info("Starting unified catalog build...")

    # Step 1: Load Kaggle enriched dataset
    if not os.path.exists(kaggle_enriched_path):
        raise FileNotFoundError(f"Authoritative Kaggle enriched CSV not found: '{kaggle_enriched_path}'")

    raw_kaggle_df = pd.read_csv(kaggle_enriched_path)
    kaggle_records_loaded = len(raw_kaggle_df)
    logger.info("Loaded %d records from '%s'.", kaggle_records_loaded, kaggle_enriched_path)

    # Step 2: Incorporate enrichment report if available
    anilist_id_col = pd.Series(np.nan, index=raw_kaggle_df.index, dtype=float)
    initial_data_source_col = pd.Series("kaggle", index=raw_kaggle_df.index, dtype=str)

    if os.path.exists(enrichment_report_path):
        enrichment_report = pd.read_csv(enrichment_report_path)
        if (
            "anime_id" in enrichment_report.columns
            and "anilist_id" in enrichment_report.columns
            and "matched" in enrichment_report.columns
        ):
            matched_mask = enrichment_report["matched"] == True
            matched_map = dict(
                zip(
                    enrichment_report.loc[matched_mask, "anime_id"],
                    enrichment_report.loc[matched_mask, "anilist_id"],
                )
            )
            # Map anilist_id
            for idx, mal_id in raw_kaggle_df["anime_id"].items():
                if mal_id in matched_map:
                    al_val = matched_map[mal_id]
                    if not pd.isna(al_val):
                        anilist_id_col.at[idx] = float(al_val)
                        initial_data_source_col.at[idx] = "kaggle+anilist"

    # Step 3: Standardize Kaggle records into UNIFIED_SCHEMA_COLUMNS
    kaggle_df = raw_kaggle_df.copy()
    kaggle_df["anilist_id"] = anilist_id_col
    kaggle_df["discovery_category"] = pd.Series(np.nan, index=kaggle_df.index, dtype=object)
    kaggle_df["data_source"] = pd.Series(initial_data_source_col, dtype=object)

    # Ensure all unified columns exist
    for col in UNIFIED_SCHEMA_COLUMNS:
        if col not in kaggle_df.columns:
            kaggle_df[col] = np.nan

    kaggle_df = kaggle_df[UNIFIED_SCHEMA_COLUMNS]

    # Step 4: Obtain AniList discovery records
    records_to_process: list[dict[str, Any]] = []
    if discovery_records is not None:
        records_to_process = list(discovery_records)
    elif fetch_discovery:
        try:
            fetched_records, _ = fetch_all_discovery_categories(
                max_pages_per_category=max_pages_per_category,
                **fetch_kwargs,
            )
            records_to_process = fetched_records if isinstance(fetched_records, list) else fetched_records.to_dict(orient="records")
        except Exception as exc:
            logger.warning(
                "Unable to fetch live discovery records (%s). Proceeding with Kaggle records only.",
                exc,
            )
            records_to_process = []

    # Step 5: Merge discovery records into Kaggle dataset
    candidate_df, merge_stats = merge_discovery_into_kaggle(
        kaggle_df=kaggle_df,
        discovery_records=records_to_process,
    )

    # Step 6: Apply Filtering Rules
    if apply_filters:
        final_df, filter_stats = filter_catalog_records(candidate_df)
    else:
        final_df = candidate_df.copy()
        filter_stats = {
            "excluded_music": 0,
            "excluded_rx_hentai": 0,
            "excluded_both_music_and_hentai": 0,
            "total_records_excluded": 0,
        }

    # Step 7: Build Provenance & Summary Statistics
    final_rows = len(final_df)

    # Data source counts
    data_source_counts = final_df["data_source"].value_counts().to_dict()

    # Discovery category breakdown
    category_counts: dict[str, int] = {
        "Releasing": int(final_df["discovery_category"].fillna("").str.contains("Releasing").sum()),
        "Upcoming": int(final_df["discovery_category"].fillna("").str.contains("Upcoming").sum()),
        "Recent": int(final_df["discovery_category"].fillna("").str.contains("Recent").sum()),
        "None (Kaggle Catalog)": int(final_df["discovery_category"].isna().sum()),
    }

    report_rows = [
        {"metric": "kaggle_records_loaded", "value": kaggle_records_loaded},
        {"metric": "anilist_discovery_fetched", "value": merge_stats["anilist_discovery_fetched"]},
        {"metric": "records_matched_to_kaggle", "value": merge_stats["records_matched_to_kaggle"]},
        {"metric": "new_anilist_only_records_added", "value": merge_stats["new_anilist_only_records_added"]},
        {"metric": "duplicates_prevented", "value": merge_stats["duplicates_prevented"]},
        {"metric": "dup_by_anilist_id", "value": merge_stats["dup_by_anilist_id"]},
        {"metric": "dup_by_mal_id", "value": merge_stats["dup_by_mal_id"]},
        {"metric": "candidate_records_before_filter", "value": merge_stats["candidate_pool_size"]},
        {"metric": "excluded_music", "value": filter_stats["excluded_music"]},
        {"metric": "excluded_rx_hentai", "value": filter_stats["excluded_rx_hentai"]},
        {"metric": "total_records_excluded", "value": filter_stats["total_records_excluded"]},
        {"metric": "final_catalog_row_count", "value": final_rows},
        {"metric": "data_source_kaggle", "value": data_source_counts.get("kaggle", 0)},
        {"metric": "data_source_kaggle_plus_anilist", "value": data_source_counts.get("kaggle+anilist", 0)},
        {"metric": "data_source_anilist", "value": data_source_counts.get("anilist", 0)},
        {"metric": "discovery_category_releasing", "value": category_counts["Releasing"]},
        {"metric": "discovery_category_upcoming", "value": category_counts["Upcoming"]},
        {"metric": "discovery_category_recent", "value": category_counts["Recent"]},
        {"metric": "discovery_category_none", "value": category_counts["None (Kaggle Catalog)"]},
    ]

    report_df = pd.DataFrame(report_rows)

    # Step 8: Persist Output Files
    if output_catalog_path:
        os.makedirs(os.path.dirname(output_catalog_path), exist_ok=True)
        final_df.to_csv(output_catalog_path, index=False)
        logger.info("Saved unified anime catalog (%d rows) to '%s'.", len(final_df), output_catalog_path)

    if output_report_path:
        os.makedirs(os.path.dirname(output_report_path), exist_ok=True)
        report_df.to_csv(output_report_path, index=False)
        logger.info("Saved catalog build report (%d rows) to '%s'.", len(report_df), output_report_path)

    return final_df, report_df


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s — %(levelname)s — %(message)s")
    catalog, report = build_unified_catalog(max_pages_per_category=2)
    print("\n--- Unified Catalog Build Complete ---")
    print(report.to_string(index=False))
