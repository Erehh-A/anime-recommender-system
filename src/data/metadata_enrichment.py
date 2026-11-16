"""
AniList Metadata Enrichment for the Anime Recommender System.

Enriches missing metadata in the cleaned Kaggle dataset (`anime_cleaned.csv`)
using AniList's GraphQL API via `fetch_anime_batch_by_mal_ids`.

Mapped fields:
    - English name  <- title.english
    - Genres        <- genres
    - Synopsis      <- description (HTML tags stripped)
    - Type          <- format (mapped to Kaggle casing)
    - Episodes      <- episodes (converted to float)
    - Studios       <- studios.nodes (prioritizing animation studios)
    - Image URL     <- coverImage.large (replaces default placeholder icon)
    - AniList Score <- averageScore (0-100 scale, stored in a separate column)

Guarantees:
    - Never overwrites existing non-missing Kaggle values.
    - Never replaces or overwrites Kaggle `Score` (kept completely separate).
    - Never overwrites or modifies `data/processed/anime_cleaned.csv`.
    - Never deletes records or alters `anime_id`.
    - Preserves unmatched records safely.
    - Emits a dedicated provenance report tracking enriched vs. remaining missing fields.

Usage:
    from src.data.metadata_enrichment import (
        enrich_dataframe,
        fetch_anilist_metadata_for_mal_ids,
        run_metadata_enrichment,
    )
"""

import html
import logging
import os
import re
from typing import Any, Optional

import numpy as np
import pandas as pd

from src.data.anilist_client import fetch_anime_batch_by_mal_ids

logger = logging.getLogger("metadata_enrichment")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PLACEHOLDER_TOKENS = {
    "unknown",
    "not available",
    "no description available for this anime.",
    "n/a",
    "none",
    "",
}

# The default MyAnimeList placeholder icon used when no poster exists
MAL_PLACEHOLDER_IMAGE = "https://cdn.myanimelist.net/img/sp/icon/apple-touch-icon-256.png"

# Mapping from AniList format strings to Kaggle Type values
FORMAT_TO_KAGGLE_TYPE = {
    "TV": "TV",
    "TV_SHORT": "TV",
    "MOVIE": "Movie",
    "SPECIAL": "Special",
    "OVA": "OVA",
    "ONA": "ONA",
    "MUSIC": "Music",
}

# Enrichable target fields
ENRICHABLE_FIELDS = [
    "English name",
    "Genres",
    "Synopsis",
    "Type",
    "Episodes",
    "Studios",
    "Image URL",
]


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------


def is_missing_kaggle_value(val: Any, field_name: str = "") -> bool:
    """
    Check if a Kaggle value is considered missing or placeholder.

    Consistent with `notebooks/02_data_preprocessing.ipynb`.
    """
    if val is None or pd.isna(val):
        return True

    if isinstance(val, (int, float)):
        return bool(np.isnan(val))

    if isinstance(val, str):
        clean_str = val.strip().lower()
        if clean_str in PLACEHOLDER_TOKENS:
            return True
        if field_name == "Image URL" and val.strip() == MAL_PLACEHOLDER_IMAGE:
            return True

    return False


def clean_synopsis_text(raw_desc: Optional[str]) -> Optional[str]:
    """
    Clean AniList HTML description into plain text.

    Replaces `<br>`, `<br/>`, `<br />` with newlines, removes remaining HTML tags,
    unescapes HTML entities, and strips extra whitespace.
    """
    if not raw_desc or not isinstance(raw_desc, str):
        return None

    # Replace <br> tags with newlines
    text = re.sub(r"(?i)<br\s*/?>", "\n", raw_desc)
    # Remove any other HTML tags
    text = re.sub(r"<[^>]+>", "", text)
    # Unescape HTML entities (e.g. &amp;, &quot;)
    text = html.unescape(text)
    # Normalize excessive newlines/whitespace
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if text.lower() in PLACEHOLDER_TOKENS:
        return None

    return text if text else None


def extract_studio_names(studios_obj: Optional[dict[str, Any]]) -> Optional[str]:
    """
    Extract studio names from AniList `studios` node structure.

    Prioritizes animation studios (isAnimationStudio=True).
    If none marked, falls back to all studio nodes.
    Returns a comma-separated string matching Kaggle format.
    """
    if not studios_obj or not isinstance(studios_obj, dict):
        return None

    nodes = studios_obj.get("nodes", [])
    if not nodes:
        return None

    # Prioritize animation studios
    anim_studios = [
        n["name"].strip()
        for n in nodes
        if isinstance(n, dict) and n.get("isAnimationStudio") and n.get("name")
    ]

    if anim_studios:
        return ", ".join(anim_studios)

    # Fall back to all named studios
    all_studios = [
        n["name"].strip()
        for n in nodes
        if isinstance(n, dict) and n.get("name")
    ]

    return ", ".join(all_studios) if all_studios else None


def map_format_to_type(raw_format: Optional[str]) -> Optional[str]:
    """Map AniList format enum string to Kaggle Type string."""
    if not raw_format or not isinstance(raw_format, str):
        return None
    return FORMAT_TO_KAGGLE_TYPE.get(raw_format.upper())


# ---------------------------------------------------------------------------
# Batch Metadata Fetcher
# ---------------------------------------------------------------------------


def fetch_anilist_metadata_for_mal_ids(
    mal_ids: list[int],
    batch_size: int = 50,
    **client_kwargs: Any,
) -> dict[int, dict[str, Any]]:
    """
    Fetch AniList metadata for a list of MyAnimeList IDs in batches.

    Uses `fetch_anime_batch_by_mal_ids` from `anilist_client` to batch requests,
    respecting pagination, disk caching, and rate limits.

    Args:
        mal_ids:         List of numeric MyAnimeList IDs.
        batch_size:      Number of IDs per batch query (default 50).
        **client_kwargs: Forwarded to `execute_query` (cache, delay, timeout).

    Returns:
        Dict mapping `idMal` (int) -> AniList media dictionary.
    """
    clean_ids = [int(m) for m in mal_ids if pd.notna(m) and int(m) > 0]
    unique_ids = list(dict.fromkeys(clean_ids))  # preserve order while deduplicating

    results_map: dict[int, dict[str, Any]] = {}
    total_batches = (len(unique_ids) + batch_size - 1) // batch_size if unique_ids else 0

    logger.info(
        "Fetching AniList metadata for %d unique MAL IDs in %d batches (batch_size=%d)...",
        len(unique_ids),
        total_batches,
        batch_size,
    )

    for i in range(0, len(unique_ids), batch_size):
        chunk = unique_ids[i : i + batch_size]
        batch_num = (i // batch_size) + 1

        try:
            records = fetch_anime_batch_by_mal_ids(chunk, per_page=min(batch_size, 50), **client_kwargs)
            for item in records:
                mid = item.get("idMal")
                if mid is not None:
                    results_map[int(mid)] = item

            logger.info(
                "Batch %d/%d: queried %d IDs, matched %d (cumulative matched: %d).",
                batch_num,
                total_batches,
                len(chunk),
                len(records),
                len(results_map),
            )
        except Exception as err:
            logger.error("Error fetching batch %d/%d: %s. Continuing with remaining batches.", batch_num, total_batches, err)

    return results_map


# ---------------------------------------------------------------------------
# Data Enrichment Engine
# ---------------------------------------------------------------------------


def enrich_dataframe(
    df_cleaned: pd.DataFrame,
    anilist_map: dict[int, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Enrich missing values in a cleaned anime DataFrame using matched AniList metadata.

    Rules:
        - Never overwrites existing non-missing Kaggle values.
        - Never replaces or overwrites Kaggle `Score`.
        - Adds separate `AniList Score` column (0-100 scale).
        - Generates an itemized provenance report tracking which fields were filled
          and which remain missing.

    Args:
        df_cleaned:  Cleaned Kaggle DataFrame (`anime_cleaned.csv`).
        anilist_map: Dict mapping `idMal` -> AniList media item.

    Returns:
        Tuple of (df_enriched, df_report, summary_metrics).
    """
    df_enriched = df_cleaned.copy()

    # Pre-record missing values before enrichment
    missing_before = {col: int(df_cleaned[col].apply(lambda v: is_missing_kaggle_value(v, col)).sum()) for col in ENRICHABLE_FIELDS}
    missing_before["Score"] = int(df_cleaned["Score"].isna().sum())

    # Add separate AniList Score column
    df_enriched["AniList Score"] = np.nan

    report_rows = []
    filled_counts = {col: 0 for col in ENRICHABLE_FIELDS}
    anilist_scores_retrieved = 0
    matched_count = 0

    for idx, row in df_enriched.iterrows():
        anime_id = int(row["anime_id"])
        item = anilist_map.get(anime_id)

        enriched_fields: list[str] = []

        if item is not None:
            matched_count += 1
            al_id = item.get("id")

            # 1. AniList Score (kept strictly separate from Kaggle Score)
            raw_score = item.get("averageScore")
            if raw_score is not None:
                try:
                    df_enriched.at[idx, "AniList Score"] = float(raw_score)
                    anilist_scores_retrieved += 1
                except (ValueError, TypeError):
                    pass

            # 2. English name
            if is_missing_kaggle_value(row["English name"], "English name"):
                eng_title = item.get("title", {}).get("english")
                if eng_title and not is_missing_kaggle_value(eng_title, "English name"):
                    df_enriched.at[idx, "English name"] = str(eng_title).strip()
                    enriched_fields.append("English name")
                    filled_counts["English name"] += 1

            # 3. Genres
            if is_missing_kaggle_value(row["Genres"], "Genres"):
                genres_list = item.get("genres", [])
                if genres_list and isinstance(genres_list, list):
                    clean_genres = [g.strip() for g in genres_list if g and g.strip()]
                    if clean_genres:
                        df_enriched.at[idx, "Genres"] = ", ".join(clean_genres)
                        enriched_fields.append("Genres")
                        filled_counts["Genres"] += 1

            # 4. Synopsis
            if is_missing_kaggle_value(row["Synopsis"], "Synopsis"):
                clean_syn = clean_synopsis_text(item.get("description"))
                if clean_syn:
                    df_enriched.at[idx, "Synopsis"] = clean_syn
                    enriched_fields.append("Synopsis")
                    filled_counts["Synopsis"] += 1

            # 5. Type
            if is_missing_kaggle_value(row["Type"], "Type"):
                mapped_type = map_format_to_type(item.get("format"))
                if mapped_type:
                    df_enriched.at[idx, "Type"] = mapped_type
                    enriched_fields.append("Type")
                    filled_counts["Type"] += 1

            # 6. Episodes
            if is_missing_kaggle_value(row["Episodes"], "Episodes"):
                eps = item.get("episodes")
                if eps is not None:
                    try:
                        df_enriched.at[idx, "Episodes"] = float(eps)
                        enriched_fields.append("Episodes")
                        filled_counts["Episodes"] += 1
                    except (ValueError, TypeError):
                        pass

            # 7. Studios
            if is_missing_kaggle_value(row["Studios"], "Studios"):
                studios_str = extract_studio_names(item.get("studios"))
                if studios_str:
                    df_enriched.at[idx, "Studios"] = studios_str
                    enriched_fields.append("Studios")
                    filled_counts["Studios"] += 1

            # 8. Image URL
            if is_missing_kaggle_value(row["Image URL"], "Image URL"):
                cover_img = item.get("coverImage", {})
                img_url = cover_img.get("large") or cover_img.get("extraLarge")
                if img_url and not is_missing_kaggle_value(img_url, "Image URL"):
                    df_enriched.at[idx, "Image URL"] = str(img_url).strip()
                    enriched_fields.append("Image URL")
                    filled_counts["Image URL"] += 1

            # Check remaining missing fields after enrichment for this row
            remaining_missing = [
                col for col in ENRICHABLE_FIELDS
                if is_missing_kaggle_value(df_enriched.at[idx, col], col)
            ]

            report_rows.append({
                "anime_id": anime_id,
                "idMal": anime_id,
                "anilist_id": al_id,
                "matched": True,
                "fields_enriched": ", ".join(enriched_fields) if enriched_fields else "None",
                "fields_remaining_missing": ", ".join(remaining_missing) if remaining_missing else "None",
            })

        else:
            # Unmatched record: preserved exactly as-is
            remaining_missing = [
                col for col in ENRICHABLE_FIELDS
                if is_missing_kaggle_value(row[col], col)
            ]
            report_rows.append({
                "anime_id": anime_id,
                "idMal": anime_id,
                "anilist_id": np.nan,
                "matched": False,
                "fields_enriched": "None",
                "fields_remaining_missing": ", ".join(remaining_missing) if remaining_missing else "None",
            })

    df_report = pd.DataFrame(report_rows)

    # Post-record missing values after enrichment
    missing_after = {col: int(df_enriched[col].apply(lambda v: is_missing_kaggle_value(v, col)).sum()) for col in ENRICHABLE_FIELDS}
    missing_after["Score"] = int(df_enriched["Score"].isna().sum())

    summary_metrics: dict[str, Any] = {
        "total_records": len(df_cleaned),
        "unique_mal_ids": int(df_cleaned["anime_id"].nunique()),
        "matched_ids_count": matched_count,
        "unmatched_ids_count": len(df_cleaned) - matched_count,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "fields_filled_counts": filled_counts,
        "anilist_scores_retrieved": anilist_scores_retrieved,
        "duplicate_records_count": int(df_enriched["anime_id"].duplicated().sum()),
    }

    return df_enriched, df_report, summary_metrics


# ---------------------------------------------------------------------------
# Pipeline Orchestrator
# ---------------------------------------------------------------------------


def run_metadata_enrichment(
    input_csv_path: str = "data/processed/anime_cleaned.csv",
    output_enriched_path: str = "data/external/anilist/anime_enriched.csv",
    output_report_path: str = "data/external/anilist/enrichment_report.csv",
    target_anime_ids: Optional[list[int]] = None,
    max_records_to_query: Optional[int] = None,
    batch_size: int = 50,
    **fetch_kwargs: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Execute the complete metadata enrichment pipeline.

    1. Loads the cleaned Kaggle dataset without modifying it.
    2. Determines the set of MAL IDs to query (targeted or candidate missing fields).
    3. Fetches batch metadata from AniList via `fetch_anilist_metadata_for_mal_ids`.
    4. Enriches missing values and tracks provenance with `enrich_dataframe`.
    5. Saves output CSVs to `data/external/anilist/`.
    6. Validates data integrity and returns summary metrics.

    Args:
        input_csv_path:       Path to `anime_cleaned.csv`.
        output_enriched_path: Path for output `anime_enriched.csv`.
        output_report_path:   Path for output `enrichment_report.csv`.
        target_anime_ids:     Explicit list of MAL IDs to query. If None, queries
                              records with missing fields.
        max_records_to_query: Limit on number of IDs to query (for controlled testing).
        batch_size:           Batch size for API queries (default 50).
        **fetch_kwargs:       Forwarded to API client (use_cache, delay, timeout).

    Returns:
        Tuple of (df_enriched, df_report, summary_metrics).
    """
    logger.info("Loading cleaned Kaggle dataset from: %s", input_csv_path)
    df_cleaned = pd.read_csv(input_csv_path)
    initial_mtime = os.path.getmtime(input_csv_path)

    # Determine IDs to query
    if target_anime_ids is not None:
        ids_to_query = target_anime_ids
    else:
        # Prioritize rows that actually have at least one enrichable missing field
        has_missing = df_cleaned.apply(
            lambda r: any(is_missing_kaggle_value(r[col], col) for col in ENRICHABLE_FIELDS),
            axis=1,
        )
        missing_ids = df_cleaned.loc[has_missing, "anime_id"].tolist()

        if max_records_to_query is not None:
            ids_to_query = missing_ids[:max_records_to_query]
        else:
            ids_to_query = missing_ids

    logger.info("Identified %d anime IDs to query from AniList.", len(ids_to_query))

    # Fetch metadata in batches
    anilist_map = fetch_anilist_metadata_for_mal_ids(ids_to_query, batch_size=batch_size, **fetch_kwargs)

    # Perform enrichment
    df_enriched, df_report, summary_metrics = enrich_dataframe(df_cleaned, anilist_map)

    # Ensure output directories exist
    os.makedirs(os.path.dirname(output_enriched_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_report_path), exist_ok=True)

    # Save enriched dataset and report
    logger.info("Saving enriched dataset to: %s", output_enriched_path)
    df_enriched.to_csv(output_enriched_path, index=False, encoding="utf-8")

    logger.info("Saving enrichment report to: %s", output_report_path)
    df_report.to_csv(output_report_path, index=False, encoding="utf-8")

    # Safety check: confirm input CSV was not modified
    final_mtime = os.path.getmtime(input_csv_path)
    summary_metrics["original_csv_unchanged"] = (initial_mtime == final_mtime)

    if not summary_metrics["original_csv_unchanged"]:
        raise RuntimeError("Safety Violation: Input CSV was modified during enrichment!")

    return df_enriched, df_report, summary_metrics
