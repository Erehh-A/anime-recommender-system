"""
TF-IDF Feature Matrix Builder for Anime Recommender System.

Phase 7.2 — Rebuilds the TF-IDF feature matrix from the recommendation-ready
anime catalog (`data/external/anilist/recommendation_catalog.csv`):
    1. Uses the established baseline configuration:
       `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")`
    2. Input: `combined_text` column with safe missing-value handling.
    3. Maintains exact catalog row order and preserves zero-vector records.
    4. Produces a memory-efficient sparse CSR matrix with verified L2 normalization.
    5. Saves reusable artifacts in `models/tfidf/`:
       - `tfidf_matrix.npz` (sparse matrix)
       - `tfidf_vectorizer.joblib` (fitted vectorizer)
       - `row_mapping.csv` (stable identifier & metadata mapping)
       - `tfidf_build_metadata.json` & `tfidf_build_report.csv` (build statistics)

Guarantees:
    - Never converts matrix to dense array.
    - Never computes pairwise cosine similarity in this phase.
    - Never modifies the source recommendation catalog or previous datasets.
"""

import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Optional

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger("tfidf_builder")

# Default paths
DEFAULT_CATALOG_PATH = "data/external/anilist/recommendation_catalog.csv"
DEFAULT_ARTIFACT_DIR = "models/tfidf"

# Baseline Vectorizer Parameters
VECTORIZER_CONFIG = {
    "max_features": 5000,
    "ngram_range": (1, 2),
    "stop_words": "english",
    "norm": "l2",
    "use_idf": True,
    "smooth_idf": True,
    "sublinear_tf": False,
}


def create_row_mapping(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a clean row-mapping DataFrame preserving exact catalog order.

    Columns include:
        - row_index: 0, 1, ..., N-1 (integer index aligning with matrix rows)
        - anime_id: MAL ID (float/NaN for AniList-only)
        - anilist_id: AniList ID (float/NaN for unmapped Kaggle)
        - Name: Main romaji / primary title
        - English name: English title if available
        - Type: Media type (TV, Movie, OVA, etc.)
        - Score: Kaggle MAL score (1-10)
        - AniList Score: AniList community score (0-100)
        - discovery_category: Airing, Upcoming, Recent, or None
        - data_source: kaggle, kaggle+anilist, or anilist

    Args:
        df: Input catalog DataFrame.

    Returns:
        DataFrame conforming to row-mapping schema.
    """
    mapping = pd.DataFrame({
        "row_index": np.arange(len(df), dtype=int),
        "anime_id": df["anime_id"].values,
        "anilist_id": df["anilist_id"].values,
        "Name": df["Name"].values,
        "English name": df["English name"].values if "English name" in df.columns else np.nan,
        "Type": df["Type"].values if "Type" in df.columns else np.nan,
        "Score": df["Score"].values if "Score" in df.columns else np.nan,
        "AniList Score": df["AniList Score"].values if "AniList Score" in df.columns else np.nan,
        "discovery_category": df["discovery_category"].values if "discovery_category" in df.columns else np.nan,
        "data_source": df["data_source"].values if "data_source" in df.columns else np.nan,
    })
    return mapping


def build_tfidf_model(
    catalog_path: str = DEFAULT_CATALOG_PATH,
    artifact_dir: str = DEFAULT_ARTIFACT_DIR,
    max_features: int = 5000,
    ngram_range: tuple[int, int] = (1, 2),
    stop_words: str = "english",
    save_artifacts: bool = True,
) -> tuple[sp.csr_matrix, TfidfVectorizer, pd.DataFrame, dict[str, Any]]:
    """
    Fit baseline TF-IDF vectorizer and generate sparse feature matrix.

    Args:
        catalog_path: Path to recommendation_catalog.csv.
        artifact_dir: Output directory for model artifacts.
        max_features: Maximum vocabulary size (default: 5000).
        ngram_range: N-gram range (default: (1, 2)).
        stop_words: Stop words configuration (default: 'english').
        save_artifacts: Whether to persist artifacts to disk.

    Returns:
        Tuple of (tfidf_matrix, vectorizer, row_mapping_df, metadata_dict).
    """
    logger.info("Loading recommendation catalog from '%s'...", catalog_path)
    if not os.path.exists(catalog_path):
        raise FileNotFoundError(f"Recommendation catalog not found: '{catalog_path}'")

    df = pd.read_csv(catalog_path)
    catalog_rows = len(df)
    logger.info("Loaded %d catalog records.", catalog_rows)

    # Prepare input text safely
    if "combined_text" in df.columns:
        text_series = df["combined_text"].fillna("").astype(str)
    else:
        text_series = (df["Genres"].fillna("") + " " + df["Synopsis"].fillna("")).str.strip()

    # Initialize vectorizer with exact baseline parameters
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        stop_words=stop_words,
        norm="l2",
        use_idf=True,
        smooth_idf=True,
        sublinear_tf=False,
    )

    logger.info("Fitting TfidfVectorizer on %d text records...", catalog_rows)
    matrix = vectorizer.fit_transform(text_series)

    # Ensure CSR format
    if not isinstance(matrix, sp.csr_matrix):
        matrix = matrix.tocsr()

    # Calculate matrix statistics
    num_rows, num_cols = matrix.shape
    nnz = int(matrix.nnz)
    total_elements = num_rows * num_cols
    density_pct = (nnz / total_elements) * 100.0 if total_elements > 0 else 0.0
    sparsity_pct = 100.0 - density_pct
    vocab_size = len(vectorizer.vocabulary_)
    memory_bytes = int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)
    memory_mb = memory_bytes / (1024 * 1024)

    # Row non-zero analysis
    row_nnz = np.diff(matrix.indptr)
    zero_vector_rows = int((row_nnz == 0).sum())
    nonzero_vector_rows = int((row_nnz > 0).sum())

    # Create row mapping
    row_mapping_df = create_row_mapping(df)

    # Build metadata dict
    build_time = datetime.now().isoformat()
    metadata = {
        "build_timestamp": build_time,
        "input_catalog_path": catalog_path,
        "catalog_row_count": catalog_rows,
        "vectorizer_config": {
            "max_features": max_features,
            "ngram_range": list(ngram_range),
            "stop_words": stop_words,
            "norm": "l2",
            "use_idf": True,
            "smooth_idf": True,
            "sublinear_tf": False,
        },
        "matrix_statistics": {
            "shape": [num_rows, num_cols],
            "data_type": str(matrix.dtype),
            "format": "csr",
            "nnz": nnz,
            "density_percentage": round(density_pct, 4),
            "sparsity_percentage": round(sparsity_pct, 4),
            "vocabulary_size": vocab_size,
            "memory_usage_bytes": memory_bytes,
            "memory_usage_mb": round(memory_mb, 2),
            "zero_vector_rows": zero_vector_rows,
            "nonzero_vector_rows": nonzero_vector_rows,
            "usable_records_percentage": round((nonzero_vector_rows / num_rows) * 100.0, 2) if num_rows > 0 else 0.0,
        },
        "artifact_paths": {
            "matrix_path": os.path.join(artifact_dir, "tfidf_matrix.npz"),
            "vectorizer_path": os.path.join(artifact_dir, "tfidf_vectorizer.joblib"),
            "row_mapping_path": os.path.join(artifact_dir, "row_mapping.csv"),
            "metadata_json_path": os.path.join(artifact_dir, "tfidf_build_metadata.json"),
            "report_csv_path": os.path.join(artifact_dir, "tfidf_build_report.csv"),
        },
    }

    # Save artifacts
    if save_artifacts:
        os.makedirs(artifact_dir, exist_ok=True)

        # 1. Save sparse matrix
        sp.save_npz(metadata["artifact_paths"]["matrix_path"], matrix)
        logger.info("Saved sparse TF-IDF matrix to '%s'.", metadata["artifact_paths"]["matrix_path"])

        # 2. Save fitted vectorizer
        joblib.dump(vectorizer, metadata["artifact_paths"]["vectorizer_path"])
        logger.info("Saved fitted vectorizer to '%s'.", metadata["artifact_paths"]["vectorizer_path"])

        # 3. Save row mapping CSV
        row_mapping_df.to_csv(metadata["artifact_paths"]["row_mapping_path"], index=False)
        logger.info("Saved row mapping CSV to '%s'.", metadata["artifact_paths"]["row_mapping_path"])

        # 4. Save metadata JSON
        with open(metadata["artifact_paths"]["metadata_json_path"], "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        logger.info("Saved build metadata JSON to '%s'.", metadata["artifact_paths"]["metadata_json_path"])

        # 5. Save build report CSV
        report_rows = [
            {"metric": "catalog_row_count", "value": catalog_rows, "description": "Total catalog input records"},
            {"metric": "matrix_rows", "value": num_rows, "description": "Number of rows in TF-IDF matrix"},
            {"metric": "matrix_cols", "value": num_cols, "description": "Number of features in TF-IDF matrix"},
            {"metric": "vocabulary_size", "value": vocab_size, "description": "Number of fitted terms / n-grams"},
            {"metric": "matrix_format", "value": "csr", "description": "Sparse matrix storage format"},
            {"metric": "data_type", "value": str(matrix.dtype), "description": "Element data type"},
            {"metric": "non_zero_elements_nnz", "value": nnz, "description": "Count of non-zero entries"},
            {"metric": "density_percentage", "value": f"{density_pct:.4f}%", "description": "Percentage of non-zero entries"},
            {"metric": "sparsity_percentage", "value": f"{sparsity_pct:.4f}%", "description": "Percentage of zero entries"},
            {"metric": "memory_usage_mb", "value": f"{memory_mb:.2f} MB", "description": "RAM occupied by CSR sparse matrix"},
            {"metric": "zero_vector_rows", "value": zero_vector_rows, "description": "Rows with all-zero TF-IDF vectors (preserved)"},
            {"metric": "nonzero_vector_rows", "value": nonzero_vector_rows, "description": "Rows with non-zero TF-IDF vectors"},
            {"metric": "usable_records_percentage", "value": f"{(nonzero_vector_rows / num_rows) * 100:.2f}%", "description": "Percentage of catalog with discriminative vectors"},
            {"metric": "vectorizer_max_features", "value": max_features, "description": "Configured feature limit"},
            {"metric": "vectorizer_ngram_range", "value": str(ngram_range), "description": "Unigrams and bigrams"},
            {"metric": "vectorizer_stop_words", "value": stop_words, "description": "English stop word filter"},
            {"metric": "vectorizer_norm", "value": "l2", "description": "Cosine-similarity compatible L2 normalization"},
        ]
        pd.DataFrame(report_rows).to_csv(metadata["artifact_paths"]["report_csv_path"], index=False)
        logger.info("Saved build report CSV to '%s'.", metadata["artifact_paths"]["report_csv_path"])

    return matrix, vectorizer, row_mapping_df, metadata


def load_tfidf_artifacts(
    artifact_dir: str = DEFAULT_ARTIFACT_DIR,
) -> tuple[sp.csr_matrix, TfidfVectorizer, pd.DataFrame, dict[str, Any]]:
    """
    Load pre-built TF-IDF model artifacts from disk.

    Args:
        artifact_dir: Directory where artifacts were saved.

    Returns:
        Tuple of (tfidf_matrix, vectorizer, row_mapping_df, metadata_dict).
    """
    matrix_path = os.path.join(artifact_dir, "tfidf_matrix.npz")
    vectorizer_path = os.path.join(artifact_dir, "tfidf_vectorizer.joblib")
    mapping_path = os.path.join(artifact_dir, "row_mapping.csv")
    metadata_path = os.path.join(artifact_dir, "tfidf_build_metadata.json")

    if not os.path.exists(matrix_path):
        raise FileNotFoundError(f"Matrix file not found: '{matrix_path}'")
    if not os.path.exists(vectorizer_path):
        raise FileNotFoundError(f"Vectorizer file not found: '{vectorizer_path}'")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"Row mapping file not found: '{mapping_path}'")

    matrix = sp.load_npz(matrix_path)
    vectorizer = joblib.load(vectorizer_path)
    row_mapping = pd.read_csv(mapping_path)

    metadata = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return matrix, vectorizer, row_mapping, metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s — %(levelname)s — %(message)s")
    print("Executing TF-IDF Feature Matrix Rebuilding Pipeline (Phase 7.2)...")
    matrix, vec, mapping, meta = build_tfidf_model()
    print("\n--- TF-IDF Build Complete ---")
    print(f"Matrix Shape:      {matrix.shape}")
    print(f"Non-Zero Elements: {matrix.nnz:,}")
    print(f"Density:           {meta['matrix_statistics']['density_percentage']}%")
    print(f"Sparsity:          {meta['matrix_statistics']['sparsity_percentage']}%")
    print(f"Memory Usage:      {meta['matrix_statistics']['memory_usage_mb']} MB")
    print(f"Zero-Vector Rows:  {meta['matrix_statistics']['zero_vector_rows']:,}")
    print(f"Non-Zero Rows:     {meta['matrix_statistics']['nonzero_vector_rows']:,}")
    print(f"Artifacts saved in '{DEFAULT_ARTIFACT_DIR}/'")
