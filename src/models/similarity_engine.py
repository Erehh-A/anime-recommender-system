"""
Sparse Cosine Similarity Engine for Anime Recommender System.

Phase 7.3 — Query-based cosine similarity retrieval engine built on
the Phase 7.2 TF-IDF sparse matrix and catalog artifacts:
    1. Loads sparse artifacts efficiently with caching (no repeated disk reads).
    2. Resolves stable identifiers (`anime_id`, `anilist_id`, `row_index`).
    3. Computes query-based cosine similarity on-the-fly using sparse dot product
       without ever calculating or storing the full pairwise N x N similarity matrix.
    4. Handles zero-vector query records explicitly with clear status reporting.
    5. Excludes zero-vector candidates from positive similarity results.
    6. Returns clean, metadata-rich DataFrames ready for the recommendation layer.

Guarantees:
    - Never generates dense matrices.
    - Never computes a full pairwise similarity matrix.
    - Never modifies the saved TF-IDF artifacts or source datasets.
"""

import logging
import os
import sys
from typing import Any, Optional, Union

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.models.tfidf_builder import (
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_CATALOG_PATH,
    load_tfidf_artifacts,
)

logger = logging.getLogger("similarity_engine")

# Output schema for similar anime results
SIMILARITY_RESULT_COLUMNS = [
    "anime_id",
    "anilist_id",
    "Name",
    "Genres",
    "Type",
    "Score",
    "AniList Score",
    "data_source",
    "similarity_score",
]


def calculate_cosine_similarity(
    query_vector: sp.csr_matrix,
    matrix: sp.csr_matrix,
) -> np.ndarray:
    """
    Compute cosine similarity between a single sparse query row and all matrix rows.

    Because both query_vector and matrix rows are L2-normalized unit vectors,
    cosine similarity simplifies to the sparse dot product:
        sim = matrix . query_vector^T

    Args:
        query_vector: Sparse CSR row of shape (1, D).
        matrix: Sparse CSR matrix of shape (N, D).

    Returns:
        1D NumPy array of length N containing cosine similarity scores.
    """
    if query_vector.shape[1] != matrix.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: query has {query_vector.shape[1]} features, "
            f"matrix has {matrix.shape[1]} features."
        )

    # If query vector has nnz == 0, similarity with all documents is exactly 0.0
    if query_vector.nnz == 0:
        return np.zeros(matrix.shape[0], dtype=np.float64)

    # Sparse matrix-vector product produces (N, 1), flattened to 1D
    scores = matrix.dot(query_vector.T)
    if sp.issparse(scores):
        scores = scores.toarray().ravel()
    else:
        scores = np.asarray(scores).ravel()

    return scores


class SimilarityEngine:
    """
    Memory-efficient, query-based sparse cosine similarity retrieval engine.
    """

    def __init__(
        self,
        matrix: sp.csr_matrix,
        row_mapping: pd.DataFrame,
        catalog: Optional[pd.DataFrame] = None,
        vectorizer: Optional[Any] = None,
    ):
        """
        Initialize the similarity engine with pre-loaded artifacts.

        Args:
            matrix: CSR sparse TF-IDF matrix (N, D).
            row_mapping: DataFrame mapping row_index to stable IDs (N rows).
            catalog: Optional full catalog DataFrame for enriched metadata.
            vectorizer: Optional fitted TfidfVectorizer.
        """
        if not isinstance(matrix, sp.csr_matrix):
            matrix = matrix.tocsr()

        if len(row_mapping) != matrix.shape[0]:
            raise ValueError(
                f"Alignment error: row_mapping has {len(row_mapping)} rows, "
                f"matrix has {matrix.shape[0]} rows."
            )

        self.matrix = matrix
        self.row_mapping = row_mapping.copy()
        self.vectorizer = vectorizer
        self.num_records = matrix.shape[0]

        # Use catalog if provided, else use row_mapping
        if catalog is not None and len(catalog) == self.num_records:
            self.catalog = catalog.copy()
        else:
            self.catalog = self.row_mapping.copy()

        # Build fast O(1) identifier lookup dictionaries
        # Drop NaNs to prevent false matches on missing identifiers
        valid_mal = self.row_mapping["anime_id"].dropna()
        self._mal_to_row: dict[float, int] = dict(zip(valid_mal.astype(float), valid_mal.index))

        valid_al = self.row_mapping["anilist_id"].dropna()
        self._al_to_row: dict[float, int] = dict(zip(valid_al.astype(float), valid_al.index))

        # Precompute row nnz to instantly detect zero-vector rows
        self._row_nnz = np.diff(self.matrix.indptr)
        self._zero_vector_mask = (self._row_nnz == 0)

    @classmethod
    def load(
        cls,
        artifact_dir: str = DEFAULT_ARTIFACT_DIR,
        catalog_path: str = DEFAULT_CATALOG_PATH,
    ) -> "SimilarityEngine":
        """
        Factory method to load artifacts from disk and instantiate the engine.

        Args:
            artifact_dir: Directory containing tfidf_matrix.npz, row_mapping.csv, etc.
            catalog_path: Path to recommendation_catalog.csv.

        Returns:
            Instantiated SimilarityEngine.
        """
        logger.info("Loading TF-IDF artifacts from '%s'...", artifact_dir)
        matrix, vectorizer, row_mapping, _ = load_tfidf_artifacts(artifact_dir)

        catalog_df = None
        if os.path.exists(catalog_path):
            catalog_df = pd.read_csv(catalog_path)
            logger.info("Loaded recommendation catalog from '%s' (%d rows).", catalog_path, len(catalog_df))

        return cls(matrix=matrix, row_mapping=row_mapping, catalog=catalog_df, vectorizer=vectorizer)

    def resolve_identifier(
        self,
        anime_id: Optional[Union[int, float]] = None,
        anilist_id: Optional[Union[int, float]] = None,
        row_index: Optional[int] = None,
    ) -> int:
        """
        Resolve an anime identifier into its stable 0-based catalog row_index.

        Supports:
            - `row_index`: Directly validated against catalog bounds.
            - `anime_id`: Looked up in MAL ID index.
            - `anilist_id`: Looked up in AniList ID index.

        Raises:
            ValueError: If no ID is provided, conflicting IDs are provided, or ID is NaN.
            KeyError: If anime_id or anilist_id is not found in the catalog.
            IndexError: If row_index is out of range.
        """
        resolved_indices: set[int] = set()

        # 1. row_index
        if row_index is not None:
            if not isinstance(row_index, (int, np.integer)):
                raise ValueError(f"row_index must be an integer, got {type(row_index).__name__}")
            idx = int(row_index)
            if idx < 0 or idx >= self.num_records:
                raise IndexError(f"row_index={idx} out of bounds (catalog size: {self.num_records})")
            resolved_indices.add(idx)

        # 2. anime_id
        if anime_id is not None:
            if pd.isna(anime_id):
                raise ValueError("anime_id cannot be null or NaN")
            mal_key = float(anime_id)
            if mal_key not in self._mal_to_row:
                raise KeyError(f"No anime found in catalog with anime_id={anime_id}")
            resolved_indices.add(self._mal_to_row[mal_key])

        # 3. anilist_id
        if anilist_id is not None:
            if pd.isna(anilist_id):
                raise ValueError("anilist_id cannot be null or NaN")
            al_key = float(anilist_id)
            if al_key not in self._al_to_row:
                raise KeyError(f"No anime found in catalog with anilist_id={anilist_id}")
            resolved_indices.add(self._al_to_row[al_key])

        # Validate results
        if not resolved_indices:
            raise ValueError("Must provide at least one identifier: anime_id, anilist_id, or row_index")

        if len(resolved_indices) > 1:
            raise ValueError(f"Ambiguous or conflicting identifiers provided: resolved to indices {resolved_indices}")

        return resolved_indices.pop()

    def is_zero_vector(self, row_index: int) -> bool:
        """Check if the given catalog row has a zero TF-IDF vector."""
        if row_index < 0 or row_index >= self.num_records:
            raise IndexError(f"row_index={row_index} out of bounds")
        return bool(self._zero_vector_mask[row_index])

    def compute_similarity_scores(self, row_index: int) -> np.ndarray:
        """
        Compute similarity scores between one catalog anime and all catalog rows.

        Args:
            row_index: Validated 0-based catalog row index.

        Returns:
            1D array of length N containing cosine similarity scores.
        """
        query_vector = self.matrix.getrow(row_index)
        return calculate_cosine_similarity(query_vector, self.matrix)

    def get_similar_anime(
        self,
        anime_id: Optional[Union[int, float]] = None,
        anilist_id: Optional[Union[int, float]] = None,
        row_index: Optional[int] = None,
        top_k: int = 10,
        min_similarity: float = 0.0,
        as_dataframe: bool = False,
    ) -> Union[dict[str, Any], pd.DataFrame]:
        """
        Retrieve top-K most similar anime based on TF-IDF cosine similarity.

        Rules:
            - Validates top_k > 0.
            - Excludes the query anime itself.
            - Excludes candidates with zero similarity or zero-vectors.
            - Sorts by cosine similarity descending.
            - Resolves ties deterministically by row_index ascending.
            - If query anime is a zero-vector, returns status='zero_vector' and empty results.
            - Never pads or fabricates results with unrelated anime.

        Args:
            anime_id: MAL ID of query anime.
            anilist_id: AniList ID of query anime.
            row_index: Row index of query anime.
            top_k: Number of similar anime to return (default: 10).
            min_similarity: Minimum cosine similarity threshold (default: 0.0).
            as_dataframe: If True, returns only the results DataFrame.

        Returns:
            If as_dataframe=False (default):
                Structured dictionary containing:
                    - 'status': 'success' or 'zero_vector'
                    - 'similarity_available': bool
                    - 'message': Descriptive status message
                    - 'query': Metadata dictionary for query anime
                    - 'results': DataFrame containing SIMILARITY_RESULT_COLUMNS
            If as_dataframe=True:
                Results DataFrame with .attrs['status'] and .attrs['message'].
        """
        if not isinstance(top_k, (int, np.integer)) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer > 0, got {top_k}")

        # Resolve query identifier
        query_idx = self.resolve_identifier(anime_id=anime_id, anilist_id=anilist_id, row_index=row_index)
        query_record = self.catalog.iloc[query_idx]

        query_info = {
            "row_index": query_idx,
            "anime_id": query_record.get("anime_id"),
            "anilist_id": query_record.get("anilist_id"),
            "Name": query_record.get("Name"),
            "Genres": query_record.get("Genres"),
            "Type": query_record.get("Type"),
            "Score": query_record.get("Score"),
            "AniList Score": query_record.get("AniList Score"),
            "is_zero_vector": self.is_zero_vector(query_idx),
        }

        empty_results = pd.DataFrame(columns=SIMILARITY_RESULT_COLUMNS)

        # Check for zero-vector query anime
        if query_info["is_zero_vector"]:
            msg = (
                f"Query anime '{query_info['Name']}' (row_index={query_idx}, anime_id={query_info['anime_id']}) "
                f"has a zero TF-IDF vector (no textual features available). "
                f"Text-based similarity is unavailable."
            )
            logger.info(msg)
            if as_dataframe:
                empty_results.attrs["status"] = "zero_vector"
                empty_results.attrs["message"] = msg
                empty_results.attrs["query"] = query_info
                return empty_results

            return {
                "status": "zero_vector",
                "similarity_available": False,
                "message": msg,
                "query": query_info,
                "results": empty_results,
            }

        # Calculate cosine similarity with all records
        scores = self.compute_similarity_scores(query_idx)

        # Candidate filtering:
        # 1. Exclude query anime itself (idx != query_idx)
        # 2. Exclude non-positive similarity (scores > min_similarity, min_similarity >= 0.0)
        # 3. Exclude zero-vector candidates
        valid_candidates = [
            i for i in range(self.num_records)
            if i != query_idx and scores[i] > min_similarity and not self._zero_vector_mask[i]
        ]

        if not valid_candidates:
            msg = f"No candidate anime met the similarity threshold (> {min_similarity})."
            if as_dataframe:
                empty_results.attrs["status"] = "no_matches"
                empty_results.attrs["message"] = msg
                empty_results.attrs["query"] = query_info
                return empty_results

            return {
                "status": "no_matches",
                "similarity_available": True,
                "message": msg,
                "query": query_info,
                "results": empty_results,
            }

        # Deterministic sorting: primary key is -similarity_score, tie-breaker is row_index ascending
        sorted_candidates = sorted(
            valid_candidates,
            key=lambda idx: (-round(scores[idx], 8), idx),
        )[:top_k]

        # Extract results
        results_df = self.catalog.iloc[sorted_candidates].copy()
        results_df["similarity_score"] = scores[sorted_candidates].round(4)

        # Filter and reorder columns
        existing_cols = [c for c in SIMILARITY_RESULT_COLUMNS if c in results_df.columns]
        results_df = results_df[existing_cols].reset_index(drop=True)

        msg = f"Successfully retrieved {len(results_df)} similar anime for '{query_info['Name']}'."
        if as_dataframe:
            results_df.attrs["status"] = "success"
            results_df.attrs["message"] = msg
            results_df.attrs["query"] = query_info
            return results_df

        return {
            "status": "success",
            "similarity_available": True,
            "message": msg,
            "query": query_info,
            "results": results_df,
        }


# ---------------------------------------------------------------------------
# Module-level Caching & Helper Functions
# ---------------------------------------------------------------------------

_CACHED_ENGINE: Optional[SimilarityEngine] = None


def get_engine(
    artifact_dir: str = DEFAULT_ARTIFACT_DIR,
    catalog_path: str = DEFAULT_CATALOG_PATH,
    reload: bool = False,
) -> SimilarityEngine:
    """
    Get or initialize the cached SimilarityEngine instance.

    Avoids repeated disk I/O when making multiple queries.

    Args:
        artifact_dir: Directory containing model artifacts.
        catalog_path: Path to recommendation catalog CSV.
        reload: If True, forces reload from disk.

    Returns:
        Cached or freshly loaded SimilarityEngine instance.
    """
    global _CACHED_ENGINE
    if _CACHED_ENGINE is None or reload:
        _CACHED_ENGINE = SimilarityEngine.load(artifact_dir=artifact_dir, catalog_path=catalog_path)
    return _CACHED_ENGINE


def get_similar_anime(
    anime_id: Optional[Union[int, float]] = None,
    anilist_id: Optional[Union[int, float]] = None,
    row_index: Optional[int] = None,
    top_k: int = 10,
    min_similarity: float = 0.0,
    as_dataframe: bool = False,
    engine: Optional[SimilarityEngine] = None,
) -> Union[dict[str, Any], pd.DataFrame]:
    """
    Convenience wrapper to retrieve top-K similar anime using the default or custom engine.

    Args:
        anime_id: MAL ID.
        anilist_id: AniList ID.
        row_index: Catalog row index.
        top_k: Number of recommendations (default: 10).
        min_similarity: Minimum cosine similarity threshold (default: 0.0).
        as_dataframe: Whether to return DataFrame directly.
        engine: Optional explicit engine instance.

    Returns:
        Structured result dict or DataFrame.
    """
    if engine is None:
        engine = get_engine()
    return engine.get_similar_anime(
        anime_id=anime_id,
        anilist_id=anilist_id,
        row_index=row_index,
        top_k=top_k,
        min_similarity=min_similarity,
        as_dataframe=as_dataframe,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s — %(levelname)s — %(message)s")
    print("Testing SimilarityEngine on real catalog...")
    eng = get_engine()
    sample = eng.get_similar_anime(anime_id=1, top_k=5)
    print("\n--- Top 5 for Cowboy Bebop (anime_id=1) ---")
    print(sample["results"].to_string(index=False))
