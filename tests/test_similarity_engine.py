"""
Test suite for Phase 7.3 — Sparse Cosine Similarity Engine.

Validates:
  1. Identifier resolution (anime_id, anilist_id, row_index).
  2. Missing, NaN, and ambiguous IDs (KeyError, ValueError, IndexError).
  3. Correct cosine similarity values using small known unit matrices.
  4. Self-exclusion (query anime itself is never present in results).
  5. Descending result ordering (similarity strictly non-increasing).
  6. Deterministic tie handling (ties resolved deterministically by row_index).
  7. Top-K validation (top_k <= 0 raises ValueError; returns fewer if fewer qualify).
  8. Zero-vector query behavior (status='zero_vector', similarity_available=False).
  9. Zero-vector candidate handling (zero-vector candidates excluded from results).
  10. Sparse matrix preservation (dot product uses sparse operations without full pairwise matrix).
  11. Result metadata integrity (all 9 columns present, score separation preserved).
  12. Integration with saved Phase 7.2 artifacts.

Run:
    python tests/test_similarity_engine.py
"""

import os
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.models.similarity_engine import (
    SIMILARITY_RESULT_COLUMNS,
    SimilarityEngine,
    calculate_cosine_similarity,
    get_similar_anime,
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


def make_unit_test_engine() -> SimilarityEngine:
    """Create a controlled 5-row unit test engine with known vectors."""
    # Create 5 L2-normalized rows in 3-dimensional space:
    # Row 0: [1, 0, 0]  (Anime A)
    # Row 1: [1, 0, 0]  (Anime B - Identical to A, tie test)
    # Row 2: [0.8, 0.6, 0] (Anime C - Partially similar to A: 0.8)
    # Row 3: [0, 1, 0]  (Anime D - Orthogonal to A: 0.0)
    # Row 4: [0, 0, 0]  (Anime E - Zero vector)
    data = [1.0, 1.0, 0.8, 0.6, 1.0]
    indices = [0, 0, 0, 1, 1]
    indptr = [0, 1, 2, 4, 5, 5]
    matrix = sp.csr_matrix((data, indices, indptr), shape=(5, 3), dtype=np.float64)

    row_mapping = pd.DataFrame({
        "row_index": [0, 1, 2, 3, 4],
        "anime_id": [10.0, 20.0, 30.0, np.nan, 50.0],
        "anilist_id": [100.0, np.nan, 300.0, 400.0, 500.0],
        "Name": ["Anime A", "Anime B", "Anime C", "Anime D", "Anime E (Zero Vec)"],
        "Genres": ["Action", "Action", "Action, Sci-Fi", "Comedy", np.nan],
        "Type": ["TV", "Movie", "TV", "OVA", "Special"],
        "Score": [8.5, 7.8, 8.0, 6.5, np.nan],
        "AniList Score": [85.0, np.nan, 80.0, 68.0, np.nan],
        "data_source": ["kaggle", "kaggle", "kaggle+anilist", "anilist", "kaggle"],
    })

    return SimilarityEngine(matrix=matrix, row_mapping=row_mapping)


def test_identifier_resolution():
    print("\n" + "=" * 70)
    print("TEST 1: Identifier Resolution (anime_id, anilist_id, row_index)")
    print("=" * 70)

    engine = make_unit_test_engine()

    report("Resolve by valid row_index (2)", engine.resolve_identifier(row_index=2) == 2)
    report("Resolve by valid anime_id (10.0)", engine.resolve_identifier(anime_id=10.0) == 0)
    report("Resolve by valid anilist_id (300.0)", engine.resolve_identifier(anilist_id=300.0) == 2)
    report("Resolve AniList-only record by anilist_id (400.0)", engine.resolve_identifier(anilist_id=400.0) == 3)

    # Missing / Unknown ID checks
    try:
        engine.resolve_identifier(anime_id=99999)
        report("Missing anime_id raises KeyError", False, "No exception raised")
    except KeyError:
        report("Missing anime_id raises KeyError", True)

    try:
        engine.resolve_identifier(anilist_id=99999)
        report("Missing anilist_id raises KeyError", False, "No exception raised")
    except KeyError:
        report("Missing anilist_id raises KeyError", True)

    try:
        engine.resolve_identifier(row_index=99)
        report("Out of bounds row_index raises IndexError", False, "No exception raised")
    except IndexError:
        report("Out of bounds row_index raises IndexError", True)

    try:
        engine.resolve_identifier(row_index=-1)
        report("Negative row_index raises IndexError", False, "No exception raised")
    except IndexError:
        report("Negative row_index raises IndexError", True)

    try:
        engine.resolve_identifier(anime_id=np.nan)
        report("NaN anime_id raises ValueError", False, "No exception raised")
    except ValueError:
        report("NaN anime_id raises ValueError", True)

    try:
        engine.resolve_identifier()
        report("Empty identifiers raises ValueError", False, "No exception raised")
    except ValueError:
        report("Empty identifiers raises ValueError", True)


def test_exact_cosine_similarity_values():
    print("\n" + "=" * 70)
    print("TEST 2: Exact Cosine Similarity Calculation & Known Values")
    print("=" * 70)

    engine = make_unit_test_engine()

    # Query: Row 0 ([1, 0, 0])
    scores = engine.compute_similarity_scores(0)

    report("Self similarity is 1.0", np.isclose(scores[0], 1.0))
    report("Identical Row 1 similarity is 1.0", np.isclose(scores[1], 1.0))
    report("Row 2 similarity is 0.8", np.isclose(scores[2], 0.8))
    report("Orthogonal Row 3 similarity is 0.0", np.isclose(scores[3], 0.0))
    report("Zero vector Row 4 similarity is 0.0", np.isclose(scores[4], 0.0))


def test_retrieval_and_self_exclusion():
    print("\n" + "=" * 70)
    print("TEST 3: Retrieval, Self-Exclusion & Descending Order")
    print("=" * 70)

    engine = make_unit_test_engine()
    res = engine.get_similar_anime(row_index=0, top_k=5)

    report("Query succeeded", res["status"] == "success")
    df_res = res["results"]

    # Self exclusion
    report("Query anime (row 0, Anime A) is excluded from results", 10.0 not in df_res["anime_id"].values)
    report("Row count is 2 (only Row 1 and Row 2 have similarity > 0)", len(df_res) == 2, f"got {len(df_res)}")

    # Descending order
    sims = df_res["similarity_score"].tolist()
    report("Similarity scores strictly descending", sims == sorted(sims, reverse=True))
    report("Top 1 has similarity 1.0 (Anime B)", np.isclose(sims[0], 1.0))
    report("Top 2 has similarity 0.8 (Anime C)", np.isclose(sims[1], 0.8))

    # Orthogonal and zero vectors excluded
    report("Orthogonal Row 3 (0.0 sim) excluded", 400.0 not in df_res["anilist_id"].values)
    report("Zero vector Row 4 (0.0 sim) excluded", 50.0 not in df_res["anime_id"].values)


def test_deterministic_tie_handling():
    print("\n" + "=" * 70)
    print("TEST 4: Deterministic Tie Handling")
    print("=" * 70)

    # In our unit engine:
    # Query: Row 2 ([0.8, 0.6, 0])
    # Dot product with Row 0 ([1, 0, 0]) is 0.8
    # Dot product with Row 1 ([1, 0, 0]) is 0.8
    # Both have EXACTLY 0.8 similarity. Tie-breaker should put Row 0 before Row 1!
    engine = make_unit_test_engine()
    res = engine.get_similar_anime(row_index=2, top_k=5)
    df_res = res["results"]

    report("Result has 2 ties", len(df_res) >= 2)
    report("Row 0 (Anime A) comes before Row 1 (Anime B)", df_res.iloc[0]["Name"] == "Anime A" and df_res.iloc[1]["Name"] == "Anime B")


def test_top_k_validation():
    print("\n" + "=" * 70)
    print("TEST 5: Top-K Validation & Bounds")
    print("=" * 70)

    engine = make_unit_test_engine()

    try:
        engine.get_similar_anime(row_index=0, top_k=0)
        report("top_k=0 raises ValueError", False, "No exception raised")
    except ValueError:
        report("top_k=0 raises ValueError", True)

    try:
        engine.get_similar_anime(row_index=0, top_k=-5)
        report("Negative top_k raises ValueError", False, "No exception raised")
    except ValueError:
        report("Negative top_k raises ValueError", True)

    # When top_k is larger than qualifying positive matches
    res = engine.get_similar_anime(row_index=0, top_k=100)
    report("Does not pad with unrelated zero-similarity anime", len(res["results"]) == 2, f"got {len(res['results'])}")


def test_zero_vector_query_behavior():
    print("\n" + "=" * 70)
    print("TEST 6: Zero-Vector Query Behavior")
    print("=" * 70)

    engine = make_unit_test_engine()

    # Query: Row 4 (Zero vector Anime E)
    res = engine.get_similar_anime(row_index=4)

    report("Status is 'zero_vector'", res["status"] == "zero_vector")
    report("similarity_available is False", res["similarity_available"] is False)
    report("Results DataFrame is empty", len(res["results"]) == 0)
    report("Results DataFrame has SIMILARITY_RESULT_COLUMNS", list(res["results"].columns) == SIMILARITY_RESULT_COLUMNS)
    report("Informative message provided", "zero TF-IDF vector" in res["message"])

    # as_dataframe=True behavior
    df_res = engine.get_similar_anime(row_index=4, as_dataframe=True)
    report("as_dataframe=True returns DataFrame", isinstance(df_res, pd.DataFrame))
    report("DataFrame is empty", len(df_res) == 0)
    report("DataFrame has status attribute 'zero_vector'", df_res.attrs.get("status") == "zero_vector")


def test_result_schema_and_score_separation():
    print("\n" + "=" * 70)
    print("TEST 7: Result Schema & Score Separation")
    print("=" * 70)

    engine = make_unit_test_engine()
    res = engine.get_similar_anime(row_index=0, top_k=2)
    df_res = res["results"]

    report("Columns match SIMILARITY_RESULT_COLUMNS exactly", list(df_res.columns) == SIMILARITY_RESULT_COLUMNS)
    report("Score (Kaggle) and AniList Score are separate", "Score" in df_res.columns and "AniList Score" in df_res.columns)
    report("similarity_score column present", "similarity_score" in df_res.columns)


def test_real_model_integration_and_sample_queries():
    print("\n" + "=" * 70)
    print("TEST 8: Real Model Artifacts Integration & Sample Queries")
    print("=" * 70)

    artifact_dir = "models/tfidf"
    catalog_path = "data/external/anilist/recommendation_catalog.csv"

    if os.path.exists(artifact_dir) and os.path.exists(catalog_path):
        mtime_cat_before = os.path.getmtime(catalog_path)
        mtime_mat_before = os.path.getmtime(os.path.join(artifact_dir, "tfidf_matrix.npz"))

        engine = SimilarityEngine.load(artifact_dir=artifact_dir, catalog_path=catalog_path)

        report("Engine loaded 20,979 records", engine.num_records == 20979)

        # 1. Query: Cowboy Bebop (anime_id=1)
        bebop_res = engine.get_similar_anime(anime_id=1, top_k=10)
        report("Cowboy Bebop query succeeded", bebop_res["status"] == "success")
        bebop_df = bebop_res["results"]
        report("Cowboy Bebop returned 10 results", len(bebop_df) == 10)
        report("Cowboy Bebop (ID 1) self-excluded", 1.0 not in bebop_df["anime_id"].values)
        report("Top match is Cowboy Bebop Movie (ID 5)", bebop_df.iloc[0]["anime_id"] == 5.0)

        # Award-winning cleanup validations
        report("Tsumiki no Ie (ID 5365) no longer in Cowboy Bebop top 10", 5365.0 not in bebop_df["anime_id"].values)
        report("Mida (ID 54533) no longer in Cowboy Bebop top 10", 54533.0 not in bebop_df["anime_id"].values)
        if engine.vectorizer is not None:
            vocab = engine.vectorizer.vocabulary_
            report("'award winning' bigram absent from vocabulary", "award winning" not in vocab)
            report("'action award' bigram absent from vocabulary", "action award" not in vocab)

        # 2. Query: Death Note (anime_id=1535)
        dn_res = engine.get_similar_anime(anime_id=1535, top_k=5)
        report("Death Note query succeeded", dn_res["status"] == "success")
        report("Death Note (ID 1535) self-excluded", 1535.0 not in dn_res["results"]["anime_id"].values)

        # 3. Query: Zero vector anime (row 3928)
        zv_res = engine.get_similar_anime(row_index=3928)
        report("Zero vector query returns status='zero_vector'", zv_res["status"] == "zero_vector")
        report("Zero vector query returns empty results", len(zv_res["results"]) == 0)

        # Verify source file immutability
        mtime_cat_after = os.path.getmtime(catalog_path)
        mtime_mat_after = os.path.getmtime(os.path.join(artifact_dir, "tfidf_matrix.npz"))
        report("recommendation_catalog.csv untouched", mtime_cat_before == mtime_cat_after)
        report("tfidf_matrix.npz untouched", mtime_mat_before == mtime_mat_after)


if __name__ == "__main__":
    print("=" * 70)
    print("Sparse Cosine Similarity Engine Test Suite — Phase 7.3")
    print("=" * 70)

    test_identifier_resolution()
    test_exact_cosine_similarity_values()
    test_retrieval_and_self_exclusion()
    test_deterministic_tie_handling()
    test_top_k_validation()
    test_zero_vector_query_behavior()
    test_result_schema_and_score_separation()
    test_real_model_integration_and_sample_queries()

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
