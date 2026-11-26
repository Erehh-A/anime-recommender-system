"""
Test suite for Phase 7.2 — TF-IDF Feature Matrix Rebuilding.

Validates:
  1. Correct vectorizer configuration (max_features=5000, ngram_range=(1,2), stop_words="english", norm="l2").
  2. Sparse CSR matrix output format (scipy.sparse.csr_matrix, not dense).
  3. Matrix dimensions match catalog row count and vocabulary size.
  4. Zero-vector preservation (zero-vector records NOT dropped; row_nnz == 0 for empty text).
  5. Row mapping integrity (row_index aligns 1:1 with catalog rows and stable identifiers).
  6. Artifact save and load consistency (saved npz, joblib, and csv match in-memory objects).
  7. Reproducibility of transformed sample rows (transforming text reproduces matrix vectors).
  8. Source catalog immutability (recommendation_catalog.csv untouched).

Run:
    python tests/test_tfidf_model.py
"""

import os
import sys
import tempfile
import numpy as np
import pandas as pd
import scipy.sparse as sp

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.models.tfidf_builder import (
    DEFAULT_CATALOG_PATH,
    build_tfidf_model,
    create_row_mapping,
    load_tfidf_artifacts,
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


def test_vectorizer_config_and_sparse_output():
    print("\n" + "=" * 70)
    print("TEST 1: Vectorizer Configuration & Sparse CSR Output (Unit Fixture)")
    print("=" * 70)

    sample_df = pd.DataFrame({
        "anime_id": [1.0, 2.0, 3.0],
        "anilist_id": [10.0, np.nan, 30.0],
        "Name": ["Anime A", "Anime B", "Anime C"],
        "combined_text": [
            "Action, Sci-Fi Space bounty hunter bebop crew.",
            "Comedy, Romance High school slice of life love story.",
            "",  # Empty text -> zero vector
        ],
        "data_source": ["kaggle", "kaggle", "anilist"],
    })

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "test_cat.csv")
        sample_df.to_csv(csv_path, index=False)

        matrix, vectorizer, mapping, meta = build_tfidf_model(
            catalog_path=csv_path,
            artifact_dir=tmpdir,
            max_features=50,
            save_artifacts=True,
        )

        report("Output is scipy.sparse.csr_matrix", isinstance(matrix, sp.csr_matrix))
        report("Matrix is not dense", not isinstance(matrix, np.ndarray))
        report("Matrix rows match input count (3)", matrix.shape[0] == 3)
        report("max_features respected", vectorizer.max_features == 50)
        report("ngram_range is (1, 2)", vectorizer.ngram_range == (1, 2))
        report("stop_words is 'english'", vectorizer.stop_words == "english")
        report("norm is 'l2'", vectorizer.norm == "l2")


def test_zero_vector_preservation():
    print("\n" + "=" * 70)
    print("TEST 2: Zero-Vector Preservation (Unit Fixture)")
    print("=" * 70)

    sample_df = pd.DataFrame({
        "anime_id": [1.0, 2.0, 3.0, 4.0],
        "anilist_id": [10.0, 20.0, np.nan, 40.0],
        "Name": ["Anime 1", "Zero Vec 1", "Anime 2", "Zero Vec 2"],
        "combined_text": [
            "Action, Adventure Ninja hidden leaf village.",
            "",  # Category 1: empty string
            "Fantasy, Magic Sorcery and dragons quest.",
            "Of it and the.",  # Category 3: English stop words only
        ],
        "data_source": ["kaggle", "kaggle", "anilist", "anilist"],
    })

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "test_cat.csv")
        sample_df.to_csv(csv_path, index=False)

        matrix, _, _, meta = build_tfidf_model(
            catalog_path=csv_path,
            artifact_dir=tmpdir,
            max_features=50,
            save_artifacts=False,
        )

        row_nnz = np.diff(matrix.indptr)
        report("Matrix retains all 4 rows (no rows dropped)", matrix.shape[0] == 4)
        report("Row 1 (empty text) is zero vector (nnz == 0)", row_nnz[1] == 0)
        report("Row 3 (stop words only) is zero vector (nnz == 0)", row_nnz[3] == 0)
        report("Row 0 is non-zero vector (nnz > 0)", row_nnz[0] > 0)
        report("Row 2 is non-zero vector (nnz > 0)", row_nnz[2] > 0)
        report("Zero vector count is exactly 2", meta["matrix_statistics"]["zero_vector_rows"] == 2)
        report("Non-zero vector count is exactly 2", meta["matrix_statistics"]["nonzero_vector_rows"] == 2)


def test_row_mapping_integrity():
    print("\n" + "=" * 70)
    print("TEST 3: Row Mapping Integrity & Stable Identifiers")
    print("=" * 70)

    sample_df = pd.DataFrame({
        "anime_id": [101.0, np.nan, 103.0],
        "anilist_id": [np.nan, 202.0, 203.0],
        "Name": ["Alpha", "Beta", "Gamma"],
        "combined_text": ["Action", "Comedy", "Drama"],
        "data_source": ["kaggle", "anilist", "kaggle+anilist"],
    })

    mapping = create_row_mapping(sample_df)

    report("Mapping has exact same row count (3)", len(mapping) == 3)
    report("Contains 'row_index' column", "row_index" in mapping.columns)
    report("Contains 'anime_id' column", "anime_id" in mapping.columns)
    report("Contains 'anilist_id' column", "anilist_id" in mapping.columns)
    report("Contains 'Name' column", "Name" in mapping.columns)
    report("Contains 'data_source' column", "data_source" in mapping.columns)
    report("row_index is sequential 0..N-1", list(mapping["row_index"]) == [0, 1, 2])
    report("Maps Alpha to row 0 with anime_id=101", mapping.loc[0, "Name"] == "Alpha" and mapping.loc[0, "anime_id"] == 101.0)
    report("Maps Beta to row 1 with anilist_id=202", mapping.loc[1, "Name"] == "Beta" and mapping.loc[1, "anilist_id"] == 202.0)


def test_artifact_save_load_consistency():
    print("\n" + "=" * 70)
    print("TEST 4: Artifact Save and Load Consistency")
    print("=" * 70)

    sample_df = pd.DataFrame({
        "anime_id": [1.0, 2.0],
        "anilist_id": [10.0, 20.0],
        "Name": ["Anime One", "Anime Two"],
        "combined_text": ["Sci-Fi Cyberpunk futuristic world.", "Romance Comedy school festival."],
        "data_source": ["kaggle", "anilist"],
    })

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "test_cat.csv")
        sample_df.to_csv(csv_path, index=False)

        orig_matrix, orig_vec, orig_mapping, orig_meta = build_tfidf_model(
            catalog_path=csv_path,
            artifact_dir=tmpdir,
            max_features=100,
            save_artifacts=True,
        )

        # Load back
        loaded_matrix, loaded_vec, loaded_mapping, loaded_meta = load_tfidf_artifacts(artifact_dir=tmpdir)

        report("Loaded matrix matches original shape", loaded_matrix.shape == orig_matrix.shape)
        report("Loaded matrix matches original nnz", loaded_matrix.nnz == orig_matrix.nnz)
        report("Loaded matrix data matches original data", np.allclose(loaded_matrix.data, orig_matrix.data))
        report("Loaded vectorizer vocabulary matches", loaded_vec.vocabulary_ == orig_vec.vocabulary_)
        report("Loaded row mapping matches original", (loaded_mapping["Name"] == orig_mapping["Name"]).all())


def test_reproducibility_of_transformed_samples():
    print("\n" + "=" * 70)
    print("TEST 5: Reproducibility of Transformed Sample Rows")
    print("=" * 70)

    sample_df = pd.DataFrame({
        "anime_id": [1.0, 2.0],
        "anilist_id": [10.0, 20.0],
        "Name": ["Cowboy Bebop", "Trigun"],
        "combined_text": [
            "Action, Sci-Fi Bounty hunters in space on the Bebop ship.",
            "Action, Adventure Vash the Stampede humanoid typhoon.",
        ],
        "data_source": ["kaggle", "kaggle"],
    })

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "test_cat.csv")
        sample_df.to_csv(csv_path, index=False)

        matrix, vectorizer, _, _ = build_tfidf_model(
            catalog_path=csv_path,
            artifact_dir=tmpdir,
            max_features=100,
            save_artifacts=False,
        )

        # Re-transform sample 0 individually
        text_0 = sample_df.loc[0, "combined_text"]
        vec_0 = vectorizer.transform([text_0])

        report("Retransformed sample shape matches (1, cols)", vec_0.shape == (1, matrix.shape[1]))
        diff = np.abs((matrix.getrow(0) - vec_0).toarray()).max()
        report("Retransformed vector reproduces matrix row 0 exactly", diff < 1e-6, f"max diff: {diff}")


def test_real_catalog_build_and_source_immutability():
    print("\n" + "=" * 70)
    print("TEST 6: Real Catalog Build Verification & Source Immutability")
    print("=" * 70)

    if os.path.exists(DEFAULT_CATALOG_PATH):
        mtime_before = os.path.getmtime(DEFAULT_CATALOG_PATH)
        df_real = pd.read_csv(DEFAULT_CATALOG_PATH)
        real_count = len(df_real)

        # Check existing artifacts in models/tfidf if already built
        artifact_dir = "models/tfidf"
        matrix_path = os.path.join(artifact_dir, "tfidf_matrix.npz")
        vec_path = os.path.join(artifact_dir, "tfidf_vectorizer.joblib")
        map_path = os.path.join(artifact_dir, "row_mapping.csv")

        if os.path.exists(matrix_path) and os.path.exists(vec_path) and os.path.exists(map_path):
            matrix, vec, mapping, meta = load_tfidf_artifacts(artifact_dir)

            report("Matrix rows match catalog row count (20,979)", matrix.shape[0] == real_count)
            report("Matrix features equal 5000", matrix.shape[1] == 5000)
            report("Row mapping count matches catalog row count (20,979)", len(mapping) == real_count)
            report("Zero-vector count matches Phase 7.1 (1,578)", meta["matrix_statistics"]["zero_vector_rows"] == 1578)
            report("Non-zero vector count matches Phase 7.1 (19,401)", meta["matrix_statistics"]["nonzero_vector_rows"] == 19401)
            report("Row mapping anime_id matches catalog", (mapping["anime_id"].fillna(-1) == df_real["anime_id"].fillna(-1)).all())
            report("Row mapping Name matches catalog", (mapping["Name"] == df_real["Name"]).all())

        mtime_after = os.path.getmtime(DEFAULT_CATALOG_PATH)
        report("recommendation_catalog.csv mtime completely unchanged", mtime_before == mtime_after)


if __name__ == "__main__":
    print("=" * 70)
    print("TF-IDF Feature Matrix Model Test Suite — Phase 7.2")
    print("=" * 70)

    test_vectorizer_config_and_sparse_output()
    test_zero_vector_preservation()
    test_row_mapping_integrity()
    test_artifact_save_load_consistency()
    test_reproducibility_of_transformed_samples()
    test_real_catalog_build_and_source_immutability()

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
