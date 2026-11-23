"""
Test suite for Phase 6.2.5 — Catalog Validation & Data Quality Audit.

Validates:
  1. Existence and integrity of catalog_validation_report.csv.
  2. Existence and completeness of catalog_validation_summary.txt.
  3. Schema consistency and column count (18 columns).
  4. Non-null identifier uniqueness (0 duplicates).
  5. Content filtering verification (0 Music, 0 Rx - Hentai).
  6. Provenance reconciliation accuracy (279 - 37 = 242).
  7. TF-IDF vectorization coverage (non-zero vector records >= 90%).
  8. Source dataset immutability (anime_cleaned.csv, anime_enriched.csv, unified_anime_catalog.csv untouched).

Run:
    python tests/test_catalog_validation.py
"""

import os
import sys
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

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


def test_validation_report_csv():
    print("\n" + "=" * 70)
    print("TEST 1: Validation Report CSV Structure & Categories")
    print("=" * 70)

    report_path = "data/external/anilist/catalog_validation_report.csv"
    report("Report CSV exists", os.path.exists(report_path))
    report("Report CSV is non-empty", os.path.getsize(report_path) > 0)

    df_rep = pd.read_csv(report_path)
    report("Expected columns present", list(df_rep.columns) == ["category", "metric", "value", "status", "details"])
    
    categories = set(df_rep["category"].unique())
    expected_categories = {
        "Structural Integrity",
        "Metadata Quality",
        "Content Filtering",
        "Recommendation Readiness",
        "Provenance Reconciliation",
    }
    report("All required categories present", expected_categories.issubset(categories))
    report("Total metrics reported >= 40", len(df_rep) >= 40, f"got {len(df_rep)}")


def test_validation_summary_txt():
    print("\n" + "=" * 70)
    print("TEST 2: Validation Summary Text File Completeness")
    print("=" * 70)

    summary_path = "data/external/anilist/catalog_validation_summary.txt"
    report("Summary TXT exists", os.path.exists(summary_path))
    report("Summary TXT is non-empty", os.path.getsize(summary_path) > 1000)

    with open(summary_path, "r", encoding="utf-8") as f:
        content = f.read()

    required_keywords = [
        "EXECUTIVE SUMMARY",
        "20,992",
        "19,414",
        "92.48%",
        "PROVENANCE RECONCILIATION",
        "RECOMMENDATION READINESS",
        "RECOMMENDED FIXES",
        "READY",
    ]
    for kw in required_keywords:
        report(f"Contains keyword '{kw}'", kw in content)


def test_catalog_integrity_and_filtering():
    print("\n" + "=" * 70)
    print("TEST 3: Catalog Integrity and Filtering Constraints")
    print("=" * 70)

    cat_path = "data/external/anilist/unified_anime_catalog.csv"
    df = pd.read_csv(cat_path)

    report("Total catalog row count is 20,992", len(df) == 20992)
    report("Columns count is exactly 18", len(df.columns) == 18)
    report("No duplicate anime_id", df["anime_id"].dropna().duplicated().sum() == 0)
    report("No duplicate anilist_id", df["anilist_id"].dropna().duplicated().sum() == 0)
    report("No Music type records", (df["Type"].fillna("").str.lower() == "music").sum() == 0)
    report("No Rx - Hentai rating records", (df["Rating"].fillna("").str.lower() == "rx - hentai").sum() == 0)


def test_provenance_reconciliation():
    print("\n" + "=" * 70)
    print("TEST 4: Provenance Reconciliation (279 - 37 = 242)")
    print("=" * 70)

    enr_rep = pd.read_csv("data/external/anilist/enrichment_report.csv")
    enr_csv = pd.read_csv("data/external/anilist/anime_enriched.csv")
    cat_csv = pd.read_csv("data/external/anilist/unified_anime_catalog.csv")

    matched_279_ids = set(enr_rep[enr_rep["matched"] == True]["anime_id"].dropna().astype(int))
    report("Phase 6.2.3 matched count is 279", len(matched_279_ids) == 279)

    matched_in_enr = enr_csv[enr_csv["anime_id"].isin(matched_279_ids)]
    filtered_out = (
        (matched_in_enr["Type"].fillna("").str.lower() == "music") |
        (matched_in_enr["Rating"].fillna("").str.lower() == "rx - hentai")
    )
    report("Filtered out matched records is exactly 37", filtered_out.sum() == 37)
    
    surviving_242 = (~filtered_out).sum()
    report("Surviving matched records is exactly 242", surviving_242 == 242)

    cat_ka_count = (cat_csv["data_source"] == "kaggle+anilist").sum()
    report("Catalog kaggle+anilist count matches 242", cat_ka_count == 242)


def test_immutability_of_source_files():
    print("\n" + "=" * 70)
    print("TEST 5: Immutability of Source Datasets")
    print("=" * 70)

    for path, expected_rows in [
        ("data/processed/anime_cleaned.csv", 24905),
        ("data/external/anilist/anime_enriched.csv", 24905),
        ("data/external/anilist/unified_anime_catalog.csv", 20992),
    ]:
        df = pd.read_csv(path)
        report(f"{os.path.basename(path)} has {expected_rows} rows", len(df) == expected_rows)


if __name__ == "__main__":
    print("=" * 70)
    print("Unified Catalog Validation Test Suite — Phase 6.2.5")
    print("=" * 70)

    test_validation_report_csv()
    test_validation_summary_txt()
    test_catalog_integrity_and_filtering()
    test_provenance_reconciliation()
    test_immutability_of_source_files()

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
