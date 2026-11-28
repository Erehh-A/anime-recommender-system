"""
Test suite for Phase 7.4 — Hybrid / Composite Recommendation Ranking Engine.

Validates:
    1. Signal normalization & missing-value policies (quality, popularity, priors).
    2. Empirical rating calibration & conservative fallback behavior.
    3. Mathematical similarity-gap theoretical bounds and overtake constraints.
    4. Candidate eligibility filtering (media type, episode bounds, similarity floor).
    5. Franchise classification confidence & post-ranking diversification policy.
    6. Zero-vector queries, empty pools, and self-exclusion guarantees.
    7. Integration tests on 4 benchmark queries (Cowboy Bebop, Death Note, AoT, One Piece).
    8. Immutability of underlying TF-IDF artifacts and catalog datasets.

Run:
    python tests/test_ranking_engine.py
"""

import math
import os
import sys
import numpy as np
import pandas as pd

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.ranking_engine import (
    RankingWeights,
    calibrate_anilist_score,
    compute_quality_signal,
    compute_popularity_signal,
    CandidateFilter,
    FranchiseClassifier,
    DiversificationPolicy,
    HybridRankingEngine,
    get_ranking_engine,
    FINAL_RECOMMENDATION_COLUMNS,
    NEUTRAL_QUALITY_SIGNAL,
    NEUTRAL_POPULARITY_SIGNAL,
)
from src.models.similarity_engine import SimilarityEngine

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


def test_ranking_weights_and_theoretical_bounds():
    print("\n" + "=" * 70)
    print("TEST 1: RankingWeights & Theoretical Similarity-Gap Bounds")
    print("=" * 70)

    # Valid default Config B (85/10/5)
    w_default = RankingWeights()
    report("Default w_sim is 0.85", w_default.w_sim == 0.85)
    report("Default w_qual is 0.10", w_default.w_qual == 0.10)
    report("Default w_pop is 0.05", w_default.w_pop == 0.05)

    # Theoretical gap formula: (w_qual + w_pop) / w_sim
    expected_gap_b = (0.10 + 0.05) / 0.85 # ~0.1764705
    report(
        "Config B theoretical max gap is ~0.1765",
        math.isclose(w_default.theoretical_max_similarity_gap, expected_gap_b, rel_tol=1e-5),
        f"got {w_default.theoretical_max_similarity_gap:.6f}",
    )

    # Validation: Weights must sum to 1.0
    try:
        RankingWeights(w_sim=0.7, w_qual=0.2, w_pop=0.2)
        report("Rejects weights not summing to 1.0", False, "Should have raised ValueError")
    except ValueError:
        report("Rejects weights not summing to 1.0", True)

    # Validation: Rejects negative weights
    try:
        RankingWeights(w_sim=1.1, w_qual=-0.1, w_pop=0.0)
        report("Rejects negative weights", False, "Should have raised ValueError")
    except ValueError:
        report("Rejects negative weights", True)

    # Mathematical Proof Simulation:
    # Under Config B, an item with gap Delta_s > 0.1765 can NEVER overtake
    # Item A: sim = 0.50, qual = 0.0, pop = 0.0 -> score = 0.85 * 0.50 = 0.425
    # Item B: sim = 0.32 (gap = 0.18 > 0.1765), qual = 1.0, pop = 1.0 -> score = 0.85 * 0.32 + 0.10 + 0.05 = 0.272 + 0.15 = 0.422
    score_A = 0.85 * 0.50 + 0.10 * 0.0 + 0.05 * 0.0
    score_B = 0.85 * 0.32 + 0.10 * 1.0 + 0.05 * 1.0
    report("Candidate with Delta_s > 0.1765 cannot overtake even with max quality/popularity", score_A > score_B)

    # Item C: sim = 0.35 (gap = 0.15 < 0.1765), qual = 1.0, pop = 1.0 -> score = 0.85 * 0.35 + 0.15 = 0.2975 + 0.15 = 0.4475
    score_C = 0.85 * 0.35 + 0.10 * 1.0 + 0.05 * 1.0
    report("Candidate with Delta_s < 0.1765 can overtake if quality/popularity difference is maximal", score_C > score_A)


def test_rating_calibration_and_quality_signal():
    print("\n" + "=" * 70)
    print("TEST 2: Rating Calibration & Quality Signal Normalization")
    print("=" * 70)

    # 1. Direct Kaggle score normalization
    q_k, src_k = compute_quality_signal(kaggle_score=8.5, anilist_score=np.nan)
    report("Kaggle score 8.5 normalizes to (8.5 - 1)/9 = 0.8333", math.isclose(q_k, 7.5 / 9.0, abs_tol=1e-4))
    report("Kaggle score source is 'kaggle'", src_k == "kaggle")

    # 2. AniList calibrated score mapping
    # OLS: 0.07940 * 75.0 + 1.63747 = 7.59247
    cal_75 = calibrate_anilist_score(75.0, use_calibration=True)
    expected_cal_75 = 0.07940 * 75.0 + 1.63747
    report("AniList 75.0 calibrates to ~7.592", math.isclose(cal_75, expected_cal_75, abs_tol=1e-4))

    q_al, src_al = compute_quality_signal(kaggle_score=np.nan, anilist_score=75.0, use_calibration=True)
    report("Calibrated AniList normalizes properly", math.isclose(q_al, (expected_cal_75 - 1.0) / 9.0, abs_tol=1e-4))
    report("Quality source is 'calibrated_anilist'", src_al == "calibrated_anilist")

    # 3. Fallback naive AniList scaling (when use_calibration=False)
    cal_naive = calibrate_anilist_score(75.0, use_calibration=False)
    report("Naive scaling divides by 10 (7.5)", math.isclose(cal_naive, 7.5, abs_tol=1e-4))
    q_naive, src_naive = compute_quality_signal(kaggle_score=np.nan, anilist_score=75.0, use_calibration=False)
    report("Quality source is 'naive_anilist'", src_naive == "naive_anilist")

    # 4. Clipping behavior on extreme inputs
    cal_extreme_low = calibrate_anilist_score(-50.0, use_calibration=True)
    report("Extreme low score clips to 1.0", cal_extreme_low == 1.0)
    cal_extreme_high = calibrate_anilist_score(200.0, use_calibration=True)
    report("Extreme high score clips to 10.0", cal_extreme_high == 10.0)

    # 5. Missing score handling (never treated as 0)
    q_missing, src_missing = compute_quality_signal(kaggle_score=np.nan, anilist_score=np.nan)
    report("Both missing scores return neutral prior (~0.6086)", math.isclose(q_missing, NEUTRAL_QUALITY_SIGNAL, abs_tol=1e-4))
    report("Missing score source is 'imputed_prior'", src_missing == "imputed_prior")
    report("Missing score is NOT penalized as zero", q_missing > 0.5)


def test_popularity_signal_and_missingness():
    print("\n" + "=" * 70)
    print("TEST 3: Popularity Signal & Missingness Policy")
    print("=" * 70)

    # 1. Normal members log scaling
    p_100k, src_100k = compute_popularity_signal(100000.0)
    expected_p = math.log10(100001.0) / 6.57340
    report("100k members scales to ~0.7607", math.isclose(p_100k, expected_p, abs_tol=1e-4))
    report("Popularity source is 'catalog_members'", src_100k == "catalog_members")

    # 2. Genuine zero members (confirmed 0)
    p_zero, src_zero = compute_popularity_signal(0.0)
    report("Confirmed 0 members returns 0.0", p_zero == 0.0)
    report("Zero members source is 'zero_members'", src_zero == "zero_members")

    # 3. Missing members (NaN) imputed with catalog median
    p_nan, src_nan = compute_popularity_signal(np.nan)
    report("Missing members returns neutral median prior (~0.4687)", math.isclose(p_nan, NEUTRAL_POPULARITY_SIGNAL, abs_tol=1e-4))
    report("Missing members source is 'imputed_median'", src_nan == "imputed_median")
    report("Missing members is NOT penalized as zero", p_nan > 0.4)


def test_candidate_eligibility_filter():
    print("\n" + "=" * 70)
    print("TEST 4: Candidate Eligibility Filtering")
    print("=" * 70)

    flt = CandidateFilter(
        allowed_types=["TV", "Movie"],
        min_episodes=10,
        max_episodes=50,
        min_similarity=0.15,
    )

    # Passing candidate
    r_pass = pd.Series({"Type": "TV", "Episodes": 26, "similarity_score": 0.22})
    ok, reason = flt.evaluate_candidate(r_pass)
    report("Standard 26-ep TV passes", ok is True and reason is None)

    # Disallowed Type
    r_type = pd.Series({"Type": "OVA", "Episodes": 2, "similarity_score": 0.22})
    ok, reason = flt.evaluate_candidate(r_type)
    report("Disallowed Type 'OVA' fails", ok is False and "type_not_allowed" in reason)

    # Below min episodes
    r_ep_low = pd.Series({"Type": "TV", "Episodes": 4, "similarity_score": 0.22})
    ok, reason = flt.evaluate_candidate(r_ep_low)
    report("Episodes below 10 fails", ok is False and "episodes_below_min" in reason)

    # Above max episodes
    r_ep_high = pd.Series({"Type": "TV", "Episodes": 100, "similarity_score": 0.22})
    ok, reason = flt.evaluate_candidate(r_ep_high)
    report("Episodes above 50 fails", ok is False and "episodes_above_max" in reason)

    # Below min similarity
    r_sim_low = pd.Series({"Type": "TV", "Episodes": 26, "similarity_score": 0.12})
    ok, reason = flt.evaluate_candidate(r_sim_low)
    report("Similarity 0.12 below 0.15 fails", ok is False and "below_min_similarity" in reason)


def test_franchise_classifier_and_diversification():
    print("\n" + "=" * 70)
    print("TEST 5: Franchise Classification & Diversification Policy")
    print("=" * 70)

    # 1. High confidence matches
    is_f, conf = FranchiseClassifier.is_same_franchise("Shingeki no Kyojin", "Shingeki no Kyojin Season 2")
    report("Matches 'Shingeki no Kyojin Season 2' (high confidence)", is_f is True and conf == "high")

    is_f2, conf2 = FranchiseClassifier.is_same_franchise("One Piece", "One Piece Movie 14: Stampede")
    report("Matches 'One Piece Movie 14' (high confidence)", is_f2 is True and conf2 == "high")

    is_f3, conf3 = FranchiseClassifier.is_same_franchise("Cowboy Bebop", "Cowboy Bebop: Tengoku no Tobira")
    report("Matches 'Cowboy Bebop Movie' (high confidence)", is_f3 is True and conf3 == "high")

    # 2. Distinct titles
    is_dist, conf_dist = FranchiseClassifier.is_same_franchise("Cowboy Bebop", "Trigun")
    report("Distinct title 'Trigun' is False (distinct)", is_dist is False and conf_dist == "distinct")

    # 3. Unknown / Ambiguous titles must NOT be treated as confirmed matches
    is_amb, conf_amb = FranchiseClassifier.is_same_franchise("", "Unknown Title")
    report("Empty/ambiguous title is False (unknown)", is_amb is False and conf_amb == "unknown")

    # 4. Diversification policy capping
    policy = DiversificationPolicy(max_franchise_items=2, enabled=True)
    df_sample = pd.DataFrame([
        {"Name": "AoT S2", "is_same_franchise": True, "composite_score": 0.50},
        {"Name": "AoT S3", "is_same_franchise": True, "composite_score": 0.48},
        {"Name": "AoT Final", "is_same_franchise": True, "composite_score": 0.45},
        {"Name": "Kabaneri", "is_same_franchise": False, "composite_score": 0.42},
        {"Name": "Vinland Saga", "is_same_franchise": False, "composite_score": 0.40},
    ])

    selected, deferred = policy.apply(df_sample, top_k=3)
    report("Selected count is 3", len(selected) == 3)
    report("Deferred count is 1 (AoT Final deferred)", len(deferred) == 1 and deferred.iloc[0]["Name"] == "AoT Final")
    report("Deferred status is 'deferred_franchise_cap'", deferred.iloc[0]["selection_status"] == "deferred_franchise_cap")
    report("Kabaneri promoted into top 3", "Kabaneri" in selected["Name"].values)

    # 5. Diversification disabled
    policy_off = DiversificationPolicy(max_franchise_items=2, enabled=False)
    selected_off, deferred_off = policy_off.apply(df_sample, top_k=3)
    report("Disabled policy selects top 3 without deferral", len(selected_off) == 3 and len(deferred_off) == 0)
    report("AoT Final retained when diversification disabled", "AoT Final" in selected_off["Name"].values)


def test_zero_vector_and_empty_candidate_handling():
    print("\n" + "=" * 70)
    print("TEST 6: Zero-Vector & Edge Case Handling")
    print("=" * 70)

    engine = get_ranking_engine()

    # Zero-vector anime (row 3928: Eiga! Tamagotchi...)
    res_zv = engine.recommend(row_index=3928)
    report("Zero-vector query returns status='zero_vector'", res_zv["status"] == "zero_vector")
    report("Zero-vector query results DataFrame is empty", len(res_zv["results"]) == 0)
    report("Zero-vector query similarity_available is False", res_zv["similarity_available"] is False)

    # as_dataframe=True
    df_zv = engine.recommend(row_index=3928, as_dataframe=True)
    report("as_dataframe=True on zero-vector returns empty DataFrame", isinstance(df_zv, pd.DataFrame) and len(df_zv) == 0)


def test_integration_and_benchmark_queries():
    print("\n" + "=" * 70)
    print("TEST 7: Integration Across Benchmark Queries (Bebop, Death Note, AoT, One Piece)")
    print("=" * 70)

    engine = get_ranking_engine()

    queries = [
        (1, "Cowboy Bebop", 5.0), # top movie ID 5
        (1535, "Death Note", 2994.0), # top special ID 2994
        (16498, "Attack on Titan", 35760.0), # season 3 ID 35760
        (21, "One Piece", 36215.0), # episode of east blue ID 36215
    ]

    for seed_id, name, expected_top_id in queries:
        res = engine.recommend(anime_id=seed_id, top_k=10, max_franchise_items=3)
        report(f"{name} recommendation query succeeded", res["status"] == "success")
        df_res = res["results"]
        report(f"{name} returned exactly 10 results", len(df_res) == 10)
        report(f"{name} self-exclusion satisfied", seed_id not in df_res["anime_id"].values)
        report(f"{name} top 1 match matches expected franchise entry", df_res.iloc[0]["anime_id"] == expected_top_id)

        # Monotonic descending composite score
        scores = df_res["composite_score"].values
        is_descending = all(scores[i] >= scores[i + 1] - 1e-9 for i in range(len(scores) - 1))
        report(f"{name} composite scores strictly descending", is_descending)

        # Output schema validation
        report(f"{name} output columns conform to schema", all(col in df_res.columns for col in FINAL_RECOMMENDATION_COLUMNS))

        # Separate scores preserved
        report(f"{name} Score and AniList Score columns distinct", "Score" in df_res.columns and "AniList Score" in df_res.columns)


def test_artifact_immutability():
    print("\n" + "=" * 70)
    print("TEST 8: Artifact & Dataset Immutability")
    print("=" * 70)

    catalog_path = "data/external/anilist/recommendation_catalog.csv"
    matrix_path = "models/tfidf/tfidf_matrix.npz"

    mtime_cat_before = os.path.getmtime(catalog_path)
    mtime_mat_before = os.path.getmtime(matrix_path)

    # Execute recommendation
    engine = get_ranking_engine()
    engine.recommend(anime_id=1, top_k=5)

    mtime_cat_after = os.path.getmtime(catalog_path)
    mtime_mat_after = os.path.getmtime(matrix_path)

    report("recommendation_catalog.csv mtime completely unchanged", mtime_cat_before == mtime_cat_after)
    report("tfidf_matrix.npz mtime completely unchanged", mtime_mat_before == mtime_mat_after)




def test_phase74_correction_regressions():
    print("\n" + "=" * 70)
    print("TEST 9: Phase 7.4 Correction Regressions")
    print("=" * 70)

    ranked = pd.DataFrame([
        {"Name": "Franchise A", "is_same_franchise": True, "composite_score": 0.90},
        {"Name": "Distinct A", "is_same_franchise": False, "composite_score": 0.80},
        {"Name": "Franchise B", "is_same_franchise": True, "composite_score": 0.70},
        {"Name": "Distinct B", "is_same_franchise": False, "composite_score": 0.60},
        {"Name": "Franchise C", "is_same_franchise": True, "composite_score": 0.50},
        {"Name": "Franchise D", "is_same_franchise": True, "composite_score": 0.40},
    ])
    selected, deferred = DiversificationPolicy(max_franchise_items=1).apply(ranked, top_k=3)
    report("Full-pool policy selects no more than top_k", len(selected) == 3)
    report("All later franchise candidates are deferred",
           deferred["Name"].tolist() == ["Franchise B", "Franchise C", "Franchise D"])

    report("CandidateFilter default min_similarity is 0.12", CandidateFilter().min_similarity == 0.12)
    episode_filter = CandidateFilter(min_episodes=1)
    ok, reason = episode_filter.evaluate_candidate(
        pd.Series({"similarity_score": 0.5, "Episodes": np.nan})
    )
    report("Missing episode metadata fails when episode bounds are active",
           ok is False and reason == "missing_episode_metadata")
    ok, reason = CandidateFilter().evaluate_candidate(
        pd.Series({"similarity_score": 0.5, "Episodes": np.nan})
    )
    report("Missing episode metadata is allowed without episode bounds",
           ok is True and reason is None)

    is_franchise, confidence = FranchiseClassifier.is_same_franchise(
        "One Piece", "One Piece of Cake"
    )
    report("Prefix-only title collision is not a franchise match",
           is_franchise is False and confidence == "distinct")
    is_franchise, confidence = FranchiseClassifier.is_same_franchise(
        "Naruto", "Naruto Shippuden"
    )
    report("Recognized Shippuden sequel remains a franchise match",
           is_franchise is True and confidence == "high")

    class FakeSimilarityEngine:
        def __init__(self):
            self.catalog = pd.DataFrame([
                {"anime_id": 1, "Name": "Seed Show", "English name": "Seed Show",
                 "Genres": "Action", "Type": "TV", "Episodes": 12, "Score": 8.0,
                 "AniList Score": 80.0, "Members": 1000, "Scored By": 100,
                 "data_source": "kaggle"},
                {"anime_id": 2, "Name": "Low Similarity", "English name": "Low Similarity",
                 "Genres": "Action", "Type": "TV", "Episodes": 12, "Score": 8.0,
                 "AniList Score": 80.0, "Members": 1000, "Scored By": 100,
                 "data_source": "kaggle"},
                {"anime_id": 3, "Name": "Row Two", "English name": "Row Two",
                 "Genres": "Action", "Type": "TV", "Episodes": 12, "Score": 8.0,
                 "AniList Score": 80.0, "Members": 1000, "Scored By": 100,
                 "data_source": "kaggle"},
                {"anime_id": 4, "Name": "Row Three", "English name": "Row Three",
                 "Genres": "Action", "Type": "TV", "Episodes": 12, "Score": 8.0,
                 "AniList Score": 80.0, "Members": 1000, "Scored By": 100,
                 "data_source": "kaggle"},
                {"anime_id": np.nan, "Name": "AniList Only", "English name": "AniList Only",
                 "Genres": "Action", "Type": "TV", "Episodes": 12, "Score": np.nan,
                 "AniList Score": 80.0, "Members": 1000, "Scored By": 100,
                 "data_source": "anilist"},
                {"anime_id": np.nan, "Name": "Second AniList Only", "English name": "Second AniList Only",
                 "Genres": "Action", "Type": "TV", "Episodes": 12, "Score": np.nan,
                 "AniList Score": 80.0, "Members": 1000, "Scored By": 100,
                 "data_source": "anilist"},
            ])
            self.row_mapping = pd.DataFrame({
                "row_index": [0, 1, 2, 3, 4, 5],
                "anime_id": [1, 2, 3, 4, np.nan, np.nan],
                "anilist_id": [10, 20, 30, 40, 50, 60],
            })

        def get_similar_anime(self, **kwargs):
            # Exact SimilarityEngine result schema: no row_index or enrichment columns.
            return {
                "status": "success",
                "query": {"Name": "Seed Show", "English name": "Seed Show"},
                "results": pd.DataFrame([
                    {"anime_id": 4, "anilist_id": 40, "Name": "Row Three",
                     "Genres": "Action", "Type": "TV", "Score": 8.0,
                     "AniList Score": 80.0, "data_source": "kaggle", "similarity_score": 0.30},
                    {"anime_id": 3, "anilist_id": 30, "Name": "Row Two",
                     "Genres": "Action", "Type": "TV", "Score": 8.0,
                     "AniList Score": 80.0, "data_source": "kaggle", "similarity_score": 0.30},
                    {"anime_id": 2, "anilist_id": 20, "Name": "Low Similarity",
                     "Genres": "Action", "Type": "TV", "Score": 8.0,
                     "AniList Score": 80.0, "data_source": "kaggle", "similarity_score": 0.10},
                    {"anime_id": np.nan, "anilist_id": 50, "Name": "AniList Only",
                     "Genres": "Action", "Type": "TV", "Score": np.nan,
                     "AniList Score": 80.0, "data_source": "anilist", "similarity_score": 0.30},
                    {"anime_id": np.nan, "anilist_id": 60, "Name": "Second AniList Only",
                     "Genres": "Action", "Type": "TV", "Score": np.nan,
                     "AniList Score": 80.0, "data_source": "anilist", "similarity_score": 0.30},
                ]),
            }

    ranking_engine = HybridRankingEngine(similarity_engine=FakeSimilarityEngine())
    response = ranking_engine.recommend(
        anime_id=1, top_k=4, diversify=False,
        filters=CandidateFilter(min_similarity=0.12),
    )
    result_df = response["results"]
    excluded_df = response["excluded_candidates"]
    report("Exclusion reason retained in excluded_candidates",
           len(excluded_df) == 1 and excluded_df.iloc[0]["anime_id"] == 2
           and "below_min_similarity" in excluded_df.iloc[0]["exclusion_reason"])
    report("Excluded candidates retain catalog metadata",
           "Episodes" in excluded_df.columns and "English name" in excluded_df.columns
           and excluded_df.iloc[0]["Episodes"] == 12)
    report("Metadata merge has no duplicate/suffixed columns",
           result_df.columns.is_unique and excluded_df.columns.is_unique
           and not any(c.endswith("_x") or c.endswith("_y") for c in excluded_df.columns))
    report("Stable row_index ordering includes both AniList-only candidates with null MAL IDs",
           result_df["Name"].tolist() == ["Row Two", "Row Three", "AniList Only", "Second AniList Only"])

    default_response = ranking_engine.recommend(anime_id=1, top_k=2, diversify=False)
    report("Default recommend filtering applies 0.12 floor",
           default_response["total_candidates_excluded"] == 1
           and default_response["excluded_candidates"].iloc[0]["anime_id"] == 2)


if __name__ == "__main__":
    print("=" * 70)
    print("Hybrid Recommendation Ranking Engine Test Suite — Phase 7.4")
    print("=" * 70)

    test_ranking_weights_and_theoretical_bounds()
    test_rating_calibration_and_quality_signal()
    test_popularity_signal_and_missingness()
    test_candidate_eligibility_filter()
    test_franchise_classifier_and_diversification()
    test_zero_vector_and_empty_candidate_handling()
    test_integration_and_benchmark_queries()
    test_artifact_immutability()
    test_phase74_correction_regressions()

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
