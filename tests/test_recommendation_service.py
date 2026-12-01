"""
Tests for RecommendationService (Phase 7.5).

Covers:
    - Service initialization and taxonomy methods (genres, formats, starter packs).
    - Substring anime search (Romanized, English, limit, format filtering).
    - Discovery anime retrieval (Releasing, Upcoming, Recent).
    - Beginner recommendations from curated starter packs.
    - Multiple-favorite vector aggregation in Experienced mode.
    - Exclusion handling (favorites, watched, disliked).
    - Custom genre and type constraints.
    - Zero-vector and missing favorite safety.
    - JSON-safety: no raw NaN values in dictionary outputs.
"""

import math
import os
import sys
import unittest
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.services.recommendation_service import (
    RecommendationService,
    get_recommendation_service,
    STARTER_PACKS,
    clean_record_for_json,
    sanitize_val,
)


class TestRecommendationService(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.service = get_recommendation_service()

    def test_01_service_initialization(self):
        self.assertIsNotNone(self.service.catalog)
        self.assertGreater(len(self.service.catalog), 20000)
        self.assertEqual(self.service.matrix.shape[0], len(self.service.catalog))
        self.assertEqual(self.service.matrix.shape[1], 5000)

    def test_02_metadata_taxonomies(self):
        genres = self.service.get_available_genres()
        self.assertIsInstance(genres, list)
        self.assertGreaterEqual(len(genres), 20)
        self.assertIn("Action", genres)
        self.assertIn("Comedy", genres)
        self.assertIn("Psychological", genres)

        formats = self.service.get_available_formats()
        self.assertIsInstance(formats, list)
        self.assertIn("TV", formats)
        self.assertIn("Movie", formats)

    def test_03_starter_packs(self):
        packs = self.service.get_starter_packs()
        self.assertEqual(len(packs), len(STARTER_PACKS))
        for p in packs:
            self.assertIn("id", p)
            self.assertIn("name", p)
            self.assertIn("description", p)
            self.assertIn("seed_anime", p)
            self.assertGreater(len(p["seed_anime"]), 0)
            for seed in p["seed_anime"]:
                self.assertIn("anime_id", seed)
                self.assertIn("Name", seed)

    def test_04_anime_search(self):
        # Search by English / Romanized
        results = self.service.search_anime("titan", limit=5)
        self.assertGreater(len(results), 0)
        self.assertLessEqual(len(results), 5)
        # Should find Attack on Titan (Shingeki no Kyojin)
        titles = [r["Name"].lower() for r in results] + [str(r.get("English name", "")).lower() for r in results]
        self.assertTrue(any("titan" in t or "kyojin" in t for t in titles))

        # Blank query returns empty list
        self.assertEqual(self.service.search_anime(""), [])
        self.assertEqual(self.service.search_anime("   "), [])

    def test_05_anime_search_with_type_filter(self):
        results = self.service.search_anime("cowboy", limit=10, preferred_type="Movie")
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertEqual(r["Type"], "Movie")

    def test_06_lookup_by_id(self):
        # Look up Death Note (anime_id = 1535)
        anime = self.service.get_anime_by_id(anime_id=1535)
        self.assertIsNotNone(anime)
        self.assertEqual(anime["Name"], "Death Note")
        self.assertEqual(anime["anime_id"], 1535.0)

        # Non-existent ID returns None
        self.assertIsNone(self.service.get_anime_by_id(anime_id=9999999))

    def test_07_discovery_anime(self):
        for cat in ["Releasing", "Upcoming", "Recent"]:
            disc = self.service.get_discovery_anime(category=cat, limit=5)
            self.assertEqual(disc["category"], cat)
            self.assertIsInstance(disc["results"], list)
            self.assertGreater(len(disc["results"]), 0)
            self.assertLessEqual(len(disc["results"]), 5)

    def test_08_beginner_recommendations(self):
        rec = self.service.get_beginner_recommendations(
            starter_pack_id="beginner_friendly",
            top_k=5,
        )
        self.assertEqual(rec["status"], "success")
        self.assertTrue(rec["similarity_available"])
        self.assertEqual(len(rec["results"]), 5)
        self.assertIn("starter_pack", rec)

        # Check rankings order and fields
        for idx, item in enumerate(rec["results"], start=1):
            self.assertEqual(item["final_rank"], idx)
            self.assertIn("composite_score", item)
            self.assertIn("similarity_score", item)
            self.assertIn("sim_signal", item)
            self.assertIn("qual_signal", item)
            self.assertIn("pop_signal", item)

    def test_09_beginner_recommendations_invalid_pack(self):
        with self.assertRaises(ValueError):
            self.service.get_beginner_recommendations(starter_pack_id="invalid_pack_id")

    def test_10_experienced_recommendations_multiple_favorites(self):
        # Seeds: Death Note (1535) and Cowboy Bebop (1)
        rec = self.service.get_experienced_recommendations(
            favorite_anime_ids=[1535, 1],
            top_k=8,
        )
        self.assertEqual(rec["status"], "success")
        self.assertEqual(len(rec["results"]), 8)

        # Verified: Neither 1535 nor 1 should appear in recommendations
        rec_ids = [r["anime_id"] for r in rec["results"]]
        self.assertNotIn(1535.0, rec_ids)
        self.assertNotIn(1.0, rec_ids)

    def test_11_experienced_exclusions_watched_and_disliked(self):
        # Code Geass R1 is 1575, Code Geass R2 is 2904
        rec = self.service.get_experienced_recommendations(
            favorite_anime_ids=[1535],  # Death Note
            watched_anime_ids=[1575],   # Exclude Code Geass R1
            disliked_anime_ids=[2904],  # Exclude Code Geass R2
            top_k=10,
        )
        self.assertEqual(rec["status"], "success")
        rec_ids = [r["anime_id"] for r in rec["results"]]
        self.assertNotIn(1535.0, rec_ids)
        self.assertNotIn(1575.0, rec_ids)
        self.assertNotIn(2904.0, rec_ids)

    def test_12_experienced_genre_and_type_filters(self):
        rec = self.service.get_experienced_recommendations(
            favorite_anime_ids=[1535],
            genre_filter=["Mystery"],
            preferred_type="TV",
            top_k=5,
        )
        self.assertEqual(rec["status"], "success")
        for r in rec["results"]:
            self.assertEqual(r["Type"], "TV")
            self.assertIn("Mystery", r["Genres"])

    def test_13_missing_or_invalid_favorite_ids(self):
        # ID that does not exist in catalog
        rec = self.service.get_experienced_recommendations(
            favorite_anime_ids=[99999999],
            top_k=5,
        )
        self.assertEqual(rec["status"], "error")
        self.assertFalse(rec["similarity_available"])
        self.assertEqual(len(rec["results"]), 0)

    def test_14_json_sanitization_helper(self):
        dirty = {
            "name": "Test",
            "score": float("nan"),
            "members": float("inf"),
            "nested_nan": np.nan,
            "valid_num": 8.5,
        }
        cleaned = clean_record_for_json(dirty)
        self.assertEqual(cleaned["name"], "Test")
        self.assertIsNone(cleaned["score"])
        self.assertIsNone(cleaned["members"])
        self.assertIsNone(cleaned["nested_nan"])
        self.assertEqual(cleaned["valid_num"], 8.5)

    def test_15_deferred_franchise_candidates_preserved(self):
        # Attack on Titan (16498) has many franchise sequels/specials in top 200
        rec = self.service.get_experienced_recommendations(
            favorite_anime_ids=[16498],
            top_k=10,
            max_franchise_items=1,
            diversify=True,
        )
        self.assertEqual(rec["status"], "success")
        self.assertIn("deferred_candidates", rec)
        deferred = rec["deferred_candidates"]
        self.assertFalse(deferred.empty)
        self.assertTrue((deferred["selection_status"] == "deferred_franchise_cap").all())
        self.assertTrue((deferred["is_same_franchise"] == True).all())

        # Selected recommendations should contain at most 1 franchise item
        selected_franchise_count = sum(1 for r in rec["results"] if r["is_same_franchise"])
        self.assertLessEqual(selected_franchise_count, 1)

    def test_16_excluded_candidates_retain_metadata_and_reason(self):
        # Filter to Movie only with min_episodes=1 & genre Mystery -> many candidates excluded
        rec = self.service.get_experienced_recommendations(
            favorite_anime_ids=[1535],  # Death Note
            genre_filter=["Mystery"],
            preferred_type="Movie",
            top_k=5,
        )
        self.assertEqual(rec["status"], "success")
        self.assertIn("excluded_candidates", rec)
        self.assertIn("total_candidates_excluded", rec)
        excluded = rec["excluded_candidates"]
        self.assertFalse(excluded.empty)
        self.assertEqual(rec["total_candidates_excluded"], len(excluded))
        self.assertIn("exclusion_reason", excluded.columns)
        self.assertIn("Name", excluded.columns)
        self.assertIn("anime_id", excluded.columns)
        self.assertIn("similarity_score", excluded.columns)
        self.assertTrue(excluded["exclusion_reason"].notna().all())

        # Selected recommendations remain unchanged (all Movies with Mystery)
        for r in rec["results"]:
            self.assertEqual(r["Type"], "Movie")
            self.assertIn("Mystery", r["Genres"])

    def test_17_empty_deferred_and_excluded_handled_correctly(self):
        # With diversify=False, deferred_candidates should be empty
        rec_no_div = self.service.get_experienced_recommendations(
            favorite_anime_ids=[1535, 1],
            top_k=5,
            diversify=False,
        )
        self.assertEqual(rec_no_div["status"], "success")
        self.assertIn("deferred_candidates", rec_no_div)
        self.assertTrue(rec_no_div["deferred_candidates"].empty)
        self.assertEqual(len(rec_no_div["results"]), 5)

        # Verify multiple-favorite recommendations still exclude seeds
        rec_ids = [r["anime_id"] for r in rec_no_div["results"]]
        self.assertNotIn(1535.0, rec_ids)
        self.assertNotIn(1.0, rec_ids)

        # Direct call with zero-similarity floor and no filters -> excluded_candidates may be empty
        # Verify empty DataFrame structure when no candidates are excluded or deferred
        empty_filter_rec = self.service.recommend_for_profile(
            query_vector=self.service.matrix[0, :],
            seed_names=[str(self.service.catalog.iloc[0]["Name"])],
            exclude_row_indices={0},
            top_k=5,
            candidate_pool_size=10,
            diversify=False,
        )
        self.assertEqual(empty_filter_rec["status"], "success")
        self.assertTrue(empty_filter_rec["deferred_candidates"].empty)
        self.assertIsNotNone(empty_filter_rec["excluded_candidates"])


if __name__ == "__main__":
    unittest.main()
