"""
Tests for FastAPI Backend Endpoints (Phase 7.5).

Covers:
    - GET /health
    - GET /api/genres
    - GET /api/formats
    - GET /api/starter-packs
    - GET /api/anime/search
    - GET /api/anime/{anime_id}
    - POST /api/recommendations/beginner
    - POST /api/recommendations/experienced
    - GET /api/discovery/latest
    - Error handling, HTTP status codes, and Pydantic validation failures.
"""

import os
import sys
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi.testclient import TestClient
from backend.main import app


class TestBackendAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertGreater(data["catalog_size"], 20000)
        self.assertEqual(data["tfidf_features"], 5000)

    def test_02_genres_endpoint(self):
        response = self.client.get("/api/genres")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIsInstance(data, list)
        self.assertIn("Action", data)
        self.assertIn("Drama", data)

    def test_03_formats_endpoint(self):
        response = self.client.get("/api/formats")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIsInstance(data, list)
        self.assertIn("TV", data)
        self.assertIn("Movie", data)

    def test_04_starter_packs_endpoint(self):
        response = self.client.get("/api/starter-packs")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIsInstance(data, list)
        self.assertGreaterEqual(len(data), 5)
        pack_ids = [p["id"] for p in data]
        self.assertIn("beginner_friendly", pack_ids)
        self.assertIn("action_adventure", pack_ids)

    def test_05_search_endpoint(self):
        response = self.client.get("/api/anime/search?q=bebop&limit=5")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIsInstance(data, list)
        self.assertGreater(len(data), 0)
        self.assertTrue(any("bebop" in d["Name"].lower() for d in data))

    def test_06_anime_details_endpoint(self):
        # Cowboy Bebop is anime_id 1
        response = self.client.get("/api/anime/1")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["Name"], "Cowboy Bebop")
        self.assertEqual(data["anime_id"], 1.0)

        # 404 for invalid ID
        response_404 = self.client.get("/api/anime/99999999")
        self.assertEqual(response_404.status_code, 404)

    def test_07_beginner_recommendations_endpoint(self):
        payload = {
            "starter_pack_id": "beginner_friendly",
            "top_k": 5,
        }
        response = self.client.post("/api/recommendations/beginner", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertTrue(data["similarity_available"])
        self.assertEqual(len(data["results"]), 5)
        self.assertIn("starter_pack", data)

    def test_08_beginner_recommendations_validation_error(self):
        # Invalid starter pack ID
        payload = {
            "starter_pack_id": "nonexistent_pack",
            "top_k": 5,
        }
        response = self.client.post("/api/recommendations/beginner", json=payload)
        self.assertEqual(response.status_code, 400)

    def test_09_experienced_recommendations_endpoint(self):
        payload = {
            "favorite_anime_ids": [1535, 1],  # Death Note, Cowboy Bebop
            "watched_anime_ids": [1575],       # Code Geass
            "top_k": 5,
            "diversify": True,
        }
        response = self.client.post("/api/recommendations/experienced", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(len(data["results"]), 5)
        self.assertIn("user_profile", data)
        self.assertEqual(data["user_profile"]["favorite_count"], 2)

    def test_10_experienced_recommendations_empty_favorites(self):
        payload = {
            "favorite_anime_ids": [],
            "top_k": 5,
        }
        response = self.client.post("/api/recommendations/experienced", json=payload)
        self.assertEqual(response.status_code, 422)  # Pydantic validation error

    def test_11_discovery_endpoint(self):
        response = self.client.get("/api/discovery/latest?category=Releasing&limit=10")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["category"], "Releasing")
        self.assertGreater(data["total"], 0)
        self.assertLessEqual(len(data["results"]), 10)

    def test_12_recommendation_counts_beginner_and_experienced(self):
        """Ensure top_k of 8, 12, and 30 return exact requested counts in both modes."""
        for k in (8, 12, 30):
            beg_resp = self.client.post(
                "/api/recommendations/beginner",
                json={"starter_pack_id": "action_adventure", "top_k": k},
            )
            self.assertEqual(beg_resp.status_code, 200)
            self.assertEqual(len(beg_resp.json()["results"]), k)

            exp_resp = self.client.post(
                "/api/recommendations/experienced",
                json={"favorite_anime_ids": [1535, 1], "top_k": k, "diversify": True},
            )
            self.assertEqual(exp_resp.status_code, 200)
            self.assertEqual(len(exp_resp.json()["results"]), k)


if __name__ == "__main__":
    unittest.main()
