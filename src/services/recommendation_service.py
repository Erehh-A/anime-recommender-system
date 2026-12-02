"""
Recommendation Service Layer for Anime Recommender System.

Phase 7.5 — Production service layer bridging the core ML engines (SimilarityEngine,
HybridRankingEngine) with the application backend (FastAPI, CLI, UI).

Key Capabilities:
    1. Multiple Favorite Anime Support (Experienced Mode):
       - Aggregates sparse TF-IDF vectors into a normalized user profile vector.
       - Vectorized candidate similarity retrieval via sparse dot product: S = M * q_norm^T.
       - Strictly avoids O(N^2) dense similarity matrices.
       - Masks out favorites, watched, and disliked anime.
       - Seamlessly executes hybrid ranking (similarity, calibrated quality, log popularity)
         and franchise diversification capping.
    2. Beginner Mode:
       - Verified, curated starter packs spanning broad anime appeals.
       - Hybrid recommendation generation seeded from starter pack archetypes.
    3. Candidate Filtering:
       - Supports genre inclusion, episode count bounds, format/type constraints.
    4. Search & Metadata Endpoints:
       - Substring search across Romanized and English titles.
       - Canonical genre and format taxonomies.
       - Catalog discovery modes (Releasing, Upcoming, Recent).
    5. Robust Data Integrity:
       - Complete NaN safety: missing scores/values are serialized as None/null, never 0.
"""

from dataclasses import dataclass, field
import logging
import math
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple, Union

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.data.image_enrichment import load_image_cache
from src.models.similarity_engine import SimilarityEngine, get_engine
from src.models.ranking_engine import (
    HybridRankingEngine,
    RankingWeights,
    CandidateFilter,
    FranchiseClassifier,
    DiversificationPolicy,
    get_ranking_engine,
    compute_quality_signal,
    compute_popularity_signal,
    FINAL_RECOMMENDATION_COLUMNS,
)

logger = logging.getLogger("recommendation_service")


# ---------------------------------------------------------------------------
# Starter Packs Definitions (Curated & Catalog-Verified)
# ---------------------------------------------------------------------------
STARTER_PACKS: Dict[str, Dict[str, Any]] = {
    "beginner_friendly": {
        "id": "beginner_friendly",
        "name": "Beginner Friendly",
        "description": "Universally acclaimed entry points with captivating stories and high production quality.",
        "anime_ids": [1535, 5114],  # Death Note, Fullmetal Alchemist: Brotherhood
        "tags": ["Popular", "Highly Rated", "Accessible"],
    },
    "action_adventure": {
        "id": "action_adventure",
        "name": "Action & Adventure",
        "description": "High-octane battles, expansive worlds, and pulse-pounding heroic journeys.",
        "anime_ids": [16498, 38000, 30276],  # Attack on Titan, Demon Slayer, One Punch Man
        "tags": ["Action", "Shounen", "Adventure"],
    },
    "mystery_thriller": {
        "id": "mystery_thriller",
        "name": "Mystery & Psychological Thriller",
        "description": "Mind-bending suspense, complex masterminds, and high-stakes psychological games.",
        "anime_ids": [1535, 9253],  # Death Note, Steins;Gate
        "tags": ["Psychological", "Mystery", "Suspense"],
    },
    "romance_slice_of_life": {
        "id": "romance_slice_of_life",
        "name": "Romance & Slice of Life",
        "description": "Heartwarming character relationships, emotional growth, and everyday warmth.",
        "anime_ids": [4224, 28851],  # Toradora!, Koe no Katachi
        "tags": ["Romance", "Slice of Life", "Drama"],
    },
    "short_anime": {
        "id": "short_anime",
        "name": "Short & Quick Watches",
        "description": "Exceptional complete stories told in 1 to 13 episodes for fast binge-watching.",
        "anime_ids": [32281, 199, 31964],  # Kimi no Na wa., Spirited Away, My Hero Academia S1
        "tags": ["Movie", "Short Series", "Quick Watch"],
    },
    "highly_rated": {
        "id": "highly_rated",
        "name": "All-Time Masterpieces",
        "description": "Timeless, critically revered classics that define the medium.",
        "anime_ids": [1, 5114, 199],  # Cowboy Bebop, Fullmetal Alchemist: Brotherhood, Spirited Away
        "tags": ["Masterpiece", "Classic", "Top Rated"],
    },
}


def sanitize_val(val: Any) -> Any:
    """Safely convert NaN, null, or inf to None for standard JSON serialization."""
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        if math.isnan(val) or math.isinf(val):
            return None
        return float(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if pd.isna(val):
        return None
    return val


def clean_record_for_json(record: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure all fields in a record dictionary are JSON-compliant."""
    cleaned = {}
    for k, v in record.items():
        cleaned[k] = sanitize_val(v)
    return cleaned


class RecommendationService:
    """
    High-level recommendation service managing user workflows, multiple-favorite
    aggregation, catalog search, and metadata querying.
    """

    def __init__(
        self,
        similarity_engine: Optional[SimilarityEngine] = None,
        ranking_engine: Optional[HybridRankingEngine] = None,
    ):
        """
        Initialize the recommendation service with underlying engines.
        """
        self.sim_engine = similarity_engine or get_engine()
        self.ranking_engine = ranking_engine or get_ranking_engine()
        self.catalog = self.sim_engine.catalog.copy()
        self.matrix = self.sim_engine.matrix
        self.row_mapping = self.sim_engine.row_mapping

        # Fill missing Image URLs from local AniList image cache (without modifying catalog CSV)
        image_cache = load_image_cache()
        if image_cache and "Image URL" in self.catalog.columns and "anilist_id" in self.catalog.columns:
            missing_img = self.catalog["Image URL"].isna() | (
                self.catalog["Image URL"].astype(str).str.strip() == ""
            )
            if missing_img.any():
                def _lookup_cached_url(al_id: Any) -> Optional[str]:
                    if pd.isna(al_id):
                        return None
                    return image_cache.get(str(int(float(al_id))))

                cached_urls = self.catalog.loc[missing_img, "anilist_id"].map(_lookup_cached_url)
                valid_cached = cached_urls.notna()
                if valid_cached.any():
                    self.catalog.loc[cached_urls[valid_cached].index, "Image URL"] = cached_urls[valid_cached]

        # Precompute canonical genre taxonomy
        all_genres = set()
        for g_str in self.catalog["Genres"].dropna():
            for g in str(g_str).split(","):
                g_clean = g.strip()
                if g_clean:
                    all_genres.add(g_clean)
        self.available_genres = sorted(list(all_genres))

        # Precompute canonical format/type taxonomy
        types = self.catalog["Type"].dropna().unique()
        self.available_formats = sorted([str(t).strip() for t in types if str(t).strip()])

        logger.info(
            f"RecommendationService initialized with {len(self.catalog)} catalog records, "
            f"{len(self.available_genres)} genres, and {len(self.available_formats)} formats."
        )

    # -----------------------------------------------------------------------
    # Metadata & Taxonomy Methods
    # -----------------------------------------------------------------------
    def get_available_genres(self) -> List[str]:
        """Return sorted list of all available unique anime genres."""
        return list(self.available_genres)

    def get_available_formats(self) -> List[str]:
        """Return sorted list of available media formats (e.g. TV, Movie, OVA, ONA, Special)."""
        return list(self.available_formats)

    def get_starter_packs(self) -> List[Dict[str, Any]]:
        """Return list of all starter pack definitions with enriched seed anime details."""
        packs = []
        for pack_id, pack_data in STARTER_PACKS.items():
            enriched_seeds = []
            for anime_id in pack_data["anime_ids"]:
                anime_info = self.get_anime_by_id(anime_id=anime_id)
                if anime_info:
                    enriched_seeds.append({
                        "anime_id": anime_info["anime_id"],
                        "Name": anime_info["Name"],
                        "English name": anime_info["English name"],
                        "Type": anime_info["Type"],
                        "Score": anime_info["Score"],
                        "Image URL": anime_info.get("Image URL"),
                    })

            packs.append({
                "id": pack_data["id"],
                "name": pack_data["name"],
                "description": pack_data["description"],
                "tags": pack_data["tags"],
                "seed_anime": enriched_seeds,
            })
        return packs

    # -----------------------------------------------------------------------
    # Search & Lookup Methods
    # -----------------------------------------------------------------------
    def get_anime_by_id(
        self,
        anime_id: Optional[int] = None,
        anilist_id: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Look up anime metadata by anime_id (MAL) or anilist_id."""
        row_idx = None
        if anime_id is not None:
            row_idx = self.sim_engine._mal_to_row.get(float(anime_id))
        if row_idx is None and anilist_id is not None:
            row_idx = self.sim_engine._al_to_row.get(float(anilist_id))

        if row_idx is None:
            return None

        row = self.catalog.iloc[row_idx].to_dict()
        row["row_index"] = int(row_idx)
        return clean_record_for_json(row)

    def search_anime(
        self,
        query: str,
        limit: int = 10,
        preferred_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fast substring search across Romanized and English titles.

        Results are ordered by popularity (Members descending) to prioritize well-known titles.
        """
        if not query or not query.strip():
            return []

        q = query.strip().lower()
        limit = max(1, min(limit, 100))

        name_series = self.catalog["Name"].astype(str).str.lower()
        en_series = self.catalog["English name"].fillna("").astype(str).str.lower()

        mask = name_series.str.contains(q, regex=False) | en_series.str.contains(q, regex=False)

        if preferred_type:
            mask = mask & (self.catalog["Type"].str.lower() == preferred_type.lower())

        matches = self.catalog[mask].copy()
        if matches.empty:
            return []

        # Sort matches by members descending, then score descending
        matches["_members_sort"] = matches["Members"].fillna(-1)
        matches["_score_sort"] = matches["Score"].fillna(-1)
        sorted_matches = matches.sort_values(
            by=["_members_sort", "_score_sort"],
            ascending=[False, False],
        ).head(limit)

        results = []
        for row_idx, r in sorted_matches.iterrows():
            d = r.to_dict()
            d.pop("_members_sort", None)
            d.pop("_score_sort", None)
            d["row_index"] = int(row_idx)
            results.append(clean_record_for_json(d))

        return results

    # -----------------------------------------------------------------------
    # Discovery Mode
    # -----------------------------------------------------------------------
    def get_discovery_anime(
        self,
        category: str = "Releasing",
        limit: int = 20,
    ) -> Dict[str, Any]:
        """
        Retrieve curated discovery anime from the catalog by category.
        Categories: 'Releasing', 'Upcoming', 'Recent'.
        """
        cat_clean = category.strip().capitalize()
        if cat_clean not in ["Releasing", "Upcoming", "Recent"]:
            cat_clean = "Releasing"

        limit = max(1, min(limit, 100))

        mask = self.catalog["discovery_category"] == cat_clean
        records = self.catalog[mask].copy()

        if records.empty:
            return {
                "category": cat_clean,
                "total": 0,
                "results": [],
            }

        # Sort by popularity / score if available
        records["_pop_sort"] = records["Members"].fillna(-1)
        records = records.sort_values(by="_pop_sort", ascending=False).head(limit)

        results = []
        for row_idx, r in records.iterrows():
            d = r.to_dict()
            d.pop("_pop_sort", None)
            d["row_index"] = int(row_idx)
            results.append(clean_record_for_json(d))

        return {
            "category": cat_clean,
            "total": len(results),
            "results": results,
        }

    # -----------------------------------------------------------------------
    # Multiple Favorite Profile Vector & Retrieval
    # -----------------------------------------------------------------------
    def _resolve_row_indices(
        self,
        anime_ids: Optional[List[int]] = None,
        anilist_ids: Optional[List[int]] = None,
    ) -> List[int]:
        """Resolve a collection of external IDs to valid catalog row indices."""
        indices = set()
        if anime_ids:
            for aid in anime_ids:
                if aid is not None:
                    idx = self.sim_engine._mal_to_row.get(float(aid))
                    if idx is not None:
                        indices.add(int(idx))
        if anilist_ids:
            for alid in anilist_ids:
                if alid is not None:
                    idx = self.sim_engine._al_to_row.get(float(alid))
                    if idx is not None:
                        indices.add(int(idx))
        return sorted(list(indices))

    def _build_aggregate_query_vector(
        self,
        row_indices: List[int],
    ) -> Tuple[Optional[sp.csr_matrix], List[int]]:
        """
        Aggregate sparse row vectors into a normalized sparse user profile vector.

        Returns:
            Tuple of (normalized_query_sparse_vector, valid_row_indices_with_non_zero_vectors).
        """
        if not row_indices:
            return None, []

        valid_rows = []
        sparse_rows = []
        for r_idx in row_indices:
            # Check if row is zero-vector
            if not self.sim_engine._zero_vector_mask[r_idx]:
                valid_rows.append(r_idx)
                sparse_rows.append(self.matrix[r_idx, :])

        if not valid_rows:
            return None, []

        # Mean aggregation across valid vectors
        # sparse sum produces matrix or ndarray
        query_sum = sp.vstack(sparse_rows).sum(axis=0)
        query_mean = np.asarray(query_sum) / len(valid_rows)

        # L2-normalize
        norm = np.linalg.norm(query_mean)
        if norm > 0:
            query_norm = sp.csr_matrix(query_mean / norm)
        else:
            query_norm = sp.csr_matrix(query_mean)

        return query_norm, valid_rows

    # -----------------------------------------------------------------------
    # Core Recommendation Pipeline for Arbitrary Profile Vector
    # -----------------------------------------------------------------------
    def recommend_for_profile(
        self,
        query_vector: sp.csr_matrix,
        seed_names: List[str],
        exclude_row_indices: Set[int],
        top_k: int = 10,
        candidate_pool_size: int = 100,
        weights: Optional[RankingWeights] = None,
        filters: Optional[CandidateFilter] = None,
        genre_filter: Optional[List[str]] = None,
        max_franchise_items: Optional[int] = 3,
        diversify: bool = True,
        use_calibration: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute vectorized similarity calculation, eligibility filtering,
        composite ranking, and franchise diversification for a sparse query vector.
        """
        weights = weights or self.ranking_engine.default_weights
        active_filters = filters or CandidateFilter()

        # Step 1: Vectorized Sparse Cosine Similarity M * q^T
        scores = self.matrix.dot(query_vector.T)
        if sp.issparse(scores):
            scores = scores.toarray().ravel()
        else:
            scores = np.asarray(scores).ravel()

        # Mask excluded row indices
        for exc_idx in exclude_row_indices:
            if 0 <= exc_idx < len(scores):
                scores[exc_idx] = -1.0

        # Step 2: Retrieve Top Candidate Pool
        # Take candidate_pool_size highest similarity indices
        if candidate_pool_size >= len(scores):
            candidate_indices = np.argsort(scores)[::-1]
        else:
            top_part = np.argpartition(scores, -candidate_pool_size)[-candidate_pool_size:]
            candidate_indices = top_part[np.argsort(scores[top_part])[::-1]]

        # Keep candidates with positive similarity
        valid_pool_indices = [idx for idx in candidate_indices if scores[idx] > 0.0]

        if not valid_pool_indices:
            return {
                "status": "success",
                "similarity_available": True,
                "message": "No candidates found with positive similarity",
                "weights": weights.to_dict(),
                "results": [],
                "deferred_candidates": pd.DataFrame(),
                "excluded_candidates": pd.DataFrame(),
                "total_candidates_retrieved": 0,
                "total_candidates_eligible": 0,
                "total_candidates_excluded": 0,
            }

        pool_df = self.catalog.iloc[valid_pool_indices].copy()
        pool_df["row_index"] = valid_pool_indices
        pool_df["similarity_score"] = scores[valid_pool_indices]

        # Step 3: Eligibility Filtering
        eligible_rows = []
        excluded_rows = []
        for _, r in pool_df.iterrows():
            # Check active filters (type, episode range, min_similarity)
            is_eligible, reason = active_filters.evaluate_candidate(r)
            if not is_eligible:
                excluded = r.to_dict()
                excluded["exclusion_reason"] = reason
                excluded_rows.append(excluded)
                continue

            # Check optional genre filter (must contain all or any requested genres)
            if genre_filter:
                anime_genres = [g.strip().lower() for g in str(r.get("Genres", "")).split(",") if g.strip()]
                # Match if any of requested genres are present
                req_genres = [g.strip().lower() for g in genre_filter if g.strip()]
                if not any(rg in anime_genres for rg in req_genres):
                    excluded = r.to_dict()
                    excluded["exclusion_reason"] = "genre_mismatch"
                    excluded_rows.append(excluded)
                    continue

            eligible_rows.append(r.to_dict())

        excluded_candidates = pd.DataFrame(excluded_rows)

        if not eligible_rows:
            return {
                "status": "success",
                "similarity_available": True,
                "message": "No candidates met eligibility and genre criteria",
                "weights": weights.to_dict(),
                "results": [],
                "deferred_candidates": pd.DataFrame(),
                "excluded_candidates": excluded_candidates,
                "total_candidates_retrieved": len(valid_pool_indices),
                "total_candidates_eligible": 0,
                "total_candidates_excluded": len(excluded_candidates),
            }

        candidates = pd.DataFrame(eligible_rows)
        total_eligible = len(candidates)

        # Step 4: Composite Scoring
        sim_signals = []
        qual_signals = []
        qual_sources = []
        pop_signals = []
        pop_sources = []
        franchise_flags = []
        composite_scores = []

        for _, r in candidates.iterrows():
            # 1. Similarity
            sim_val = float(r.get("similarity_score", 0.0))
            sim_signals.append(sim_val)

            # 2. Quality
            q_val, q_src = compute_quality_signal(
                r.get("Score"),
                r.get("AniList Score"),
                use_calibration=use_calibration,
            )
            qual_signals.append(q_val)
            qual_sources.append(q_src)

            # 3. Popularity
            p_val, p_src = compute_popularity_signal(r.get("Members"))
            pop_signals.append(p_val)
            pop_sources.append(p_src)

            # 4. Franchise Relationship against any seed title
            cand_name = str(r.get("Name", ""))
            cand_en = r.get("English name")
            is_franchise = False
            for s_name in seed_names:
                same_franchise, _ = FranchiseClassifier.is_same_franchise(
                    s_name, cand_name, cand_english=cand_en
                )
                if same_franchise:
                    is_franchise = True
                    break
            franchise_flags.append(is_franchise)

            # 5. Composite Score
            c_score = (
                weights.w_sim * sim_val +
                weights.w_qual * q_val +
                weights.w_pop * p_val
            )
            composite_scores.append(c_score)

        candidates["sim_signal"] = sim_signals
        candidates["qual_signal"] = qual_signals
        candidates["qual_source"] = qual_sources
        candidates["pop_signal"] = pop_signals
        candidates["pop_source"] = pop_sources
        candidates["is_same_franchise"] = franchise_flags
        candidates["composite_score"] = composite_scores

        # Deterministic sorting
        candidates = candidates.sort_values(
            by=["composite_score", "sim_signal", "row_index"],
            ascending=[False, False, True],
            kind="mergesort",
        ).reset_index(drop=True)

        # Step 5: Diversification
        policy = DiversificationPolicy(
            max_franchise_items=max_franchise_items,
            enabled=diversify,
        )
        selected_df, deferred_df = policy.apply(candidates, top_k=top_k)

        # Format and sanitize output records
        final_results = []
        for rank, (_, row) in enumerate(selected_df.iterrows(), start=1):
            rec = row.to_dict()
            rec["final_rank"] = rank
            final_results.append(clean_record_for_json(rec))

        return {
            "status": "success",
            "similarity_available": True,
            "weights": weights.to_dict(),
            "results": final_results,
            "deferred_candidates": deferred_df,
            "excluded_candidates": excluded_candidates,
            "total_candidates_retrieved": len(valid_pool_indices),
            "total_candidates_eligible": total_eligible,
            "total_candidates_excluded": len(excluded_candidates),
        }

    # -----------------------------------------------------------------------
    # Beginner Recommendation Flow
    # -----------------------------------------------------------------------
    def get_beginner_recommendations(
        self,
        starter_pack_id: str,
        preferred_genres: Optional[List[str]] = None,
        min_episodes: Optional[int] = None,
        max_episodes: Optional[int] = None,
        preferred_type: Optional[str] = None,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Produce beginner recommendations seeded from a curated starter pack.
        """
        pack = STARTER_PACKS.get(starter_pack_id)
        if not pack:
            raise ValueError(f"Unknown starter pack: '{starter_pack_id}'. Available: {list(STARTER_PACKS.keys())}")

        seed_anime_ids = pack["anime_ids"]
        seed_row_indices = self._resolve_row_indices(anime_ids=seed_anime_ids)

        if not seed_row_indices:
            raise ValueError(f"Starter pack '{starter_pack_id}' seed anime could not be resolved in catalog.")

        query_vec, valid_rows = self._build_aggregate_query_vector(seed_row_indices)
        if query_vec is None:
            raise ValueError(f"Starter pack '{starter_pack_id}' produced no valid query vector.")

        seed_names = [str(self.catalog.iloc[r]["Name"]) for r in valid_rows]
        exclude_set = set(seed_row_indices)

        allowed_types = [preferred_type] if preferred_type else None
        active_filter = CandidateFilter(
            allowed_types=allowed_types,
            min_episodes=min_episodes,
            max_episodes=max_episodes,
            min_similarity=0.10,  # Beginner friendly threshold
        )

        outcome = self.recommend_for_profile(
            query_vector=query_vec,
            seed_names=seed_names,
            exclude_row_indices=exclude_set,
            top_k=top_k,
            candidate_pool_size=150,
            filters=active_filter,
            genre_filter=preferred_genres,
            max_franchise_items=2,  # Keep beginner recommendations diverse
            diversify=True,
        )

        outcome["starter_pack"] = {
            "id": pack["id"],
            "name": pack["name"],
            "description": pack["description"],
            "seeds": seed_names,
        }
        return outcome

    # -----------------------------------------------------------------------
    # Experienced Recommendation Flow
    # -----------------------------------------------------------------------
    def get_experienced_recommendations(
        self,
        favorite_anime_ids: List[int],
        genre_filter: Optional[List[str]] = None,
        min_episodes: Optional[int] = None,
        max_episodes: Optional[int] = None,
        preferred_type: Optional[str] = None,
        watched_anime_ids: Optional[List[int]] = None,
        disliked_anime_ids: Optional[List[int]] = None,
        top_k: int = 10,
        weights: Optional[RankingWeights] = None,
        max_franchise_items: Optional[int] = 3,
        diversify: bool = True,
    ) -> Dict[str, Any]:
        """
        Produce tailored recommendations for experienced users based on multiple
        favorite anime, exclusion rules, and personal filters.
        """
        if not favorite_anime_ids:
            raise ValueError("favorite_anime_ids must contain at least one anime ID.")

        # Deduplicate favorite IDs
        unique_favorites = list(dict.fromkeys(favorite_anime_ids))

        fav_row_indices = self._resolve_row_indices(anime_ids=unique_favorites)
        if not fav_row_indices:
            return {
                "status": "error",
                "similarity_available": False,
                "message": f"None of the provided favorite anime IDs ({unique_favorites}) exist in the catalog.",
                "results": [],
            }

        # Build aggregate query vector
        query_vec, valid_fav_rows = self._build_aggregate_query_vector(fav_row_indices)
        if query_vec is None:
            return {
                "status": "error",
                "similarity_available": False,
                "message": "All provided favorite anime have zero-vector TF-IDF representations.",
                "results": [],
            }

        # Resolve exclusions
        watched_rows = self._resolve_row_indices(anime_ids=watched_anime_ids or [])
        disliked_rows = self._resolve_row_indices(anime_ids=disliked_anime_ids or [])

        exclude_set = set(fav_row_indices) | set(watched_rows) | set(disliked_rows)

        seed_names = [str(self.catalog.iloc[r]["Name"]) for r in valid_fav_rows]

        allowed_types = [preferred_type] if preferred_type else None
        active_filter = CandidateFilter(
            allowed_types=allowed_types,
            min_episodes=min_episodes,
            max_episodes=max_episodes,
            min_similarity=0.10,
        )

        outcome = self.recommend_for_profile(
            query_vector=query_vec,
            seed_names=seed_names,
            exclude_row_indices=exclude_set,
            top_k=top_k,
            candidate_pool_size=200,
            weights=weights,
            filters=active_filter,
            genre_filter=genre_filter,
            max_franchise_items=max_franchise_items,
            diversify=diversify,
        )

        outcome["user_profile"] = {
            "favorite_count": len(valid_fav_rows),
            "favorites": seed_names,
            "excluded_count": len(exclude_set),
        }
        return outcome


# Global cached singleton instance
_CACHED_SERVICE: Optional[RecommendationService] = None


def get_recommendation_service(reload: bool = False) -> RecommendationService:
    """Retrieve or initialize the cached RecommendationService singleton."""
    global _CACHED_SERVICE
    if _CACHED_SERVICE is None or reload:
        _CACHED_SERVICE = RecommendationService()
    return _CACHED_SERVICE
