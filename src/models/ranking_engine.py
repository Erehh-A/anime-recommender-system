"""
Hybrid / Composite Recommendation Ranking Engine for Anime Recommender System.

Phase 7.4 — Implements a modular, explainable ranking layer that refines
similarity candidate ordering using calibrated quality, log-popularity, and
franchise diversification without modifying or corrupting the underlying
sparse TF-IDF cosine similarity engine.

Responsibilities:
    1. Retrieval — Delegates to existing `SimilarityEngine.get_similar_anime()`.
    2. Eligibility Filtering — Independent format, episode, and similarity constraints.
    3. Composite Scoring — Linear combination of normalized similarity, calibrated
       quality, and log-popularity with neutral imputation for missing data.
    4. Franchise Diversification — Post-ranking selection policy that defers excessive
       franchise sequels/movies without modifying scores or deleting candidates.

Guarantees:
    - Never modifies original Kaggle Score or AniList Score columns.
    - Preserves TF-IDF artifacts and SimilarityEngine immutability.
    - Preserves deterministic tie-breaking.
    - Fully explainable output schema with every constituent signal exposed.
"""

from dataclasses import dataclass, field
import logging
import math
import os
import re
import sys
from typing import Any, Optional, Union

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd

from src.models.similarity_engine import (
    SimilarityEngine,
    get_engine,
    SIMILARITY_RESULT_COLUMNS,
)

logger = logging.getLogger("ranking_engine")

# ---------------------------------------------------------------------------
# Calibration & Empirical Constants
# ---------------------------------------------------------------------------
# Ordinary Least Squares (OLS) regression fitted on 135 paired catalog records:
# Kaggle_Score = 0.07940 * AniList_Score + 1.63747
# Evaluated via 5-Fold Cross-Validation: Held-out MAE = 0.2391 (+/- 0.0427)
CALIBRATION_SLOPE: float = 0.07940
CALIBRATION_INTERCEPT: float = 1.63747
CALIBRATION_SAMPLE_SIZE: int = 135
CALIBRATION_HELD_OUT_MAE: float = 0.2391

# Kaggle score scale
SCORE_MIN: float = 1.0
SCORE_MAX: float = 10.0
# Catalog empirical mean across 12,742 rated Kaggle records
GLOBAL_MEAN_SCORE: float = 6.477811
NEUTRAL_QUALITY_SIGNAL: float = (GLOBAL_MEAN_SCORE - SCORE_MIN) / (SCORE_MAX - SCORE_MIN) # ~0.608646

# Popularity scale (Log10 Members)
# Max catalog members = 3,744,541 -> log10(max + 1) ~ 6.57340
MAX_LOG_MEMBERS: float = 6.57340
# Catalog empirical median members across 20,731 valid records = 1,207
CATALOG_MEDIAN_MEMBERS: float = 1207.0
NEUTRAL_POPULARITY_SIGNAL: float = math.log10(CATALOG_MEDIAN_MEMBERS + 1) / MAX_LOG_MEMBERS # ~0.46874

# Result schema for ranked recommendations
FINAL_RECOMMENDATION_COLUMNS = [
    "final_rank",
    "anime_id",
    "anilist_id",
    "Name",
    "English name",
    "Genres",
    "Type",
    "Episodes",
    "Score",
    "AniList Score",
    "Members",
    "similarity_score",
    "sim_signal",
    "qual_signal",
    "pop_signal",
    "composite_score",
    "qual_source",
    "pop_source",
    "is_same_franchise",
    "selection_status",
]


# ---------------------------------------------------------------------------
# 1. Ranking Weights Configuration
# ---------------------------------------------------------------------------
@dataclass
class RankingWeights:
    """
    Configurable weights for the composite ranking formula:
        S_composite = w_sim * S_sim + w_qual * S_qual + w_pop * S_pop

    Default is Config B (Relevance-First):
        w_sim = 0.85, w_qual = 0.10, w_pop = 0.05
    """
    w_sim: float = 0.85
    w_qual: float = 0.10
    w_pop: float = 0.05

    def __post_init__(self):
        if self.w_sim < 0 or self.w_qual < 0 or self.w_pop < 0:
            raise ValueError(f"Weights must be non-negative: got ({self.w_sim}, {self.w_qual}, {self.w_pop})")
        total = self.w_sim + self.w_qual + self.w_pop
        if not math.isclose(total, 1.0, abs_tol=1e-5):
            raise ValueError(f"Weights must sum to 1.0 (got {total:.6f})")

    @property
    def theoretical_max_similarity_gap(self) -> float:
        """
        Calculate the theoretical maximum similarity gap (s_A - s_B) that a lower-similarity
        candidate B can overcome against higher-similarity candidate A:
            Delta_s_max = (w_qual + w_pop) / w_sim
        """
        if self.w_sim == 0:
            return float("inf")
        return (self.w_qual + self.w_pop) / self.w_sim

    def to_dict(self) -> dict[str, Any]:
        return {
            "w_sim": self.w_sim,
            "w_qual": self.w_qual,
            "w_pop": self.w_pop,
            "theoretical_max_similarity_gap": self.theoretical_max_similarity_gap,
        }


# ---------------------------------------------------------------------------
# 2. Rating Calibration & Signal Normalization
# ---------------------------------------------------------------------------
def calibrate_anilist_score(
    anilist_score: Union[int, float],
    use_calibration: bool = True,
) -> float:
    """
    Map AniList 0-100 rating to the calibrated Kaggle 1-10 scale.

    Args:
        anilist_score: Raw score on 0-100 scale (e.g. 75.0).
        use_calibration: If True, uses empirical OLS regression (held-out MAE 0.2391).
                         If False, uses conservative naive scaling (score / 10.0).

    Returns:
        Predicted / calibrated score on 1.0-10.0 scale, clipped to bounds.
    """
    if pd.isna(anilist_score):
        return np.nan

    score_val = float(anilist_score)
    if use_calibration:
        calibrated = CALIBRATION_SLOPE * score_val + CALIBRATION_INTERCEPT
    else:
        calibrated = score_val / 10.0

    return float(np.clip(calibrated, SCORE_MIN, SCORE_MAX))


def compute_quality_signal(
    kaggle_score: Any,
    anilist_score: Any,
    use_calibration: bool = True,
) -> tuple[float, str]:
    """
    Compute normalized quality signal S_qual in [0, 1] with explicit source tracking.

    Priority:
        1. Kaggle Score available -> normalized directly over [1.0, 10.0].
        2. AniList Score available -> calibrated to Kaggle scale and normalized.
        3. Both missing -> neutral global dataset prior (~0.6086, never treated as 0).

    Returns:
        Tuple of (signal_value, quality_source_label).
    """
    if pd.notna(kaggle_score):
        score_val = float(kaggle_score)
        norm_val = (score_val - SCORE_MIN) / (SCORE_MAX - SCORE_MIN)
        return float(np.clip(norm_val, 0.0, 1.0)), "kaggle"

    if pd.notna(anilist_score):
        calibrated = calibrate_anilist_score(anilist_score, use_calibration=use_calibration)
        norm_val = (calibrated - SCORE_MIN) / (SCORE_MAX - SCORE_MIN)
        source = "calibrated_anilist" if use_calibration else "naive_anilist"
        return float(np.clip(norm_val, 0.0, 1.0)), source

    # Neutral imputation
    return NEUTRAL_QUALITY_SIGNAL, "imputed_prior"


def compute_popularity_signal(members: Any) -> tuple[float, str]:
    """
    Compute log-transformed popularity signal S_pop in [0, 1].

    Distinguishes genuine zero popularity from missing popularity:
        - members > 0: log10(members + 1) / log10(max_members + 1).
        - members == 0: 0.0 (confirmed zero members).
        - members is NaN: imputed with catalog median popularity (~0.4687).

    Returns:
        Tuple of (signal_value, popularity_source_label).
    """
    if pd.isna(members):
        return NEUTRAL_POPULARITY_SIGNAL, "imputed_median"

    mem_val = float(members)
    if mem_val <= 0.0:
        return 0.0, "zero_members"

    norm_val = math.log10(mem_val + 1.0) / MAX_LOG_MEMBERS
    return float(min(1.0, max(0.0, norm_val))), "catalog_members"


# ---------------------------------------------------------------------------
# 3. Candidate Eligibility Filter
# ---------------------------------------------------------------------------
@dataclass
class CandidateFilter:
    """
    Explicit eligibility criteria applied prior to composite ranking.

    Attributes:
        allowed_types: Allowed media formats (e.g. ['TV', 'Movie', 'OVA']).
        min_episodes: Minimum required episode count.
        max_episodes: Maximum allowed episode count.
        min_similarity: Floor on content similarity score.
    """
    allowed_types: Optional[list[str]] = None
    min_episodes: Optional[int] = None
    max_episodes: Optional[int] = None
    min_similarity: float = 0.12

    def evaluate_candidate(self, row: pd.Series) -> tuple[bool, Optional[str]]:
        """
        Evaluate candidate against eligibility rules.

        Returns:
            Tuple of (is_eligible, failure_reason_or_None).
        """
        sim = row.get("similarity_score", np.nan)
        if pd.isna(sim):
            return False, "missing_similarity"
        try:
            sim = float(sim)
        except (ValueError, TypeError):
            return False, "invalid_similarity"
        if sim < self.min_similarity:
            return False, f"below_min_similarity ({sim:.4f} < {self.min_similarity:.4f})"

        if self.allowed_types:
            cand_type = str(row.get("Type", "")).strip()
            allowed_clean = [t.strip().lower() for t in self.allowed_types]
            if cand_type.lower() not in allowed_clean:
                return False, f"type_not_allowed ({cand_type})"

        has_episode_bound = self.min_episodes is not None or self.max_episodes is not None
        if has_episode_bound:
            episodes = row.get("Episodes", np.nan)
            if pd.isna(episodes):
                return False, "missing_episode_metadata"
            try:
                ep_count = float(episodes)
            except (ValueError, TypeError):
                return False, "invalid_episode_metadata"
            if self.min_episodes is not None and ep_count < self.min_episodes:
                return False, f"episodes_below_min ({ep_count} < {self.min_episodes})"
            if self.max_episodes is not None and ep_count > self.max_episodes:
                return False, f"episodes_above_max ({ep_count} > {self.max_episodes})"

        return True, None


# ---------------------------------------------------------------------------
# 4. Franchise Classifier & Diversification Policy
# ---------------------------------------------------------------------------
_FRANCHISE_DELIMITER_REGEX = re.compile(
    r"\s*(?::|—|–|-|\bseason\b|\bmovie\b|\bpart\b|\bthe final\b|\bova\b|\bspecial\b|\bfilm\b|\bthe movie\b|\bshippuden\b).*$",
    re.IGNORECASE,
)


class FranchiseClassifier:
    """
    Deterministic title prefix franchise classifier.

    Separates high-confidence root matches from ambiguous / unknown relationships.
    Unknown or ambiguous relationships are NEVER assumed to be confirmed matches.
    """

    @staticmethod
    def extract_root_stem(title: str) -> str:
        """Extract normalized root stem of an anime title."""
        if not title or pd.isna(title):
            return ""
        norm = str(title).strip()
        stem = _FRANCHISE_DELIMITER_REGEX.sub("", norm).strip()
        # Clean non-alphanumeric trailing chars
        stem = re.sub(r"[^\w\s]+$", "", stem).strip()
        return stem.lower()

    @classmethod
    def is_same_franchise(
        cls,
        seed_name: str,
        cand_name: str,
        seed_english: Optional[str] = None,
        cand_english: Optional[str] = None,
    ) -> tuple[bool, str]:
        """
        Classify whether candidate belongs to the seed anime's franchise.

        Returns:
            Tuple of (is_same_franchise: bool, confidence: str).
            confidence in ['high', 'unknown', 'distinct'].
        """
        seed_stem = cls.extract_root_stem(seed_name)
        cand_stem = cls.extract_root_stem(cand_name)

        if not seed_stem or not cand_stem:
            return False, "unknown"

        # Exact normalized roots avoid false positives from arbitrary prefixes.
        if len(seed_stem) >= 3 and len(cand_stem) >= 3 and seed_stem == cand_stem:
            return True, "high"

        # Apply the same exact-root rule to English titles.
        if seed_english and cand_english and pd.notna(seed_english) and pd.notna(cand_english):
            seed_en_stem = cls.extract_root_stem(seed_english)
            cand_en_stem = cls.extract_root_stem(cand_english)
            if len(seed_en_stem) >= 3 and len(cand_en_stem) >= 3 and seed_en_stem == cand_en_stem:
                return True, "high"

        return False, "distinct"


class DiversificationPolicy:
    """
    Post-ranking selection policy that bounds franchise concentration.

    Does not modify scores or delete candidates. Excess franchise titles are
    labeled as deferred, allowing distinct thematic titles to advance into top K.
    """

    def __init__(
        self,
        max_franchise_items: Optional[int] = 3,
        enabled: bool = True,
    ):
        self.max_franchise_items = max_franchise_items
        self.enabled = enabled

    def apply(
        self,
        ranked_df: pd.DataFrame,
        top_k: int = 10,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Apply diversification policy to an already scored and ordered DataFrame.

        Args:
            ranked_df: Candidates sorted by composite score descending.
            top_k: Number of recommendations to select.

        Returns:
            Tuple of (selected_top_k_df, deferred_candidates_df).
        """
        if not self.enabled or self.max_franchise_items is None or ranked_df.empty:
            selected = ranked_df.head(top_k).copy()
            selected["final_rank"] = range(1, len(selected) + 1)
            selected["selection_status"] = "selected"
            return selected, pd.DataFrame(columns=ranked_df.columns)

        selected_rows = []
        deferred_rows = []
        franchise_count = 0

        # Process the entire ranked pool so later franchise candidates are
        # retained as deferred even after top_k recommendations are selected.
        for _, row in ranked_df.iterrows():
            is_franchise = bool(row.get("is_same_franchise", False))

            if is_franchise and franchise_count >= self.max_franchise_items:
                row_dict = row.to_dict()
                row_dict["selection_status"] = "deferred_franchise_cap"
                deferred_rows.append(row_dict)
                continue

            if len(selected_rows) >= top_k:
                continue

            row_dict = row.to_dict()
            row_dict["selection_status"] = "selected"
            selected_rows.append(row_dict)
            if is_franchise:
                franchise_count += 1

        selected_df = pd.DataFrame(selected_rows)
        if not selected_df.empty:
            selected_df["final_rank"] = range(1, len(selected_df) + 1)

        deferred_df = pd.DataFrame(deferred_rows)
        return selected_df, deferred_df


# ---------------------------------------------------------------------------
# 5. Hybrid Ranking Engine
# ---------------------------------------------------------------------------
class HybridRankingEngine:
    """
    Modular, explainable hybrid recommendation engine combining sparse TF-IDF
    cosine similarity with calibrated quality, log popularity, and diversification.
    """

    def __init__(
        self,
        similarity_engine: Optional[SimilarityEngine] = None,
        default_weights: Optional[RankingWeights] = None,
    ):
        """
        Initialize the ranking engine.

        Args:
            similarity_engine: Reusable SimilarityEngine instance.
            default_weights: Default RankingWeights configuration (default: 85/10/5).
        """
        if similarity_engine is None:
            similarity_engine = get_engine()
        self.sim_engine = similarity_engine
        self.default_weights = default_weights or RankingWeights()
        self.catalog = self.sim_engine.catalog

    def recommend(
        self,
        anime_id: Optional[Union[int, float]] = None,
        anilist_id: Optional[Union[int, float]] = None,
        row_index: Optional[int] = None,
        top_k: int = 10,
        candidate_pool_size: int = 50,
        weights: Optional[RankingWeights] = None,
        filters: Optional[CandidateFilter] = None,
        max_franchise_items: Optional[int] = 3,
        diversify: bool = True,
        use_calibration: bool = True,
        as_dataframe: bool = False,
    ) -> Union[dict[str, Any], pd.DataFrame]:
        """
        Execute the 4-stage hybrid recommendation pipeline.

        Stages:
            1. Candidate Retrieval via SimilarityEngine (top M pool).
            2. Candidate Eligibility Filtering (type, episodes, similarity floor).
            3. Composite Scoring (sim, calibrated quality, log popularity).
            4. Post-Ranking Diversification (franchise capping).

        Args:
            anime_id: MAL ID of seed anime.
            anilist_id: AniList ID of seed anime.
            row_index: Catalog row index of seed anime.
            top_k: Number of final recommendations (default: 10).
            candidate_pool_size: Retrieval pool depth (default: 50).
            weights: RankingWeights instance (default: 0.85 Sim, 0.10 Qual, 0.05 Pop).
            filters: Optional CandidateFilter instance.
            max_franchise_items: Maximum allowed titles from same franchise (default: 3).
            diversify: Whether to apply franchise diversification (default: True).
            use_calibration: Whether to use empirical OLS calibration for AniList score.
            as_dataframe: If True, returns only the final DataFrame.

        Returns:
            Structured dictionary or DataFrame with explainability fields.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if candidate_pool_size < top_k:
            candidate_pool_size = top_k

        weights = weights or self.default_weights

        # -------------------------------------------------------------
        # Stage 1: Retrieval
        # -------------------------------------------------------------
        sim_response = self.sim_engine.get_similar_anime(
            anime_id=anime_id,
            anilist_id=anilist_id,
            row_index=row_index,
            top_k=candidate_pool_size,
            min_similarity=0.0,
            as_dataframe=False,
        )

        # Handle zero-vector or missing query
        if sim_response.get("status") != "success":
            empty_df = pd.DataFrame(columns=FINAL_RECOMMENDATION_COLUMNS)
            if as_dataframe:
                return empty_df
            return {
                "status": sim_response.get("status", "error"),
                "similarity_available": False,
                "message": sim_response.get("message", "Retrieval failed"),
                "seed": sim_response.get("query", {}),
                "weights": weights.to_dict(),
                "results": empty_df,
                "deferred_candidates": pd.DataFrame(),
                "excluded_candidates": pd.DataFrame(),
                "total_candidates_retrieved": 0,
                "total_candidates_eligible": 0,
            }

        seed_info = sim_response["query"]
        raw_candidates: pd.DataFrame = sim_response["results"]

        if raw_candidates.empty:
            empty_df = pd.DataFrame(columns=FINAL_RECOMMENDATION_COLUMNS)
            if as_dataframe:
                return empty_df
            return {
                "status": "success",
                "similarity_available": True,
                "message": "No candidates exceeded similarity threshold",
                "seed": seed_info,
                "weights": weights.to_dict(),
                "results": empty_df,
                "deferred_candidates": pd.DataFrame(),
                "excluded_candidates": pd.DataFrame(),
                "total_candidates_retrieved": 0,
                "total_candidates_eligible": 0,
                "total_candidates_excluded": 0,
            }

        # SimilarityEngine result rows preserve catalog identifiers but omit row_index.
        # Resolve candidates against the aligned row_mapping, then enrich by row position.
        row_mapping = self.sim_engine.row_mapping.reset_index(drop=True)
        required_mapping_cols = {"anime_id", "row_index"}
        if not required_mapping_cols.issubset(row_mapping.columns):
            raise ValueError("SimilarityEngine row_mapping must contain anime_id and row_index")
        if len(self.catalog) != len(row_mapping):
            raise ValueError("Ranking catalog and SimilarityEngine row_mapping are not row-aligned")

        mal_mapping = row_mapping.dropna(subset=["anime_id"])
        if mal_mapping["anime_id"].duplicated().any():
            raise ValueError("Duplicate non-null anime_id values found in SimilarityEngine row_mapping")
        mal_row_lookup = mal_mapping.set_index("anime_id")["row_index"]
        merged = raw_candidates.copy()
        merged["row_index"] = merged["anime_id"].map(mal_row_lookup)

        # AniList-only records may share a null MAL ID. Resolve them by their
        # non-null AniList IDs instead of merging on null anime_id values.
        if "anilist_id" in row_mapping.columns and "anilist_id" in merged.columns:
            al_mapping = row_mapping.dropna(subset=["anilist_id"])
            if al_mapping["anilist_id"].duplicated().any():
                raise ValueError("Duplicate non-null anilist_id values found in SimilarityEngine row_mapping")
            al_row_lookup = al_mapping.set_index("anilist_id")["row_index"]
            missing_row = merged["row_index"].isna()
            if missing_row.any():
                merged.loc[missing_row, "row_index"] = merged.loc[missing_row, "anilist_id"].map(al_row_lookup)

        if merged["row_index"].isna().any():
            missing_ids = merged.loc[merged["row_index"].isna(), ["anime_id", "anilist_id"]]
            raise ValueError(f"Could not recover row_index for candidate IDs: {missing_ids.to_dict('records')}")

        merged["row_index"] = merged["row_index"].astype(int)
        # Positional enrichment is safe because SimilarityEngine enforces that
        # catalog and row_mapping have the same number and order of rows.
        enrich_cols = [
            c for c in ["English name", "Episodes", "Members", "Scored By"]
            if c in self.catalog.columns and c not in merged.columns
        ]
        if enrich_cols:
            aligned_metadata = self.catalog.reset_index(drop=True)
            for col in enrich_cols:
                merged[col] = aligned_metadata.iloc[merged["row_index"].to_numpy()][col].to_numpy()

        # -------------------------------------------------------------
        # Stage 2: Eligibility Filtering
        # -------------------------------------------------------------
        active_filters = filters if filters is not None else CandidateFilter()
        eligible_rows = []
        excluded_rows = []
        for _, r in merged.iterrows():
            is_eligible, reason = active_filters.evaluate_candidate(r)
            if is_eligible:
                eligible_rows.append(r.to_dict())
            else:
                excluded = r.to_dict()
                excluded["exclusion_reason"] = reason
                excluded_rows.append(excluded)

        candidates = pd.DataFrame(eligible_rows) if eligible_rows else pd.DataFrame(columns=merged.columns)
        excluded_candidates = pd.DataFrame(excluded_rows)
        total_eligible = len(candidates)
        if candidates.empty:
            empty_df = pd.DataFrame(columns=FINAL_RECOMMENDATION_COLUMNS)
            if as_dataframe:
                return empty_df
            return {
                "status": "success",
                "similarity_available": True,
                "message": "No candidates met the eligibility criteria",
                "seed": seed_info,
                "weights": weights.to_dict(),
                "results": empty_df,
                "deferred_candidates": pd.DataFrame(),
                "excluded_candidates": excluded_candidates,
                "total_candidates_retrieved": len(raw_candidates),
                "total_candidates_eligible": 0,
                "total_candidates_excluded": len(excluded_candidates),
            }

        # -------------------------------------------------------------
        # Stage 3: Composite Scoring
        # -------------------------------------------------------------
        seed_name = str(seed_info.get("Name", ""))
        seed_english = seed_info.get("English name")

        sim_signals = []
        qual_signals = []
        qual_sources = []
        pop_signals = []
        pop_sources = []
        franchise_flags = []
        composite_scores = []

        for _, r in candidates.iterrows():
            # 1. Similarity Signal
            sim_val = float(r.get("similarity_score", 0.0))
            sim_signals.append(sim_val)

            # 2. Quality Signal
            q_val, q_src = compute_quality_signal(
                r.get("Score"),
                r.get("AniList Score"),
                use_calibration=use_calibration,
            )
            qual_signals.append(q_val)
            qual_sources.append(q_src)

            # 3. Popularity Signal
            p_val, p_src = compute_popularity_signal(r.get("Members"))
            pop_signals.append(p_val)
            pop_sources.append(p_src)

            # 4. Franchise Relationship
            cand_name = str(r.get("Name", ""))
            cand_en = r.get("English name")
            is_franchise, _ = FranchiseClassifier.is_same_franchise(
                seed_name, cand_name, seed_english=seed_english, cand_english=cand_en
            )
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

        # Deterministic sorting: (-composite_score, -similarity_score, row_index)
        candidates = candidates.sort_values(
            by=["composite_score", "sim_signal", "row_index"],
            ascending=[False, False, True],
            kind="mergesort",
        ).reset_index(drop=True)

        # -------------------------------------------------------------
        # Stage 4: Post-Ranking Diversification
        # -------------------------------------------------------------
        policy = DiversificationPolicy(
            max_franchise_items=max_franchise_items,
            enabled=diversify,
        )
        selected_df, deferred_df = policy.apply(candidates, top_k=top_k)

        # Re-order columns strictly according to FINAL_RECOMMENDATION_COLUMNS
        final_cols = [c for c in FINAL_RECOMMENDATION_COLUMNS if c in selected_df.columns]
        selected_df = selected_df[final_cols]

        if as_dataframe:
            return selected_df

        return {
            "status": "success",
            "similarity_available": True,
            "seed": seed_info,
            "weights": weights.to_dict(),
            "results": selected_df,
            "deferred_candidates": deferred_df,
            "excluded_candidates": excluded_candidates,
            "total_candidates_retrieved": len(raw_candidates),
            "total_candidates_eligible": total_eligible,
            "total_candidates_excluded": len(excluded_candidates),
        }


# Global cached singleton instance
_CACHED_RANKING_ENGINE: Optional[HybridRankingEngine] = None


def get_ranking_engine(reload: bool = False) -> HybridRankingEngine:
    """Retrieve or initialize the cached HybridRankingEngine."""
    global _CACHED_RANKING_ENGINE
    if _CACHED_RANKING_ENGINE is None or reload:
        _CACHED_RANKING_ENGINE = HybridRankingEngine()
    return _CACHED_RANKING_ENGINE
