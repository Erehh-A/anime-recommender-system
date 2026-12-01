"""
Pydantic schemas and request/response models for the Anime Recommender API.

Phase 7.5 — Strict type validation, sanitization of missing values (NaN -> None),
and explainable output representations.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Base & Common Schemas
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str = Field(..., example="healthy")
    message: str = Field(..., example="Anime Recommender System API is running")
    catalog_size: int = Field(..., example=20979)
    tfidf_features: int = Field(..., example=5000)
    version: str = Field("1.0.0", example="1.0.0")


class AnimeSummary(BaseModel):
    anime_id: Optional[float] = None
    anilist_id: Optional[float] = None
    Name: str
    English_name: Optional[str] = Field(None, alias="English name")
    Type: Optional[str] = None
    Episodes: Optional[float] = None
    Score: Optional[float] = None
    AniList_Score: Optional[float] = Field(None, alias="AniList Score")
    Members: Optional[float] = None
    Genres: Optional[str] = None
    Image_URL: Optional[str] = Field(None, alias="Image URL")
    Synopsis: Optional[str] = None

    class Config:
        populate_by_name = True


class RankedAnimeRecommendation(AnimeSummary):
    final_rank: int
    similarity_score: float
    composite_score: float
    sim_signal: float
    qual_signal: float
    pop_signal: float
    qual_source: str
    pop_source: str
    is_same_franchise: bool
    selection_status: Optional[str] = "selected"


class StarterPackSummary(BaseModel):
    id: str
    name: str
    description: str
    tags: List[str]
    seed_anime: List[Dict[str, Any]]


# ---------------------------------------------------------------------------
# Recommendation Request Schemas
# ---------------------------------------------------------------------------
class BeginnerRecommendationRequest(BaseModel):
    starter_pack_id: str = Field(..., description="ID of curated starter pack")
    preferred_genres: Optional[List[str]] = Field(default=None, description="Optional genre filters")
    min_episodes: Optional[int] = Field(default=None, ge=1, description="Minimum episode count")
    max_episodes: Optional[int] = Field(default=None, ge=1, description="Maximum episode count")
    preferred_type: Optional[str] = Field(default=None, description="Preferred format (TV, Movie, OVA, etc.)")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of recommendations (1-50)")

    @field_validator("starter_pack_id")
    @classmethod
    def validate_starter_pack_id(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("starter_pack_id cannot be blank")
        return v.strip().lower()


class ExperiencedRecommendationRequest(BaseModel):
    favorite_anime_ids: List[int] = Field(..., min_length=1, description="List of favorite MAL anime IDs")
    genre_filter: Optional[List[str]] = Field(default=None, description="Optional genre filter")
    min_episodes: Optional[int] = Field(default=None, ge=1, description="Minimum episode count")
    max_episodes: Optional[int] = Field(default=None, ge=1, description="Maximum episode count")
    preferred_type: Optional[str] = Field(default=None, description="Preferred format (TV, Movie, OVA, etc.)")
    watched_anime_ids: Optional[List[int]] = Field(default=None, description="List of watched anime IDs to exclude")
    disliked_anime_ids: Optional[List[int]] = Field(default=None, description="List of disliked anime IDs to exclude")
    top_k: int = Field(default=10, ge=1, le=50, description="Number of recommendations (1-50)")
    max_franchise_items: Optional[int] = Field(default=3, ge=1, le=10, description="Max sequels/movies from same franchise")
    diversify: bool = Field(default=True, description="Whether to apply franchise diversification")


# ---------------------------------------------------------------------------
# Recommendation Response Schemas
# ---------------------------------------------------------------------------
class RecommendationResponse(BaseModel):
    status: str
    similarity_available: bool
    message: Optional[str] = None
    starter_pack: Optional[Dict[str, Any]] = None
    user_profile: Optional[Dict[str, Any]] = None
    weights: Optional[Dict[str, Any]] = None
    results: List[RankedAnimeRecommendation]
    total_candidates_retrieved: Optional[int] = 0
    total_candidates_eligible: Optional[int] = 0


# ---------------------------------------------------------------------------
# Discovery Response Schema
# ---------------------------------------------------------------------------
class DiscoveryResponse(BaseModel):
    category: str
    total: int
    results: List[AnimeSummary]
