"""
FastAPI Application Entry Point for Anime Recommender System.

Phase 7.5 — Production API exposing recommendation workflows, search,
metadata taxonomies, and catalog discovery.
"""

from contextlib import asynccontextmanager
import logging
import os
import sys
from typing import Any, Dict, List, Optional

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.dependencies import ServiceDep, get_service
from backend.schemas import (
    HealthResponse,
    AnimeSummary,
    StarterPackSummary,
    BeginnerRecommendationRequest,
    ExperiencedRecommendationRequest,
    RecommendationResponse,
    DiscoveryResponse,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("backend_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager:
    Pre-loads ML artifacts and initializes RecommendationService on startup.
    """
    logger.info("Initializing Anime Recommender System ML artifacts...")
    service = get_service()
    logger.info(
        f"Initialization complete. Catalog records: {len(service.catalog)}, "
        f"TF-IDF shape: {service.matrix.shape}"
    )
    yield
    logger.info("Shutting down Anime Recommender API...")


app = FastAPI(
    title="Anime Recommender System API",
    description=(
        "Hybrid Anime Recommendation Service combining sparse TF-IDF cosine similarity, "
        "calibrated quality scoring, log-popularity, and franchise diversification."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for local React/Vite development and configured production origins
_DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
]
_ENV_CORS_ORIGINS = [
    origin.strip().rstrip("/")
    for origin in os.getenv("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
_ALLOWED_ORIGINS = list(dict.fromkeys(_DEFAULT_CORS_ORIGINS + _ENV_CORS_ORIGINS))

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Health & Status
# ---------------------------------------------------------------------------
@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Service Health Check",
    tags=["System"],
)
def health_check(service: ServiceDep) -> Dict[str, Any]:
    """Verify that the API server and recommendation engines are fully operational."""
    return {
        "status": "healthy",
        "message": "Anime Recommender System API is running",
        "catalog_size": len(service.catalog),
        "tfidf_features": service.matrix.shape[1],
        "version": "1.0.0",
    }


# ---------------------------------------------------------------------------
# Metadata & Taxonomies
# ---------------------------------------------------------------------------
@app.get(
    "/api/genres",
    response_model=List[str],
    summary="Get Available Genres",
    tags=["Metadata"],
)
def get_genres(service: ServiceDep) -> List[str]:
    """Retrieve canonical list of all unique anime genres available in the catalog."""
    return service.get_available_genres()


@app.get(
    "/api/formats",
    response_model=List[str],
    summary="Get Available Media Formats",
    tags=["Metadata"],
)
def get_formats(service: ServiceDep) -> List[str]:
    """Retrieve all available media formats (e.g. TV, Movie, OVA, ONA, Special)."""
    return service.get_available_formats()


@app.get(
    "/api/starter-packs",
    response_model=List[StarterPackSummary],
    summary="Get Curated Beginner Starter Packs",
    tags=["Recommendations"],
)
def get_starter_packs(service: ServiceDep) -> List[Dict[str, Any]]:
    """Retrieve curated starter packs with enriched seed anime details for Beginner Mode."""
    return service.get_starter_packs()


# ---------------------------------------------------------------------------
# Search & Item Lookup
# ---------------------------------------------------------------------------
@app.get(
    "/api/anime/search",
    response_model=List[AnimeSummary],
    summary="Search Anime Catalog",
    tags=["Catalog"],
)
def search_anime(
    service: ServiceDep,
    q: str = Query(..., min_length=1, description="Search query string (title)"),
    limit: int = Query(10, ge=1, le=100, description="Max results to return"),
    preferred_type: Optional[str] = Query(None, description="Optional format filter"),
) -> List[Dict[str, Any]]:
    """
    Search anime by Romanized or English title.
    Results are prioritized by catalog popularity.
    """
    return service.search_anime(query=q, limit=limit, preferred_type=preferred_type)


@app.get(
    "/api/anime/{anime_id}",
    response_model=AnimeSummary,
    summary="Get Anime Details by ID",
    tags=["Catalog"],
)
def get_anime_details(
    anime_id: int,
    service: ServiceDep,
) -> Dict[str, Any]:
    """Retrieve full metadata for a specific anime by its MyAnimeList (MAL) ID."""
    anime = service.get_anime_by_id(anime_id=anime_id)
    if not anime:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Anime with ID {anime_id} not found in catalog",
        )
    return anime


# ---------------------------------------------------------------------------
# Recommendation Endpoints
# ---------------------------------------------------------------------------
@app.post(
    "/api/recommendations/beginner",
    response_model=RecommendationResponse,
    summary="Generate Beginner Recommendations",
    tags=["Recommendations"],
)
def generate_beginner_recommendations(
    request: BeginnerRecommendationRequest,
    service: ServiceDep,
) -> Dict[str, Any]:
    """
    Generate recommendations tailored for newcomers based on a selected starter pack
    and optional user preferences (genres, episode limits, format).
    """
    try:
        return service.get_beginner_recommendations(
            starter_pack_id=request.starter_pack_id,
            preferred_genres=request.preferred_genres,
            min_episodes=request.min_episodes,
            max_episodes=request.max_episodes,
            preferred_type=request.preferred_type,
            top_k=request.top_k,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


@app.post(
    "/api/recommendations/experienced",
    response_model=RecommendationResponse,
    summary="Generate Experienced User Recommendations",
    tags=["Recommendations"],
)
def generate_experienced_recommendations(
    request: ExperiencedRecommendationRequest,
    service: ServiceDep,
) -> Dict[str, Any]:
    """
    Generate personalized recommendations based on multiple favorite anime,
    custom exclusion sets (watched, disliked), format constraints, and diversification.
    """
    try:
        return service.get_experienced_recommendations(
            favorite_anime_ids=request.favorite_anime_ids,
            genre_filter=request.genre_filter,
            min_episodes=request.min_episodes,
            max_episodes=request.max_episodes,
            preferred_type=request.preferred_type,
            watched_anime_ids=request.watched_anime_ids,
            disliked_anime_ids=request.disliked_anime_ids,
            top_k=request.top_k,
            max_franchise_items=request.max_franchise_items,
            diversify=request.diversify,
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


# ---------------------------------------------------------------------------
# Catalog Discovery Endpoint
# ---------------------------------------------------------------------------
@app.get(
    "/api/discovery/latest",
    response_model=DiscoveryResponse,
    summary="Explore Current & Upcoming Anime",
    tags=["Discovery"],
)
def get_discovery_anime(
    service: ServiceDep,
    category: str = Query("Releasing", pattern="^(?i)(Releasing|Upcoming|Recent)$"),
    limit: int = Query(20, ge=1, le=100),
) -> Dict[str, Any]:
    """
    Explore curated ongoing, upcoming, and recent anime releases from the catalog.
    """
    return service.get_discovery_anime(category=category, limit=limit)
