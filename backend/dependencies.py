"""
FastAPI dependency injection provider for RecommendationService.

Phase 7.5 — Ensures clean dependency injection, testability, and single service lifecycle.
"""

from typing import Annotated
from fastapi import Depends

from src.services.recommendation_service import RecommendationService, get_recommendation_service


def get_service() -> RecommendationService:
    """Dependency that supplies the initialized RecommendationService singleton."""
    return get_recommendation_service()


ServiceDep = Annotated[RecommendationService, Depends(get_service)]
