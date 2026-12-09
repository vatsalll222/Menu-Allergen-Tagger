"""FastAPI service for real-time and batch menu allergen tagging."""

from __future__ import annotations

from fastapi import FastAPI

from src.engine import MenuAllergenTagger
from src.models import BatchTagRequest, BatchTagResponse, DishInput, TagPrediction

app = FastAPI(
    title="Menu Allergen Tagger",
    version="1.0.0",
    description="Safety-first diet and allergen tagging service with human-review routing.",
)

_tagger = MenuAllergenTagger()


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness and engine mode check."""
    return {
        "status": "ok",
        "llm_enabled": _tagger.use_llm,
        "model": _tagger.model_name if _tagger.use_llm else "offline_rules_kb",
    }


@app.post("/tag", response_model=TagPrediction)
def tag_single_dish(dish: DishInput) -> TagPrediction:
    """Tag a single menu dish."""
    return _tagger.tag_dish(dish)


@app.post("/tag/batch", response_model=BatchTagResponse)
def tag_batch(request: BatchTagRequest) -> BatchTagResponse:
    """Tag a batch of menu dishes and return results + summary."""
    return _tagger.tag_batch(request.dishes)
