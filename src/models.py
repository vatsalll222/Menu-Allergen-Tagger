"""Data models for the Menu Allergen Tagger service."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

DietLabel = Literal["veg", "egg", "non-veg"]
YesNoLabel = Literal["yes", "no"]


class DishInput(BaseModel):
    """Input representation of a menu dish."""

    id: str = Field(..., description="Unique dish ID, e.g. D-001")
    restaurant: str = Field(default="", description="Restaurant name")
    dish_name: str = Field(..., description="Dish name as shown on the menu")
    description: str = Field(default="", description="Menu description (may be empty)")
    price: Optional[float] = Field(default=None, description="Price in INR")


class TagPrediction(BaseModel):
    """Structured tagging output for a single dish."""

    id: str
    restaurant: str = ""
    dish_name: str
    diet: Optional[DietLabel] = None
    nuts: Optional[YesNoLabel] = None
    dairy: Optional[YesNoLabel] = None
    gluten: Optional[YesNoLabel] = None
    needs_review: YesNoLabel
    confidence: float = Field(..., ge=0.0, le=1.0)
    source: Literal["opaque_guard", "rules+kb", "hybrid_llm", "llm_fallback"]
    uncertain_fields: list[str] = Field(default_factory=list)
    review_reason: str = ""
    notes: list[str] = Field(default_factory=list)

    def to_tags_csv_row(self) -> dict[str, str]:
        """Serialize to the required tags.csv schema.

        When needs_review == 'yes', label columns are left empty so unverified
        predictions never leak into customer dietary/allergen filters.
        """
        if self.needs_review == "yes":
            return {
                "id": self.id,
                "diet": "",
                "nuts": "",
                "dairy": "",
                "gluten": "",
                "needs_review": "yes",
            }
        return {
            "id": self.id,
            "diet": self.diet or "",
            "nuts": self.nuts or "",
            "dairy": self.dairy or "",
            "gluten": self.gluten or "",
            "needs_review": "no",
        }


class BatchTagRequest(BaseModel):
    """Batch API request payload."""

    dishes: list[DishInput]


class BatchSummary(BaseModel):
    """Summary report across a batch of tagged dishes."""

    total_dishes: int
    auto_tagged_count: int
    needs_review_count: int
    auto_tagged_pct: float
    needs_review_pct: float
    diet_counts: dict[str, int]
    allergen_yes_counts: dict[str, int]
    source_counts: dict[str, int]
    restaurant_review_counts: dict[str, int]
    review_reasons_top: dict[str, int]


class BatchTagResponse(BaseModel):
    """Batch API response payload."""

    summary: BatchSummary
    results: list[TagPrediction]
