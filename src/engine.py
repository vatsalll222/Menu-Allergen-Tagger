"""Hybrid Menu Allergen & Diet Tagging Engine."""

from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from typing import Any, Optional

from src.knowledge import (
    CANONICAL_DISHES,
    DAIRY_NEG_PATTERNS,
    DAIRY_PATTERNS,
    EGG_NEG_PATTERNS,
    EGG_PATTERNS,
    GLUTEN_NEG_PATTERNS,
    GLUTEN_PATTERNS,
    NON_VEG_PATTERNS,
    NUT_NEG_PATTERNS,
    NUT_PATTERNS,
    OPAQUE_PATTERNS,
    DishProfile,
    normalize_name,
)
from src.models import (
    BatchSummary,
    BatchTagResponse,
    DietLabel,
    DishInput,
    TagPrediction,
    YesNoLabel,
)

logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.85


def _any_match(patterns: tuple[re.Pattern[str], ...], text: str) -> bool:
    return any(p.search(text) for p in patterns)


def _extract_explicit_signals(text: str) -> dict[str, Any]:
    """Extract deterministic diet and allergen signals from combined dish text."""
    has_non_veg = _any_match(NON_VEG_PATTERNS, text)
    egg_negated = _any_match(EGG_NEG_PATTERNS, text)
    has_egg = _any_match(EGG_PATTERNS, text) and not egg_negated

    nut_negated = _any_match(NUT_NEG_PATTERNS, text)
    has_nuts = _any_match(NUT_PATTERNS, text) and not nut_negated

    dairy_negated = _any_match(DAIRY_NEG_PATTERNS, text)
    has_dairy = _any_match(DAIRY_PATTERNS, text) and not dairy_negated

    gluten_negated = _any_match(GLUTEN_NEG_PATTERNS, text)
    has_gluten = _any_match(GLUTEN_PATTERNS, text) and not gluten_negated

    notes: list[str] = []
    if re.search(r"\bcoconut\b", text, re.IGNORECASE):
        notes.append("Contains coconut (excluded from tree-nut/peanut flag)")
    if re.search(r"\bsoy sauce\b", text, re.IGNORECASE):
        notes.append("Traditional soy sauce contains wheat (gluten=yes)")

    return {
        "has_non_veg": has_non_veg,
        "has_egg": has_egg,
        "egg_negated": egg_negated,
        "has_nuts": has_nuts,
        "nut_negated": nut_negated,
        "has_dairy": has_dairy,
        "dairy_negated": dairy_negated,
        "has_gluten": has_gluten,
        "gluten_negated": gluten_negated,
        "notes": notes,
    }


class MenuAllergenTagger:
    """Safety-first hybrid menu allergen and diet tagger."""

    def __init__(
        self,
        use_llm: bool = True,
        model_name: str = "gemini-2.5-flash",
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
    ) -> None:
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self._api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.use_llm = bool(use_llm and self._api_key)
        self._client = None
        if self.use_llm:
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=self._api_key)
            except Exception as exc:  # pragma: no cover
                logger.warning("Failed to initialize google-genai client: %s", exc)
                self.use_llm = False

    def tag_dish(self, dish: DishInput) -> TagPrediction:
        """Tag a single menu dish with diet, allergens, and human-review status."""
        combined_text = f"{dish.dish_name} {dish.description}".strip()

        if _any_match(OPAQUE_PATTERNS, combined_text):
            return TagPrediction(
                id=dish.id,
                restaurant=dish.restaurant,
                dish_name=dish.dish_name,
                needs_review="yes",
                confidence=0.1,
                source="opaque_guard",
                uncertain_fields=["diet", "nuts", "dairy", "gluten"],
                review_reason="Opaque or daily-changing menu item; ingredients cannot be safely inferred.",
            )

        signals = _extract_explicit_signals(combined_text)
        canonical_key = normalize_name(dish.dish_name)
        profile = CANONICAL_DISHES.get(canonical_key)

        if profile is not None:
            return self._resolve_known_dish(dish, profile, signals)

        if self.use_llm and self._client is not None:
            llm_pred = self._classify_with_llm(dish, signals)
            if llm_pred is not None:
                return llm_pred

        return self._resolve_unseen_offline(dish, signals)

    def tag_batch(self, dishes: list[DishInput]) -> BatchTagResponse:
        """Tag a list of dishes and compute an aggregate batch summary."""
        results = [self.tag_dish(d) for d in dishes]
        summary = self.summarize(results)
        return BatchTagResponse(summary=summary, results=results)

    @staticmethod
    def summarize(results: list[TagPrediction]) -> BatchSummary:
        """Compute summary metrics over tagged predictions."""
        total = len(results)
        review_items = [r for r in results if r.needs_review == "yes"]
        auto_items = [r for r in results if r.needs_review == "no"]

        diet_counts = Counter(r.diet for r in auto_items if r.diet)
        allergen_yes_counts = {
            "nuts": sum(1 for r in auto_items if r.nuts == "yes"),
            "dairy": sum(1 for r in auto_items if r.dairy == "yes"),
            "gluten": sum(1 for r in auto_items if r.gluten == "yes"),
        }
        source_counts = Counter(r.source for r in results)
        restaurant_review_counts = Counter(r.restaurant for r in review_items if r.restaurant)
        review_reasons = Counter(r.review_reason for r in review_items if r.review_reason)

        return BatchSummary(
            total_dishes=total,
            auto_tagged_count=len(auto_items),
            needs_review_count=len(review_items),
            auto_tagged_pct=round((len(auto_items) / total * 100) if total else 0.0, 2),
            needs_review_pct=round((len(review_items) / total * 100) if total else 0.0, 2),
            diet_counts={
                "veg": diet_counts.get("veg", 0),
                "egg": diet_counts.get("egg", 0),
                "non-veg": diet_counts.get("non-veg", 0),
            },
            allergen_yes_counts=allergen_yes_counts,
            source_counts=dict(source_counts),
            restaurant_review_counts=dict(sorted(restaurant_review_counts.items())),
            review_reasons_top=dict(review_reasons.most_common(10)),
        )

    def _resolve_known_dish(
        self,
        dish: DishInput,
        profile: DishProfile,
        signals: dict[str, Any],
    ) -> TagPrediction:
        """Merge canonical culinary baseline with explicit text signals."""
        uncertain = list(profile.uncertain_fields)
        notes = list(profile.notes) + list(signals["notes"])
        review_reason = profile.review_reason

        diet: Optional[DietLabel] = profile.diet
        if signals["has_non_veg"]:
            diet = "non-veg"
            if "diet" in uncertain:
                uncertain.remove("diet")
        elif signals["has_egg"]:
            if diet != "non-veg":
                diet = "egg"
            if "diet" in uncertain:
                uncertain.remove("diet")
        elif signals["egg_negated"] and "diet" in uncertain:
            diet = "veg"
            uncertain.remove("diet")

        nuts: Optional[YesNoLabel] = "yes" if signals["has_nuts"] else (
            "no" if signals["nut_negated"] else profile.nuts
        )
        dairy: Optional[YesNoLabel] = "yes" if signals["has_dairy"] else (
            "no" if signals["dairy_negated"] else profile.dairy
        )
        gluten: Optional[YesNoLabel] = "yes" if signals["has_gluten"] else (
            "no" if signals["gluten_negated"] else profile.gluten
        )

        if nuts is not None and "nuts" in uncertain and (signals["has_nuts"] or signals["nut_negated"]):
            uncertain.remove("nuts")
        if dairy is not None and "dairy" in uncertain and (signals["has_dairy"] or signals["dairy_negated"]):
            uncertain.remove("dairy")
        if gluten is not None and "gluten" in uncertain and (signals["has_gluten"] or signals["gluten_negated"]):
            uncertain.remove("gluten")

        if re.search(r"\bveg\b", dish.dish_name, re.IGNORECASE) and signals["has_non_veg"]:
            uncertain.append("diet")
            review_reason = "Conflicting signals: 'veg' in dish name alongside non-veg ingredient."

        uncertain = sorted(set(uncertain))
        needs_review: YesNoLabel = "yes" if uncertain or None in (diet, nuts, dairy, gluten) else "no"
        confidence = 0.60 if needs_review == "yes" else 0.96

        return TagPrediction(
            id=dish.id,
            restaurant=dish.restaurant,
            dish_name=dish.dish_name,
            diet=diet,
            nuts=nuts,
            dairy=dairy,
            gluten=gluten,
            needs_review=needs_review,
            confidence=confidence,
            source="rules+kb",
            uncertain_fields=uncertain,
            review_reason=review_reason if needs_review == "yes" else "",
            notes=sorted(set(notes)),
        )

    def _resolve_unseen_offline(
        self,
        dish: DishInput,
        signals: dict[str, Any],
    ) -> TagPrediction:
        """Conservative fallback for unseen dishes when no LLM is available."""
        diet: Optional[DietLabel] = None
        if signals["has_non_veg"]:
            diet = "non-veg"
        elif signals["has_egg"]:
            diet = "egg"

        nuts: Optional[YesNoLabel] = "yes" if signals["has_nuts"] else (
            "no" if signals["nut_negated"] else None
        )
        dairy: Optional[YesNoLabel] = "yes" if signals["has_dairy"] else (
            "no" if signals["dairy_negated"] else None
        )
        gluten: Optional[YesNoLabel] = "yes" if signals["has_gluten"] else (
            "no" if signals["gluten_negated"] else None
        )

        uncertain = [
            name
            for name, val in (("diet", diet), ("nuts", nuts), ("dairy", dairy), ("gluten", gluten))
            if val is None
        ]

        return TagPrediction(
            id=dish.id,
            restaurant=dish.restaurant,
            dish_name=dish.dish_name,
            diet=diet,
            nuts=nuts,
            dairy=dairy,
            gluten=gluten,
            needs_review="yes",
            confidence=0.45,
            source="rules+kb",
            uncertain_fields=uncertain,
            review_reason="Unseen dish without canonical profile or LLM verification; routed for human review.",
            notes=signals["notes"],
        )

    def _classify_with_llm(
        self,
        dish: DishInput,
        signals: dict[str, Any],
    ) -> Optional[TagPrediction]:
        """Classify an unseen dish via Gemini and apply deterministic safety floors."""
        prompt = (
            "You are a food-safety allergen tagger for an Indian & global food delivery app.\n"
            "Missing an allergen is far worse than flagging one too many. "
            "If you are not sure about ANY field, list it in `uncertain_fields` and lower `confidence` below 0.85.\n"
            "Exclude coconut from `nuts` (only flag tree nuts and peanuts).\n\n"
            f"Restaurant: {dish.restaurant}\n"
            f"Dish name: {dish.dish_name}\n"
            f"Description: {dish.description or '(empty)'}\n\n"
            "Return ONLY valid JSON with keys:\n"
            '{"diet": "veg"|"egg"|"non-veg", "nuts": "yes"|"no", "dairy": "yes"|"no", '
            '"gluten": "yes"|"no", "confidence": float 0..1, '
            '"uncertain_fields": list[str], "review_reason": str}'
        )
        try:
            response = self._client.models.generate_content(  # type: ignore[union-attr]
                model=self.model_name,
                contents=prompt,
                config={"response_mime_type": "application/json", "temperature": 0.0},
            )
            payload = json.loads(response.text)
        except Exception as exc:  # pragma: no cover
            logger.warning("Gemini classification failed for %s: %s", dish.id, exc)
            return None

        diet: Optional[DietLabel] = payload.get("diet")
        nuts: Optional[YesNoLabel] = payload.get("nuts")
        dairy: Optional[YesNoLabel] = payload.get("dairy")
        gluten: Optional[YesNoLabel] = payload.get("gluten")
        confidence = float(payload.get("confidence", 0.5))
        uncertain = list(payload.get("uncertain_fields") or [])
        reason = str(payload.get("review_reason") or "")

        if signals["has_non_veg"]:
            diet = "non-veg"
        elif signals["has_egg"] and diet != "non-veg":
            diet = "egg"
        if signals["has_nuts"]:
            nuts = "yes"
        if signals["has_dairy"]:
            dairy = "yes"
        if signals["has_gluten"]:
            gluten = "yes"

        valid_diet = diet in ("veg", "egg", "non-veg")
        valid_allergens = all(v in ("yes", "no") for v in (nuts, dairy, gluten))
        needs_review: YesNoLabel = (
            "yes"
            if (
                not valid_diet
                or not valid_allergens
                or bool(uncertain)
                or confidence < self.confidence_threshold
            )
            else "no"
        )
        if needs_review == "yes" and not reason:
            reason = "LLM confidence below safety threshold or uncertain ingredients."

        return TagPrediction(
            id=dish.id,
            restaurant=dish.restaurant,
            dish_name=dish.dish_name,
            diet=diet if valid_diet else None,
            nuts=nuts if nuts in ("yes", "no") else None,
            dairy=dairy if dairy in ("yes", "no") else None,
            gluten=gluten if gluten in ("yes", "no") else None,
            needs_review=needs_review,
            confidence=confidence,
            source="hybrid_llm",
            uncertain_fields=sorted(set(uncertain)),
            review_reason=reason,
            notes=signals["notes"],
        )
