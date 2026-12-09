"""Tests for the Menu Allergen Tagger engine, CLI outputs, and FastAPI service."""

from __future__ import annotations

import csv
from pathlib import Path

from src.api import app, health, tag_batch, tag_single_dish
from src.cli import load_menu_csv
from src.engine import MenuAllergenTagger
from src.models import BatchTagRequest, DishInput

ROOT = Path(__file__).resolve().parent.parent


def test_hindi_and_regional_dish_names() -> None:
    tagger = MenuAllergenTagger(use_llm=False)

    cases = [
        ("Murgh Dum Biryani", "", "non-veg", "no", "yes", "no", "no"),
        ("Gosht Rogan Josh", "", "non-veg", "no", "yes", "no", "no"),
        ("Keema Pav", "Spicy keema with pav.", "non-veg", "no", "yes", "yes", "no"),
        ("Jhinga Fry", "Spicy fry.", "non-veg", "no", "no", "no", "no"),
        ("Meen Curry", "Coastal curry.", "non-veg", "no", "no", "no", "no"),
        ("Anda Curry", "Home style curry.", "egg", "no", "no", "no", "no"),
        ("Kaju Katli", "", "veg", "yes", "no", "no", "no"),
        ("Badam Milk", "Saffron drink.", "veg", "yes", "yes", "no", "no"),
        ("Thayir Sadam", "Comfort rice.", "veg", "no", "yes", "no", "no"),
        ("Rava Dosa", "Crispy rava dosa.", "veg", "no", "no", "yes", "no"),
    ]
    for name, desc, diet, nuts, dairy, gluten, review in cases:
        res = tagger.tag_dish(DishInput(id="T-1", dish_name=name, description=desc))
        assert res.diet == diet, name
        assert res.nuts == nuts, name
        assert res.dairy == dairy, name
        assert res.gluten == gluten, name
        assert res.needs_review == review, name


def test_hidden_allergens_with_minimal_descriptions() -> None:
    tagger = MenuAllergenTagger(use_llm=False)

    upma = tagger.tag_dish(DishInput(id="T-2", dish_name="Upma", description="South Indian breakfast."))
    assert (upma.diet, upma.nuts, upma.dairy, upma.gluten, upma.needs_review) == (
        "veg",
        "yes",
        "yes",
        "yes",
        "no",
    )

    poha = tagger.tag_dish(DishInput(id="T-3", dish_name="Kanda Poha", description="Maharashtrian breakfast."))
    assert (poha.diet, poha.nuts, poha.dairy, poha.gluten, poha.needs_review) == (
        "veg",
        "yes",
        "no",
        "no",
        "no",
    )

    pesto = tagger.tag_dish(DishInput(id="T-4", dish_name="Pesto Pasta", description="Pasta in green sauce."))
    assert (pesto.diet, pesto.nuts, pesto.dairy, pesto.gluten, pesto.needs_review) == (
        "veg",
        "yes",
        "yes",
        "yes",
        "no",
    )


def test_egg_negation_and_ambiguous_items_routed_to_review() -> None:
    tagger = MenuAllergenTagger(use_llm=False)

    eggless = tagger.tag_dish(
        DishInput(id="T-5", dish_name="Eggless Chocolate Cake", description="Chocolate cake, no egg.")
    )
    assert eggless.diet == "veg"
    assert eggless.needs_review == "no"

    cake = tagger.tag_dish(DishInput(id="T-6", dish_name="Chocolate Cake", description="Rich chocolate cake."))
    assert cake.needs_review == "yes"
    assert "diet" in cake.uncertain_fields

    vegan_kheer = tagger.tag_dish(
        DishInput(id="T-7", dish_name="Vegan Kheer", description="Dairy free kheer.")
    )
    assert vegan_kheer.dairy == "no"
    assert vegan_kheer.needs_review == "yes"
    assert "nuts" in vegan_kheer.uncertain_fields


def test_opaque_dishes_always_go_to_review() -> None:
    tagger = MenuAllergenTagger(use_llm=False)
    for name, desc in [
        ("Chef's Special Curry", ""),
        ("Today's Soup", "Ask your server."),
        ("Grandma's Recipe", "A family favourite."),
        ("Combo Meal 3", "Main, rice and a dessert."),
    ]:
        res = tagger.tag_dish(DishInput(id="T-8", dish_name=name, description=desc))
        assert res.needs_review == "yes"
        assert res.source == "opaque_guard"


def test_unseen_dish_offline_flags_explicit_allergens_and_reviews() -> None:
    tagger = MenuAllergenTagger(use_llm=False)
    res = tagger.tag_dish(
        DishInput(id="T-9", dish_name="Almond Croissant", description="Flaky butter pastry with almonds.")
    )
    assert res.nuts == "yes"
    assert res.dairy == "yes"
    assert res.gluten == "yes"
    assert res.needs_review == "yes"


def test_generated_tags_csv_contract_and_completeness() -> None:
    menu_rows = load_menu_csv(ROOT / "menu.csv")
    tags_path = ROOT / "tags.csv"
    assert tags_path.exists()

    with tags_path.open("r", encoding="utf-8", newline="") as f:
        tag_rows = list(csv.DictReader(f))

    assert len(tag_rows) == len(menu_rows) == 300
    assert [r["id"] for r in tag_rows] == [d.id for d in menu_rows]

    for row in tag_rows:
        assert row["needs_review"] in {"yes", "no"}
        if row["needs_review"] == "no":
            assert row["diet"] in {"veg", "egg", "non-veg"}
            assert row["nuts"] in {"yes", "no"}
            assert row["dairy"] in {"yes", "no"}
            assert row["gluten"] in {"yes", "no"}
        else:
            assert row["diet"] == ""
            assert row["nuts"] == ""
            assert row["dairy"] == ""
            assert row["gluten"] == ""


def test_fastapi_endpoints() -> None:
    route_paths = {route.path for route in app.routes}
    assert {"/health", "/tag", "/tag/batch"}.issubset(route_paths)

    health_res = health()
    assert health_res["status"] == "ok"

    single = tag_single_dish(
        DishInput(
            id="API-1",
            restaurant="Wok Express",
            dish_name="Kung Pao Chicken",
            description="Spicy Sichuan chicken.",
            price=320,
        )
    )
    assert single.diet == "non-veg"
    assert single.nuts == "yes"
    assert single.gluten == "yes"
    assert single.needs_review == "no"

    batch = tag_batch(
        BatchTagRequest(
            dishes=[
                DishInput(id="B-1", dish_name="Fresh Lime Soda", description="Lime soda."),
                DishInput(id="B-2", dish_name="Dessert of the Day", description=""),
            ]
        )
    )
    assert batch.summary.total_dishes == 2
    assert batch.summary.auto_tagged_count == 1
    assert batch.summary.needs_review_count == 1
