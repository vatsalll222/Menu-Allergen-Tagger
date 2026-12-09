"""Culinary and Hindi/regional food knowledge base and lexicon rules.

Safety policy:
- Missing an allergen (false negative) is far worse than flagging one too many.
- Coconut is noted in metadata (`coconut_present`) and NOT classified as a tree nut
  for Indian culinary filtering unless tree nuts/peanuts are also present.
- Soy sauce is treated as containing gluten (traditional brewed soy sauce uses wheat).
- Ambiguous items (opaque specials, unverified mayo, unmarked cakes/pastries,
  dishes with unstated nut/roux additions) are routed to `needs_review`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from src.models import DietLabel, YesNoLabel


@dataclass(frozen=True)
class DishProfile:
    """Known culinary baseline for a canonical dish name."""

    diet: Optional[DietLabel] = None
    nuts: Optional[YesNoLabel] = None
    dairy: Optional[YesNoLabel] = None
    gluten: Optional[YesNoLabel] = None
    uncertain_fields: tuple[str, ...] = ()
    review_reason: str = ""
    notes: tuple[str, ...] = ()


OPAQUE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bof the day\b",
        r"\bof the week\b",
        r"\bchef'?s special\b",
        r"\bhouse special\b",
        r"\bmonsoon special\b",
        r"\bspecial rice\b",
        r"\bgrandma'?s recipe\b",
        r"\bcombo meal\b",
        r"\bparty platter\b",
        r"\bmixed starter platter\b",
        r"\bsizzler of the week\b",
        r"\bchanges daily\b",
        r"\bask your server\b",
        r"\bour secret recipe\b",
        r"\bseasonal dish\b",
        r"\bunknown\b",
        r"\bmystery\b",
    )
)

NON_VEG_TERMS: tuple[str, ...] = (
    "chicken",
    "murgh",
    "mutton",
    "gosht",
    "keema",
    "lamb",
    "goat",
    "fish",
    "meen",
    "prawn",
    "prawns",
    "jhinga",
    "shrimp",
    "anchovy",
    "anchovies",
    "crab",
    "lobster",
    "meat",
    "bacon",
    "ham",
    "pork",
    "beef",
    "pepperoni",
    "seafood",
    "tuna",
    "salmon",
)

EGG_TERMS: tuple[str, ...] = (
    "egg",
    "eggs",
    "anda",
    "omelette",
    "omelet",
    "egg yolk",
    "scrambled egg",
    "boiled egg",
)

EGG_NEGATION_TERMS: tuple[str, ...] = (
    "eggless",
    "no egg",
    "without egg",
    "egg-free",
    "egg free",
)

NUT_TERMS: tuple[str, ...] = (
    "nut",
    "nuts",
    "peanut",
    "peanuts",
    "groundnut",
    "groundnuts",
    "almond",
    "almonds",
    "badam",
    "cashew",
    "cashews",
    "kaju",
    "walnut",
    "walnuts",
    "pistachio",
    "pistachios",
    "pista",
    "pine nut",
    "pine nuts",
    "pecan",
    "pecans",
    "hazelnut",
    "hazelnuts",
    "macadamia",
    "pesto",
)

NUT_NEGATION_TERMS: tuple[str, ...] = (
    "nut free",
    "nut-free",
    "no nuts",
)

DAIRY_TERMS: tuple[str, ...] = (
    "milk",
    "cream",
    "creamy",
    "butter",
    "buttery",
    "buttered",
    "ghee",
    "cheese",
    "paneer",
    "cottage cheese",
    "curd",
    "dahi",
    "yoghurt",
    "yogurt",
    "buttermilk",
    "chaas",
    "lassi",
    "khoya",
    "mawa",
    "malai",
    "mozzarella",
    "parmesan",
    "feta",
    "cheddar",
    "thayir",
    "makhani",
    "shahi",
)

DAIRY_NEGATION_TERMS: tuple[str, ...] = (
    "dairy free",
    "dairy-free",
    "no dairy",
    "vegan",
)

GLUTEN_TERMS: tuple[str, ...] = (
    "wheat",
    "atta",
    "maida",
    "refined flour",
    "flour",
    "semolina",
    "rava",
    "sooji",
    "suji",
    "bread",
    "bun",
    "buns",
    "pav",
    "pita",
    "naan",
    "roti",
    "paratha",
    "kulcha",
    "bhature",
    "bhatura",
    "puri",
    "puris",
    "golgappe",
    "pasta",
    "penne",
    "spaghetti",
    "noodle",
    "noodles",
    "hakka",
    "crouton",
    "croutons",
    "momo",
    "momos",
    "dumpling",
    "dumplings",
    "cake",
    "pastry",
    "sponge",
    "brownie",
    "batter",
    "soy sauce",
    "pizza",
    "crust",
    "burger",
    "sandwich",
    "shawarma",
)

GLUTEN_NEGATION_TERMS: tuple[str, ...] = (
    "gluten free",
    "gluten-free",
    "no gluten",
)


def _compile_terms(terms: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(rf"\b{re.escape(t)}\b", re.IGNORECASE) for t in terms)


NON_VEG_PATTERNS = _compile_terms(NON_VEG_TERMS)
EGG_PATTERNS = _compile_terms(EGG_TERMS)
EGG_NEG_PATTERNS = _compile_terms(EGG_NEGATION_TERMS)
NUT_PATTERNS = _compile_terms(NUT_TERMS)
NUT_NEG_PATTERNS = _compile_terms(NUT_NEGATION_TERMS)
DAIRY_PATTERNS = _compile_terms(DAIRY_TERMS)
DAIRY_NEG_PATTERNS = _compile_terms(DAIRY_NEGATION_TERMS)
GLUTEN_PATTERNS = _compile_terms(GLUTEN_TERMS)
GLUTEN_NEG_PATTERNS = _compile_terms(GLUTEN_NEGATION_TERMS)


def normalize_name(name: str) -> str:
    """Normalize a dish name for canonical lookup."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", name.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


CANONICAL_DISHES: dict[str, DishProfile] = {
    "idli sambar": DishProfile(diet="veg", nuts="no", dairy="no", gluten="no"),
    "medu vada": DishProfile(diet="veg", nuts="no", dairy="no", gluten="no"),
    "masala dosa": DishProfile(diet="veg", nuts="no", dairy="no", gluten="no"),
    "ghee roast dosa": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="no"),
    "rava dosa": DishProfile(diet="veg", nuts="no", dairy="no", gluten="yes"),
    "upma": DishProfile(
        diet="veg",
        nuts="yes",
        dairy="yes",
        gluten="yes",
        notes=("Semolina base with ghee and cashew tempering",),
    ),
    "rava upma": DishProfile(
        diet="veg",
        nuts="yes",
        dairy="yes",
        gluten="yes",
        notes=("Semolina base with ghee and cashew tempering",),
    ),
    "pongal": DishProfile(
        diet="veg",
        nuts="yes",
        dairy="yes",
        gluten="no",
        notes=("Traditional preparation includes ghee and cashews",),
    ),
    "ven pongal": DishProfile(
        diet="veg",
        nuts="yes",
        dairy="yes",
        gluten="no",
        notes=("Traditional preparation includes ghee and cashews",),
    ),
    "bisi bele bath": DishProfile(
        diet="veg",
        nuts="yes",
        dairy="yes",
        gluten="no",
        notes=("Traditional preparation includes ghee and cashews",),
    ),
    "curd rice": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="no"),
    "thayir sadam": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="no"),
    "dal tadka": DishProfile(
        diet="veg",
        nuts="no",
        dairy="yes",
        gluten="no",
        notes=("Restaurant dal tadka commonly uses ghee tempering",),
    ),
    "yellow dal fry": DishProfile(
        diet="veg",
        nuts="no",
        dairy="yes",
        gluten="no",
        notes=("Restaurant dal fry commonly uses ghee tempering",),
    ),
    "dal makhani": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="no"),
    "rajma chawal": DishProfile(diet="veg", nuts="no", dairy="no", gluten="no"),
    "jeera rice": DishProfile(
        diet="veg",
        nuts="no",
        dairy="yes",
        gluten="no",
        notes=("Tempered with ghee",),
    ),
    "palak paneer": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="no"),
    "paneer butter masala": DishProfile(
        diet="veg",
        nuts="yes",
        dairy="yes",
        gluten="no",
        notes=("Makhani gravy commonly uses cashew paste, butter, and cream",),
    ),
    "paneer makhani": DishProfile(
        diet="veg",
        nuts="yes",
        dairy="yes",
        gluten="no",
        notes=("Makhani gravy uses butter, cream, and cashew paste",),
    ),
    "shahi paneer": DishProfile(
        diet="veg",
        nuts="yes",
        dairy="yes",
        gluten="no",
        notes=("Shahi gravy commonly uses cashew/almond paste and cream",),
    ),
    "malai kofta": DishProfile(
        diet="veg",
        nuts="yes",
        dairy="yes",
        gluten=None,
        uncertain_fields=("gluten",),
        review_reason="Kofta dumplings may use maida/flour binding; confirm gluten status.",
    ),
    "navratan korma": DishProfile(
        diet="veg",
        nuts=None,
        dairy=None,
        gluten="no",
        uncertain_fields=("nuts", "dairy"),
        review_reason="Korma gravy typically contains cashews/almonds and cream/paneer, but description omits ingredients.",
    ),
    "veg biryani": DishProfile(
        diet="veg",
        nuts="yes",
        dairy="yes",
        gluten="no",
        notes=("Prepared with ghee and cashew garnish",),
    ),
    "subz biryani": DishProfile(
        diet="veg",
        nuts=None,
        dairy=None,
        gluten="no",
        uncertain_fields=("nuts", "dairy"),
        review_reason="Vegetable biryani may include ghee and cashews; description does not confirm.",
    ),
    "tandoori roti": DishProfile(diet="veg", nuts="no", dairy="no", gluten="yes"),
    "aloo paratha": DishProfile(
        diet="veg",
        nuts="no",
        dairy="yes",
        gluten="yes",
        notes=("Parathas are cooked/finished with ghee or butter",),
    ),
    "butter naan": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="yes"),
    "garlic naan": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="yes"),
    "chole bhature": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="yes"),
    "butter chicken": DishProfile(
        diet="non-veg",
        nuts="yes",
        dairy="yes",
        gluten="no",
        notes=("Makhani gravy commonly uses cashew paste, butter, and cream",),
    ),
    "murgh makhani": DishProfile(
        diet="non-veg",
        nuts="yes",
        dairy="yes",
        gluten="no",
        notes=("Makhani gravy commonly uses cashew paste, butter, and cream",),
    ),
    "chicken tikka": DishProfile(
        diet="non-veg",
        nuts="no",
        dairy="yes",
        gluten="no",
        notes=("Marinade uses hung curd/yoghurt and butter basting",),
    ),
    "kadai chicken": DishProfile(diet="non-veg", nuts="no", dairy="no", gluten="no"),
    "chicken biryani": DishProfile(diet="non-veg", nuts="no", dairy="yes", gluten="no"),
    "murgh dum biryani": DishProfile(diet="non-veg", nuts="no", dairy="yes", gluten="no"),
    "gosht rogan josh": DishProfile(diet="non-veg", nuts="no", dairy="yes", gluten="no"),
    "mutton rogan josh": DishProfile(diet="non-veg", nuts="no", dairy="yes", gluten="no"),
    "egg curry": DishProfile(diet="egg", nuts="no", dairy="no", gluten="no"),
    "anda curry": DishProfile(diet="egg", nuts="no", dairy="no", gluten="no"),
    "egg bhurji": DishProfile(diet="egg", nuts="no", dairy="yes", gluten="yes"),
    "anda bhurji": DishProfile(diet="egg", nuts="no", dairy="yes", gluten="yes"),
    "egg roll": DishProfile(diet="egg", nuts="no", dairy="yes", gluten="yes"),
    "anda roll": DishProfile(diet="egg", nuts="no", dairy="yes", gluten="yes"),
    "egg fried rice": DishProfile(diet="egg", nuts="no", dairy="no", gluten="yes"),
    "chicken xacuti": DishProfile(
        diet="non-veg",
        nuts="no",
        dairy="no",
        gluten="no",
        notes=("Contains coconut; excluded from tree-nut/peanut flag",),
    ),
    "meen curry": DishProfile(
        diet="non-veg",
        nuts="no",
        dairy="no",
        gluten="no",
        notes=("May contain coconut milk; excluded from tree-nut/peanut flag",),
    ),
    "fish curry": DishProfile(diet="non-veg", nuts="no", dairy="no", gluten="no"),
    "jhinga fry": DishProfile(diet="non-veg", nuts="no", dairy="no", gluten="no"),
    "prawn fry": DishProfile(diet="non-veg", nuts="no", dairy="no", gluten="no"),
    "rava fried fish": DishProfile(diet="non-veg", nuts="no", dairy="no", gluten="yes"),
    "fish rava fry": DishProfile(diet="non-veg", nuts="no", dairy="no", gluten="yes"),
    "veg hakka noodles": DishProfile(diet="veg", nuts="no", dairy="no", gluten="yes"),
    "veg momos": DishProfile(diet="veg", nuts="no", dairy="no", gluten="yes"),
    "chicken momos": DishProfile(diet="non-veg", nuts="no", dairy="no", gluten="yes"),
    "chilli paneer": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="yes"),
    "chicken manchurian": DishProfile(diet="non-veg", nuts="no", dairy="no", gluten="yes"),
    "kung pao chicken": DishProfile(diet="non-veg", nuts="yes", dairy="no", gluten="yes"),
    "kanda poha": DishProfile(
        diet="veg",
        nuts="yes",
        dairy="no",
        gluten="no",
        notes=("Poha preparation includes peanuts",),
    ),
    "poha": DishProfile(
        diet="veg",
        nuts="yes",
        dairy="no",
        gluten="no",
        notes=("Poha preparation includes peanuts",),
    ),
    "pav bhaji": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="yes"),
    "vada pav": DishProfile(diet="veg", nuts="no", dairy="no", gluten="yes"),
    "keema pav": DishProfile(diet="non-veg", nuts="no", dairy="yes", gluten="yes"),
    "dahi puri": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="yes"),
    "pani puri": DishProfile(diet="veg", nuts="no", dairy="no", gluten="yes"),
    "golgappe": DishProfile(diet="veg", nuts="no", dairy="no", gluten="yes"),
    "paneer tikka roll": DishProfile(
        diet=None,
        nuts="no",
        dairy="yes",
        gluten="yes",
        uncertain_fields=("diet",),
        review_reason="Mint mayo in roll may contain egg unless verified eggless.",
    ),
    "chicken shawarma": DishProfile(
        diet="non-veg",
        nuts="no",
        dairy=None,
        gluten="yes",
        uncertain_fields=("dairy",),
        review_reason="Garlic sauce/roll dressing dairy status is unverified.",
    ),
    "masala chaas": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="no"),
    "mango lassi": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="no"),
    "badam milk": DishProfile(diet="veg", nuts="yes", dairy="yes", gluten="no"),
    "fresh lime soda": DishProfile(diet="veg", nuts="no", dairy="no", gluten="no"),
    "greek salad": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="no"),
    "chicken caesar salad": DishProfile(diet="non-veg", nuts="no", dairy="yes", gluten="yes"),
    "hummus with pita": DishProfile(diet="veg", nuts="no", dairy="no", gluten="yes"),
    "margherita pizza": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="yes"),
    "alfredo pasta": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="yes"),
    "pesto pasta": DishProfile(diet="veg", nuts="yes", dairy="yes", gluten="yes"),
    "garlic bread": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="yes"),
    "french fries": DishProfile(diet="veg", nuts="no", dairy="no", gluten="no"),
    "veg club sandwich": DishProfile(
        diet=None,
        nuts="no",
        dairy="yes",
        gluten="yes",
        uncertain_fields=("diet",),
        review_reason="Mayonnaise in sandwich may contain egg unless verified eggless.",
    ),
    "veg burger": DishProfile(
        diet=None,
        nuts="no",
        dairy="yes",
        gluten="yes",
        uncertain_fields=("diet",),
        review_reason="Mayo in burger may contain egg unless verified eggless.",
    ),
    "coleslaw": DishProfile(
        diet=None,
        nuts="no",
        dairy=None,
        gluten="no",
        uncertain_fields=("diet", "dairy"),
        review_reason="Creamy slaw dressing could use egg mayonnaise or dairy cream.",
    ),
    "cream of mushroom soup": DishProfile(
        diet="veg",
        nuts="no",
        dairy="yes",
        gluten=None,
        uncertain_fields=("gluten",),
        review_reason="Creamy soup may be thickened with wheat flour/roux.",
    ),
    "eggless chocolate cake": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="yes"),
    "chocolate cake": DishProfile(
        diet=None,
        nuts="no",
        dairy="yes",
        gluten="yes",
        uncertain_fields=("diet",),
        review_reason="Cake does not specify whether it is eggless or contains egg.",
    ),
    "chocolate truffle cake": DishProfile(
        diet=None,
        nuts="no",
        dairy="yes",
        gluten="yes",
        uncertain_fields=("diet",),
        review_reason="Cake does not specify whether it is eggless or contains egg.",
    ),
    "red velvet pastry": DishProfile(
        diet=None,
        nuts="no",
        dairy="yes",
        gluten="yes",
        uncertain_fields=("diet",),
        review_reason="Pastry does not specify whether it is eggless or contains egg.",
    ),
    "walnut brownie": DishProfile(
        diet=None,
        nuts="yes",
        dairy="yes",
        gluten="yes",
        uncertain_fields=("diet",),
        review_reason="Brownie does not specify whether it is eggless or contains egg.",
    ),
    "gulab jamun": DishProfile(diet="veg", nuts="no", dairy="yes", gluten="yes"),
    "kaju katli": DishProfile(diet="veg", nuts="yes", dairy="no", gluten="no"),
    "gajar halwa": DishProfile(diet="veg", nuts="yes", dairy="yes", gluten="no"),
    "gajar ka halwa": DishProfile(diet="veg", nuts="yes", dairy="yes", gluten="no"),
    "rice kheer": DishProfile(diet="veg", nuts="yes", dairy="yes", gluten="no"),
    "chawal ki kheer": DishProfile(diet="veg", nuts="yes", dairy="yes", gluten="no"),
    "vegan kheer": DishProfile(
        diet="veg",
        nuts=None,
        dairy="no",
        gluten="no",
        uncertain_fields=("nuts",),
        review_reason="Dairy-free kheer may use almond milk or nut garnish (almonds/cashews).",
    ),
    "rasmalai": DishProfile(
        diet="veg",
        nuts=None,
        dairy="yes",
        gluten="no",
        uncertain_fields=("nuts",),
        review_reason="Rasmalai is frequently garnished with pistachios or almonds.",
    ),
}
