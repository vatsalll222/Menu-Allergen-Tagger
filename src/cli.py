"""CLI batch runner for the Menu Allergen Tagger."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.engine import MenuAllergenTagger
from src.models import BatchSummary, DishInput, TagPrediction


def load_menu_csv(path: Path) -> list[DishInput]:
    """Load dishes from a UTF-8 CSV file."""
    dishes: list[DishInput] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_price = (row.get("price") or "").strip()
            dishes.append(
                DishInput(
                    id=row["id"].strip(),
                    restaurant=(row.get("restaurant") or "").strip(),
                    dish_name=(row.get("dish_name") or "").strip(),
                    description=(row.get("description") or "").strip(),
                    price=float(raw_price) if raw_price else None,
                )
            )
    return dishes


def write_tags_csv(path: Path, results: list[TagPrediction]) -> None:
    """Write the required tags.csv output file."""
    fieldnames = ["id", "diet", "nuts", "dairy", "gluten", "needs_review"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in results:
            writer.writerow(item.to_tags_csv_row())


def write_review_queue_csv(
    path: Path,
    dishes: list[DishInput],
    results: list[TagPrediction],
) -> None:
    """Write a dedicated human-review queue with preliminary guesses and reasons."""
    dish_map = {d.id: d for d in dishes}
    fieldnames = [
        "id",
        "restaurant",
        "dish_name",
        "description",
        "price",
        "preliminary_diet",
        "preliminary_nuts",
        "preliminary_dairy",
        "preliminary_gluten",
        "uncertain_fields",
        "review_reason",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for res in results:
            if res.needs_review != "yes":
                continue
            src = dish_map[res.id]
            writer.writerow(
                {
                    "id": res.id,
                    "restaurant": src.restaurant,
                    "dish_name": src.dish_name,
                    "description": src.description,
                    "price": "" if src.price is None else int(src.price) if src.price.is_integer() else src.price,
                    "preliminary_diet": res.diet or "",
                    "preliminary_nuts": res.nuts or "",
                    "preliminary_dairy": res.dairy or "",
                    "preliminary_gluten": res.gluten or "",
                    "uncertain_fields": ",".join(res.uncertain_fields),
                    "review_reason": res.review_reason,
                }
            )


def format_report(summary: BatchSummary) -> str:
    """Render a concise human-readable report of tagging results."""
    lines = [
        "=== Menu Allergen Tagger Report ===",
        f"Total dishes processed : {summary.total_dishes}",
        f"Auto-tagged (confident): {summary.auto_tagged_count} ({summary.auto_tagged_pct:.1f}%)",
        f"Sent to human review   : {summary.needs_review_count} ({summary.needs_review_pct:.1f}%)",
        "",
        "Diet breakdown (auto-tagged):",
        f"  veg     : {summary.diet_counts.get('veg', 0)}",
        f"  egg     : {summary.diet_counts.get('egg', 0)}",
        f"  non-veg : {summary.diet_counts.get('non-veg', 0)}",
        "",
        "Allergens flagged = yes (auto-tagged):",
        f"  nuts    : {summary.allergen_yes_counts.get('nuts', 0)}",
        f"  dairy   : {summary.allergen_yes_counts.get('dairy', 0)}",
        f"  gluten  : {summary.allergen_yes_counts.get('gluten', 0)}",
        "",
        "Human review items by restaurant:",
    ]
    for restaurant, count in summary.restaurant_review_counts.items():
        lines.append(f"  {restaurant}: {count}")
    lines.append("")
    lines.append("Top review reasons:")
    for reason, count in summary.review_reasons_top.items():
        lines.append(f"  [{count}x] {reason}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tag menu dishes for diet and allergens.")
    parser.add_argument("--input", type=Path, default=Path("menu.csv"), help="Input menu CSV path")
    parser.add_argument("--output", type=Path, default=Path("tags.csv"), help="Output tags CSV path")
    parser.add_argument(
        "--review-output",
        type=Path,
        default=Path("review_queue.csv"),
        help="Output human review queue CSV path",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("report.json"),
        help="Output JSON summary report path",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable Gemini LLM fallback even if GEMINI_API_KEY is set",
    )
    args = parser.parse_args()

    dishes = load_menu_csv(args.input)
    tagger = MenuAllergenTagger(use_llm=not args.no_llm)
    batch = tagger.tag_batch(dishes)

    write_tags_csv(args.output, batch.results)
    write_review_queue_csv(args.review_output, dishes, batch.results)
    args.report_output.write_text(
        json.dumps(batch.summary.model_dump(), indent=2),
        encoding="utf-8",
    )

    print(format_report(batch.summary))


if __name__ == "__main__":
    main()
