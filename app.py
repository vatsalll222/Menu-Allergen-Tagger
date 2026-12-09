"""Streamlit frontend for the Menu Allergen Tagger service."""

from __future__ import annotations

import csv
import io
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.cli import load_menu_csv
from src.engine import MenuAllergenTagger
from src.models import BatchSummary, DishInput, TagPrediction

DEFAULT_MENU_PATH = Path(__file__).resolve().parent / "menu.csv"

st.set_page_config(
    page_title="Menu Allergen Tagger",
    page_icon="🍽️",
    layout="wide",
)


def build_tagger(use_llm: bool, api_key: str, threshold: float) -> MenuAllergenTagger:
    """Instantiate a MenuAllergenTagger with optional session API key."""
    if api_key.strip():
        os.environ["GEMINI_API_KEY"] = api_key.strip()
    return MenuAllergenTagger(use_llm=use_llm, confidence_threshold=threshold)


def predictions_to_dataframe(
    dishes: list[DishInput],
    results: list[TagPrediction],
    overrides: dict[str, dict[str, str]] | None = None,
) -> pd.DataFrame:
    """Combine DishInput and TagPrediction records into a display DataFrame."""
    overrides = overrides or {}
    dish_map = {d.id: d for d in dishes}
    rows: list[dict[str, object]] = []
    for res in results:
        src = dish_map.get(res.id)
        ov = overrides.get(res.id)
        if ov:
            diet = ov["diet"]
            nuts = ov["nuts"]
            dairy = ov["dairy"]
            gluten = ov["gluten"]
            needs_review = "no"
            status = "human_verified"
        else:
            diet = res.diet or ""
            nuts = res.nuts or ""
            dairy = res.dairy or ""
            gluten = res.gluten or ""
            needs_review = res.needs_review
            status = "needs_review" if res.needs_review == "yes" else "auto_tagged"

        rows.append(
            {
                "id": res.id,
                "restaurant": res.restaurant,
                "dish_name": res.dish_name,
                "description": src.description if src else "",
                "price": src.price if src else None,
                "diet": diet,
                "nuts": nuts,
                "dairy": dairy,
                "gluten": gluten,
                "needs_review": needs_review,
                "status": status,
                "confidence": round(res.confidence, 2),
                "source": res.source,
                "uncertain_fields": ", ".join(res.uncertain_fields),
                "review_reason": res.review_reason,
                "notes": "; ".join(res.notes),
            }
        )
    return pd.DataFrame(rows)


def to_tags_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export the strict tags.csv schema (empty labels when needs_review == 'yes')."""
    buf = io.StringIO()
    fieldnames = ["id", "diet", "nuts", "dairy", "gluten", "needs_review"]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for _, row in df.iterrows():
        if row["needs_review"] == "yes":
            writer.writerow(
                {
                    "id": row["id"],
                    "diet": "",
                    "nuts": "",
                    "dairy": "",
                    "gluten": "",
                    "needs_review": "yes",
                }
            )
        else:
            writer.writerow(
                {
                    "id": row["id"],
                    "diet": row["diet"],
                    "nuts": row["nuts"],
                    "dairy": row["dairy"],
                    "gluten": row["gluten"],
                    "needs_review": "no",
                }
            )
    return buf.getvalue().encode("utf-8")


def render_summary_kpis(summary: BatchSummary) -> None:
    """Render top-level metrics for a tagged batch."""
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Dishes", summary.total_dishes)
    c2.metric("Auto-Tagged", f"{summary.auto_tagged_count} ({summary.auto_tagged_pct:.1f}%)")
    c3.metric("Human Review", f"{summary.needs_review_count} ({summary.needs_review_pct:.1f}%)")
    c4.metric("Nuts Flagged", summary.allergen_yes_counts.get("nuts", 0))
    c5.metric("Dairy / Gluten", f"{summary.allergen_yes_counts.get('dairy', 0)} / {summary.allergen_yes_counts.get('gluten', 0)}")


def main() -> None:
    st.title("Menu Allergen Tagger")
    st.caption(
        "Safety-first diet & allergen tagging service — missing an allergen is worse than "
        "flagging one too many, and uncertain dishes route to human review."
    )

    if "human_overrides" not in st.session_state:
        st.session_state["human_overrides"] = {}

    with st.sidebar:
        st.header("Engine Settings")
        env_key_present = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        use_llm = st.checkbox(
            "Enable Gemini LLM for unseen dishes",
            value=env_key_present,
            help="Uses google-genai (gemini-2.5-flash) for dishes not in the culinary KB.",
        )
        api_key_input = st.text_input(
            "Gemini API Key (optional)",
            type="password",
            placeholder="Uses GEMINI_API_KEY env var if set",
        )
        threshold = st.slider(
            "Confidence threshold for auto-tag",
            min_value=0.50,
            max_value=0.99,
            value=0.85,
            step=0.01,
        )
        tagger = build_tagger(use_llm=use_llm, api_key=api_key_input, threshold=threshold)
        st.info(f"Active engine: `{'hybrid_llm' if tagger.use_llm else 'offline_rules_kb'}`")

    dishes = load_menu_csv(DEFAULT_MENU_PATH)
    batch = tagger.tag_batch(dishes)
    overrides: dict[str, dict[str, str]] = st.session_state["human_overrides"]
    df = predictions_to_dataframe(dishes, batch.results, overrides=overrides)

    tab_explore, tab_review, tab_single, tab_upload = st.tabs(
        [
            "Menu Explorer & Report",
            f"Human Review Queue ({int((df['needs_review'] == 'yes').sum())})",
            "Single Dish Tester",
            "Batch CSV Upload",
        ]
    )

    # --- Tab 1: Explorer & Summary Report ---
    with tab_explore:
        render_summary_kpis(batch.summary)

        col_chart1, col_chart2, col_chart3 = st.columns(3)
        with col_chart1:
            st.subheader("Diet Breakdown (Auto-Tagged)")
            diet_df = pd.DataFrame(
                {"Count": list(batch.summary.diet_counts.values())},
                index=list(batch.summary.diet_counts.keys()),
            )
            st.bar_chart(diet_df)

        with col_chart2:
            st.subheader("Allergens Flagged = Yes")
            alg_df = pd.DataFrame(
                {"Count": list(batch.summary.allergen_yes_counts.values())},
                index=list(batch.summary.allergen_yes_counts.keys()),
            )
            st.bar_chart(alg_df)

        with col_chart3:
            st.subheader("Review Items by Restaurant")
            if batch.summary.restaurant_review_counts:
                rest_df = pd.DataFrame(
                    {"Count": list(batch.summary.restaurant_review_counts.values())},
                    index=list(batch.summary.restaurant_review_counts.keys()),
                )
                st.bar_chart(rest_df)

        st.divider()
        st.subheader("Customer Filter & Menu Table")

        f1, f2, f3, f4, f5 = st.columns(5)
        with f1:
            search_q = st.text_input("Search dish / description", "")
        with f2:
            restaurants = ["All"] + sorted(df["restaurant"].unique().tolist())
            sel_rest = st.selectbox("Restaurant", restaurants)
        with f3:
            sel_diet = st.selectbox("Diet filter", ["All", "veg", "egg", "non-veg"])
        with f4:
            exclude_allergens = st.multiselect("Exclude allergens (safe filter)", ["nuts", "dairy", "gluten"])
        with f5:
            sel_review = st.selectbox("Review status", ["All", "auto_tagged / verified", "needs_review"])

        filtered = df.copy()
        if search_q.strip():
            q = search_q.strip().lower()
            filtered = filtered[
                filtered["dish_name"].str.lower().str.contains(q, na=False)
                | filtered["description"].str.lower().str.contains(q, na=False)
            ]
        if sel_rest != "All":
            filtered = filtered[filtered["restaurant"] == sel_rest]
        if sel_diet != "All":
            # Safety rule: hide unverified dishes when a customer filters by diet
            filtered = filtered[(filtered["needs_review"] == "no") & (filtered["diet"] == sel_diet)]
        for alg in exclude_allergens:
            # Safety rule: exclude dishes with allergen='yes' OR unverified dishes
            filtered = filtered[(filtered["needs_review"] == "no") & (filtered[alg] == "no")]
        if sel_review == "auto_tagged / verified":
            filtered = filtered[filtered["needs_review"] == "no"]
        elif sel_review == "needs_review":
            filtered = filtered[filtered["needs_review"] == "yes"]

        st.caption(f"Showing {len(filtered)} of {len(df)} dishes")
        st.dataframe(
            filtered[
                [
                    "id",
                    "restaurant",
                    "dish_name",
                    "description",
                    "diet",
                    "nuts",
                    "dairy",
                    "gluten",
                    "needs_review",
                    "status",
                    "review_reason",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            label="Download tags.csv (with any human verifications)",
            data=to_tags_csv_bytes(df),
            file_name="tags.csv",
            mime="text/csv",
        )

    # --- Tab 2: Human-in-the-Loop Review Queue ---
    with tab_review:
        st.subheader("Human-in-the-Loop Review Queue")
        st.write(
            "Dishes below were held back from customer-facing filters because key ingredients "
            "are missing or ambiguous. Verify and approve them to update the exportable `tags.csv`."
        )

        pending_rows = df[df["needs_review"] == "yes"]
        if pending_rows.empty:
            st.success("All items in the review queue have been verified!")
        else:
            options = [
                f"{r['id']} | {r['restaurant']} — {r['dish_name']}"
                for _, r in pending_rows.iterrows()
            ]
            selected_label = st.selectbox("Select dish to review", options)
            selected_id = selected_label.split(" | ")[0]
            row = pending_rows[pending_rows["id"] == selected_id].iloc[0]
            raw_pred = next(r for r in batch.results if r.id == selected_id)

            st.markdown(f"**Dish:** `{row['dish_name']}` ({row['restaurant']})")
            st.markdown(f"**Description:** {row['description'] or '*(empty)*'}")
            st.warning(f"**Review Reason:** {row['review_reason']}  \n**Uncertain fields:** `{row['uncertain_fields']}`")

            with st.form(key=f"review_form_{selected_id}"):
                c_a, c_b, c_c, c_d = st.columns(4)
                diet_opts = ["veg", "egg", "non-veg"]
                yn_opts = ["no", "yes"]

                def _idx(opts: list[str], val: str | None) -> int:
                    return opts.index(val) if val in opts else 0

                with c_a:
                    v_diet = st.selectbox("Diet", diet_opts, index=_idx(diet_opts, raw_pred.diet))
                with c_b:
                    v_nuts = st.selectbox("Nuts", yn_opts, index=_idx(yn_opts, raw_pred.nuts or "yes"))
                with c_c:
                    v_dairy = st.selectbox("Dairy", yn_opts, index=_idx(yn_opts, raw_pred.dairy or "yes"))
                with c_d:
                    v_gluten = st.selectbox("Gluten", yn_opts, index=_idx(yn_opts, raw_pred.gluten or "yes"))

                if st.form_submit_button("Approve & Mark Verified"):
                    st.session_state["human_overrides"][selected_id] = {
                        "diet": v_diet,
                        "nuts": v_nuts,
                        "dairy": v_dairy,
                        "gluten": v_gluten,
                    }
                    st.rerun()

        if overrides:
            st.success(f"{len(overrides)} dish(es) verified in this session.")
            if st.button("Clear session verifications"):
                st.session_state["human_overrides"] = {}
                st.rerun()

        st.dataframe(
            pending_rows[["id", "restaurant", "dish_name", "description", "uncertain_fields", "review_reason"]],
            use_container_width=True,
            hide_index=True,
        )

    # --- Tab 3: Single Dish Tester ---
    with tab_single:
        st.subheader("Test Any Single Dish")
        preset_col1, preset_col2, preset_col3, preset_col4 = st.columns(4)
        preset = None
        if preset_col1.button("Upma (short desc)"):
            preset = ("Udupi Corner", "Upma", "South Indian breakfast.")
        if preset_col2.button("Chef's Special Curry"):
            preset = ("Punjab Grill House", "Chef's Special Curry", "")
        if preset_col3.button("Eggless Chocolate Cake"):
            preset = ("The Bake House", "Eggless Chocolate Cake", "Chocolate cake, no egg.")
        if preset_col4.button("Almond Croissant (unseen)"):
            preset = ("Cafe Paris", "Almond Croissant", "Flaky butter pastry topped with sliced almonds.")

        default_rest, default_name, default_desc = preset or ("", "", "")
        with st.form("single_dish_form"):
            in_rest = st.text_input("Restaurant", value=default_rest)
            in_name = st.text_input("Dish Name", value=default_name, placeholder="e.g. Murgh Dum Biryani")
            in_desc = st.text_area("Description", value=default_desc, placeholder="Optional menu description")
            submitted = st.form_submit_button("Tag Dish")

        if submitted or preset is not None:
            if not in_name.strip():
                st.error("Please enter a dish name.")
            else:
                res = tagger.tag_dish(
                    DishInput(
                        id="TEST-001",
                        restaurant=in_rest.strip(),
                        dish_name=in_name.strip(),
                        description=in_desc.strip(),
                    )
                )
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Diet", res.diet or "uncertain")
                m2.metric("Nuts", res.nuts or "uncertain")
                m3.metric("Dairy", res.dairy or "uncertain")
                m4.metric("Gluten", res.gluten or "uncertain")
                m5.metric("Needs Review", res.needs_review.upper())

                st.write(f"**Source:** `{res.source}` | **Confidence:** `{res.confidence:.2f}`")
                if res.review_reason:
                    st.warning(f"**Review Reason:** {res.review_reason}")
                if res.notes:
                    st.info(f"**Notes:** {'; '.join(res.notes)}")

    # --- Tab 4: Batch CSV Upload ---
    with tab_upload:
        st.subheader("Upload Custom Menu CSV")
        st.write("Expected columns: `id, restaurant, dish_name, description, price`")
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded is not None:
            raw_text = uploaded.getvalue().decode("utf-8")
            reader = csv.DictReader(io.StringIO(raw_text))
            up_dishes: list[DishInput] = []
            for idx, row in enumerate(reader, start=1):
                raw_price = (row.get("price") or "").strip()
                up_dishes.append(
                    DishInput(
                        id=(row.get("id") or f"ROW-{idx}").strip(),
                        restaurant=(row.get("restaurant") or "").strip(),
                        dish_name=(row.get("dish_name") or "").strip(),
                        description=(row.get("description") or "").strip(),
                        price=float(raw_price) if raw_price else None,
                    )
                )
            up_batch = tagger.tag_batch(up_dishes)
            render_summary_kpis(up_batch.summary)
            up_df = predictions_to_dataframe(up_dishes, up_batch.results)
            st.dataframe(up_df, use_container_width=True, hide_index=True)
            st.download_button(
                label="Download Uploaded Batch tags.csv",
                data=to_tags_csv_bytes(up_df),
                file_name="tags.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
