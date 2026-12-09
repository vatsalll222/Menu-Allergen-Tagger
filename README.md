# Menu Allergen Tagger

Safety-first diet (`veg`, `egg`, `non-veg`) and allergen (`nuts`, `dairy`, `gluten`) tagging service for restaurant menus, with conservative uncertainty routing to a human review queue.

## Architecture

The tagging pipeline (`src/engine.py`) processes each dish through four stages:

1. **Opaque Dish Guard**: Immediately flags daily-changing or uninformative items (`Chef's Special Curry`, `Today's Soup`, `Grandma's Recipe`, `Combo Meal 3`, `Thali of the Day`, etc.) with `needs_review = "yes"`.
2. **Deterministic Lexicon & Negation Extractor (`src/knowledge.py`)**: Extracts explicit English and Hindi/regional ingredient signals (`murgh`, `gosht`, `keema`, `jhinga`, `meen`, `anda`, `kaju`, `badam`, `rava`, `chaas`, `thayir`, `ghee`, `khoya`) while respecting negations (`eggless`, `no egg`, `dairy free`, `vegan`).
3. **Canonical Culinary KB + Optional Gemini LLM Fallback**:
   - Known dishes resolve against a curated Indian & cafe culinary knowledge base so hidden allergens (e.g., cashews in `Upma`, `Pongal`, `Bisi Bele Bath`, `Paneer Makhani`; peanuts in `Kanda Poha`; pine nuts in `Pesto Pasta`) are caught even when descriptions are short or empty.
   - Unseen dishes automatically invoke Gemini (`gemini-2.5-flash` via `google-genai` structured JSON output) when `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) is set; otherwise, they route conservatively to human review.
4. **Safety Floor & Uncertainty Gate**: Explicit allergen/meat signals can never be overridden downward, and dishes with unverified ambiguity (e.g., cakes/pastries without an explicit `eggless` or `egg` label, `mayonnaise` on `Veg` sandwiches/burgers/rolls, or unstated nut garnishes on `Vegan Kheer` / `Rasmalai`) are routed to `needs_review = "yes"`.

### Allergen Policy Decisions
- **Safe `tags.csv` isolation**: When `needs_review == "yes"`, `diet`, `nuts`, `dairy`, and `gluten` are left empty in `tags.csv` so unverified guesses never leak into customer-facing filters. Preliminary predictions, uncertain fields, and reasons are written to `review_queue.csv` to accelerate human review.
- **Coconut**: Tracked in `notes` and excluded from the `nuts` (tree nut/peanut) flag (e.g., `Chicken Xacuti`, `Meen Curry`).
- **Soy sauce**: Treated as `gluten = "yes"` because traditionally brewed soy sauce contains wheat.

---

## Quickstart

```bash
pip install -r requirements.txt
```

### 1. Run Batch Tagging on `menu.csv`

```bash
python -m src.cli --input menu.csv --output tags.csv --review-output review_queue.csv --report-output report.json
```

Optional: set `GEMINI_API_KEY` to enable Gemini LLM classification for unseen dishes, or pass `--no-llm` to force offline mode.

### 2. Run the Streamlit Frontend

```bash
streamlit run app.py
```

Includes four tabs: **Menu Explorer & Report** (customer-safe allergen filters + `tags.csv` export), **Human Review Queue** (approve/verify uncertain dishes in-app), **Single Dish Tester**, and **Batch CSV Upload**.

### 3. Run the FastAPI Service

```bash
uvicorn src.api:app --reload --port 8000
```

Endpoints:
- `GET /health` — service status and active mode (`offline_rules_kb` or Gemini model)
- `POST /tag` — tag a single `DishInput` JSON payload
- `POST /tag/batch` — tag a list of dishes and return `summary` + `results`

### 4. Run Tests

```bash
pytest -v
```

---

## Results on `menu.csv` (300 Dishes)

Generated in `tags.csv`, `review_queue.csv`, and `report.json`:

- **Total dishes processed**: 300
- **Auto-tagged (high confidence)**: 250 (`83.33%`)
  - Diet breakdown: `veg`: 175 | `egg`: 16 | `non-veg`: 59
  - Allergens flagged `yes`: `nuts`: 59 | `dairy`: 153 | `gluten`: 110
- **Sent to human review (`needs_review = yes`)**: 50 (`16.67%`)
  - 12 opaque/seasonal specials (`Chef's Special Curry`, `Today's Soup`, etc.)
  - 11 unmarked cakes/pastries/coleslaw (egg vs. eggless unverified)
  - 15 mayo/garlic-sauce dishes (`Veg Club Sandwich`, `Veg Burger`, `Paneer Tikka Roll`, `Chicken Shawarma`)
  - 12 dishes with unstated nut/roux additions (`Vegan Kheer`, `Rasmalai`, `Malai Kofta`, `Navratan Korma`, `Subz Biryani`, `Cream of Mushroom Soup`)

---

## Design Note: Running at 50,000 New Dishes/Week & Ensuring Trustworthiness

* **Tiered Deduplication & Async Batch Routing**: At 50,000 dishes/week (~5 dishes/min average, bursty during restaurant onboarding), normalize `(restaurant_id, dish_name, description)` and hash-cache exact matches so repeat dishes across branches resolve in `<5 ms` via deterministic rules/KB; only unseen/ambiguous dishes enter an async worker queue (e.g., Celery/Cloud Tasks) calling a lightweight structured-output LLM in micro-batches, keeping LLM spend under a few dollars/week and p99 latency predictable.
* **Asymmetric Safety Floor & Strict Fail-Closed Filtering**: Never expose a customer-facing `"nut-free"` / `"veg"` filter badge unless `needs_review == "no"`; enforce a deterministic post-LLM safety floor so explicit keywords (e.g., `kaju`, `badam`, `murgh`, `rava`, `soy sauce`) cannot be flipped to `"no"` by model hallucinations, and route any prediction with calibrated confidence `< 0.85` or conflicting signals to human review.
* **Risk-Ranked Human-in-the-Loop (HITL) Queue**: Route the ~15–20% uncertain items into a prioritized review queue ordered by dish impression volume and allergy severity (`nuts` / `non-veg` before `gluten`), displaying the model's pre-filled guesses and `review_reason` so reviewers verify in seconds—and feeding verified labels back into the restaurant-scoped override cache and KB.
* **Restaurant-Level Dish Verification**: Most ambiguity stems from kitchen-specific practices (eggless vs. egg mayo, cashew thickeners in gravies, ghee vs. oil tempering). Capture a one-time kitchen profile during restaurant onboarding (e.g., *"All mayo/cakes are eggless"* or *"Makhani gravies use cashew paste"*) to safely unlock auto-tagging across an entire restaurant's menu.
* **Golden Evaluation Suite & Continuous Recall Auditing**: Maintain a versioned, dietitian-audited golden set (1,000+ dishes weighted heavily toward regional/Hindi names, negations, and hidden nuts) that gates every prompt, KB, or threshold deploy in CI—measuring **allergen recall (target >= 99.5% on nuts/non-veg)** separately from overall accuracy, plus weekly random stratified audits of auto-tagged production dishes.
* **Menu-Mutation Re-Tagging & Full Audit Lineage**: Trigger automatic re-tagging whenever a merchant edits a dish name, description, or price, and store `(tag_version, model_version, source, confidence, reviewer_id, timestamp)` on every tag row so customer allergy incidents can be traced immediately and stale/unverified tags are quarantined automatically.
