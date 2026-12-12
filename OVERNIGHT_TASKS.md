# Overnight Tasks for Local Offline AI (`overnight-ai` branch)

You are working offline on **Grocery Saver** (`/Users/joeyp/.gemini/antigravity/scratch/grocery-saver`).
You have **no internet access**. Everything you need is already cached locally on disk (`state/grocery_saver.duckdb`, `data/fixtures/`, and `.venv/`).

## Hard Guardrails (Read First)
1. **Work only on branch `overnight-ai`** — never force-push or rewrite `main`.
2. **Do NOT modify `pyproject.toml` dependencies** or run `pip install` — you are offline; use only Python 3.11+ stdlib and already-installed packages (`pydantic`, `duckdb`, `pyyaml`, `beautifulsoup4`, `httpx`, `pytest`).
3. **Do NOT invent store addresses, postal codes, `store_id`s, or live scraper URLs.** Keep all verified Laval branches in `config.yaml` intact.
4. **Preserve core domain invariants:**
   - Verified Laval branch filter (`local_laval == True` and `verified_laval == True`) + offer active on `shopping_date` required to win rankings.
   - Outside-Laval / unverified banners (`Bonanza`, `T&T Supermarket`, `Fruiterie 440 Terrebonne`, etc.) stay flagged in `outside_laval_or_unverified`.
   - `costco_member` defaults to `false` in `config.yaml` (watchlist only when `false`; stale baselines marked as estimates when `true`).
   - Discount-only ads (`"Save $4"`, `"Économisez 4$"`, `"4$ de rabais"`) must keep `checkout_price_unknown = True` and never be priced at `$4.00`.
   - Show both **lowest unit price** and **lowest actual checkout cost** (`item_comparisons`), keep `"No prices retrieved"` when `eligible_offer_count == 0`, and preserve the `$10.00` (`1000` cents) minimum savings threshold for recommending a two-store split.
5. **Testing discipline:**
   - Do NOT open live TCP/loopback sockets inside `pytest`; test Web UI routes via `ui.server.dispatch_get` and `ui.server.dispatch_post`.
   - After **each** task below, run:
     ```bash
     .venv/bin/pytest -v && .venv/bin/python main.py demo
     ```
   - Only create a small, atomic `git commit` when **all** tests pass with zero failures.

---

## Task 1 — Audit Cached Live Offers & Improve Bilingual Normalizer Yield (`core/normalizer.py`, `data/nutrients.csv`)
Inspect `observations` in `state/grocery_saver.duckdb` where `excluded_non_food = FALSE` and `review_required = TRUE`.
- Identify high-frequency false-negative rejections across Laval grocery banners:
  - Bilingual `"FR | EN"` titles (e.g., `"BEURRE SELECTION | SELECTION BUTTER"`).
  - Cut/state synonyms (e.g., `"filets de poitrine de poulet"` is boneless skinless chicken breast).
  - Package weights/volumes present in `raw_payload_json` or `offer_conditions` when omitted from `raw_name`.
  - Common staple foods missing from `map_canonical_ingredient` / `data/nutrients.csv` (e.g., cheddar vs mozzarella vs feta, plain vs Greek yogurt, common produce/meats).
- Keep all non-food, pet, pharmacy, processed/breaded/marinated meat, and ambiguous BOGO (`2e à 50%`) exclusions strict.
- Add focused unit tests in `tests/test_normalizer.py` and record before/after `norm_ok` counts in your commit message.

## Task 2 — UI Settings, Receipt Price Entry & Copyable Shopping List (`ui/server.py`, `ui/index.html`)
Add a **Settings & Receipt Prices** tab to `ui/index.html` backed by clean JSON endpoints in `ui/server.py`:
- **Settings (`GET/POST /api/settings`):** Toggle `costco_member`, `pc_optimum`, `moi`, and `cad_budget`, saving overrides to `config.local.yaml` (so `config.yaml` stays clean in git).
- **Receipt / Shelf Baselines (`GET/POST/DELETE /api/baselines`):** Add or remove dated receipt/shelf rows in `data/fruiterie_baselines.csv` (branch dropdown from `cfg.enabled_branches()`, product name, package/unit like `2 kg` or `$/lb`, CAD price, date, notes) and display a freshness badge (`Fresh` vs `Estimate >30d`).
- **Copy Shopping List button:** One-click copy to clipboard (plain-text / Markdown checklist grouped by store) on the Recommended Shopping List card.
- Add endpoint tests in `tests/test_ui.py` using `tmp_path` so real `config.local.yaml` and `data/fruiterie_baselines.csv` are never mutated during tests.

## Task 3 — Browseable "Top Laval Deals & 90-Day Stock-Up" Tab (`core/storage.py`, `ui/server.py`, `ui/index.html`)
Surface verified Laval deals and 90-day historical lows in a new **Top Deals** tab:
- Group active verified-Laval offers by category (`protein`, `produce`, `dairy`, `grain_staple`) sorted by `normalized_cents_per_basis`.
- Badge offers where `GroceryStorage.compute_historical_low(...)` reports `stock_up_deal = True` (or note when historical evidence is insufficient).
- Add a **`+ Add to Basket`** button on each deal row that appends the canonical item to the Shop by Items input.
- Add tests in `tests/test_ui.py` / `tests/test_storage_and_history.py`.

## Task 4 — Opt-In Same-Category Swap Suggestions (`core/optimizer.py`, `planner/meal_generator.py`, `ui/index.html`)
Because weekly flyers advertise specials rather than full store catalogs, requested items are often missing at a branch even when a close substitute is on sale:
- Add a non-destructive `swap_suggestions` list on `OptimizationSummary` (never altering exact basket totals) that suggests active verified-Laval flyer deals in the same `category_group` for missing items, filtering out any item matching `cfg.household.allergies` or `cfg.household.dislikes`.
- Render `swap_suggestions` clearly in both the Markdown report and Web UI, with unit tests in `tests/test_optimizer.py`.
