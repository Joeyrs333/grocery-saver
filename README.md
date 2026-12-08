# Grocery Saver — Laval (H7X)

Self-hosted, open-source Python 3.11+ application for grocery price comparison, Maxi virtual price-matching, two-store split evaluation, and weekly macro-verified meal planning in **Laval, Québec** (centred on postal code **H7X**).

- **License:** [MIT](LICENSE)
- **Zero paid dependencies:** No paid APIs, Apify, hosted scraping services, or cloud LLM calls. Uses public JSON/HTML endpoints, local DuckDB storage, local Health Canada CNF nutrition data, and an optional local OpenAI-compatible `/v1/chat/completions` endpoint (such as `llama.cpp` `llama-server` or Ollama).

---

## Layout & Architecture

```text
grocery-saver/
├── main.py                      # CLI entrypoint (cron-safe path resolution & flock locking)
├── config.yaml                  # Laval H7X postal code, branches, household macros, budget, LLM URL
├── pyproject.toml               # Python 3.11+ dependencies (httpx, bs4, duckdb, pydantic, pyyaml)
├── LICENSE                      # MIT License
├── core/
│   ├── models.py                # Pydantic config/offer models, timezone & Decimal cent-rounding helpers
│   ├── normalizer.py            # Bilingual FR/EN unit/promo parser, non-food filter, SKU & ingredient mapper
│   ├── storage.py               # DuckDB transactional store, idempotent upserts, 90-day low detector
│   ├── optimizer.py             # Pantry subtraction, mixed-pack DP solver, Maxi price-match, 2-store pairs
│   └── pipeline.py              # CLI handlers, job lock (`fcntl.flock`), live/fixture ingestion
├── scrapers/
│   ├── http.py                  # Polite async HTTP client (User-Agent, per-host rate limit, Retry-After)
│   ├── flipp.py                 # Flipp (`backflipp.wishabi.com`) live & fixture flyer scraper
│   ├── catalogs.py              # Super C, Metro, Maxi & Provigo (PC Express) adapters + branch verification
│   └── independents.py          # Supermarché PA, Fruiterie 440, and manual CSV baseline loader
├── planner/
│   └── meal_generator.py        # 25-item shortlist, prompt exporter, local LLM revisions, CNF verifier, report
├── data/
│   ├── pantry.yaml              # Personal pantry inventory (`g`, `ml`, or `count`)
│   ├── fruiterie_baselines.csv  # Manually entered independent-store shelf baselines
│   ├── nutrients.csv            # 85 staples from 2026 Health Canada Canadian Nutrient File (CNF)
│   └── fixtures/                # Network-free demo & regression test fixtures
├── ui/
│   ├── server.py                # Stdlib HTTP server & JSON API (`python main.py ui`)
│   └── index.html               # Single-page local web dashboard (items, macros, pantry, reports)
└── tests/                       # Focused pytest regression test suite
```

### Money & Cent Rounding Policy

- All monetary amounts are stored as **integer CAD cents** (`int`) or `Decimal`.
- Unit-rate conversions (e.g., `$4.99/lb` to cents per `100 g` using `1 lb = 453.59237 g`) retain `Decimal` precision during intermediate scaling and round to integer cents via **`ROUND_HALF_UP`** (`round_decimal_to_cents` / `round_cents_decimal` in `core/models.py`).
- Variable-weight meat/fish/produce rates are explicitly flagged as estimated (`EST`) using configured purchasing increments (`454 g` meat/fish, `250 g` produce).

### `data/nutrients.csv` Columns

All 85 entries were extracted from Health Canada's **2026 Canadian Nutrient File (CNF)** Open Government CSV release:

| Column | Description |
|---|---|
| `ingredient_id` | Canonical recipe & shopping ingredient identifier |
| `cnf_food_code` | Official Health Canada CNF 4-digit food code |
| `cnf_description_en`, `cnf_description_fr` | Official English and French CNF descriptions |
| `basis_unit`, `basis_qty` | Always `g` and `100` (nutrients per 100 g edible raw/dry portion) |
| `prep_state` | Raw/dry/canned/liquid state matching as-purchased groceries |
| `edible_portion_factor` | Ratio of edible weight to as-purchased gross weight (e.g. `0.68` bone-in drumstick, `1.00` boneless breast) |
| `raw_to_cooked_yield_factor` | Cooked-to-raw yield multiplier (e.g. `3.00` dry white rice, `2.25` dry pasta, `0.75` cooked chicken) |
| `calories_kcal`, `protein_g`, `fat_g`, `carbs_g`, `fiber_g`, `sodium_mg` | CNF nutrient values per 100 g edible basis |
| `grams_per_unit`, `grams_per_100ml` | Explicit ingredient-specific unit/volume conversions (never guessed blindly) |
| `allergen_tags`, `notes` | Allergen tags (e.g. `peanuts`, `tree_nuts`, `dairy;milk`, `eggs`) and yield notes |

---

## Setup & CLI Commands

### 1. Installation & Setup (Headless Debian / macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # optional: customize LLM_BASE_URL / LLM_MODEL outside git

python main.py setup
```

### 2. Network-Free Offline Demo (No Internet or LLM Required)

```bash
python main.py demo
```

Generates `output/weekly_prompt.txt` and `output/weekly_plan_2026-12-10.md` (clearly labelled `DEMO (OFFLINE FIXTURE)`) using `state/grocery_saver_demo.duckdb`, seeded 90-day history fixtures, all store/catalog fixtures, and `data/fixtures/demo_model_response.json`.

### 3. Laval (`H7X`) Live Pull

```bash
python main.py --shopping-date 2026-12-08 pull
```

Queries Flipp (`locale=fr-ca`, `postal_code=H7X4C9`) across configured bilingual search terms, fetches active specials from Supermarché PA and Fruiterie 440, ingests `data/fruiterie_baselines.csv`, and stores idempotent snapshots in `state/grocery_saver.duckdb`.

### 4. Shop by Custom Items or Macro Targets (No LLM Required)

Enter specific items you want (in French, English, or canonical IDs) or pass daily macro targets and let Grocery Saver build & price the basket:

```bash
# Option A: Enter items directly
python main.py shop --items "poitrine de poulet desossee 1.5kg, riz blanc 1kg, brocoli 2 un, oeufs 12 un, lait 2L"

# Option B: Shop to hit daily per-person macro targets (deterministic, no LLM needed)
python main.py shop --calories 2200 --protein 140 --fat 70 --carbs 240 --budget 160

# Option C: Interactive prompt
python main.py shop --interactive
```

### 5. Local Web UI

Launch the built-in web dashboard (no extra dependencies required) to enter items, adjust daily macro targets, run the offline demo, edit your pantry, and browse reports:

```bash
python main.py ui --port 8765
# Open http://127.0.0.1:8765 in your browser
```

### 6. Price a Fixed Basket Without the LLM

```bash
# Using offline fixtures:
python main.py --shopping-date 2026-12-10 price-basket --fixture --pull --basket data/fixtures/fixed_basket.yaml

# Using live snapshot already pulled into DuckDB (add --output output/basket.md for Markdown):
python main.py --shopping-date 2026-12-08 price-basket --basket data/fixtures/fixed_basket.yaml
```

### 5. Export Prompt & Import a Pasted Model JSON Response

```bash
# Write output/weekly_prompt.txt (up to 25 value-ranked items + separate pantry + schema)
python main.py export-prompt --fixture --pull --shopping-date 2026-12-10

# Paste/save model JSON to a file, then validate macros & optimize checkout:
python main.py import-plan --fixture --shopping-date 2026-12-10 --plan-file data/fixtures/demo_model_response.json
```

### 6. Full Weekly Job (Local OpenAI-Compatible Endpoint)

Configure `LLM_BASE_URL` (default `http://127.0.0.1:8080/v1`) and `LLM_MODEL` in `.env` or `config.yaml`, then run:

```bash
python main.py weekly
```

If the local LLM times out or is offline, `output/weekly_prompt.txt` and the store price report `output/weekly_plan_YYYY-MM-DD.md` are still written atomically.

---

## Automated Thursday 06:00 `America/Toronto` Cron Setup (Debian)

According to Debian `cron(8)`, standard Debian Vixie `cron` schedules jobs using the **system timezone (`/etc/localtime`)** and does **not** honor per-crontab `CRON_TZ=` settings for scheduling (`TZ=` inside a crontab only affects the child process environment, not when `cron` fires). During Daylight Saving Time clock shifts of less than 3 hours, jobs scheduled at `06:00` avoid the `02:00`–`03:00` transition window cleanly.

### Option A — Debian host timezone set to `America/Toronto` (Recommended)

```bash
sudo timedatectl set-timezone America/Toronto
```

Add to `crontab -e` (with `flock` preventing overlapping jobs and atomic output replacement inside `grocery-saver`):

```cron
0 6 * * 4 /usr/bin/flock -n /opt/grocery-saver/state/cron.lock /opt/grocery-saver/.venv/bin/python /opt/grocery-saver/main.py weekly >> /opt/grocery-saver/state/cron.log 2>&1
```

### Option B — Host `/etc/localtime` stays in `UTC` (DST-safe dual-hour trigger)

Run at both `10:00 UTC` (EDT) and `11:00 UTC` (EST) on Thursdays and let `--require-toronto-hour 6` exit cleanly on the non-06:00 hour:

```cron
0 10,11 * * 4 /usr/bin/flock -n /opt/grocery-saver/state/cron.lock /opt/grocery-saver/.venv/bin/python /opt/grocery-saver/main.py --require-toronto-hour 6 weekly >> /opt/grocery-saver/state/cron.log 2>&1
```

---

## Receipt Reconciliation Example

After shopping with the generated list (`output/weekly_plan_2026-12-10.md`):

| Item | Planned / Estimated Line | Actual Register Receipt | Reconciliation Action |
|---|---|---|---|
| `chicken_breast_boneless_skinless_raw` | `4x ~454 g` (`1816 g`) @ `$4.99/lb` (`$19.96 EST` at Maxi via Super C price-match) | `1.88 kg` tray weighed on scale, price-matched to `$11.00/kg` = **`$20.68`** | Expected `+$0.72` variable-weight scale variance (`+64 g` meat) |
| `eggs_whole_raw` | `2 x 12 un` Burnbrae @ `$2.99` (price-matched from `$3.79` Maxi) = **`$5.98`** | `$2.99 x 2` = **`$5.98`** (tax-exempt basic grocery) | Exact match; keep leftover `0` |
| `broccoli_raw` | `2x` bundle (`2/$5` matched) + `1x` Maxi reg (`$2.79`) = **`$7.79`** | `3` crowns (`$5.00 + $2.79`) = **`$7.79`** | Exact match |
| Pantry / Baseline Update | `white_rice_dry` `2 kg` bought (`1500 g` leftover) | Update `data/pantry.yaml` -> `white_rice_dry: 1500 g` | Next week subtracts leftover rice once; log unadvertised shelf prices in `data/fruiterie_baselines.csv` |

---

## Source-Status Table (Live Verification: 2026-12-07)

| Source / Adapter | Banner & Branch Scope | Last Live Verification | Live Outcome | Known Gaps |
|---|---|---|---|---|
| `scrapers/flipp.py` | Regional FSA `H7X` flyers (`Super C`, `Metro`, `Maxi`, `Provigo`, `Walmart`, `IGA`, `Adonis`, `Supermarché PA`, etc.) | **2026-12-07** (`HTTP 200` on `backflipp.wishabi.com/flipp/items/search?locale=fr-ca&postal_code=H7X4C9`) | **Live Verified** — 1,001 raw hits / 834 deduplicated items across 22 queries | Regional FSA flyers do not verify single-branch stock or branch-level exclusions (`branch_eligibility_verified=False`). |
| `scrapers/independents.py` (`SupermarchePAAdapter`) | Supermarché PA (`PA Samson Laval`, `4600 boul. Samson`) | **2026-12-07** (`HTTP 200` on `/pages/speciaux-de-la-semaine` and `/collections/specials-december-7-2026?view=fr`) | **Live Verified** — 133 raw / 109 unique weekly specials with Dec 7–13 dates | Regular non-special shelf staples (`riz`, `pâtes`, `lait`) require `data/fruiterie_baselines.csv`. |
| `scrapers/independents.py` (`Fruiterie440Adapter`) | Fruiterie 440 (`Terrebonne`, `Greenfield Park`, `Québec` listed on site) | **2026-12-07** (`HTTP 200` on `https://www.fruiterie440.com/`) | **Live Verified** — 7 produce specials (`Dec 7–10` super special + `Dec 7–13` weekly) | Official `fruiterie440.com` does not list a Laval H7X/Cosmodôme branch (`Marché 440` Laval uses manual baselines). |
| `scrapers/catalogs.py` (`SuperCCatalogAdapter`) | `Super C Ste-Dorothée` (`1110 rue Desserte Ouest`) | **2026-12-07** (`HTTP 200` homepage; **`HTTP 403`** Cloudflare on `/epicerie-en-ligne/recherche`) | **`fixture_only`** (`unverified_branch` in live config) | Live search blocked by Cloudflare; flyer deals still arrive via Flipp. Parser verified via HTML/JSON-LD fixture tests. |
| `scrapers/catalogs.py` (`MetroCatalogAdapter`) | `Metro Denigil Ste-Dorothée` (`555 boul. Samson Ouest`) | **2026-12-07** (`HTTP 200` homepage; **`HTTP 403`** WAF on `/epicerie-en-ligne/recherche`) | **`fixture_only`** (`unverified_branch` in live config) | Live search blocked by WAF; flyer deals arrive via Flipp. `__NEXT_DATA__` & `Moi` loyalty parser verified by fixtures. |
| `scrapers/catalogs.py` (`MaxiCatalogAdapter`, `ProvigoCatalogAdapter`) | `Maxi Laval Curé-Labelle`, `Provigo Laval Le Corbusier` | **2026-12-07** (**`HTTP 403`** Akamai EdgeSuite `Access Denied` on `maxi.ca` & `provigo.ca`) | **`fixture_only`** (`unverified_branch` in live config) | PC Express endpoints blocked by Akamai; flyer deals arrive via Flipp. Store ID validation & `PC Optimum` pricing verified by fixtures. |
| `scrapers/independents.py` (`load_csv_baselines`) | `Marché 440 Laval (Cosmodôme)` & `PA Samson` shelf staples | **2026-12-07** (local CSV ingestion) | **`manual_baseline`** (7 rows loaded; >30d rows flagged stale) | Requires manual receipt/shelf updates in `data/fruiterie_baselines.csv`. |
