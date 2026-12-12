"""Shared Pydantic models, money rounding helpers, and path/config loaders."""

from __future__ import annotations

import csv
import os
from datetime import date, datetime, timedelta, timezone, tzinfo
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_timezone(name: str = "America/Toronto") -> tzinfo:
    """Return ZoneInfo for *name*, falling back safely if tzdata is missing on minimal OS images."""
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=-5), name="EST")


def round_decimal_to_cents(amount_dollars: Decimal | float | str | int) -> int:
    """Convert a CAD dollar amount to integer cents using standard half-up cent rounding.

    Policy: intermediate unit calculations preserve full Decimal precision; final line totals
    and unit display prices round half-up (`ROUND_HALF_UP`) to the nearest integer cent.
    """
    dec = Decimal(str(amount_dollars))
    cents = (dec * Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return int(cents)


def round_cents_decimal(cents_decimal: Decimal) -> int:
    """Round an exact Decimal cent quantity to integer cents via ROUND_HALF_UP."""
    return int(cents_decimal.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def format_cad(cents: int | None) -> str:
    """Format integer CAD cents as `$X.YY` (or `N/A` if None)."""
    if cents is None:
        return "N/A"
    sign = "-" if cents < 0 else ""
    abs_cents = abs(cents)
    return f"{sign}${abs_cents // 100}.{abs_cents % 100:02d}"


def normalize_postal_code(postal_code: str) -> str:
    """Return uppercase alphanumeric postal code without spaces (e.g. `H7X4C9`)."""
    cleaned = "".join(ch for ch in postal_code.upper() if ch.isalnum())
    if len(cleaned) != 6:
        raise ValueError(f"Expected 6-character Canadian postal code, got {postal_code!r}")
    return cleaned


def resolve_project_path(raw_path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve *raw_path* relative to *base_dir* (or PROJECT_ROOT) so cron execution works regardless of CWD."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    anchor = base_dir or PROJECT_ROOT
    return (anchor / p).resolve()


def resolve_shopping_date(setting: str | date, tz_name: str = "America/Toronto") -> date:
    """Resolve explicit YYYY-MM-DD, `today`/`auto` (today's date), or `auto_thursday`."""
    if isinstance(setting, date):
        return setting
    text = str(setting).strip().lower()
    if text in ("auto", "today"):
        return datetime.now(get_timezone(tz_name)).date()
    if text == "auto_thursday":
        today = datetime.now(get_timezone(tz_name)).date()
        # Python weekday(): Mon=0 ... Thu=3 ... Sun=6
        days_until_thu = (3 - today.weekday()) % 7
        return today + timedelta(days=days_until_thu)
    return date.fromisoformat(str(setting).strip())


def thursday_snapshot_week(shopping_date: date) -> str:
    """Compute canonical Thursday snapshot week label `YYYY-MM-DD` anchored to Thursday of the shopping cycle."""
    # Roll back to Thursday on or before shopping_date (Thu=3)
    delta = (shopping_date.weekday() - 3) % 7
    thu = shopping_date - timedelta(days=delta)
    return thu.isoformat()


class LocationConfig(BaseModel):
    postal_code: str = "H7X 4C9"
    city: str = "Laval"
    province: str = "QC"
    timezone: str = "America/Toronto"
    include_montreal: bool = False

    @property
    def compact_postal_code(self) -> str:
        return normalize_postal_code(self.postal_code)

    @property
    def fsa(self) -> str:
        return self.compact_postal_code[:3]


class PathsConfig(BaseModel):
    db_path: str = "state/grocery_saver.duckdb"
    demo_db_path: str = "state/grocery_saver_demo.duckdb"
    lock_path: str = "state/grocery_saver.lock"
    output_dir: str = "output"
    pantry_file: str = "data/pantry.yaml"
    baselines_file: str = "data/fruiterie_baselines.csv"
    nutrients_file: str = "data/nutrients.csv"
    fixtures_dir: str = "data/fixtures"


class ToleranceConfig(BaseModel):
    calories: float = 10.0
    protein: float = 12.0
    fat: float = 15.0
    carbs: float = 15.0


class MacroTargets(BaseModel):
    calories_kcal: float = 2150.0
    protein_g: float = 130.0
    fat_g: float = 70.0
    carbs_g: float = 245.0
    tolerance_pct: ToleranceConfig = Field(default_factory=ToleranceConfig)


class HouseholdMember(BaseModel):
    name: str
    scale_multiplier: float = Field(default=1.0, gt=0.0, le=5.0)


class HouseholdConfig(BaseModel):
    size: int = Field(default=2, ge=1)
    cad_budget: Decimal = Decimal("165.00")
    daily_macro_targets_per_person: MacroTargets = Field(default_factory=MacroTargets)
    members: list[HouseholdMember] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    dislikes: list[str] = Field(default_factory=list)
    memberships: dict[str, bool] = Field(default_factory=dict)
    school_days: list[str] = Field(default_factory=lambda: ["Mon", "Tue", "Wed", "Thu", "Fri"])
    packable_lunches: bool = True
    max_cooking_sessions: int = Field(default=2, ge=1, le=2)

    @property
    def cad_budget_cents(self) -> int:
        return round_decimal_to_cents(self.cad_budget)

    @property
    def effective_members(self) -> list[HouseholdMember]:
        if self.members:
            return self.members
        return [HouseholdMember(name=f"Membre {i + 1}", scale_multiplier=1.0) for i in range(self.size)]

    @property
    def total_macro_scale(self) -> float:
        """Sum of per-person scaling multipliers (equals household.size when all multipliers are 1.0)."""
        return sum(m.scale_multiplier for m in self.effective_members)

    @property
    def daily_household_targets(self) -> dict[str, float]:
        t = self.daily_macro_targets_per_person
        s = self.total_macro_scale
        return {
            "calories_kcal": round(t.calories_kcal * s, 1),
            "protein_g": round(t.protein_g * s, 1),
            "fat_g": round(t.fat_g * s, 1),
            "carbs_g": round(t.carbs_g * s, 1),
        }

    @property
    def has_costco_membership(self) -> bool:
        """Return True if Costco membership is explicitly enabled (`costco_member` or legacy `costco`)."""
        return bool(self.memberships.get("costco_member", self.memberships.get("costco", False)))


class PriceMatchPolicy(BaseModel):
    enabled: bool = False
    max_qty_per_item: int = Field(default=4, ge=1)
    eligible_competitors: list[str] = Field(default_factory=list)
    allow_private_label_staples: list[str] = Field(default_factory=list)


class BranchConfig(BaseModel):
    branch_id: str
    banner: str
    name: str
    address: str = ""
    postal_code: str = ""
    store_id: str | None = None
    catalog_adapter: str = "flipp_only"
    enabled: bool = True
    local_laval: bool = True
    verified_laval: bool = True
    region: Literal["laval", "montreal", "other"] = "laval"
    price_match_policy: PriceMatchPolicy = Field(default_factory=PriceMatchPolicy)


class FreshnessConfig(BaseModel):
    baseline_max_age_days: int = Field(default=30, ge=1)
    flyer_grace_days: int = Field(default=0, ge=0)
    history_lookback_days: int = Field(default=90, ge=1)
    stock_up_threshold_pct: int = Field(default=110, ge=50)


class OptimizerConfig(BaseModel):
    two_store_split_min_savings_cents: int = Field(default=1000, ge=0)
    default_variable_weight_increments_g: dict[str, int] = Field(
        default_factory=lambda: {"meat": 900, "fish": 500, "produce": 250, "default": 250}
    )


class HttpConfig(BaseModel):
    user_agent: str = "GrocerySaverLaval/0.1 (+https://github.com/local/grocery-saver; self-hosted)"
    timeout_seconds: float = 12.0
    max_retries: int = 2
    min_interval_per_host_seconds: float = 0.6


class LlmConfig(BaseModel):
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "qwen2.5-7b-instruct"
    api_key_env: str = "LLM_API_KEY"
    timeout_seconds: float = 45.0
    temperature: float = 0.2
    max_revisions: int = Field(default=2, ge=0, le=2)

    def resolved_base_url(self) -> str:
        return (os.environ.get("LLM_BASE_URL") or self.base_url).rstrip("/")

    def resolved_model(self) -> str:
        return os.environ.get("LLM_MODEL") or self.model

    def resolved_api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) or None


class AppConfig(BaseModel):
    location: LocationConfig = Field(default_factory=LocationConfig)
    planned_shopping_date: str = "auto_thursday"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    search_terms: list[str] = Field(default_factory=list)
    household: HouseholdConfig = Field(default_factory=HouseholdConfig)
    freshness: FreshnessConfig = Field(default_factory=FreshnessConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    http: HttpConfig = Field(default_factory=HttpConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    branches: list[BranchConfig] = Field(default_factory=list)
    base_dir: Path = Field(default=PROJECT_ROOT, exclude=True)

    def path_for(self, key: str) -> Path:
        raw = getattr(self.paths, key)
        return resolve_project_path(raw, self.base_dir)

    def shopping_date(self, override: str | date | None = None) -> date:
        if override is not None:
            return resolve_shopping_date(override, self.location.timezone)
        return resolve_shopping_date(self.planned_shopping_date, self.location.timezone)

    def enabled_branches(self) -> list[BranchConfig]:
        return [b for b in self.branches if b.enabled]

    def is_branch_in_area(self, branch: BranchConfig) -> bool:
        """Return True when *branch* is a verified Laval branch, or a verified Montréal branch if enabled."""
        if branch.local_laval and branch.verified_laval:
            return True
        if self.location.include_montreal and branch.region == "montreal" and branch.verified_laval:
            return True
        return False


def _load_dotenv_if_present(dotenv_path: Path) -> None:
    """Load KEY=VALUE pairs from *dotenv_path* into os.environ without overwriting existing env vars."""
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load config.yaml (plus optional ignored config.local.yaml and .env) relative to project root."""
    cfg_file = resolve_project_path(config_path or "config.yaml", PROJECT_ROOT)
    _load_dotenv_if_present(cfg_file.parent / ".env")
    with open(cfg_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    local_override = cfg_file.parent / "config.local.yaml"
    if local_override.exists() and config_path is None:
        with open(local_override, "r", encoding="utf-8") as f:
            override_data = yaml.safe_load(f) or {}
        data = _deep_merge(data, override_data)

    cfg = AppConfig.model_validate(data)
    cfg.base_dir = cfg_file.parent
    return cfg


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class PantryItem(BaseModel):
    ingredient_id: str
    name: str
    quantity: float = Field(ge=0.0)
    unit: Literal["g", "ml", "count"]
    usable: bool = True
    expires_on: date | None = None
    notes: str = ""


class PantryConfig(BaseModel):
    items: list[PantryItem] = Field(default_factory=list)


def load_pantry(path: str | Path) -> PantryConfig:
    p = Path(path)
    if not p.exists():
        return PantryConfig(items=[])
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return PantryConfig.model_validate(data)


class NutrientEntry(BaseModel):
    ingredient_id: str
    cnf_food_code: str
    cnf_description_en: str
    cnf_description_fr: str
    basis_unit: Literal["g"] = "g"
    basis_qty: float = 100.0
    prep_state: str
    edible_portion_factor: float = Field(default=1.0, gt=0.0, le=1.0)
    raw_to_cooked_yield_factor: float = Field(default=1.0, gt=0.0)
    calories_kcal: float
    protein_g: float
    fat_g: float
    carbs_g: float
    fiber_g: float = 0.0
    sodium_mg: float = 0.0
    grams_per_unit: float | None = None
    grams_per_100ml: float | None = None
    allergen_tags: list[str] = Field(default_factory=list)
    notes: str = ""


def load_nutrients(path: str | Path) -> dict[str, NutrientEntry]:
    """Load data/nutrients.csv keyed by canonical ingredient_id."""
    out: dict[str, NutrientEntry] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tags = [t.strip().lower() for t in (row.get("allergen_tags") or "").split(";") if t.strip()]
            g_unit = float(row["grams_per_unit"]) if row.get("grams_per_unit") else None
            g_100ml = float(row["grams_per_100ml"]) if row.get("grams_per_100ml") else None
            entry = NutrientEntry(
                ingredient_id=row["ingredient_id"].strip(),
                cnf_food_code=row["cnf_food_code"].strip(),
                cnf_description_en=row["cnf_description_en"].strip(),
                cnf_description_fr=row["cnf_description_fr"].strip(),
                basis_unit="g",
                basis_qty=float(row.get("basis_qty") or 100.0),
                prep_state=row["prep_state"].strip(),
                edible_portion_factor=float(row.get("edible_portion_factor") or 1.0),
                raw_to_cooked_yield_factor=float(row.get("raw_to_cooked_yield_factor") or 1.0),
                calories_kcal=float(row["calories_kcal"]),
                protein_g=float(row["protein_g"]),
                fat_g=float(row["fat_g"]),
                carbs_g=float(row["carbs_g"]),
                fiber_g=float(row.get("fiber_g") or 0.0),
                sodium_mg=float(row.get("sodium_mg") or 0.0),
                grams_per_unit=g_unit,
                grams_per_100ml=g_100ml,
                allergen_tags=tags,
                notes=(row.get("notes") or "").strip(),
            )
            out[entry.ingredient_id] = entry
    return out


class RawOffer(BaseModel):
    """Raw observation captured by Flipp, catalog adapter, independent scraper, or CSV baseline."""

    source_name: str
    adapter: str
    source_mode: Literal["live", "fixture", "manual_baseline"]
    source_item_id: str
    merchant_name: str
    branch_id: str | None = None
    branch_name: str | None = None
    location_scope: str
    branch_eligibility_verified: bool = False
    raw_name: str
    brand: str | None = None
    upc: str | None = None
    category_hint: str | None = None
    current_price_cents: int | None = None
    regular_price_cents: int | None = None
    promo_price_cents: int | None = None
    loyalty_price_cents: int | None = None
    loyalty_program: str | None = None
    pre_price_text: str | None = None
    post_price_text: str | None = None
    sale_story: str | None = None
    raw_description_weight: str = ""
    offer_conditions: str = ""
    matched_queries: list[str] = Field(default_factory=list)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    observed_at: datetime
    source_url: str = ""
    allergen_evidence_complete: bool = False
    is_baseline_estimate: bool = False
    raw_payload: dict[str, Any] = Field(default_factory=dict)


class NormalizedOffer(BaseModel):
    """Normalized offer stored in DuckDB and fed to history & checkout optimization."""

    observation_key: str
    snapshot_week: str
    source_name: str
    adapter: str
    source_mode: Literal["live", "fixture", "manual_baseline"]
    source_item_id: str
    banner: str
    branch_id: str | None = None
    branch_name: str | None = None
    location_scope: str
    branch_eligibility_verified: bool = False
    raw_name: str
    brand: str | None = None
    upc: str | None = None
    variety: str | None = None
    canonical_ingredient_id: str | None = None
    category_group: Literal["protein", "produce", "dairy", "grain_staple", "other", "excluded_non_food"] = "other"
    sku_key: str
    prep_state: str = "unknown"
    cut_state: str = "unknown"
    dimension: Literal["mass", "volume", "count", "unknown"] = "unknown"
    package_qty: float | None = None
    package_unit: Literal["g", "ml", "count"] | None = None
    is_variable_weight_rate: bool = False
    package_price_cents: int | None = None
    regular_price_cents: int | None = None
    promo_price_cents: int | None = None
    loyalty_price_cents: int | None = None
    loyalty_program: str | None = None
    effective_price_cents: int | None = None
    price_type: Literal["regular", "promo", "loyalty", "baseline", "unknown"] = "unknown"
    unit_basis: Literal["100g", "100ml", "1unit", "unknown"] = "unknown"
    normalized_cents_per_basis: int | None = None
    normalized_decimal_cents_per_basis: str | None = None
    min_purchase_qty: int = 1
    quantity_limit: int | None = None
    promo_qty: int | None = None
    promo_total_cents: int | None = None
    promo_ambiguous: bool = False
    checkout_price_unknown: bool = False
    membership_required: str | None = None
    is_private_label: bool = False
    excluded_non_food: bool = False
    review_required: bool = False
    ambiguity_reason: str = ""
    offer_conditions: str = ""
    matched_queries: list[str] = Field(default_factory=list)
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    observed_at: datetime
    source_url: str = ""
    allergen_evidence_complete: bool = False
    is_baseline_estimate: bool = False
    is_stale_baseline: bool = False
    raw_payload: dict[str, Any] = Field(default_factory=dict)


class SourceRunRecord(BaseModel):
    source_name: str
    adapter: str
    live_status: Literal["live_verified", "fixture_only", "manual_baseline", "blocked", "unverified_branch"]
    status: Literal["success", "failed", "partial", "zero_result", "blocked", "unverified_branch"]
    items_raw: int = 0
    items_kept: int = 0
    error_message: str = ""
    fetched_at: datetime


class HistoricalLowStats(BaseModel):
    canonical_ingredient_id: str | None
    sku_key: str
    unit_basis: str
    current_cents_per_basis: int | None
    prior_low_cents_per_basis: int | None = None
    prior_low_dates: list[str] = Field(default_factory=list)
    prior_distinct_weeks: int = 0
    stock_up_deal: bool = False
    insufficient_evidence: bool = True
    note: str = ""
