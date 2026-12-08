"""Meal plan shortlist builder, local OpenAI-compatible LLM client, Pydantic/macro verifier, and report generator."""

from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from core.models import (
    AppConfig,
    HistoricalLowStats,
    NormalizedOffer,
    NutrientEntry,
    PantryItem,
    SourceRunRecord,
    format_cad,
    thursday_snapshot_week,
)
from core.normalizer import convert_quantity_explicit, strip_accents
from core.optimizer import (
    IngredientDemand,
    OptimizationSummary,
    optimize_checkout,
)
from core.storage import GroceryStorage
from scrapers.flipp import is_offer_active_on_date


DAYS_OF_WEEK = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def atomic_write_text(target_path: str | Path, content: str) -> Path:
    """Write *content* to a temporary file in the same directory and replace atomically."""
    p = Path(target_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, p)
    return p


class ShortlistItem(BaseModel):
    ingredient_id: str
    category_group: str
    best_banner: str
    sample_product_name: str
    package_description: str
    realistic_checkout_cents: int
    unit_basis: str
    normalized_cents_per_basis: int
    is_estimated: bool = False
    stock_up_deal: bool = False
    history_note: str = ""


class ShortlistBundle(BaseModel):
    items: list[ShortlistItem]
    pantry_items: list[PantryItem]
    allowed_ingredient_ids: list[str]


class PrepSession(BaseModel):
    session_id: str
    day: Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    label: str


class RecipeIngredient(BaseModel):
    ingredient_id: str
    quantity: float = Field(gt=0.0)
    unit: Literal["g", "ml", "count"]
    weight_basis: Literal["as_purchased", "raw_edible", "cooked"] = "as_purchased"


class RecipeSpec(BaseModel):
    recipe_id: str
    name: str
    session_id: str
    servings_produced: int = Field(ge=1, le=28)
    packable_for_lunch: bool = False
    ingredients: list[RecipeIngredient] = Field(min_length=1)


class MealEntry(BaseModel):
    recipe_id: str | None = None
    portions_consumed: float = Field(default=0.0, ge=0.0)
    direct_items: list[RecipeIngredient] = Field(default_factory=list)
    label: str = ""


class DaySchedule(BaseModel):
    day: Literal["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    breakfast: MealEntry
    lunch: MealEntry
    dinner: MealEntry
    snack: MealEntry | None = None


class WeeklyMealPlan(BaseModel):
    plan_title: str
    sessions: list[PrepSession] = Field(min_length=1, max_length=2)
    recipes: list[RecipeSpec] = Field(min_length=1)
    schedule: list[DaySchedule] = Field(min_length=7, max_length=7)
    notes: str = ""


class DailyMacroActual(BaseModel):
    day: str
    calories_kcal: float
    protein_g: float
    fat_g: float
    carbs_g: float
    fiber_g: float
    sodium_mg: float


class PlanVerificationResult(BaseModel):
    valid_schema_and_rules: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    allergen_review_flags: list[str] = Field(default_factory=list)
    unresolved_constraints: list[str] = Field(default_factory=list)
    missing_nutrition_ids: list[str] = Field(default_factory=list)
    daily_macros_per_person: list[DailyMacroActual] = Field(default_factory=list)
    avg_daily_per_person: DailyMacroActual | None = None
    batch_portions_produced: dict[str, int] = Field(default_factory=dict)
    batch_portions_consumed: dict[str, float] = Field(default_factory=dict)
    batch_leftover_portions: dict[str, float] = Field(default_factory=dict)
    weekly_demands: list[IngredientDemand] = Field(default_factory=list)
    optimization: OptimizationSummary | None = None


def _is_blocked_for_household(
    ing_id: str,
    nutrients: dict[str, NutrientEntry],
    cfg: AppConfig,
) -> bool:
    allergies = {strip_accents(a) for a in cfg.household.allergies}
    dislikes = {strip_accents(d) for d in cfg.household.dislikes}
    na_id = strip_accents(ing_id).replace("_", " ")
    entry = nutrients.get(ing_id)
    tags = {strip_accents(t) for t in entry.allergen_tags} if entry else set()
    desc = strip_accents(f"{entry.cnf_description_en} {entry.cnf_description_fr}") if entry else ""

    for al in allergies:
        if al in tags or al in na_id or al in desc:
            return True
    for dl in dislikes:
        if dl in na_id or dl in desc:
            return True
    return False


def build_value_shortlist(
    offers: list[NormalizedOffer],
    pantry_items: list[PantryItem],
    nutrients: dict[str, NutrientEntry],
    cfg: AppConfig,
    shopping_date: date,
    storage: GroceryStorage | None = None,
    max_items: int = 25,
) -> ShortlistBundle:
    """Select up to 25 good-value ingredients balanced across proteins, produce, and staples, plus pantry separately."""
    snap_week = thursday_snapshot_week(shopping_date)
    memberships = cfg.household.memberships

    # Find best active non-ambiguous offer per canonical_ingredient_id
    best_by_ing: dict[str, NormalizedOffer] = {}
    for off in offers:
        if off.excluded_non_food or off.promo_ambiguous or off.review_required:
            continue
        if not off.canonical_ingredient_id or off.normalized_cents_per_basis is None:
            continue
        if off.is_stale_baseline:
            continue
        if _is_blocked_for_household(off.canonical_ingredient_id, nutrients, cfg):
            continue
        if off.membership_required and not memberships.get(off.membership_required, False):
            continue
        if not off.is_baseline_estimate and not is_offer_active_on_date(
            off.valid_from, off.valid_to, shopping_date, cfg.location.timezone, cfg.freshness.flyer_grace_days
        ):
            continue

        cur = best_by_ing.get(off.canonical_ingredient_id)
        if cur is None or (off.normalized_cents_per_basis < (cur.normalized_cents_per_basis or 10**9)):
            best_by_ing[off.canonical_ingredient_id] = off

    # Score / bucket into comparable groups so no single category dominates
    buckets: dict[str, list[tuple[bool, int, NormalizedOffer, HistoricalLowStats | None]]] = {
        "protein": [],
        "produce": [],
        "dairy": [],
        "grain_staple": [],
    }
    for ing_id, off in best_by_ing.items():
        hist: HistoricalLowStats | None = None
        if storage is not None:
            hist = storage.compute_historical_low(
                off,
                shopping_date=shopping_date,
                current_snapshot_week=snap_week,
                lookback_days=cfg.freshness.history_lookback_days,
                stock_up_threshold_pct=cfg.freshness.stock_up_threshold_pct,
            )
        is_stock_up = bool(hist and hist.stock_up_deal)
        group = off.category_group if off.category_group in buckets else "grain_staple"
        buckets[group].append((not is_stock_up, off.normalized_cents_per_basis or 10**9, off, hist))

    for grp in buckets:
        buckets[grp].sort(key=lambda t: (t[0], t[1], t[2].canonical_ingredient_id or ""))

    # Round-robin balanced quota across protein (7), produce (8), dairy (5), grain_staple (5)
    quotas = {"protein": 7, "produce": 8, "dairy": 5, "grain_staple": 5}
    selected_rows: list[tuple[NormalizedOffer, HistoricalLowStats | None]] = []
    used_ids: set[str] = set()

    for grp, quota in quotas.items():
        for _, _, off, hist in buckets[grp][:quota]:
            if off.canonical_ingredient_id and off.canonical_ingredient_id not in used_ids:
                selected_rows.append((off, hist))
                used_ids.add(off.canonical_ingredient_id)

    # Top up to max_items round-robin if some categories had fewer offers
    if len(selected_rows) < max_items:
        remainders = []
        for grp in ("protein", "produce", "dairy", "grain_staple"):
            remainders.extend(buckets[grp][quotas[grp] :])
        remainders.sort(key=lambda t: (t[0], t[1]))
        for _, _, off, hist in remainders:
            if len(selected_rows) >= max_items:
                break
            if off.canonical_ingredient_id and off.canonical_ingredient_id not in used_ids:
                selected_rows.append((off, hist))
                used_ids.add(off.canonical_ingredient_id)

    shortlist: list[ShortlistItem] = []
    for off, hist in selected_rows[:max_items]:
        if off.package_price_cents is not None and off.package_qty:
            pkg_desc = f"{off.package_qty:g} {off.package_unit}"
            checkout_cents = off.package_price_cents
        else:
            pkg_desc = f"variable ({off.unit_basis})"
            checkout_cents = off.normalized_cents_per_basis or 0

        shortlist.append(
            ShortlistItem(
                ingredient_id=off.canonical_ingredient_id or "",
                category_group=off.category_group,
                best_banner=off.banner,
                sample_product_name=off.raw_name,
                package_description=pkg_desc,
                realistic_checkout_cents=checkout_cents,
                unit_basis=off.unit_basis,
                normalized_cents_per_basis=off.normalized_cents_per_basis or 0,
                is_estimated=off.is_variable_weight_rate or off.is_baseline_estimate,
                stock_up_deal=bool(hist and hist.stock_up_deal),
                history_note=hist.note if hist else "",
            )
        )

    usable_pantry = [
        p
        for p in pantry_items
        if p.usable
        and p.quantity > 0
        and (p.expires_on is None or p.expires_on >= shopping_date)
        and not _is_blocked_for_household(p.ingredient_id, nutrients, cfg)
    ]
    allowed = sorted({s.ingredient_id for s in shortlist} | {p.ingredient_id for p in usable_pantry})

    return ShortlistBundle(
        items=shortlist,
        pantry_items=usable_pantry,
        allowed_ingredient_ids=allowed,
    )


def render_weekly_prompt(
    shortlist: ShortlistBundle,
    cfg: AppConfig,
    shopping_date: date,
) -> str:
    """Render deterministic prompt text for `output/weekly_prompt.txt` and LLM calls."""
    t = cfg.household.daily_macro_targets_per_person
    members_desc = ", ".join(
        f"{m.name} (x{m.scale_multiplier:.2f})" for m in cfg.household.effective_members
    )
    hh_targets = cfg.household.daily_household_targets
    schema_json = json.dumps(WeeklyMealPlan.model_json_schema(), indent=2)

    lines = [
        f"# Grocery Saver Weekly Meal Plan Prompt — Shopping Date {shopping_date.isoformat()} ({cfg.location.postal_code})",
        "",
        "## Household Constraints",
        f"- Household size: {cfg.household.size} ({members_desc})",
        f"- Total scaling multiplier: {cfg.household.total_macro_scale:.2f}",
        f"- Weekly CAD budget: {format_cad(cfg.household.cad_budget_cents)}",
        (
            f"- Daily per-person target: {t.calories_kcal:.0f} kcal (±{t.tolerance_pct.calories:.0f}%), "
            f"Protein {t.protein_g:.0f}g (±{t.tolerance_pct.protein:.0f}%), "
            f"Fat {t.fat_g:.0f}g (±{t.tolerance_pct.fat:.0f}%), "
            f"Carbs {t.carbs_g:.0f}g (±{t.tolerance_pct.carbs:.0f}%)"
        ),
        (
            f"- Daily household total target: {hh_targets['calories_kcal']:.0f} kcal, "
            f"Protein {hh_targets['protein_g']:.0f}g, Fat {hh_targets['fat_g']:.0f}g, Carbs {hh_targets['carbs_g']:.0f}g"
        ),
        f"- Allergies (STRICTLY FORBIDDEN): {', '.join(cfg.household.allergies) or 'None'}",
        f"- Dislikes (AVOID): {', '.join(cfg.household.dislikes) or 'None'}",
        f"- School days requiring packable lunches: {', '.join(cfg.household.school_days) if cfg.household.packable_lunches else 'None'}",
        f"- Maximum cooking sessions: {cfg.household.max_cooking_sessions} (e.g., Sunday & Wednesday)",
        "- Weight basis rule: Specify recipe ingredient quantities as `as_purchased` (preferred, matching shopping list) or `raw_edible`/`cooked` explicitly. Leftovers MUST reuse `recipe_id` portions so ingredients are never bought twice.",
        "",
        f"## Value-Ranked Shortlist ({len(shortlist.items)} items, across categories)",
    ]
    for it in shortlist.items:
        su = " [STOCK-UP DEAL]" if it.stock_up_deal else ""
        est = " (est.)" if it.is_estimated else ""
        lines.append(
            f"- `{it.ingredient_id}` [{it.category_group}] — {it.sample_product_name} "
            f"| {it.best_banner} | {it.package_description} ~{format_cad(it.realistic_checkout_cents)}{est} "
            f"({format_cad(it.normalized_cents_per_basis)}/{it.unit_basis}){su}"
        )

    lines.extend(["", "## Available Pantry Items (already on hand, separate from 25 deal slots)"])
    if shortlist.pantry_items:
        for p in shortlist.pantry_items:
            lines.append(f"- `{p.ingredient_id}`: {p.quantity:g} {p.unit} ({p.name})")
    else:
        lines.append("- None")

    lines.extend(
        [
            "",
            "## Allowed Ingredient IDs",
            ", ".join(shortlist.allowed_ingredient_ids),
            "",
            "## Required JSON Output Schema",
            "Return ONLY valid JSON conforming strictly to this schema (no prose outside JSON):",
            "```json",
            schema_json,
            "```",
        ]
    )
    return "\n".join(lines)


def _ingredient_to_raw_edible_and_as_purchased_g(
    ing: RecipeIngredient,
    entry: NutrientEntry,
    nutrients: dict[str, NutrientEntry],
) -> tuple[float, float, Literal["g", "ml", "count"]]:
    """Return `(raw_edible_grams, as_purchased_qty, as_purchased_unit)` preserving raw vs cooked yield consistency."""
    # Convert quantity to grams if needed for nutrition
    if ing.unit == "g":
        qty_g = ing.quantity
    elif ing.unit == "ml":
        g_conv = convert_quantity_explicit(ing.ingredient_id, ing.quantity, "ml", "g", nutrients)
        if g_conv is None:
            raise ValueError(f"Missing ml->g conversion for {ing.ingredient_id!r}")
        qty_g = g_conv
    else:  # count
        g_conv = convert_quantity_explicit(ing.ingredient_id, ing.quantity, "count", "g", nutrients)
        if g_conv is None:
            raise ValueError(f"Missing count->g conversion for {ing.ingredient_id!r}")
        qty_g = g_conv

    if ing.weight_basis == "cooked":
        raw_edible_g = qty_g / entry.raw_to_cooked_yield_factor
        as_purchased_g = raw_edible_g / entry.edible_portion_factor
    elif ing.weight_basis == "raw_edible":
        raw_edible_g = qty_g
        as_purchased_g = raw_edible_g / entry.edible_portion_factor
    else:  # as_purchased
        as_purchased_g = qty_g
        raw_edible_g = as_purchased_g * entry.edible_portion_factor

    if ing.unit == "ml" and entry.grams_per_100ml:
        as_purchased_qty = as_purchased_g / (entry.grams_per_100ml / 100.0)
        return raw_edible_g, as_purchased_qty, "ml"
    if ing.unit == "count" and entry.grams_per_unit:
        as_purchased_qty = as_purchased_g / entry.grams_per_unit
        return raw_edible_g, as_purchased_qty, "count"
    return raw_edible_g, as_purchased_g, "g"


def verify_and_price_plan(
    plan: WeeklyMealPlan,
    *,
    shortlist: ShortlistBundle,
    offers: list[NormalizedOffer],
    pantry_items: list[PantryItem],
    nutrients: dict[str, NutrientEntry],
    cfg: AppConfig,
    shopping_date: date,
    strict_allowed_ids: bool = True,
) -> PlanVerificationResult:
    """Validate meal plan rules, compute daily per-person CNF macros, and optimize weekly checkout."""
    errors: list[str] = []
    warnings: list[str] = []
    unresolved: list[str] = []
    missing_nutr: set[str] = set()

    if len(plan.sessions) > cfg.household.max_cooking_sessions:
        errors.append(
            f"Plan defines {len(plan.sessions)} cooking sessions, exceeding max {cfg.household.max_cooking_sessions}."
        )
    session_ids = {s.session_id for s in plan.sessions}
    allowed_set = set(shortlist.allowed_ingredient_ids)

    recipe_map: dict[str, RecipeSpec] = {}
    for rec in plan.recipes:
        if rec.recipe_id in recipe_map:
            errors.append(f"Duplicate recipe_id {rec.recipe_id!r}.")
        recipe_map[rec.recipe_id] = rec
        if rec.session_id not in session_ids:
            errors.append(f"Recipe {rec.recipe_id!r} references unknown session_id {rec.session_id!r}.")

    # Inspect all ingredients across recipes & direct schedule items
    def check_ingredient(ing: RecipeIngredient, ctx: str) -> None:
        if strict_allowed_ids and ing.ingredient_id not in allowed_set:
            errors.append(f"{ctx}: ingredient {ing.ingredient_id!r} is not in allowed shortlist or pantry IDs.")
        if _is_blocked_for_household(ing.ingredient_id, nutrients, cfg):
            errors.append(f"{ctx}: ingredient {ing.ingredient_id!r} violates household allergy or dislike rules.")
        if ing.ingredient_id not in nutrients:
            missing_nutr.add(ing.ingredient_id)
            warnings.append(f"{ctx}: missing nutrition row for {ing.ingredient_id!r} in data/nutrients.csv.")

    for rec in plan.recipes:
        for ing in rec.ingredients:
            check_ingredient(ing, f"Recipe {rec.recipe_id}")

    # Check 7-day coverage, school-day packable lunches, and batch portion consumption
    sched_days = [d.day for d in plan.schedule]
    if set(sched_days) != set(DAYS_OF_WEEK):
        errors.append(f"Schedule must cover all 7 days {DAYS_OF_WEEK}, got {sched_days}.")

    consumed_by_recipe: dict[str, float] = {rid: 0.0 for rid in recipe_map}
    school_set = set(cfg.household.school_days)

    for ds in plan.schedule:
        for slot_name in ("breakfast", "lunch", "dinner", "snack"):
            slot: MealEntry | None = getattr(ds, slot_name)
            if slot is None:
                continue
            if slot.recipe_id:
                if slot.recipe_id not in recipe_map:
                    errors.append(f"{ds.day} {slot_name}: unknown recipe_id {slot.recipe_id!r}.")
                else:
                    if slot.portions_consumed <= 0:
                        errors.append(f"{ds.day} {slot_name}: portions_consumed must be > 0 when referencing {slot.recipe_id!r}.")
                    consumed_by_recipe[slot.recipe_id] += slot.portions_consumed
            elif not slot.direct_items:
                errors.append(f"{ds.day} {slot_name}: empty meal slot (needs recipe_id or direct_items).")

            for di in slot.direct_items:
                check_ingredient(di, f"{ds.day} {slot_name}")

        if cfg.household.packable_lunches and ds.day in school_set:
            if ds.lunch.recipe_id and ds.lunch.recipe_id in recipe_map:
                if not recipe_map[ds.lunch.recipe_id].packable_for_lunch:
                    errors.append(f"School day {ds.day} lunch uses non-packable recipe {ds.lunch.recipe_id!r}.")
            elif not ds.lunch.direct_items:
                errors.append(f"School day {ds.day} lunch has no packable meal.")

    produced_by_recipe = {rid: rec.servings_produced for rid, rec in recipe_map.items()}
    leftover_portions: dict[str, float] = {}
    for rid, prod in produced_by_recipe.items():
        cons = consumed_by_recipe.get(rid, 0.0)
        if cons > prod + 1e-6:
            errors.append(
                f"Recipe {rid!r} consumes {cons:g} portions across the week, exceeding servings_produced={prod}."
            )
        leftover_portions[rid] = round(max(0.0, prod - cons), 2)

    # Aggregate weekly shopping demand ONCE per recipe batch + direct items (reheating leftovers buys nothing twice!)
    demands: list[IngredientDemand] = []
    for rec in plan.recipes:
        for ing in rec.ingredients:
            entry = nutrients.get(ing.ingredient_id)
            if entry is None:
                demands.append(IngredientDemand(ingredient_id=ing.ingredient_id, quantity=ing.quantity, unit=ing.unit))
                continue
            _, as_purch_qty, as_purch_unit = _ingredient_to_raw_edible_and_as_purchased_g(ing, entry, nutrients)
            demands.append(
                IngredientDemand(
                    ingredient_id=ing.ingredient_id,
                    quantity=round(as_purch_qty, 4),
                    unit=as_purch_unit,
                )
            )

    for ds in plan.schedule:
        for slot_name in ("breakfast", "lunch", "dinner", "snack"):
            slot = getattr(ds, slot_name)
            if slot is None:
                continue
            for di in slot.direct_items:
                entry = nutrients.get(di.ingredient_id)
                if entry is None:
                    demands.append(IngredientDemand(ingredient_id=di.ingredient_id, quantity=di.quantity, unit=di.unit))
                else:
                    _, as_purch_qty, as_purch_unit = _ingredient_to_raw_edible_and_as_purchased_g(di, entry, nutrients)
                    demands.append(
                        IngredientDemand(
                            ingredient_id=di.ingredient_id,
                            quantity=round(as_purch_qty, 4),
                            unit=as_purch_unit,
                        )
                    )

    # Compute per-recipe batch nutrition
    recipe_totals: dict[str, dict[str, float]] = {}
    for rid, rec in recipe_map.items():
        tot = {"kcal": 0.0, "protein": 0.0, "fat": 0.0, "carbs": 0.0, "fiber": 0.0, "sodium": 0.0}
        for ing in rec.ingredients:
            entry = nutrients.get(ing.ingredient_id)
            if entry is None:
                continue
            raw_ed_g, _, _ = _ingredient_to_raw_edible_and_as_purchased_g(ing, entry, nutrients)
            factor = raw_ed_g / entry.basis_qty
            tot["kcal"] += entry.calories_kcal * factor
            tot["protein"] += entry.protein_g * factor
            tot["fat"] += entry.fat_g * factor
            tot["carbs"] += entry.carbs_g * factor
            tot["fiber"] += entry.fiber_g * factor
            tot["sodium"] += entry.sodium_mg * factor
        recipe_totals[rid] = tot

    # Compute daily per-person macros (divided by total_macro_scale)
    scale = cfg.household.total_macro_scale
    daily_macros: list[DailyMacroActual] = []
    for ds in plan.schedule:
        day_tot = {"kcal": 0.0, "protein": 0.0, "fat": 0.0, "carbs": 0.0, "fiber": 0.0, "sodium": 0.0}
        for slot_name in ("breakfast", "lunch", "dinner", "snack"):
            slot = getattr(ds, slot_name)
            if slot is None:
                continue
            if slot.recipe_id and slot.recipe_id in recipe_totals:
                rec = recipe_map[slot.recipe_id]
                frac = slot.portions_consumed / float(rec.servings_produced)
                rt = recipe_totals[slot.recipe_id]
                for k in day_tot:
                    day_tot[k] += rt[k] * frac
            for di in slot.direct_items:
                entry = nutrients.get(di.ingredient_id)
                if entry is None:
                    continue
                raw_ed_g, _, _ = _ingredient_to_raw_edible_and_as_purchased_g(di, entry, nutrients)
                factor = raw_ed_g / entry.basis_qty
                day_tot["kcal"] += entry.calories_kcal * factor
                day_tot["protein"] += entry.protein_g * factor
                day_tot["fat"] += entry.fat_g * factor
                day_tot["carbs"] += entry.carbs_g * factor
                day_tot["fiber"] += entry.fiber_g * factor
                day_tot["sodium"] += entry.sodium_mg * factor

        daily_macros.append(
            DailyMacroActual(
                day=ds.day,
                calories_kcal=round(day_tot["kcal"] / scale, 1),
                protein_g=round(day_tot["protein"] / scale, 1),
                fat_g=round(day_tot["fat"] / scale, 1),
                carbs_g=round(day_tot["carbs"] / scale, 1),
                fiber_g=round(day_tot["fiber"] / scale, 1),
                sodium_mg=round(day_tot["sodium"] / scale, 1),
            )
        )

    avg_macros = DailyMacroActual(
        day="7d_avg",
        calories_kcal=round(sum(d.calories_kcal for d in daily_macros) / len(daily_macros), 1),
        protein_g=round(sum(d.protein_g for d in daily_macros) / len(daily_macros), 1),
        fat_g=round(sum(d.fat_g for d in daily_macros) / len(daily_macros), 1),
        carbs_g=round(sum(d.carbs_g for d in daily_macros) / len(daily_macros), 1),
        fiber_g=round(sum(d.fiber_g for d in daily_macros) / len(daily_macros), 1),
        sodium_mg=round(sum(d.sodium_mg for d in daily_macros) / len(daily_macros), 1),
    )

    # Check macro tolerance bands
    tgt = cfg.household.daily_macro_targets_per_person
    tol = tgt.tolerance_pct
    for label, actual, target, pct in [
        ("calories_kcal", avg_macros.calories_kcal, tgt.calories_kcal, tol.calories),
        ("protein_g", avg_macros.protein_g, tgt.protein_g, tol.protein),
        ("fat_g", avg_macros.fat_g, tgt.fat_g, tol.fat),
        ("carbs_g", avg_macros.carbs_g, tgt.carbs_g, tol.carbs),
    ]:
        lo = target * (1.0 - pct / 100.0)
        hi = target * (1.0 + pct / 100.0)
        if actual < lo or actual > hi:
            unresolved.append(
                f"Daily avg {label}={actual:.1f} outside target {target:.1f} ±{pct:.0f}% ([{lo:.1f}, {hi:.1f}])"
            )

    # Run checkout optimizer on final weekly demand
    opt = optimize_checkout(demands, pantry_items, offers, nutrients, cfg, shopping_date)
    best_cost = (
        opt.best_pair.total_cents
        if (opt.recommended_scenario_type == "two_store_split" and opt.best_pair)
        else (
            opt.best_single_store.total_cents
            if opt.best_single_store
            else (opt.best_pair.total_cents if opt.best_pair else None)
        )
    )
    if best_cost is None:
        unresolved.append("No complete single-store or two-store checkout scenario covers all required ingredients.")
    elif best_cost > cfg.household.cad_budget_cents:
        unresolved.append(
            f"Estimated checkout {format_cad(best_cost)} exceeds weekly budget {format_cad(cfg.household.cad_budget_cents)}."
        )

    # Check packaged items with incomplete allergen evidence
    allergen_flags: list[str] = []
    chosen_lines = (
        opt.best_pair.lines
        if (opt.recommended_scenario_type in ("two_store_split", "two_store_for_coverage") and opt.best_pair)
        else (opt.best_single_store.lines if opt.best_single_store else [])
    )
    offer_by_name = {o.raw_name: o for o in offers}
    for ln in chosen_lines:
        base_name = re.sub(r"\s*\[PM <- [^\]]+\]$", "", ln.raw_name)
        matched_off = offer_by_name.get(base_name) or offer_by_name.get(ln.raw_name)
        is_packaged_non_produce = (
            matched_off is not None
            and not (matched_off.category_group == "produce" and matched_off.prep_state == "raw")
        ) or ("variable" not in ln.package_description and "increment" not in ln.package_description and matched_off is None)
        if is_packaged_non_produce and (matched_off is None or not matched_off.allergen_evidence_complete):
            allergen_flags.append(
                f"{ln.ingredient_id} ({ln.raw_name} @ {ln.banner}): packaged item lacks complete allergen label evidence — verify label manually"
            )

    return PlanVerificationResult(
        valid_schema_and_rules=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        allergen_review_flags=sorted(set(allergen_flags)),
        unresolved_constraints=unresolved,
        missing_nutrition_ids=sorted(missing_nutr),
        daily_macros_per_person=daily_macros,
        avg_daily_per_person=avg_macros,
        batch_portions_produced=produced_by_recipe,
        batch_portions_consumed=consumed_by_recipe,
        batch_leftover_portions=leftover_portions,
        weekly_demands=demands,
        optimization=opt,
    )


def extract_json_object(raw_text: str) -> str:
    """Extract JSON payload from plain JSON or fenced markdown block."""
    s = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, flags=re.S)
    if m:
        return m.group(1)
    first = s.find("{")
    last = s.rfind("}")
    if first != -1 and last != -1 and last > first:
        return s[first : last + 1]
    return s


async def request_local_llm_plan(
    prompt_text: str,
    cfg: AppConfig,
    *,
    shortlist: ShortlistBundle,
    offers: list[NormalizedOffer],
    pantry_items: list[PantryItem],
    nutrients: dict[str, NutrientEntry],
    shopping_date: date,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[WeeklyMealPlan | None, PlanVerificationResult | None, str]:
    """Call local OpenAI-compatible `/v1/chat/completions` with up to 2 bounded constraint revisions."""
    base_url = cfg.llm.resolved_base_url()
    endpoint = f"{base_url}/chat/completions"
    model_name = cfg.llm.resolved_model()
    api_key = cfg.llm.resolved_api_key()

    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "You are a bilingual meal planner for Laval, Quebec. Output ONLY valid JSON matching the schema.",
        },
        {"role": "user", "content": prompt_text},
    ]

    last_err = ""
    best_plan: WeeklyMealPlan | None = None
    best_ver: PlanVerificationResult | None = None

    async with httpx.AsyncClient(timeout=cfg.llm.timeout_seconds, transport=transport) as client:
        for attempt in range(cfg.llm.max_revisions + 1):
            payload = {
                "model": model_name,
                "temperature": cfg.llm.temperature,
                "messages": messages,
                "response_format": {"type": "json_object"},
            }
            try:
                resp = await client.post(endpoint, json=payload, headers=headers)
                resp.raise_for_status()
                body = resp.json()
                content = body["choices"][0]["message"]["content"]
            except (httpx.TimeoutException, httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last_err = f"Local LLM error at {endpoint}: {type(exc).__name__}: {exc}"
                return best_plan, best_ver, last_err

            try:
                parsed_json = json.loads(extract_json_object(content))
                plan = WeeklyMealPlan.model_validate(parsed_json)
            except (json.JSONDecodeError, ValidationError) as exc:
                last_err = f"Invalid model JSON on attempt {attempt + 1}: {exc}"
                messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Your JSON failed schema validation: {exc}. Return valid JSON matching the exact schema.",
                    }
                )
                continue

            ver = verify_and_price_plan(
                plan,
                shortlist=shortlist,
                offers=offers,
                pantry_items=pantry_items,
                nutrients=nutrients,
                cfg=cfg,
                shopping_date=shopping_date,
            )
            best_plan = plan
            best_ver = ver
            if ver.valid_schema_and_rules and not ver.unresolved_constraints:
                return plan, ver, ""

            gaps = ver.errors + ver.unresolved_constraints
            last_err = "; ".join(gaps)
            if attempt < cfg.llm.max_revisions:
                messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Please revise the JSON meal plan to fix these computed gaps:\n- "
                            + "\n- ".join(gaps)
                        ),
                    }
                )

    return best_plan, best_ver, last_err


def load_plan_json_file(plan_path: str | Path) -> WeeklyMealPlan:
    """Import and Pydantic-validate a pasted/saved JSON meal plan file."""
    raw = Path(plan_path).read_text(encoding="utf-8")
    data = json.loads(extract_json_object(raw))
    return WeeklyMealPlan.model_validate(data)


def render_weekly_markdown_report(
    *,
    shopping_date: date,
    mode_label: Literal["DEMO (OFFLINE FIXTURE)", "LIVE"],
    postal_code: str,
    cfg: AppConfig,
    source_runs: list[SourceRunRecord],
    offers: list[NormalizedOffer],
    shortlist: ShortlistBundle,
    plan: WeeklyMealPlan | None,
    verification: PlanVerificationResult | None,
    optimization: OptimizationSummary,
    storage: GroceryStorage | None = None,
    llm_note: str = "",
) -> str:
    """Render complete weekly markdown report `output/weekly_plan_YYYY-MM-DD.md`."""
    snap_week = thursday_snapshot_week(shopping_date)
    now_str = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M %Z")

    active_flyers = [
        o
        for o in offers
        if not o.excluded_non_food
        and not o.is_baseline_estimate
        and is_offer_active_on_date(o.valid_from, o.valid_to, shopping_date, cfg.location.timezone, cfg.freshness.flyer_grace_days)
    ]
    review_items = [o for o in offers if o.review_required and not o.excluded_non_food]

    lines = [
        f"# Grocery Saver Weekly Report — {shopping_date.isoformat()}",
        "",
        f"- **Status:** `{mode_label}`",
        f"- **Shopping Date:** `{shopping_date.isoformat()}` (Snapshot Week: `{snap_week}`)",
        f"- **Postal Code:** `{postal_code}` ({cfg.location.city}, {cfg.location.province})",
        f"- **Generated:** `{now_str}`",
        f"- **Weekly Budget:** {format_cad(cfg.household.cad_budget_cents)}",
        f"- **Valid Deduplicated Offers:** {len(active_flyers)} active non-food offers ({len(review_items)} flagged for review)",
        "",
        "## 1. Store & Source Coverage",
        "| Source | Adapter | Live Status | Run Status | Raw | Kept | Notes |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for sr in source_runs:
        lines.append(
            f"| {sr.source_name} | {sr.adapter} | `{sr.live_status}` | `{sr.status}` | {sr.items_raw} | {sr.items_kept} | {sr.error_message or 'OK'} |"
        )

    lines.extend(["", "## 2. Store Comparison & Checkout Optimization"])
    lines.append("### Complete Single-Store Rankings (including Virtual Maxi Price-Match)")
    if optimization.complete_single_store_ranked:
        lines.append("| Rank | Scenario | Status | Total (CAD) | Est. Lines? | Regional Scope? | Verified Price Matches |")
        lines.append("|---:|---|---|---:|---|---|---:|")
        for idx, res in enumerate(optimization.complete_single_store_ranked, start=1):
            lines.append(
                f"| {idx} | {res.branch_name} | `{res.completeness_status}` | {format_cad(res.total_cents)} | "
                f"{'Yes' if res.has_estimated_lines else 'No'} | {'Yes' if res.has_regional_flyer_lines else 'No'} | "
                f"{len(res.verified_price_matches)} |"
            )
    else:
        lines.append("_No single physical branch covers all required ingredients._")

    lines.append("")
    lines.append("### Incomplete Single-Store Subtotals (Excluded from Complete Rankings)")
    if optimization.incomplete_single_store:
        lines.append("| Branch | Partial Subtotal | Missing Items |")
        lines.append("|---|---:|---|")
        for res in optimization.incomplete_single_store:
            sub_disp = format_cad(res.total_cents) if res.prices_retrieved else "No prices retrieved"
            lines.append(
                f"| {res.branch_name} | {sub_disp} | {', '.join(res.missing_items)} |"
            )
    else:
        lines.append("_All evaluated branches covered the full demand._")

    # Ordinary Maxi vs Virtual Price-Match comparison
    maxi_ord = [r for r in optimization.single_store_results if strip_accents(r.banner) == "maxi" and not r.is_virtual_price_match]
    maxi_pm = [r for r in optimization.single_store_results if strip_accents(r.banner) == "maxi" and r.is_virtual_price_match]
    if maxi_ord or maxi_pm:
        lines.extend(["", "### Ordinary Maxi vs. Conditional Virtual Maxi Price-Match"])
        for ord_r in maxi_ord:
            pm_r = next((p for p in maxi_pm if p.branch_id == ord_r.branch_id), None)
            lines.append(
                f"- **Ordinary {ord_r.branch_name}:** {format_cad(ord_r.total_cents)} (`{ord_r.completeness_status}`)"
            )
            if pm_r:
                lines.append(
                    f"- **Virtual Price-Match {pm_r.branch_name}:** {format_cad(pm_r.total_cents)} (`{pm_r.completeness_status}`, "
                    f"savings {format_cad(ord_r.total_cents - pm_r.total_cents)})"
                )
                for pr in pm_r.verified_price_matches:
                    lines.append(
                        f"  - Match proof: **{pr.competitor_banner}** — `{pr.competitor_item_name}` at "
                        f"{format_cad(pr.competitor_price_cents)} (`{pr.match_basis}`, limit {pr.max_matched_qty}, "
                        f"valid_to `{pr.valid_to}`, ad: {pr.ad_url})"
                    )
                if pm_r.unverified_price_match_candidates:
                    lines.append("  - Unverified competitor candidates (excluded from savings, kept for review):")
                    for uc in pm_r.unverified_price_match_candidates[:10]:
                        lines.append(
                            f"    - `{uc.ingredient_id}` @ {uc.competitor_banner} ({uc.competitor_item_name}): {uc.rejection_reason}"
                        )

    lines.extend(["", "### Two-Store Pair Analysis"])
    if optimization.best_pair:
        bp = optimization.best_pair
        sav_str = (
            f"{format_cad(bp.savings_vs_best_single_cents)} ({'estimated' if bp.savings_are_estimated else 'verified'})"
            if bp.savings_vs_best_single_cents is not None
            else "Unknown (no complete 1-store baseline)"
        )
        lines.append(
            f"- **Best Complete Pair:** {bp.branch_a.name} + {bp.branch_b.name} — {format_cad(bp.total_cents)} (`{bp.completeness_status}`)"
        )
        lines.append(f"- **Savings vs. Cheapest Complete 1-Store:** {sav_str}")
        lines.append(
            f"- **Split Verdict:** `{'RECOMMEND_SPLIT' if bp.recommend_split else 'KEEP_SINGLE_STOP'}` — {bp.recommendation_reason}"
        )
    else:
        lines.append("_No complete two-store combination found._")

    if optimization.item_comparisons:
        lines.extend(["", "### Lowest Unit Price vs. Lowest Actual Checkout Cost (Per Item)"])
        lines.append("| Item | Weekly Need | Lowest Unit Price | Lowest Actual Checkout Cost |")
        lines.append("|---|---:|---|---|")
        for ic in optimization.item_comparisons:
            u_est = " (est)" if ic.lowest_unit_price_is_estimate else ""
            c_est = " (est)" if ic.lowest_checkout_is_estimate else ""
            lines.append(
                f"| `{ic.ingredient_id}` | {ic.demand_qty:g} {ic.demand_unit} | "
                f"**{ic.lowest_unit_price_display}** @ {ic.lowest_unit_price_banner} (`{ic.lowest_unit_price_raw_name}`, pack checkout {format_cad(ic.lowest_unit_price_checkout_cents)}{u_est}) | "
                f"**{format_cad(ic.lowest_checkout_cents)}** @ {ic.lowest_checkout_banner} (`{ic.lowest_checkout_raw_name}`, {ic.lowest_checkout_packages:g}x, {ic.lowest_checkout_unit_price_display}{c_est}) |"
            )

    if optimization.costco_watchlist:
        costco_status = "enabled (`costco_member: true`)" if cfg.household.has_costco_membership else "disabled (`costco_member: false`)"
        lines.extend(["", f"### Costco Laval (#505) Watchlist (membership {costco_status})"])
        for cw in optimization.costco_watchlist:
            est_tag = " [ESTIMATE]" if cw.is_estimate else ""
            lines.append(
                f"- **{cw.banner}** — `{cw.raw_name}` | Price: `{cw.effective_price_display}` | Unit: `{cw.unit_price_display}` | Flag: `{cw.flag_reason}`{est_tag}"
            )

    if optimization.outside_laval_or_unverified:
        lines.extend(["", "### Outside Laval or Unverified Branches (Excluded from Laval Rankings)"])
        for fl in optimization.outside_laval_or_unverified[:25]:
            lines.append(
                f"- **{fl.banner}** — `{fl.raw_name}` ({fl.effective_price_display}, {fl.unit_price_display}) — `{fl.flag_reason}`"
            )

    # Selected Shopping List grouped by physical store
    lines.extend(["", "## 3. Recommended Shopping List (Grouped by Physical Store)"])
    if optimization.recommended_scenario_type == "two_store_split" and optimization.best_pair:
        chosen_lines = optimization.best_pair.lines
        chosen_total = optimization.best_pair.total_cents
        chosen_label = f"{optimization.best_pair.branch_a.name} + {optimization.best_pair.branch_b.name}"
    elif optimization.recommended_scenario_type == "two_store_for_coverage" and optimization.best_pair:
        chosen_lines = optimization.best_pair.lines
        chosen_total = optimization.best_pair.total_cents
        chosen_label = f"{optimization.best_pair.branch_a.name} + {optimization.best_pair.branch_b.name} (coverage)"
    elif optimization.best_single_store:
        chosen_lines = optimization.best_single_store.lines
        chosen_total = optimization.best_single_store.total_cents
        chosen_label = optimization.best_single_store.branch_name
    else:
        chosen_lines = []
        chosen_total = 0
        chosen_label = "Incomplete"

    lines.append(
        f"- **Selected Checkout:** {chosen_label} — Estimated Total: **{format_cad(chosen_total)}** "
        f"(vs. Budget {format_cad(cfg.household.cad_budget_cents)})"
    )

    by_store: dict[str, list[Any]] = {}
    for ln in chosen_lines:
        by_store.setdefault(ln.branch_name, []).append(ln)

    for store_name, slines in by_store.items():
        store_sub = sum(l.line_cost_cents for l in slines)
        lines.extend(["", f"### {store_name} (Subtotal: {format_cad(store_sub)})"])
        lines.append("| Ingredient | Product | Qty / Packs | Unit Price | Line Cost | Provenance & Proof |")
        lines.append("|---|---|---|---:|---:|---|")
        for l in slines:
            flags = []
            if l.is_estimated:
                flags.append("EST")
            if l.is_stale_baseline:
                flags.append("STALE_HIST")
            if not l.branch_eligibility_verified:
                flags.append("REGIONAL_FLYER")
            if l.price_match_proof:
                flags.append(f"PM:{l.price_match_proof.competitor_banner}({l.price_match_proof.match_basis})")
            flag_str = ", ".join(flags) or "VERIFIED"
            lines.append(
                f"| `{l.ingredient_id}` | {l.raw_name} | {l.packages_or_units:g}x ({l.package_description}; bought {l.purchased_qty:g} {l.purchased_unit}, leftover {l.leftover_qty:g}) | "
                f"{l.unit_price_display} | {format_cad(l.line_cost_cents)} | `{flag_str}` ({l.valid_to or 'n/a'}) |"
            )

    # Stock-up deals & 90-day historical comparison
    if storage is not None:
        lines.extend(["", "## 4. 90-Day Historical Low & Stock-Up Deals (<=110% of 90d Low)"])
        seen_hist: set[str] = set()
        hist_rows = []
        for it in shortlist.items:
            if it.ingredient_id in seen_hist:
                continue
            seen_hist.add(it.ingredient_id)
            matching_off = next(
                (o for o in active_flyers if o.canonical_ingredient_id == it.ingredient_id and o.normalized_cents_per_basis == it.normalized_cents_per_basis),
                None,
            )
            if matching_off:
                hs = storage.compute_historical_low(
                    matching_off,
                    shopping_date=shopping_date,
                    current_snapshot_week=snap_week,
                    lookback_days=cfg.freshness.history_lookback_days,
                    stock_up_threshold_pct=cfg.freshness.stock_up_threshold_pct,
                )
                hist_rows.append((it.ingredient_id, matching_off.banner, hs))
        if hist_rows:
            lines.append("| Ingredient | Banner | Current Norm. | 90d Prior Low | Prior Weeks | Low Dates | Verdict |")
            lines.append("|---|---|---:|---:|---:|---|---|")
            for ing_id, ban, hs in hist_rows[:15]:
                verdict = (
                    "INSUFFICIENT_EVIDENCE"
                    if hs.insufficient_evidence
                    else ("STOCK_UP_DEAL" if hs.stock_up_deal else "NORMAL")
                )
                lines.append(
                    f"| `{ing_id}` | {ban} | {format_cad(hs.current_cents_per_basis)}/{hs.unit_basis} | "
                    f"{format_cad(hs.prior_low_cents_per_basis)} | {hs.prior_distinct_weeks} | "
                    f"{', '.join(hs.prior_low_dates) or '-'} | `{verdict}` |"
                )

    # Pantry usage & leftovers
    lines.extend(["", "## 5. Pantry Usage & Leftovers"])
    if optimization.pantry_usage:
        lines.append("| Ingredient | Gross Demand | Pantry Used | Net Shopping Demand | Unit |")
        lines.append("|---|---:|---:|---:|---|")
        for pu in optimization.pantry_usage:
            if pu.pantry_used > 0:
                lines.append(
                    f"| `{pu.ingredient_id}` | {pu.gross_demand:g} | {pu.pantry_used:g} | {pu.net_demand:g} | {pu.unit} |"
                )
    else:
        lines.append("_No pantry deductions applied._")

    if verification and verification.batch_leftover_portions:
        lines.append("")
        lines.append("### Cooked Batch Portion Ledger")
        for rid, prod in verification.batch_portions_produced.items():
            cons = verification.batch_portions_consumed.get(rid, 0.0)
            rem = verification.batch_leftover_portions.get(rid, 0.0)
            lines.append(f"- `{rid}`: produced {prod}, consumed {cons:g}, remaining {rem:g}")

    # Meal Plan, Prep Schedule, and Daily Per-Person Macros
    lines.extend(["", "## 6. Seven-Day Menu & Prep Schedule"])
    if llm_note:
        lines.append(f"> Note: {llm_note}")
    if plan and verification:
        lines.append(f"**Plan:** {plan.plan_title}")
        lines.append("")
        lines.append("### Cooking Sessions (Max 2)")
        for s in plan.sessions:
            lines.append(f"- **{s.session_id} ({s.day}):** {s.label}")
        lines.append("")
        lines.append("### Daily Schedule")
        lines.append("| Day | Breakfast | Lunch (Packable on School Days) | Dinner | Snack |")
        lines.append("|---|---|---|---|---|")
        rec_names = {r.recipe_id: r.name for r in plan.recipes}
        for ds in plan.schedule:
            def _fmt_slot(m: MealEntry | None) -> str:
                if not m:
                    return "-"
                if m.recipe_id:
                    return f"{rec_names.get(m.recipe_id, m.recipe_id)} ({m.portions_consumed:g} p.)"
                return m.label or ", ".join(f"{d.ingredient_id} {d.quantity:g}{d.unit}" for d in m.direct_items)

            lines.append(
                f"| {ds.day} | {_fmt_slot(ds.breakfast)} | {_fmt_slot(ds.lunch)} | {_fmt_slot(ds.dinner)} | {_fmt_slot(ds.snack)} |"
            )

        lines.extend(["", "## 7. Daily Per-Person Macros (CNF Raw/As-Purchased Basis)"])
        tgt = cfg.household.daily_macro_targets_per_person
        lines.append(
            f"- **Reference Target (x1.00 person):** {tgt.calories_kcal:.0f} kcal | "
            f"Protein {tgt.protein_g:.0f} g | Fat {tgt.fat_g:.0f} g | Carbs {tgt.carbs_g:.0f} g"
        )
        for mem in cfg.household.effective_members:
            lines.append(
                f"  - **{mem.name} (x{mem.scale_multiplier:.2f}):** "
                f"{tgt.calories_kcal * mem.scale_multiplier:.0f} kcal | "
                f"P {tgt.protein_g * mem.scale_multiplier:.0f} g | "
                f"F {tgt.fat_g * mem.scale_multiplier:.0f} g | "
                f"C {tgt.carbs_g * mem.scale_multiplier:.0f} g"
            )
        lines.append("")
        lines.append("| Day | Calories (kcal) | Protein (g) | Fat (g) | Carbs (g) | Fiber (g) | Sodium (mg) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for dm in verification.daily_macros_per_person:
            lines.append(
                f"| {dm.day} | {dm.calories_kcal:.1f} | {dm.protein_g:.1f} | {dm.fat_g:.1f} | {dm.carbs_g:.1f} | {dm.fiber_g:.1f} | {dm.sodium_mg:.1f} |"
            )
        if verification.avg_daily_per_person:
            av = verification.avg_daily_per_person
            lines.append(
                f"| **7d Avg** | **{av.calories_kcal:.1f}** | **{av.protein_g:.1f}** | **{av.fat_g:.1f}** | **{av.carbs_g:.1f}** | **{av.fiber_g:.1f}** | **{av.sodium_mg:.1f}** |"
            )

        if verification.unresolved_constraints or verification.errors or verification.allergen_review_flags:
            lines.extend(["", "## 8. Warnings, Allergen Label Review & Unresolved Constraints"])
            for err in verification.errors:
                lines.append(f"- **RULE ERROR:** {err}")
            for uc in verification.unresolved_constraints:
                lines.append(f"- **UNRESOLVED CONSTRAINT:** {uc}")
            for af in verification.allergen_review_flags:
                lines.append(f"- **ALLERGEN LABEL REVIEW:** {af}")
    else:
        lines.append("_No meal plan generated (LLM unavailable or price-only run). Exported `weekly_prompt.txt` remains ready._")

    return "\n".join(lines) + "\n"
