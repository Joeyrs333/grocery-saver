"""Checkout optimizer: demand aggregation, pantry subtraction, branch pricing, Maxi price-matching, and 2-store pairs."""

from __future__ import annotations

import itertools
import math
import re
from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field

from core.models import (
    AppConfig,
    BranchConfig,
    NormalizedOffer,
    NutrientEntry,
    PantryItem,
    round_cents_decimal,
)
from core.normalizer import convert_quantity_explicit, strip_accents
from scrapers.flipp import is_offer_active_on_date


class IngredientDemand(BaseModel):
    ingredient_id: str
    quantity: float = Field(gt=0.0)
    unit: Literal["g", "ml", "count"]
    display_label: str = ""
    match_mode: Literal["canonical", "family", "freeform"] = "canonical"
    family_ids: list[str] = Field(default_factory=list)
    search_tokens: list[str] = Field(default_factory=list)


class PantryUsageLine(BaseModel):
    ingredient_id: str
    gross_demand: float
    pantry_used: float
    net_demand: float
    unit: Literal["g", "ml", "count"]


class PriceMatchProof(BaseModel):
    competitor_banner: str
    competitor_item_name: str
    competitor_price_cents: int
    unit_basis: str
    normalized_cents_per_basis: int
    ad_url: str
    valid_to: str
    match_basis: Literal["upc", "exact_attributes"]
    max_matched_qty: int
    savings_cents_per_unit: int


class UnverifiedPriceMatchCandidate(BaseModel):
    ingredient_id: str
    competitor_banner: str
    competitor_item_name: str
    competitor_cents_per_basis: int
    maxi_cents_per_basis: int | None
    ad_url: str
    rejection_reason: str


class CheckoutLine(BaseModel):
    ingredient_id: str
    branch_id: str
    branch_name: str
    banner: str
    raw_name: str
    packages_or_units: float
    package_description: str
    purchased_qty: float
    purchased_unit: Literal["g", "ml", "count"]
    demand_qty: float
    leftover_qty: float
    unit_price_display: str
    line_cost_cents: int
    is_estimated: bool = False
    is_stale_baseline: bool = False
    branch_eligibility_verified: bool = False
    source_name: str
    source_url: str
    valid_from: str = ""
    valid_to: str = ""
    price_match_proof: PriceMatchProof | None = None


class BranchBasketResult(BaseModel):
    scenario_id: str
    branch_id: str
    branch_name: str
    banner: str
    is_virtual_price_match: bool = False
    complete: bool
    completeness_status: Literal["complete_verified", "complete_estimated", "incomplete"]
    total_cents: int
    lines: list[CheckoutLine] = Field(default_factory=list)
    missing_items: list[str] = Field(default_factory=list)
    has_estimated_lines: bool = False
    has_regional_flyer_lines: bool = False
    eligible_offer_count: int = 0
    prices_retrieved: bool = True
    source_status_note: str = ""
    verified_price_matches: list[PriceMatchProof] = Field(default_factory=list)
    unverified_price_match_candidates: list[UnverifiedPriceMatchCandidate] = Field(default_factory=list)


class PairBasketResult(BaseModel):
    pair_id: str
    branch_a: BranchConfig
    branch_b: BranchConfig
    complete: bool
    completeness_status: Literal["complete_verified", "complete_estimated", "incomplete"]
    total_cents: int
    lines: list[CheckoutLine] = Field(default_factory=list)
    missing_items: list[str] = Field(default_factory=list)
    has_estimated_lines: bool = False
    savings_vs_best_single_cents: int | None = None
    savings_are_estimated: bool = False
    recommend_split: bool = False
    recommendation_reason: str = ""


class FlaggedOfferRecord(BaseModel):
    banner: str
    raw_name: str
    canonical_ingredient_id: str | None = None
    flag_reason: str
    effective_price_display: str = "unknown"
    unit_price_display: str = "N/A"
    is_estimate: bool = False
    source_url: str = ""
    valid_from: str = ""
    valid_to: str = ""


class ItemComparisonRecord(BaseModel):
    ingredient_id: str
    demand_qty: float
    demand_unit: Literal["g", "ml", "count"]
    lowest_unit_price_banner: str
    lowest_unit_price_branch: str
    lowest_unit_price_raw_name: str
    lowest_unit_price_display: str
    lowest_unit_price_cents_per_basis: int
    lowest_unit_price_checkout_cents: int
    lowest_unit_price_is_estimate: bool = False
    lowest_checkout_banner: str
    lowest_checkout_branch: str
    lowest_checkout_raw_name: str
    lowest_checkout_cents: int
    lowest_checkout_packages: float
    lowest_checkout_unit_price_display: str
    lowest_checkout_is_estimate: bool = False


class OptimizationSummary(BaseModel):
    shopping_date: str
    pantry_usage: list[PantryUsageLine] = Field(default_factory=list)
    net_demands: list[IngredientDemand] = Field(default_factory=list)
    single_store_results: list[BranchBasketResult] = Field(default_factory=list)
    complete_single_store_ranked: list[BranchBasketResult] = Field(default_factory=list)
    incomplete_single_store: list[BranchBasketResult] = Field(default_factory=list)
    best_single_store: BranchBasketResult | None = None
    pair_results: list[PairBasketResult] = Field(default_factory=list)
    best_pair: PairBasketResult | None = None
    recommended_scenario_type: Literal["single_store", "two_store_split", "two_store_for_coverage", "incomplete"] = "incomplete"
    outside_laval_or_unverified: list[FlaggedOfferRecord] = Field(default_factory=list)
    costco_watchlist: list[FlaggedOfferRecord] = Field(default_factory=list)
    item_comparisons: list[ItemComparisonRecord] = Field(default_factory=list)


def aggregate_and_subtract_pantry(
    demands: list[IngredientDemand],
    pantry_items: list[PantryItem],
    nutrients: dict[str, NutrientEntry],
    shopping_date: date,
) -> tuple[list[IngredientDemand], list[PantryUsageLine]]:
    """Aggregate weekly ingredient demands and subtract usable pantry stock once."""
    gross_by_ing: dict[str, tuple[float, Literal["g", "ml", "count"]]] = {}
    meta_by_ing: dict[str, IngredientDemand] = {}
    for d in demands:
        if d.ingredient_id not in gross_by_ing:
            gross_by_ing[d.ingredient_id] = (d.quantity, d.unit)
            meta_by_ing[d.ingredient_id] = d
        else:
            cur_q, cur_u = gross_by_ing[d.ingredient_id]
            if d.unit == cur_u:
                gross_by_ing[d.ingredient_id] = (cur_q + d.quantity, cur_u)
            else:
                conv = convert_quantity_explicit(d.ingredient_id, d.quantity, d.unit, cur_u, nutrients)
                if conv is None:
                    raise ValueError(
                        f"Cannot aggregate incompatible demand units for {d.ingredient_id!r}: {d.unit} vs {cur_u}"
                    )
                gross_by_ing[d.ingredient_id] = (cur_q + conv, cur_u)

    usable_pantry: dict[str, list[PantryItem]] = {}
    for p in pantry_items:
        if not p.usable or p.quantity <= 0:
            continue
        if p.expires_on is not None and p.expires_on < shopping_date:
            continue
        usable_pantry.setdefault(p.ingredient_id, []).append(p)

    net_demands: list[IngredientDemand] = []
    usage_lines: list[PantryUsageLine] = []

    for ing_id, (gross_q, unit) in sorted(gross_by_ing.items()):
        pantry_avail = 0.0
        for p in usable_pantry.get(ing_id, []):
            if p.unit == unit:
                pantry_avail += p.quantity
            else:
                conv = convert_quantity_explicit(ing_id, p.quantity, p.unit, unit, nutrients)
                if conv is not None:
                    pantry_avail += conv
        used = min(gross_q, pantry_avail)
        net_q = max(0.0, round(gross_q - used, 4))
        usage_lines.append(
            PantryUsageLine(
                ingredient_id=ing_id,
                gross_demand=round(gross_q, 2),
                pantry_used=round(used, 2),
                net_demand=round(net_q, 2),
                unit=unit,
            )
        )
        if net_q > 1e-6:
            src_meta = meta_by_ing[ing_id]
            net_demands.append(
                IngredientDemand(
                    ingredient_id=ing_id,
                    quantity=net_q,
                    unit=unit,
                    display_label=src_meta.display_label,
                    match_mode=src_meta.match_mode,
                    family_ids=list(src_meta.family_ids),
                    search_tokens=list(src_meta.search_tokens),
                )
            )

    return net_demands, usage_lines


def _canonical_banner(name: str) -> str:
    na = strip_accents(name).replace(" ", "")
    if na in ("supermarchepa", "pa"):
        return "supermarchepa"
    if "clubentrepot" in na or "wholesaleclub" in na:
        return "clubentrepot"
    if "adonis" in na:
        return "adonis"
    if "kabul" in na:
        return "marchekabul"
    if "euromarche" in na:
        return "euromarche"
    if "costco" in na:
        return "costco"
    if "col-fax" in na or "colfax" in na:
        return "colfax"
    if "tigregeant" in na or "gianttiger" in na:
        return "tigregeant"
    if "inter-marche" in na or "intermarche" in na:
        return "intermarche"
    if "aures" in na:
        return "aures"
    if "atlantis" in na:
        return "atlantis"
    if "avril" in na:
        return "avril"
    if "alimentsm&m" in na or "m&mfood" in na or na == "m&m":
        return "mmfoodmarket"
    if "marchestau" in na or "marchetau" in na:
        return "marchestau"
    if "premieremoisson" in na:
        return "premieremoisson"
    if "rachellebery" in na:
        return "rachellebery"
    if "vieenvert" in na:
        return "vieenvert"
    if "marchenuvo" in na:
        return "marchenuvo"
    if "marchec&t" in na or "marchect" in na:
        return "marchect"
    if "bonanza" in na:
        return "bonanza"
    if na in ("t&t", "t&tsupermarket", "tandt", "ttsupermarket", "tnt"):
        return "tnt"
    return na


def _has_membership(cfg: AppConfig, req: str) -> bool:
    if req in ("costco", "costco_member"):
        return cfg.household.has_costco_membership
    return bool(cfg.household.memberships.get(req, False))


_STOP_TOKENS = {"de", "du", "des", "la", "le", "les", "au", "aux", "et", "en", "a", "d", "l", "of", "the", "and", "with"}


def _phrase_matches_text(phrase: str, hay: str) -> bool:
    """Return True if all significant words in *phrase* appear as whole words (allowing simple plurals) in *hay*."""
    words = [w for w in re.findall(r"[a-z0-9]+", strip_accents(phrase)) if len(w) >= 2 and w not in _STOP_TOKENS]
    if not words:
        return False
    for w in words:
        stem = w[:-1] if len(w) >= 4 and w.endswith("s") else w
        if not re.search(rf"(?<![a-z0-9]){re.escape(stem)}(?:s|es|x)?(?![a-z0-9])", hay):
            return False
    return True


def offer_matches_demand(off: NormalizedOffer, d: IngredientDemand) -> bool:
    """Match an offer against a canonical, broad-family, or freeform user demand."""
    if off.excluded_non_food or off.promo_ambiguous or off.checkout_price_unknown:
        return False

    if d.match_mode == "canonical":
        return off.canonical_ingredient_id == d.ingredient_id

    hay = strip_accents(f"{off.raw_name} {off.brand or ''}")
    if d.match_mode == "family":
        if off.canonical_ingredient_id and off.canonical_ingredient_id in d.family_ids:
            return True
        # Also allow non-processed, non-excluded items whose title clearly matches the family (e.g. Brie/Oka for "cheese", Filets de poitrine for "chicken")
        if off.prep_state not in ("processed", "non_food") and any(_phrase_matches_text(tok, hay) for tok in d.search_tokens):
            return True
        return False

    # Freeform product search
    return any(_phrase_matches_text(tok, hay) for tok in d.search_tokens)


def filter_eligible_offers_for_branch(
    offers: list[NormalizedOffer],
    branch: BranchConfig,
    cfg: AppConfig,
    shopping_date: date,
    *,
    allow_freeform: bool = False,
) -> list[NormalizedOffer]:
    """Filter offers valid for *branch* on *shopping_date* respecting area verification, expiry, and memberships."""
    if not cfg.is_branch_in_area(branch):
        return []
    if _canonical_banner(branch.banner) == "costco" and not cfg.household.has_costco_membership:
        return []

    eligible: list[NormalizedOffer] = []

    for off in offers:
        if off.excluded_non_food or off.promo_ambiguous or off.checkout_price_unknown:
            continue
        if not allow_freeform:
            if off.review_required or off.normalized_cents_per_basis is None or off.unit_basis == "unknown":
                continue
        else:
            if off.effective_price_cents is None:
                continue
        if off.location_scope.startswith("outside_laval"):
            continue

        # Branch isolation: branch-specific offers MUST match exact branch_id!
        if off.branch_id:
            if off.branch_id != branch.branch_id:
                continue
        else:
            # Regional flyer: must match banner name AND branch must be verified Laval
            if _canonical_banner(off.banner) != _canonical_banner(branch.banner):
                continue

        # Validity window check (keep future and expired offers out of shopping-date comparison)
        if not off.is_baseline_estimate:
            if not is_offer_active_on_date(
                off.valid_from,
                off.valid_to,
                shopping_date,
                tz_name=cfg.location.timezone,
                grace_days=cfg.freshness.flyer_grace_days,
            ):
                continue

        # Membership check
        if off.membership_required:
            has_member = _has_membership(cfg, off.membership_required)
            if not has_member:
                # If non-member regular price exists, synthesize regular view instead of member promo
                if off.regular_price_cents is not None and off.package_qty:
                    reg_off = off.model_copy(
                        update={
                            "effective_price_cents": off.regular_price_cents,
                            "package_price_cents": None if off.is_variable_weight_rate else off.regular_price_cents,
                            "price_type": "regular",
                            "membership_required": None,
                            "normalized_cents_per_basis": round_cents_decimal(
                                Decimal(off.regular_price_cents) * Decimal("100") / Decimal(str(off.package_qty))
                            )
                            if off.package_unit in ("g", "ml")
                            else round_cents_decimal(Decimal(off.regular_price_cents) / Decimal(str(off.package_qty))),
                        }
                    )
                    eligible.append(reg_off)
                continue

        eligible.append(off)
    return eligible


class _SelectableLot:
    """Discrete purchasable unit/bundle or variable-weight increment lot for checkout optimization."""

    def __init__(
        self,
        offer: NormalizedOffer,
        *,
        branch: BranchConfig,
        lot_qty_in_demand_unit: float,
        lot_cost_cents: int,
        pack_count_per_lot: float,
        lot_desc: str,
        max_lots: int | None,
        is_estimated: bool,
        unit_price_display: str,
        price_match_proof: PriceMatchProof | None = None,
    ) -> None:
        self.offer = offer
        self.branch = branch
        self.lot_qty = lot_qty_in_demand_unit
        self.lot_cost_cents = lot_cost_cents
        self.pack_count_per_lot = pack_count_per_lot
        self.lot_desc = lot_desc
        self.max_lots = max_lots
        self.is_estimated = is_estimated
        self.unit_price_display = unit_price_display
        self.price_match_proof = price_match_proof


def _category_increment_g(cat_group: str, cfg: AppConfig) -> int:
    incs = cfg.optimizer.default_variable_weight_increments_g
    if cat_group == "protein":
        return int(incs.get("meat", 454))
    if cat_group == "produce":
        return int(incs.get("produce", 250))
    return int(incs.get("default", 250))


def _offer_to_lots(
    off: NormalizedOffer,
    branch: BranchConfig,
    demand: IngredientDemand,
    nutrients: dict[str, NutrientEntry],
    cfg: AppConfig,
    price_match_proof: PriceMatchProof | None = None,
) -> list[_SelectableLot]:
    """Build discrete selectable lots for *off* in *demand.unit*."""
    lots: list[_SelectableLot] = []

    if off.is_variable_weight_rate:
        # Variable-weight rate per 100g / 100ml / 1unit
        if off.unit_basis == "100g":
            offer_unit: Literal["g", "ml", "count"] = "g"
            basis_size = 100.0
        elif off.unit_basis == "100ml":
            offer_unit = "ml"
            basis_size = 100.0
        else:
            offer_unit = "count"
            basis_size = 1.0

        # Convert demand to offer_unit if needed via explicit nutrient table factor
        demand_in_offer_unit = convert_quantity_explicit(
            demand.ingredient_id, demand.quantity, demand.unit, offer_unit, nutrients
        )
        if demand_in_offer_unit is None:
            if demand.match_mode in ("family", "freeform") and demand.unit == "count" and offer_unit == "g":
                inc_offer = float(_category_increment_g(off.category_group, cfg))
                dec_rate = Decimal(off.normalized_decimal_cents_per_basis or str(off.normalized_cents_per_basis or 0))
                cost_inc = round_cents_decimal(dec_rate * Decimal(str(inc_offer)) / Decimal(str(basis_size)))
                unit_disp = f"${(off.normalized_cents_per_basis or 0) / 100:.2f}/{off.unit_basis}"
                lots.append(
                    _SelectableLot(
                        off,
                        branch=branch,
                        lot_qty_in_demand_unit=1.0,
                        lot_cost_cents=cost_inc,
                        pack_count_per_lot=1.0,
                        lot_desc=f"~{int(round(inc_offer))} g est. pack (rate {unit_disp})",
                        max_lots=off.quantity_limit,
                        is_estimated=True,
                        unit_price_display=unit_disp,
                        price_match_proof=price_match_proof,
                    )
                )
                return lots
            return []

        if offer_unit == "g":
            inc_offer = float(_category_increment_g(off.category_group, cfg))
        elif offer_unit == "ml":
            inc_offer = 250.0
        else:
            inc_offer = 1.0

        inc_in_demand = convert_quantity_explicit(
            demand.ingredient_id, inc_offer, offer_unit, demand.unit, nutrients
        )
        if inc_in_demand is None or inc_in_demand <= 0:
            return []

        dec_rate = Decimal(off.normalized_decimal_cents_per_basis or str(off.normalized_cents_per_basis or 0))
        cost_inc = round_cents_decimal(dec_rate * Decimal(str(inc_offer)) / Decimal(str(basis_size)))
        max_lots: int | None = None
        if off.quantity_limit is not None:
            # Treat limit on variable weight as max lbs or max units; tolerate 10g rounding on 1 lb = 453.59g increments
            limit_in_offer = float(off.quantity_limit) * 453.59237 if offer_unit == "g" else float(off.quantity_limit)
            max_lots = max(1, int((limit_in_offer + 10.0) // inc_offer))

        unit_disp = f"${off.normalized_cents_per_basis / 100:.2f}/{off.unit_basis}"
        lots.append(
            _SelectableLot(
                off,
                branch=branch,
                lot_qty_in_demand_unit=inc_in_demand,
                lot_cost_cents=cost_inc,
                pack_count_per_lot=1.0,
                lot_desc=f"~{int(round(inc_offer))} {offer_unit} increment (rate {unit_disp})",
                max_lots=max_lots,
                is_estimated=True,
                unit_price_display=unit_disp,
                price_match_proof=price_match_proof,
            )
        )
        # If there is a quantity limit AND a regular rate exists, allow excess at regular price?
        if max_lots is not None and off.regular_price_cents is not None and off.effective_price_cents and off.regular_price_cents > off.effective_price_cents:
            ratio = Decimal(off.regular_price_cents) / Decimal(off.effective_price_cents)
            reg_cost_inc = round_cents_decimal(Decimal(cost_inc) * ratio)
            lots.append(
                _SelectableLot(
                    off,
                    branch=branch,
                    lot_qty_in_demand_unit=inc_in_demand,
                    lot_cost_cents=reg_cost_inc,
                    pack_count_per_lot=1.0,
                    lot_desc=f"~{int(round(inc_offer))} {offer_unit} increment (regular rate)",
                    max_lots=None,
                    is_estimated=True,
                    unit_price_display="regular rate",
                )
            )
        return lots

    # Fixed package offer (or unquantified freeform product priced per item/pack ONLY when demand is count-based)
    if off.package_qty is None or off.package_unit is None or off.package_price_cents is None:
        if demand.match_mode in ("family", "freeform") and demand.unit == "count" and off.effective_price_cents is not None:
            unit_disp = (
                f"${off.normalized_cents_per_basis / 100:.2f}/{off.unit_basis}"
                if off.normalized_cents_per_basis is not None and off.unit_basis != "unknown"
                else f"${off.effective_price_cents / 100:.2f}/item"
            )
            lots.append(
                _SelectableLot(
                    off,
                    branch=branch,
                    lot_qty_in_demand_unit=1.0,
                    lot_cost_cents=off.effective_price_cents,
                    pack_count_per_lot=1.0,
                    lot_desc="1 pack/item (size not listed in ad)",
                    max_lots=off.quantity_limit,
                    is_estimated=True,
                    unit_price_display=unit_disp,
                    price_match_proof=price_match_proof,
                )
            )
            return lots
        return []

    qty_in_demand = convert_quantity_explicit(
        demand.ingredient_id, off.package_qty, off.package_unit, demand.unit, nutrients
    )
    if qty_in_demand is None or qty_in_demand <= 0:
        if demand.match_mode in ("family", "freeform") and demand.unit == "count":
            qty_in_demand = 1.0
        else:
            return []

    is_est = bool(off.is_baseline_estimate or off.is_stale_baseline)
    unit_disp = f"${(off.normalized_cents_per_basis or 0) / 100:.2f}/{off.unit_basis}"

    if off.promo_qty and off.promo_total_cents and off.min_purchase_qty >= off.promo_qty:
        # Multi-buy bundle lot (e.g. 2/$5 -> 2 packs for 500 cents)
        bundle_qty = qty_in_demand * off.promo_qty
        max_bundles = (off.quantity_limit // off.promo_qty) if off.quantity_limit else None
        lots.append(
            _SelectableLot(
                off,
                branch=branch,
                lot_qty_in_demand_unit=bundle_qty,
                lot_cost_cents=off.promo_total_cents,
                pack_count_per_lot=float(off.promo_qty),
                lot_desc=f"{off.promo_qty}x ({off.package_qty:g} {off.package_unit}) promo bundle",
                max_lots=max_bundles,
                is_estimated=is_est,
                unit_price_display=unit_disp,
                price_match_proof=price_match_proof,
            )
        )
        # If regular single-pack price is known, allow mixing 1 single pack if cheaper than buying an entire extra bundle
        if off.regular_price_cents is not None:
            lots.append(
                _SelectableLot(
                    off,
                    branch=branch,
                    lot_qty_in_demand_unit=qty_in_demand,
                    lot_cost_cents=off.regular_price_cents,
                    pack_count_per_lot=1.0,
                    lot_desc=f"{off.package_qty:g} {off.package_unit} (regular single)",
                    max_lots=None,
                    is_estimated=is_est,
                    unit_price_display=unit_disp,
                )
            )
    else:
        lots.append(
            _SelectableLot(
                off,
                branch=branch,
                lot_qty_in_demand_unit=qty_in_demand,
                lot_cost_cents=off.package_price_cents,
                pack_count_per_lot=1.0,
                lot_desc=f"{off.package_qty:g} {off.package_unit}",
                max_lots=off.quantity_limit,
                is_estimated=is_est,
                unit_price_display=unit_disp,
                price_match_proof=price_match_proof,
            )
        )
        if off.quantity_limit is not None and off.regular_price_cents is not None and off.regular_price_cents > off.package_price_cents:
            lots.append(
                _SelectableLot(
                    off,
                    branch=branch,
                    lot_qty_in_demand_unit=qty_in_demand,
                    lot_cost_cents=off.regular_price_cents,
                    pack_count_per_lot=1.0,
                    lot_desc=f"{off.package_qty:g} {off.package_unit} (regular above limit)",
                    max_lots=None,
                    is_estimated=is_est,
                    unit_price_display=unit_disp,
                )
            )
    return lots


def _solve_ingredient_lots(
    lots: list[_SelectableLot],
    target_qty: float,
) -> list[tuple[_SelectableLot, int]] | None:
    """Find exact minimum-cost combination of *lots* covering *target_qty*.

    Prefers non-stale offers over stale baselines whenever non-stale offers can satisfy demand.
    Breaks exact cost ties by preferring non-estimated lines, then fewer total leftover units.
    """
    if not lots:
        return None

    non_stale = [l for l in lots if not l.offer.is_stale_baseline]
    candidates = non_stale if non_stale else lots

    # Keep cheapest unit-cost lots AND smallest absolute-cost lots so mixed-pack remainder combinations are never pruned
    by_unit = sorted(
        candidates,
        key=lambda l: (
            l.lot_cost_cents / max(l.lot_qty, 1e-6),
            1 if l.is_estimated else 0,
            l.offer.is_stale_baseline,
        ),
    )[:6]
    by_abs = sorted(
        candidates,
        key=lambda l: (l.lot_cost_cents, -l.lot_qty),
    )[:6]
    sorted_lots = list(dict.fromkeys([*by_unit, *by_abs]))

    best_score: tuple[int, int, float, int] | None = None
    best_counts: list[int] | None = None

    # Pre-commit bulk prefix for very large quantities (e.g. "poulet 50kg") using the strictly
    # cheapest unlimited per-unit lot, then solve the remaining window with branch-and-bound.
    prefix_counts = [0] * len(sorted_lots)
    effective_target = target_qty
    max_lot_qty = max(l.lot_qty for l in sorted_lots)
    if sorted_lots[0].max_lots is None and target_qty > max(4.0 * max_lot_qty, 8.0 * sorted_lots[0].lot_qty):
        rem_window = max(2.0 * max_lot_qty, 4.0 * sorted_lots[0].lot_qty)
        bulk_n = int((target_qty - rem_window) // sorted_lots[0].lot_qty)
        if bulk_n > 0:
            prefix_counts[0] = bulk_n
            effective_target = target_qty - bulk_n * sorted_lots[0].lot_qty

    # Seed best_score / best_counts with a fast greedy feasible upper bound
    rem = effective_target
    g_counts = [0] * len(sorted_lots)
    g_cost = 0
    g_est = 0
    g_stops: set[str] = set()
    g_qty = 0.0
    for i, lot in enumerate(sorted_lots):
        if rem <= 1e-6:
            break
        need = math.ceil((rem - 1e-6) / lot.lot_qty)
        take = min(need, lot.max_lots) if lot.max_lots is not None else need
        if take > 0:
            g_counts[i] = take
            g_cost += take * lot.lot_cost_cents
            g_qty += take * lot.lot_qty
            rem -= take * lot.lot_qty
            g_stops.add(lot.branch.branch_id)
            if lot.is_estimated:
                g_est += 1
    if g_qty >= effective_target - 1e-6:
        best_score = (g_cost, g_est, g_qty - effective_target, len(g_stops))
        best_counts = list(g_counts)

    # Suffix minimum cost-per-unit for tight admissible lower-bound pruning
    n_lots = len(sorted_lots)
    min_rate_suffix = [0.0] * (n_lots + 1)
    min_rate_suffix[n_lots] = float("inf")
    for i in range(n_lots - 1, -1, -1):
        rate = sorted_lots[i].lot_cost_cents / max(sorted_lots[i].lot_qty, 1e-6)
        min_rate_suffix[i] = min(rate, min_rate_suffix[i + 1])

    nodes_visited = 0
    max_nodes = 2500

    def dfs(idx: int, cur_qty: float, cur_cost: int, cur_est: int, cur_stops: set[str], counts: list[int]) -> None:
        nonlocal best_score, best_counts, nodes_visited
        nodes_visited += 1
        if nodes_visited > max_nodes:
            return
        if best_score is not None and cur_cost > best_score[0]:
            return
        if cur_qty >= effective_target - 1e-6:
            score = (cur_cost, cur_est, cur_qty - effective_target, len(cur_stops))
            if best_score is None or score < best_score:
                best_score = score
                best_counts = list(counts) + [0] * (n_lots - len(counts))
            return
        if idx >= n_lots:
            return

        rem_need = max(0.0, effective_target - cur_qty)
        if best_score is not None:
            lb = cur_cost + int(math.floor(rem_need * min_rate_suffix[idx] - 1e-6))
            if lb > best_score[0]:
                return

        lot = sorted_lots[idx]
        max_useful = math.ceil((rem_need - 1e-6) / lot.lot_qty)
        if lot.max_lots is not None:
            max_useful = min(max_useful, lot.max_lots)

        # Try largest useful count down to 0 so tight bounds trigger early
        for cnt in range(max_useful, -1, -1):
            if nodes_visited > max_nodes:
                break
            new_cost = cur_cost + cnt * lot.lot_cost_cents
            if best_score is not None and new_cost > best_score[0]:
                continue
            counts.append(cnt)
            new_stops = cur_stops | ({lot.branch.branch_id} if cnt > 0 else set())
            new_est = cur_est + (1 if (cnt > 0 and lot.is_estimated) else 0)
            dfs(idx + 1, cur_qty + cnt * lot.lot_qty, new_cost, new_est, new_stops, counts)
            counts.pop()

    dfs(0, 0.0, 0, 0, set(), [])
    if best_counts is None:
        return None
    final_counts = [best_counts[i] + prefix_counts[i] for i in range(n_lots)]
    return [(sorted_lots[i], c) for i, c in enumerate(final_counts) if c > 0]


def _build_checkout_lines(
    demand: IngredientDemand,
    chosen: list[tuple[_SelectableLot, int]],
) -> list[CheckoutLine]:
    total_purchased = sum(lot.lot_qty * cnt for lot, cnt in chosen)
    remaining_leftover = max(0.0, round(total_purchased - demand.quantity, 2))
    lines: list[CheckoutLine] = []
    for idx, (lot, cnt) in enumerate(chosen):
        off = lot.offer
        purchased = round(lot.lot_qty * cnt, 2)
        leftover = remaining_leftover if idx == len(chosen) - 1 else 0.0
        packs_count = round(lot.pack_count_per_lot * cnt, 2)
        lines.append(
            CheckoutLine(
                ingredient_id=demand.ingredient_id,
                branch_id=lot.branch.branch_id,
                branch_name=lot.branch.name,
                banner=lot.branch.banner,
                raw_name=off.raw_name,
                packages_or_units=packs_count,
                package_description=lot.lot_desc,
                purchased_qty=purchased,
                purchased_unit=demand.unit,
                demand_qty=round(demand.quantity, 2) if idx == 0 else 0.0,
                leftover_qty=leftover,
                unit_price_display=lot.unit_price_display,
                line_cost_cents=lot.lot_cost_cents * cnt,
                is_estimated=lot.is_estimated,
                is_stale_baseline=off.is_stale_baseline,
                branch_eligibility_verified=off.branch_eligibility_verified,
                source_name=off.source_name,
                source_url=off.source_url,
                valid_from=off.valid_from.date().isoformat() if off.valid_from else "",
                valid_to=off.valid_to.date().isoformat() if off.valid_to else "",
                price_match_proof=lot.price_match_proof,
            )
        )
    return lines


def _price_branch_from_offer_map(
    *,
    scenario_id: str,
    branch: BranchConfig,
    is_virtual_price_match: bool,
    demands: list[IngredientDemand],
    offer_lots_by_ing: dict[str, list[_SelectableLot]],
    eligible_offer_count: int = 0,
    verified_matches: list[PriceMatchProof] | None = None,
    unverified_candidates: list[UnverifiedPriceMatchCandidate] | None = None,
) -> BranchBasketResult:
    all_lines: list[CheckoutLine] = []
    missing: list[str] = []
    total_cents = 0

    for d in demands:
        lots = offer_lots_by_ing.get(d.ingredient_id, [])
        chosen = _solve_ingredient_lots(lots, d.quantity)
        if not chosen:
            missing.append(d.ingredient_id)
            continue
        lines = _build_checkout_lines(d, chosen)
        all_lines.extend(lines)
        total_cents += sum(ln.line_cost_cents for ln in lines)

    complete = len(missing) == 0
    has_est = any(ln.is_estimated for ln in all_lines)
    has_reg = any(not ln.branch_eligibility_verified for ln in all_lines)
    status: Literal["complete_verified", "complete_estimated", "incomplete"] = (
        "incomplete" if not complete else ("complete_estimated" if has_est else "complete_verified")
    )

    prices_retrieved = eligible_offer_count > 0 or len(all_lines) > 0
    status_note = "" if prices_retrieved else "No prices retrieved"

    return BranchBasketResult(
        scenario_id=scenario_id,
        branch_id=branch.branch_id,
        branch_name=branch.name + (" (avec égalisation Maxi)" if is_virtual_price_match else ""),
        banner=branch.banner,
        is_virtual_price_match=is_virtual_price_match,
        complete=complete,
        completeness_status=status,
        total_cents=total_cents,
        lines=all_lines,
        missing_items=missing,
        has_estimated_lines=has_est,
        has_regional_flyer_lines=has_reg,
        eligible_offer_count=eligible_offer_count,
        prices_retrieved=prices_retrieved,
        source_status_note=status_note,
        verified_price_matches=verified_matches or [],
        unverified_price_match_candidates=unverified_candidates or [],
    )


def _check_maxi_identity_match(
    maxi_off: NormalizedOffer,
    comp_off: NormalizedOffer,
    branch: BranchConfig,
) -> tuple[bool, Literal["upc", "exact_attributes"] | None, str]:
    """Verify strict Maxi price-match identity & policy rules."""
    policy = branch.price_match_policy
    if comp_off.banner not in policy.eligible_competitors:
        return False, None, f"Competitor {comp_off.banner!r} not in branch eligible_competitors"
    if comp_off.source_mode == "manual_baseline" or comp_off.is_stale_baseline:
        return False, None, "Manual/stale baseline lacks current flyer ad proof"
    if not comp_off.source_url:
        return False, None, "Missing competitor flyer/ad proof URL"
    if comp_off.membership_required:
        return False, None, f"Loyalty-only offer ({comp_off.membership_required}) ineligible for price match"
    if comp_off.promo_ambiguous:
        return False, None, "Ambiguous promotion ineligible for price match"
    if maxi_off.canonical_ingredient_id != comp_off.canonical_ingredient_id:
        return False, None, "Different canonical ingredient"
    if maxi_off.unit_basis != comp_off.unit_basis:
        return False, None, f"Incompatible unit basis ({maxi_off.unit_basis} vs {comp_off.unit_basis})"

    # Private label rule: excluded unless staple exception explicitly enabled for branch
    if comp_off.is_private_label and (comp_off.canonical_ingredient_id not in policy.allow_private_label_staples):
        return False, None, f"Competitor private-label brand ({comp_off.brand}) excluded by policy"

    # UPC match if both present
    if maxi_off.upc and comp_off.upc:
        if maxi_off.upc == comp_off.upc:
            return True, "upc", ""
        return False, None, f"UPC mismatch ({maxi_off.upc} vs {comp_off.upc})"

    # Required attribute match: cut, prep_state, variety, format/size, and brand (for packaged branded goods)
    if maxi_off.cut_state != comp_off.cut_state or maxi_off.prep_state != comp_off.prep_state:
        return False, None, f"Cut/state mismatch ({maxi_off.cut_state}/{maxi_off.prep_state} vs {comp_off.cut_state}/{comp_off.prep_state})"

    if (maxi_off.variety or comp_off.variety) and (
        strip_accents(maxi_off.variety or "") != strip_accents(comp_off.variety or "")
    ):
        return False, None, f"Variety mismatch ({maxi_off.variety} vs {comp_off.variety})"

    if maxi_off.is_variable_weight_rate != comp_off.is_variable_weight_rate:
        return False, None, "Variable-weight rate vs fixed-pack format mismatch"

    if not maxi_off.is_variable_weight_rate:
        if maxi_off.package_unit != comp_off.package_unit or not maxi_off.package_qty or not comp_off.package_qty:
            return False, None, "Missing or incompatible fixed package sizes"
        rel_diff = abs(maxi_off.package_qty - comp_off.package_qty) / max(maxi_off.package_qty, 1.0)
        if rel_diff > 0.02:
            return False, None, f"Package size mismatch ({maxi_off.package_qty}{maxi_off.package_unit} vs {comp_off.package_qty}{comp_off.package_unit})"

    # Brand check: packaged dairy/grain/canned staples require matching brand unless both are commodity produce/fresh meat
    # or both are private-label items on an explicitly allowed staple exception (e.g. Sans Nom eggs vs Selection eggs)
    is_commodity_fresh = maxi_off.category_group in ("produce", "protein") and maxi_off.prep_state == "raw"
    is_staple_exc = maxi_off.canonical_ingredient_id in policy.allow_private_label_staples
    both_private_staple = is_staple_exc and maxi_off.is_private_label and comp_off.is_private_label
    if not is_commodity_fresh and not both_private_staple:
        if not maxi_off.brand or not comp_off.brand:
            return False, None, "Insufficient brand identity evidence for packaged item"
        if strip_accents(maxi_off.brand) != strip_accents(comp_off.brand):
            return False, None, f"Brand mismatch ({maxi_off.brand} vs {comp_off.brand})"
    elif not both_private_staple and maxi_off.brand and comp_off.brand and strip_accents(maxi_off.brand) != strip_accents(comp_off.brand):
        return False, None, f"Brand mismatch ({maxi_off.brand} vs {comp_off.brand})"

    return True, "exact_attributes", ""


def build_maxi_price_match_offers(
    maxi_branch: BranchConfig,
    maxi_offers: list[NormalizedOffer],
    all_offers: list[NormalizedOffer],
    cfg: AppConfig,
    shopping_date: date,
) -> tuple[list[NormalizedOffer], dict[str, PriceMatchProof], list[UnverifiedPriceMatchCandidate]]:
    """Compute verified virtual price-match offers for *maxi_branch* alongside unverified review candidates."""
    policy = maxi_branch.price_match_policy
    if not policy.enabled:
        return [], {}, []

    # Collect active eligible competitor offers (not Maxi itself, active on shopping_date)
    comp_offers: list[NormalizedOffer] = []
    for off in all_offers:
        if _canonical_banner(off.banner) == "maxi":
            continue
        if off.excluded_non_food or off.promo_ambiguous or off.review_required:
            continue
        if off.normalized_cents_per_basis is None:
            continue
        if not is_offer_active_on_date(
            off.valid_from,
            off.valid_to,
            shopping_date,
            tz_name=cfg.location.timezone,
            grace_days=cfg.freshness.flyer_grace_days,
        ):
            continue
        comp_offers.append(off)

    maxi_by_ing: dict[str, list[NormalizedOffer]] = {}
    for mo in maxi_offers:
        if mo.canonical_ingredient_id:
            maxi_by_ing.setdefault(mo.canonical_ingredient_id, []).append(mo)

    virtual_offers: list[NormalizedOffer] = []
    proof_by_obs_key: dict[str, PriceMatchProof] = {}
    unverified: list[UnverifiedPriceMatchCandidate] = []

    for ing_id, m_list in maxi_by_ing.items():
        cheapest_maxi = min(m_list, key=lambda o: o.normalized_cents_per_basis or 10**9)
        maxi_norm = cheapest_maxi.normalized_cents_per_basis or 10**9

        for co in comp_offers:
            if co.canonical_ingredient_id != ing_id:
                continue
            if (co.normalized_cents_per_basis or 10**9) >= maxi_norm:
                continue

            matched = False
            match_basis: Literal["upc", "exact_attributes"] | None = None
            last_reason = ""
            best_maxi_match: NormalizedOffer | None = None

            for mo in m_list:
                ok, mb, reason = _check_maxi_identity_match(mo, co, maxi_branch)
                if ok and mb is not None:
                    if (co.normalized_cents_per_basis or 10**9) < (mo.normalized_cents_per_basis or 10**9):
                        matched = True
                        match_basis = mb
                        best_maxi_match = mo
                        break
                else:
                    last_reason = reason

            if not matched or best_maxi_match is None or match_basis is None:
                unverified.append(
                    UnverifiedPriceMatchCandidate(
                        ingredient_id=ing_id,
                        competitor_banner=co.banner,
                        competitor_item_name=co.raw_name,
                        competitor_cents_per_basis=co.normalized_cents_per_basis or 0,
                        maxi_cents_per_basis=maxi_norm,
                        ad_url=co.source_url,
                        rejection_reason=last_reason or "Failed identity verification",
                    )
                )
                continue

            # Verified match! Respect branch max_qty_per_item and competitor limit
            eff_limit = policy.max_qty_per_item
            if co.quantity_limit is not None:
                eff_limit = min(eff_limit, co.quantity_limit)

            pm_key = f"pm_{best_maxi_match.observation_key}_{co.observation_key}"
            matched_offer = best_maxi_match.model_copy(
                update={
                    "observation_key": pm_key,
                    "source_name": f"maxi_price_match:{maxi_branch.branch_id}",
                    "raw_name": f"{best_maxi_match.raw_name} [PM <- {co.banner}]",
                    "effective_price_cents": co.effective_price_cents,
                    "package_price_cents": co.package_price_cents if not co.is_variable_weight_rate else None,
                    "promo_price_cents": co.effective_price_cents,
                    "regular_price_cents": best_maxi_match.effective_price_cents,
                    "normalized_cents_per_basis": co.normalized_cents_per_basis,
                    "normalized_decimal_cents_per_basis": co.normalized_decimal_cents_per_basis,
                    "promo_qty": co.promo_qty,
                    "promo_total_cents": co.promo_total_cents,
                    "min_purchase_qty": co.min_purchase_qty,
                    "quantity_limit": eff_limit,
                    "is_variable_weight_rate": co.is_variable_weight_rate,
                    "source_url": co.source_url,
                    "valid_from": co.valid_from,
                    "valid_to": co.valid_to,
                }
            )
            savings_per_unit = (best_maxi_match.effective_price_cents or 0) - (co.effective_price_cents or 0)
            proof = PriceMatchProof(
                competitor_banner=co.banner,
                competitor_item_name=co.raw_name,
                competitor_price_cents=co.effective_price_cents or 0,
                unit_basis=co.unit_basis,
                normalized_cents_per_basis=co.normalized_cents_per_basis or 0,
                ad_url=co.source_url,
                valid_to=co.valid_to.date().isoformat() if co.valid_to else "",
                match_basis=match_basis,
                max_matched_qty=eff_limit,
                savings_cents_per_unit=max(0, savings_per_unit),
            )
            virtual_offers.append(matched_offer)
            proof_by_obs_key[pm_key] = proof

    return virtual_offers, proof_by_obs_key, unverified


def _format_flagged_offer(off: NormalizedOffer, reason: str) -> FlaggedOfferRecord:
    if off.checkout_price_unknown or off.effective_price_cents is None:
        eff_disp = "unknown (discount-only ad)" if off.checkout_price_unknown else "unknown"
    else:
        eff_disp = f"${off.effective_price_cents / 100:.2f}"
    unit_disp = (
        f"${off.normalized_cents_per_basis / 100:.2f}/{off.unit_basis}"
        if off.normalized_cents_per_basis is not None and off.unit_basis != "unknown"
        else "unknown"
    )
    return FlaggedOfferRecord(
        banner=off.banner,
        raw_name=off.raw_name,
        canonical_ingredient_id=off.canonical_ingredient_id,
        flag_reason=reason,
        effective_price_display=eff_disp,
        unit_price_display=unit_disp,
        is_estimate=bool(off.is_baseline_estimate or off.is_stale_baseline),
        source_url=off.source_url,
        valid_from=off.valid_from.date().isoformat() if off.valid_from else "",
        valid_to=off.valid_to.date().isoformat() if off.valid_to else "",
    )


def _collect_flagged_offers(
    offers: list[NormalizedOffer],
    cfg: AppConfig,
    shopping_date: date,
) -> tuple[list[FlaggedOfferRecord], list[FlaggedOfferRecord]]:
    """Collect outside-area/unverified offers and Costco watchlist items."""
    verified_banners = {
        _canonical_banner(b.banner)
        for b in cfg.enabled_branches()
        if cfg.is_branch_in_area(b)
    }
    unverified_branch_ids = {
        b.branch_id
        for b in cfg.branches
        if not cfg.is_branch_in_area(b)
    }
    outside_or_unverified: list[FlaggedOfferRecord] = []
    costco_watchlist: list[FlaggedOfferRecord] = []
    seen_outside: set[str] = set()
    seen_costco: set[str] = set()

    for off in offers:
        if off.excluded_non_food:
            continue
        c_banner = _canonical_banner(off.banner)

        # Costco watchlist gating
        if c_banner == "costco":
            if off.checkout_price_unknown:
                if off.observation_key not in seen_costco:
                    seen_costco.add(off.observation_key)
                    costco_watchlist.append(_format_flagged_offer(off, "checkout_price_unknown"))
                continue
            if not cfg.household.has_costco_membership:
                if off.observation_key not in seen_costco:
                    seen_costco.add(off.observation_key)
                    costco_watchlist.append(_format_flagged_offer(off, "costco_membership_required"))
                continue

        # Outside Laval or unverified branch check
        is_outside = (
            off.location_scope.startswith("outside_laval")
            or (off.branch_id is not None and off.branch_id in unverified_branch_ids)
            or (off.branch_id is None and c_banner not in verified_banners)
        )
        if is_outside and off.observation_key not in seen_outside:
            seen_outside.add(off.observation_key)
            outside_or_unverified.append(_format_flagged_offer(off, "outside_laval_or_unverified"))

    return outside_or_unverified, costco_watchlist


def _build_item_comparisons(
    net_demands: list[IngredientDemand],
    branch_offers_pairs: list[tuple[BranchConfig, list[NormalizedOffer]]],
    nutrients: dict[str, NutrientEntry],
    cfg: AppConfig,
) -> list[ItemComparisonRecord]:
    """Compare both lowest unit price AND lowest actual checkout cost per demanded ingredient."""
    out: list[ItemComparisonRecord] = []
    for d in net_demands:
        candidates: list[tuple[int, int, float, bool, BranchConfig, NormalizedOffer]] = []
        for br, br_offers in branch_offers_pairs:
            for off in br_offers:
                if not offer_matches_demand(off, d):
                    continue
                if d.match_mode == "canonical" and (off.review_required or off.normalized_cents_per_basis is None):
                    continue
                lots = _offer_to_lots(off, br, d, nutrients, cfg)
                if not lots:
                    continue
                chosen = _solve_ingredient_lots(lots, d.quantity)
                if not chosen:
                    continue
                checkout_cents = sum(lot.lot_cost_cents * count for lot, count in chosen)
                pkgs = round(sum(lot.pack_count_per_lot * count for lot, count in chosen), 2)
                is_est = bool(off.is_baseline_estimate or off.is_stale_baseline or any(lot.is_estimated for lot, _ in chosen))
                unit_rank = off.normalized_cents_per_basis if off.normalized_cents_per_basis is not None else checkout_cents
                candidates.append(
                    (unit_rank, checkout_cents, pkgs, is_est, br, off)
                )

        if not candidates:
            continue

        best_unit = min(candidates, key=lambda c: (c[0], c[1], 1 if c[3] else 0))
        best_checkout = min(candidates, key=lambda c: (c[1], c[0], 1 if c[3] else 0))

        u_norm, u_chk, _u_pkgs, u_est, u_br, u_off = best_unit
        c_norm, c_chk, c_pkgs, c_est, c_br, c_off = best_checkout

        u_disp = (
            f"${u_off.normalized_cents_per_basis / 100:.2f}/{u_off.unit_basis}"
            if u_off.normalized_cents_per_basis is not None and u_off.unit_basis != "unknown"
            else f"${u_chk / 100:.2f}/item"
        )
        c_disp = (
            f"${c_off.normalized_cents_per_basis / 100:.2f}/{c_off.unit_basis}"
            if c_off.normalized_cents_per_basis is not None and c_off.unit_basis != "unknown"
            else f"${c_chk / 100:.2f}/item"
        )

        out.append(
            ItemComparisonRecord(
                ingredient_id=d.ingredient_id,
                demand_qty=d.quantity,
                demand_unit=d.unit,
                lowest_unit_price_banner=u_br.banner,
                lowest_unit_price_branch=u_br.name,
                lowest_unit_price_raw_name=u_off.raw_name,
                lowest_unit_price_display=u_disp,
                lowest_unit_price_cents_per_basis=u_norm,
                lowest_unit_price_checkout_cents=u_chk,
                lowest_unit_price_is_estimate=u_est,
                lowest_checkout_banner=c_br.banner,
                lowest_checkout_branch=c_br.name,
                lowest_checkout_raw_name=c_off.raw_name,
                lowest_checkout_cents=c_chk,
                lowest_checkout_packages=c_pkgs,
                lowest_checkout_unit_price_display=c_disp,
                lowest_checkout_is_estimate=c_est,
            )
        )
    return out


def optimize_checkout(
    demands: list[IngredientDemand],
    pantry_items: list[PantryItem],
    offers: list[NormalizedOffer],
    nutrients: dict[str, NutrientEntry],
    cfg: AppConfig,
    shopping_date: date,
) -> OptimizationSummary:
    """Optimize weekly grocery checkout across verified Laval branches, Maxi price-match, and 2-store pairs."""
    net_demands, pantry_usage = aggregate_and_subtract_pantry(
        demands, pantry_items, nutrients, shopping_date
    )
    branches = [
        b
        for b in cfg.enabled_branches()
        if cfg.is_branch_in_area(b)
        and (_canonical_banner(b.banner) != "costco" or cfg.household.has_costco_membership)
    ]

    outside_or_unverified, costco_watchlist = _collect_flagged_offers(offers, cfg, shopping_date)
    branch_offers_pairs: list[tuple[BranchConfig, list[NormalizedOffer]]] = []

    single_results: list[BranchBasketResult] = []
    # Map branch_id -> (best_branch_result, lots_by_ingredient_for_pair_evaluation)
    best_branch_lots: dict[str, tuple[BranchBasketResult, dict[str, list[_SelectableLot]]]] = {}

    has_flexible = any(d.match_mode != "canonical" for d in net_demands)

    for br in branches:
        br_offers = filter_eligible_offers_for_branch(
            offers, br, cfg, shopping_date, allow_freeform=has_flexible
        )
        branch_offers_pairs.append((br, br_offers))
        ord_lots: dict[str, list[_SelectableLot]] = {}
        for off in br_offers:
            for d in net_demands:
                if not offer_matches_demand(off, d):
                    continue
                if d.match_mode == "canonical" and (off.review_required or off.normalized_cents_per_basis is None):
                    continue
                ord_lots.setdefault(d.ingredient_id, []).extend(
                    _offer_to_lots(off, br, d, nutrients, cfg)
                )

        ord_res = _price_branch_from_offer_map(
            scenario_id=br.branch_id,
            branch=br,
            is_virtual_price_match=False,
            demands=net_demands,
            offer_lots_by_ing=ord_lots,
            eligible_offer_count=len(br_offers),
        )
        single_results.append(ord_res)
        best_for_pair_res = ord_res
        best_for_pair_lots = ord_lots

        if _canonical_banner(br.banner) == "maxi" and br.price_match_policy.enabled:
            pm_offers, proof_map, unverified = build_maxi_price_match_offers(
                br, br_offers, offers, cfg, shopping_date
            )
            pm_lots: dict[str, list[_SelectableLot]] = {k: list(v) for k, v in ord_lots.items()}
            used_proofs: list[PriceMatchProof] = []
            for pmo in pm_offers:
                if not pmo.canonical_ingredient_id:
                    continue
                proof = proof_map.get(pmo.observation_key)
                for d in net_demands:
                    if d.ingredient_id == pmo.canonical_ingredient_id:
                        lots = _offer_to_lots(pmo, br, d, nutrients, cfg, price_match_proof=proof)
                        if lots and proof:
                            pm_lots.setdefault(d.ingredient_id, []).extend(lots)
                            used_proofs.append(proof)

            pm_res = _price_branch_from_offer_map(
                scenario_id=f"{br.branch_id}_price_match",
                branch=br,
                is_virtual_price_match=True,
                demands=net_demands,
                offer_lots_by_ing=pm_lots,
                eligible_offer_count=len(br_offers) + len(pm_offers),
                verified_matches=[ln.price_match_proof for ln in []],
                unverified_candidates=unverified,
            )
            # Attach only the proofs actually used on chosen lines
            pm_res.verified_price_matches = [
                ln.price_match_proof for ln in pm_res.lines if ln.price_match_proof is not None
            ]
            single_results.append(pm_res)
            if (pm_res.complete and not ord_res.complete) or (
                pm_res.complete == ord_res.complete and pm_res.total_cents < ord_res.total_cents
            ):
                best_for_pair_res = pm_res
                best_for_pair_lots = pm_lots

        best_branch_lots[br.branch_id] = (best_for_pair_res, best_for_pair_lots)

    complete_ranked = sorted(
        [r for r in single_results if r.complete],
        key=lambda r: (r.total_cents, 1 if r.has_estimated_lines else 0, 1 if r.is_virtual_price_match else 0),
    )
    incomplete_list = sorted(
        [r for r in single_results if not r.complete],
        key=lambda r: (len(r.missing_items), r.total_cents),
    )
    best_single = complete_ranked[0] if complete_ranked else None

    # Evaluate every pair of distinct physical branches
    pair_results: list[PairBasketResult] = []
    min_savings = cfg.optimizer.two_store_split_min_savings_cents

    active_pair_branches = [b for b in branches if any(best_branch_lots[b.branch_id][1].values())]
    for br_a, br_b in itertools.combinations(active_pair_branches, 2):
        res_a, lots_a = best_branch_lots[br_a.branch_id]
        res_b, lots_b = best_branch_lots[br_b.branch_id]
        combined_lots: dict[str, list[_SelectableLot]] = {}
        for d in net_demands:
            combined_lots[d.ingredient_id] = list(lots_a.get(d.ingredient_id, [])) + list(
                lots_b.get(d.ingredient_id, [])
            )

        all_lines: list[CheckoutLine] = []
        missing: list[str] = []
        total_cents = 0
        for d in net_demands:
            chosen = _solve_ingredient_lots(combined_lots.get(d.ingredient_id, []), d.quantity)
            if not chosen:
                missing.append(d.ingredient_id)
                continue
            lines = _build_checkout_lines(d, chosen)
            all_lines.extend(lines)
            total_cents += sum(ln.line_cost_cents for ln in lines)

        complete = len(missing) == 0
        has_est = any(ln.is_estimated for ln in all_lines)
        status: Literal["complete_verified", "complete_estimated", "incomplete"] = (
            "incomplete" if not complete else ("complete_estimated" if has_est else "complete_verified")
        )

        savings_cents: int | None = None
        savings_est = False
        rec_split = False
        reason = ""

        if complete and best_single is not None:
            savings_cents = best_single.total_cents - total_cents
            savings_est = has_est or best_single.has_estimated_lines
            if savings_cents >= min_savings:
                rec_split = True
                tag = "estimated savings" if savings_est else "verified savings"
                reason = (
                    f"Saves ${savings_cents / 100:.2f} CAD ({tag}) vs cheapest 1-stop "
                    f"({best_single.branch_name}), meeting >= ${min_savings / 100:.2f} split threshold."
                )
            elif savings_cents > 0:
                reason = (
                    f"Saves ${savings_cents / 100:.2f} CAD (< ${min_savings / 100:.2f} threshold); prefer 1 stop."
                )
            else:
                reason = "No savings over cheapest single store; prefer 1 stop."
        elif complete and best_single is None:
            reason = "No single branch covers complete basket; 2-store pair provides full coverage (savings vs 1-store unknown)."

        pair_results.append(
            PairBasketResult(
                pair_id=f"{br_a.branch_id}+{br_b.branch_id}",
                branch_a=br_a,
                branch_b=br_b,
                complete=complete,
                completeness_status=status,
                total_cents=total_cents,
                lines=all_lines,
                missing_items=missing,
                has_estimated_lines=has_est,
                savings_vs_best_single_cents=savings_cents,
                savings_are_estimated=savings_est,
                recommend_split=rec_split,
                recommendation_reason=reason,
            )
        )

    complete_pairs = sorted(
        [p for p in pair_results if p.complete],
        key=lambda p: (p.total_cents, 1 if p.has_estimated_lines else 0),
    )
    best_pair = complete_pairs[0] if complete_pairs else None

    if best_pair and best_pair.recommend_split:
        rec_type: Literal["single_store", "two_store_split", "two_store_for_coverage", "incomplete"] = "two_store_split"
    elif best_single is not None:
        rec_type = "single_store"
    elif best_pair is not None:
        rec_type = "two_store_for_coverage"
    else:
        rec_type = "incomplete"

    item_comparisons = _build_item_comparisons(net_demands, branch_offers_pairs, nutrients, cfg)

    return OptimizationSummary(
        shopping_date=shopping_date.isoformat(),
        pantry_usage=pantry_usage,
        net_demands=net_demands,
        single_store_results=single_results,
        complete_single_store_ranked=complete_ranked,
        incomplete_single_store=incomplete_list,
        best_single_store=best_single,
        pair_results=pair_results,
        best_pair=best_pair,
        recommended_scenario_type=rec_type,
        outside_laval_or_unverified=outside_or_unverified,
        costco_watchlist=costco_watchlist,
        item_comparisons=item_comparisons,
    )
