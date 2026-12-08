"""Regression tests for checkout optimization: pantry subtraction, pack mixing, Maxi matching, and $9.99/$10.00 split."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

from core.models import AppConfig, BranchConfig, PantryItem, PriceMatchPolicy, RawOffer, load_nutrients
from core.normalizer import normalize_offer
from core.optimizer import IngredientDemand, aggregate_and_subtract_pantry, optimize_checkout


NOW = datetime(2026, 12, 10, 11, 0, tzinfo=timezone.utc)
VF = datetime(2026, 12, 10, 5, 0, tzinfo=timezone.utc)
VT = datetime(2026, 12, 17, 4, 59, tzinfo=timezone.utc)
NUTRIENTS = load_nutrients(Path(__file__).resolve().parent.parent / "data" / "nutrients.csv")
S_DATE = date(2026, 12, 10)


def _norm(
    item_id: str,
    banner: str,
    name: str,
    cents: int,
    *,
    branch_id: str | None = None,
    brand: str | None = None,
    upc: str | None = None,
    post: str | None = None,
    story: str | None = None,
    valid_to: datetime = VT,
    loyalty_cents: int | None = None,
    loyalty_prog: str | None = None,
) -> object:
    ro = RawOffer(
        source_name=f"test:{banner}",
        adapter="test",
        source_mode="fixture",
        source_item_id=item_id,
        merchant_name=banner,
        branch_id=branch_id,
        branch_name=branch_id,
        location_scope=f"branch:{branch_id}" if branch_id else "regional_fsa:H7X",
        branch_eligibility_verified=bool(branch_id),
        raw_name=name,
        brand=brand,
        upc=upc,
        current_price_cents=cents,
        regular_price_cents=cents,
        loyalty_price_cents=loyalty_cents,
        loyalty_program=loyalty_prog,
        post_price_text=post,
        sale_story=story,
        offer_conditions=story or "",
        valid_from=VF,
        valid_to=valid_to,
        observed_at=NOW,
        source_url=f"https://example.test/{item_id}",
    )
    return normalize_offer(ro, "2026-12-10")


def test_pantry_subtraction_once_and_competing_mixed_packs() -> None:
    demands = [
        IngredientDemand(ingredient_id="white_rice_dry", quantity=1000, unit="g"),
        IngredientDemand(ingredient_id="white_rice_dry", quantity=800, unit="g"),
    ]
    pantry = [
        PantryItem(ingredient_id="white_rice_dry", name="Riz", quantity=500, unit="g", usable=True),
        PantryItem(ingredient_id="white_rice_dry", name="Vieux riz expiré", quantity=500, unit="g", usable=True, expires_on=date(2026, 11, 1)),
        PantryItem(ingredient_id="white_rice_dry", name="Riz bloqué", quantity=500, unit="g", usable=False),
    ]
    net, usage = aggregate_and_subtract_pantry(demands, pantry, NUTRIENTS, S_DATE)
    assert len(net) == 1
    assert net[0].quantity == 1300  # 1800 - 500 usable once
    assert usage[0].pantry_used == 500

    # Competing pack sizes: 1kg ($3.50) + 500g ($1.90) = $5.40 beats 2x 1kg ($7.00)
    cfg = AppConfig(
        branches=[BranchConfig(branch_id="sc", banner="Super C", name="Super C", store_id="sc1")]
    )
    offers = [
        _norm("r1", "Super C", "Riz blanc basmati 1 kg", 350, branch_id="sc", brand="Dainty"),
        _norm("r2", "Super C", "Riz blanc basmati 500 g", 190, branch_id="sc", brand="Dainty"),
    ]
    summary = optimize_checkout(demands, pantry, offers, NUTRIENTS, cfg, S_DATE)
    res = summary.best_single_store
    assert res is not None
    assert res.total_cents == 540
    assert sum(l.leftover_qty for l in res.lines) == 200.0  # bought 1500g - 1300g net


def test_ineligible_maxi_price_matches_and_ordinary_vs_virtual() -> None:
    cfg = AppConfig(
        branches=[
            BranchConfig(
                branch_id="mx",
                banner="Maxi",
                name="Maxi Laval",
                store_id="mx1",
                price_match_policy=PriceMatchPolicy(
                    enabled=True,
                    max_qty_per_item=4,
                    eligible_competitors=["Super C", "Metro"],
                    allow_private_label_staples=["eggs_whole_raw"],
                ),
            ),
            BranchConfig(branch_id="sc", banner="Super C", name="Super C", store_id="sc1"),
            BranchConfig(branch_id="met", banner="Metro", name="Metro", store_id="met1"),
        ]
    )
    demands = [
        IngredientDemand(ingredient_id="apples_raw", quantity=900, unit="g"),
        IngredientDemand(ingredient_id="cheddar_cheese", quantity=400, unit="g"),
        IngredientDemand(ingredient_id="eggs_whole_raw", quantity=12, unit="count"),
    ]
    offers = [
        # Maxi items
        _norm("mx-app", "Maxi", "Pommes Cortland 2 lb", 499, branch_id="mx"),
        _norm("mx-ched", "Maxi", "Fromage cheddar Black Diamond 400 g", 699, branch_id="mx", brand="Black Diamond", upc="111"),
        _norm("mx-egg", "Maxi", "Œufs gros Sans Nom 12 un", 399, branch_id="mx", brand="Sans Nom"),
        # Ineligible 1: different apple variety (Gala vs Cortland) -> rejected
        _norm("sc-gala", "Super C", "Pommes Gala 2 lb", 199, branch_id="sc"),
        # Ineligible 2: private label cheddar (Selection) NOT in allow_private_label_staples -> rejected
        _norm("met-priv", "Metro", "Fromage cheddar Selection 400 g", 299, branch_id="met", brand="Selection"),
        # Ineligible 3: loyalty-only offer -> rejected
        _norm("met-loy", "Metro", "Fromage cheddar Black Diamond 400 g", 349, branch_id="met", brand="Black Diamond", story="Avec carte Moi", loyalty_cents=349, loyalty_prog="moi"),
        # Eligible: eggs private-label staple allowed by policy
        _norm("sc-egg", "Super C", "Œufs gros Selection 12 un", 279, branch_id="sc", brand="Selection"),
    ]
    summary = optimize_checkout(demands, [], offers, NUTRIENTS, cfg, S_DATE)
    mx_ord = next(r for r in summary.single_store_results if r.branch_id == "mx" and not r.is_virtual_price_match)
    mx_pm = next(r for r in summary.single_store_results if r.branch_id == "mx" and r.is_virtual_price_match)

    # Ordinary Maxi preserved at $4.99 + $6.99 + $3.99 = $15.97
    assert mx_ord.total_cents == 1597
    # Virtual price match ONLY applies to eggs ($3.99 -> $2.79 = $14.77), NOT Gala apples or Selection cheddar or Moi cheddar!
    assert mx_pm.total_cents == 1477
    assert len(mx_pm.verified_price_matches) == 1
    assert len(mx_pm.unverified_price_match_candidates) >= 2


def test_two_store_split_999_vs_1000_boundary_and_coverage_unknown_savings() -> None:
    def _run_boundary(b_pasta_cents: int) -> object:
        cfg = AppConfig(
            branches=[
                BranchConfig(branch_id="a", banner="Super C", name="Store A", store_id="a"),
                BranchConfig(branch_id="b", banner="Metro", name="Store B", store_id="b"),
            ]
        )
        demands = [
            IngredientDemand(ingredient_id="pasta_dry", quantity=900, unit="g"),
            IngredientDemand(ingredient_id="white_rice_dry", quantity=1000, unit="g"),
        ]
        # Store A complete at $15.00 (pasta 12.00 + rice 3.00)
        # Store B complete at $15.00 (pasta b_pasta_cents + rice 13.00) -> pair = b_pasta_cents + 3.00
        offers = [
            _norm("a-p", "Super C", "Pâtes 900 g", 1200, branch_id="a"),
            _norm("a-r", "Super C", "Riz blanc 1 kg", 300, branch_id="a"),
            _norm("b-p", "Metro", "Pâtes 900 g", b_pasta_cents, branch_id="b"),
            _norm("b-r", "Metro", "Riz blanc 1 kg", 1300, branch_id="b"),
        ]
        return optimize_checkout(demands, [], offers, NUTRIENTS, cfg, S_DATE)

    # Pair = 201 + 300 = 501 vs best single = 1500 -> savings = 999 cents ($9.99) -> DO NOT SPLIT
    s999 = _run_boundary(201)
    assert s999.best_pair is not None
    assert s999.best_pair.savings_vs_best_single_cents == 999
    assert s999.best_pair.recommend_split is False

    # Pair = 200 + 300 = 500 vs best single = 1500 -> savings = 1000 cents ($10.00) -> RECOMMEND SPLIT
    s1000 = _run_boundary(200)
    assert s1000.best_pair is not None
    assert s1000.best_pair.savings_vs_best_single_cents == 1000
    assert s1000.best_pair.recommend_split is True

    # No single branch covers complete basket -> coverage pair shown with unknown savings
    cfg_cov = AppConfig(
        branches=[
            BranchConfig(branch_id="a", banner="Super C", name="Store A", store_id="a"),
            BranchConfig(branch_id="b", banner="Metro", name="Store B", store_id="b"),
        ]
    )
    offers_cov = [
        _norm("a-r", "Super C", "Riz blanc 1 kg", 300, branch_id="a"),
        _norm("b-p", "Metro", "Pâtes 900 g", 200, branch_id="b"),
    ]
    cov_sum = optimize_checkout(
        [
            IngredientDemand(ingredient_id="pasta_dry", quantity=900, unit="g"),
            IngredientDemand(ingredient_id="white_rice_dry", quantity=1000, unit="g"),
        ],
        [],
        offers_cov,
        NUTRIENTS,
        cfg_cov,
        S_DATE,
    )
    assert cov_sum.best_single_store is None
    assert cov_sum.best_pair is not None and cov_sum.best_pair.complete is True
    assert cov_sum.best_pair.savings_vs_best_single_cents is None
    assert cov_sum.recommended_scenario_type == "two_store_for_coverage"
    # Verify incomplete store subtotals are kept out of complete_single_store_ranked
    assert cov_sum.complete_single_store_ranked == []
    assert len(cov_sum.incomplete_single_store) == 2
