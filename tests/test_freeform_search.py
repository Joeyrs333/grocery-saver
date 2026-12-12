"""Focused tests for broad-family classification, bilingual freeform search, and on-demand Flipp fallback."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from core.models import RawOffer, SourceRunRecord, load_config, load_nutrients, thursday_snapshot_week
from core.normalizer import normalize_offer
from core.optimizer import optimize_checkout
from core.pipeline import fetch_on_demand_flipp_for_demands, parse_freeform_item_spec
from core.storage import GroceryStorage


def _utc(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, 12, 0, tzinfo=timezone.utc)


def _raw(item_id: str, merchant: str, name: str, price_cents: int | None, **extra: object) -> RawOffer:
    return RawOffer(
        source_name="flipp",
        adapter="flipp",
        source_mode="live",
        source_item_id=item_id,
        merchant_name=merchant,
        location_scope="regional_fsa:H7X",
        raw_name=name,
        current_price_cents=price_cents,
        valid_from=_utc(2026, 12, 10),
        valid_to=_utc(2026, 12, 16),
        observed_at=_utc(2026, 12, 11),
        **extra,  # type: ignore[arg-type]
    )


def test_broad_family_chicken_and_cheese_match_all_cuts_and_varieties() -> None:
    cfg = load_config()
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    s_date = date(2026, 12, 11)
    week = thursday_snapshot_week(s_date)

    d_chicken = parse_freeform_item_spec("chicken", nutrients)
    assert d_chicken.match_mode == "family"
    assert d_chicken.ingredient_id == "family:chicken"
    assert "chicken_breast_boneless_skinless_raw" in d_chicken.family_ids
    assert "chicken_drumstick_bone_in_raw" in d_chicken.family_ids

    d_cheese = parse_freeform_item_spec("cheese", nutrients)
    assert d_cheese.match_mode == "family"
    assert d_cheese.ingredient_id == "family:cheese"

    offers = [
        normalize_offer(_raw("c1", "Maxi", "Pilons de poulet frais 1 kg", 499), week),
        normalize_offer(_raw("c2", "Adonis", "Poitrine de poulet desossee 1 kg", 1099), week),
        normalize_offer(_raw("c3", "Super C", "Nourriture pour chat au poulet 1 kg", 299, category_hint="Pet Supplies"), week),
        normalize_offer(_raw("ch1", "Metro", "Fromage Brie Artisan 400 g", 699), week),
    ]

    summary = optimize_checkout([d_chicken, d_cheese], [], offers, nutrients, cfg, s_date)
    comps = {c.ingredient_id: c for c in summary.item_comparisons}
    # Maxi chicken drumsticks beat Adonis breast and ignore pet food!
    assert comps["family:chicken"].lowest_checkout_banner == "Maxi"
    assert comps["family:chicken"].lowest_checkout_cents == 499
    # Broad "cheese" matches Brie even though strict canonical mapping leaves Brie variety unspecified
    assert comps["family:cheese"].lowest_checkout_banner == "Metro"
    assert comps["family:cheese"].lowest_checkout_cents == 699


def test_freeform_bilingual_matching_coffee_avocado_and_oreos() -> None:
    cfg = load_config()
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    s_date = date(2026, 12, 11)
    week = thursday_snapshot_week(s_date)

    d_coffee = parse_freeform_item_spec("coffee", nutrients)
    assert d_coffee.match_mode == "freeform"
    assert "cafe" in d_coffee.search_tokens

    d_syrup = parse_freeform_item_spec("maple syrup", nutrients)
    assert d_syrup.match_mode == "freeform"
    assert "sirop d'erable" in d_syrup.search_tokens

    d_oreos = parse_freeform_item_spec("oreos", nutrients)
    assert d_oreos.match_mode == "freeform"

    offers = [
        normalize_offer(_raw("k1", "Super C", "CAFÉ MOULU MAXWELL HOUSE 925 G", 999), week),
        normalize_offer(_raw("s1", "Maxi", "SIROP D'ÉRABLE PUR 540 ML", 649), week),
        normalize_offer(_raw("o1", "Walmart", "BISCUITS OREO", 297), week),
        normalize_offer(_raw("o2", "Costco", "BISCUITS OREO 1 KG", 400, pre_price_text="Save $", sale_story="Save $4"), week),
    ]

    summary = optimize_checkout([d_coffee, d_syrup, d_oreos], [], offers, nutrients, cfg, s_date)
    comps = {c.ingredient_id: c for c in summary.item_comparisons}
    assert comps["item:coffee"].lowest_checkout_banner == "Super C"
    assert comps["item:coffee"].lowest_checkout_cents == 999
    assert comps["item:maple_syrup"].lowest_checkout_banner == "Maxi"
    assert comps["item:maple_syrup"].lowest_checkout_cents == 649
    # Unquantified OREO at Walmart prices as 1 item ($2.97), while Costco Save $4 stays unknown in watchlist
    assert comps["item:oreos"].lowest_checkout_banner == "Walmart"
    assert comps["item:oreos"].lowest_checkout_cents == 297
    assert any(w.flag_reason == "checkout_price_unknown" for w in summary.costco_watchlist)


def test_on_demand_flipp_fetches_and_caches_unmatched_freeform_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_config()
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    s_date = date(2026, 12, 11)
    d_nutella = parse_freeform_item_spec("nutella", nutrients)

    called_queries: list[str] = []

    async def fake_fetch_flipp(client, *, postal_code, queries, observed_at=None):  # type: ignore[no-untyped-def]
        called_queries.extend(queries)
        return (
            [_raw("nut_1", "Maxi", "Tartinade Nutella 725 g", 599)],
            SourceRunRecord(
                source_name="flipp",
                adapter="flipp",
                live_status="live_verified",
                status="success",
                items_raw=1,
                items_kept=1,
                fetched_at=_utc(2026, 12, 11),
            ),
        )

    monkeypatch.setattr("core.pipeline.fetch_flipp_offers", fake_fetch_flipp)

    db_file = tmp_path / "ondemand.duckdb"
    with GroceryStorage(db_file) as st:
        merged, queried = fetch_on_demand_flipp_for_demands(cfg, st, [d_nutella], [], s_date)
        assert queried == ["nutella"]
        assert called_queries == ["nutella"]
        assert st.count_observations() == 1

    summary = optimize_checkout([d_nutella], [], merged, nutrients, cfg, s_date)
    assert len(summary.item_comparisons) == 1
    assert summary.item_comparisons[0].lowest_checkout_banner == "Maxi"
    assert summary.item_comparisons[0].lowest_checkout_cents == 599


def test_large_quantity_poulet_50kg_completes_fast() -> None:
    import time

    cfg = load_config()
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    s_date = date(2026, 12, 11)
    week = thursday_snapshot_week(s_date)

    d = parse_freeform_item_spec("poulet 50kg", nutrients)
    assert d.match_mode == "family"
    assert d.quantity == pytest.approx(50000.0)

    offers = [
        normalize_offer(_raw("p0", "Adonis", "Bouillon poulet", 125), week),  # no weight -> must NOT satisfy 50kg!
        normalize_offer(_raw("p1", "Maxi", "Poulet entier frais", 199, post_price_text="/lb"), week),
        normalize_offer(_raw("p2", "Maxi", "Pilons de poulet 1 kg", 599), week),
        normalize_offer(_raw("p3", "Super C", "Poitrines de poulet desossee", 486, post_price_text="/lb"), week),
        normalize_offer(_raw("p4", "Adonis", "Hauts de cuisse de poulet 2 kg", 999), week),
    ]
    t0 = time.perf_counter()
    summary = optimize_checkout([d], [], offers, nutrients, cfg, s_date)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5
    assert summary.best_single_store is not None
    assert summary.best_single_store.banner == "Maxi"
    assert summary.best_single_store.total_cents > 20000  # ~50kg @ $1.99/lb ~= $220, never $1.25!

