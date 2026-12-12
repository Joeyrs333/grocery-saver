"""Focused tests for Laval H7X branch verification, Costco #505 eligibility, and bulk-pack comparison."""

from __future__ import annotations

from datetime import date, datetime, timezone

from core.models import BranchConfig, RawOffer, load_config, load_nutrients, thursday_snapshot_week
from core.normalizer import normalize_offer
from core.optimizer import IngredientDemand, optimize_checkout
from ui.server import _best_available_deals


def _utc(y: int, m: int, d: int) -> datetime:
    return datetime(y, m, d, 12, 0, tzinfo=timezone.utc)


def _make_raw(
    *,
    item_id: str,
    merchant: str,
    raw_name: str,
    price_cents: int | None,
    branch_id: str | None = None,
    location_scope: str = "regional_fsa:H7X",
    source_mode: str = "live",
    valid_from: datetime | None = None,
    valid_to: datetime | None = None,
    observed_at: datetime | None = None,
    pre_price_text: str | None = None,
    sale_story: str | None = None,
    is_baseline_estimate: bool = False,
) -> RawOffer:
    return RawOffer(
        source_name=f"test:{merchant}",
        adapter="flipp" if source_mode == "live" else "csv_baseline",
        source_mode=source_mode,  # type: ignore[arg-type]
        source_item_id=item_id,
        merchant_name=merchant,
        branch_id=branch_id,
        location_scope=location_scope,
        branch_eligibility_verified=bool(branch_id),
        raw_name=raw_name,
        current_price_cents=price_cents,
        pre_price_text=pre_price_text,
        sale_story=sale_story,
        valid_from=valid_from or _utc(2026, 12, 10),
        valid_to=valid_to or _utc(2026, 12, 16),
        observed_at=observed_at or _utc(2026, 12, 10),
        is_baseline_estimate=is_baseline_estimate,
    )


def test_laval_branches_configured_and_bonanza_tnt_flagged_outside_laval() -> None:
    cfg = load_config()
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    s_date = date(2026, 12, 10)
    week = thursday_snapshot_week(s_date)

    # Confirm all requested Laval stores are configured and costco_member defaults to False
    branch_ids = {b.branch_id for b in cfg.branches}
    for expected in (
        "mayrand_laval",
        "aubut_laval",
        "metro_samson",
        "walmart_laval",
        "adonis_laval",
        "marche_kabul_laval",
        "euromarche_bellerose_laval",
        "club_entrepot_laval",
        "costco_laval_505",
        "col_fax_laval",
        "tigre_geant_laval_207",
        "metro_laval_ouest_123",
        "superc_dagenais_554",
        "inter_marche_laval",
        "aures_laval",
        "atlantis_laval",
        "avril_laval",
        "mm_food_market_laval",
        "marches_tau_laval",
        "premiere_moisson_laval",
        "rachelle_bery_laval",
        "vie_en_vert_laval",
    ):
        assert expected in branch_ids

    # Montréal entries are tracked honestly as region='montreal' (local_laval=False),
    # while non-Laval/non-Montréal entries are region='other' (verified_laval=False)
    for mtl_id in ("bonanza_outside", "tnt_outside", "kim_phat_outside"):
        b = next(x for x in cfg.branches if x.branch_id == mtl_id)
        assert b.local_laval is False
        assert b.region == "montreal"
    la_moisson = next(x for x in cfg.branches if x.branch_id == "la_moisson_outside")
    assert la_moisson.local_laval is False
    assert la_moisson.region == "other"

    # Verify strict Laval-only mode flags Bonanza & T&T as outside_laval_or_unverified
    cfg.location.include_montreal = False

    walmart = next(b for b in cfg.branches if b.branch_id == "walmart_laval")
    assert walmart.store_id == "3189"
    costco = next(b for b in cfg.branches if b.branch_id == "costco_laval_505")
    assert costco.store_id == "505"
    assert cfg.household.has_costco_membership is False

    # Bonanza & T&T return in H7X regional Flipp, plus an expired Walmart deal, plus valid Club Entrepôt (no membership)
    offers = [
        normalize_offer(
            _make_raw(item_id="bon_1", merchant="Bonanza", raw_name="Poulet entier 1 kg", price_cents=199),
            snapshot_week=week,
        ),
        normalize_offer(
            _make_raw(item_id="tnt_1", merchant="T&T Supermarket", raw_name="Riz jasmin 2 kg", price_cents=299),
            snapshot_week=week,
        ),
        normalize_offer(
            _make_raw(
                item_id="wal_exp",
                merchant="Walmart",
                raw_name="Poitrine de poulet desossee 1 kg",
                price_cents=499,
                valid_from=_utc(2026, 11, 26),
                valid_to=_utc(2026, 12, 2),
            ),
            snapshot_week=week,
        ),
        normalize_offer(
            _make_raw(
                item_id="ce_1",
                merchant="Club Entrepôt et Wholesale Club",
                raw_name="Riz jasmin 2 kg",
                price_cents=549,
            ),
            snapshot_week=week,
        ),
        normalize_offer(
            _make_raw(
                item_id="adr_1",
                merchant="Adonis",
                raw_name="Poitrine de poulet desossee 1 kg",
                price_cents=999,
            ),
            snapshot_week=week,
        ),
    ]

    demands = [
        IngredientDemand(ingredient_id="chicken_breast_boneless_skinless_raw", quantity=1000.0, unit="g"),
        IngredientDemand(ingredient_id="white_rice_dry", quantity=1000.0, unit="g"),
    ]
    summary = optimize_checkout(demands, [], offers, nutrients, cfg, s_date)

    # Bonanza and T&T must be flagged outside_laval_or_unverified and CANNOT win
    flagged_banners = {f.banner for f in summary.outside_laval_or_unverified}
    assert "Bonanza" in flagged_banners
    assert "T&T Supermarket" in flagged_banners

    # Club Entrepôt Laval is eligible WITHOUT a membership and wins rice; Adonis wins chicken (expired Walmart ignored)
    comp_by_id = {c.ingredient_id: c for c in summary.item_comparisons}
    assert comp_by_id["white_rice_dry"].lowest_checkout_banner == "Club Entrepôt"
    assert comp_by_id["chicken_breast_boneless_skinless_raw"].lowest_checkout_banner == "Adonis"

    # UI helper also excludes Bonanza, T&T, and expired offers
    ui_deals = {d["ingredient_id"]: d for d in _best_available_deals(demands, offers, cfg, s_date)}
    assert ui_deals["white_rice_dry"]["banner"] == "Club Entrepôt et Wholesale Club"
    assert ui_deals["chicken_breast_boneless_skinless_raw"]["banner"] == "Adonis"

    # Branch with 0 retrieved/eligible offers reports prices_retrieved=False & "No prices retrieved"
    aubut_res = next(r for r in summary.incomplete_single_store if r.branch_id == "aubut_laval")
    assert aubut_res.prices_retrieved is False
    assert aubut_res.source_status_note == "No prices retrieved"

    # With include_montreal=True (default in config.yaml), Montréal stores (T&T) become eligible
    cfg.location.include_montreal = True
    summary_mtl = optimize_checkout(demands, [], offers, nutrients, cfg, s_date)
    comp_mtl = {c.ingredient_id: c for c in summary_mtl.item_comparisons}
    assert comp_mtl["white_rice_dry"].lowest_checkout_banner == "T&T Supermarket"


def test_costco_eligibility_watchlist_stale_estimate_and_save4_unknown() -> None:
    cfg = load_config()
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    s_date = date(2026, 12, 10)
    week = thursday_snapshot_week(s_date)

    # 1. "Save $4" discount-only ad alone leaves checkout price unknown
    save4_offer = normalize_offer(
        _make_raw(
            item_id="costco_save4",
            merchant="Costco",
            branch_id="costco_laval_505",
            raw_name="Poitrine de poulet desossee 2 kg",
            price_cents=400,
            pre_price_text="Save $",
            sale_story="Save $4",
        ),
        snapshot_week=week,
    )
    assert save4_offer.checkout_price_unknown is True
    assert save4_offer.effective_price_cents is None
    assert save4_offer.normalized_cents_per_basis is None
    assert save4_offer.review_required is True

    # 2. Dated receipt price >30 days old -> stale estimate; plus Adonis verified offer
    stale_costco_rice = normalize_offer(
        _make_raw(
            item_id="costco_receipt_old",
            merchant="Costco",
            branch_id="costco_laval_505",
            raw_name="Riz jasmin 8 kg",
            price_cents=1499,
            source_mode="manual_baseline",
            observed_at=_utc(2026, 10, 15),
            is_baseline_estimate=True,
        ),
        snapshot_week=week,
    ).model_copy(update={"is_stale_baseline": True})
    assert stale_costco_rice.is_stale_baseline is True

    adonis_rice = normalize_offer(
        _make_raw(
            item_id="adonis_rice",
            merchant="Adonis",
            branch_id="adonis_laval",
            raw_name="Riz jasmin 2 kg",
            price_cents=599,
        ),
        snapshot_week=week,
    )

    demands = [IngredientDemand(ingredient_id="white_rice_dry", quantity=2000.0, unit="g")]

    # Default costco_member=False -> Costco goes to watchlist only; Adonis wins
    assert cfg.household.has_costco_membership is False
    summary_off = optimize_checkout(demands, [], [save4_offer, stale_costco_rice, adonis_rice], nutrients, cfg, s_date)
    assert any(w.banner == "Costco" and w.flag_reason == "costco_membership_required" for w in summary_off.costco_watchlist)
    assert summary_off.best_single_store is not None
    assert summary_off.best_single_store.branch_id == "adonis_laval"

    # Enable costco_member=True -> stale receipt price eligible AND labelled as estimate; Save $4 still unknown in watchlist
    cfg.household.memberships["costco_member"] = True
    summary_on = optimize_checkout(demands, [], [save4_offer, stale_costco_rice, adonis_rice], nutrients, cfg, s_date)
    assert any(w.flag_reason == "checkout_price_unknown" for w in summary_on.costco_watchlist)
    costco_res = next(r for r in summary_on.single_store_results if r.branch_id == "costco_laval_505" and r.complete)
    assert costco_res.has_estimated_lines is True
    assert costco_res.lines[0].is_stale_baseline is True


def test_bulk_pack_lowest_unit_price_vs_lowest_checkout_and_10_dollar_split() -> None:
    cfg = load_config()
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    s_date = date(2026, 12, 10)
    week = thursday_snapshot_week(s_date)

    # 18 kg bag at $32.99 (~$0.18/100g) vs 2 kg bag at $5.49 (~$0.27/100g) for a 1 kg weekly basket
    bulk_18kg = normalize_offer(
        _make_raw(
            item_id="mayrand_18kg",
            merchant="Mayrand",
            branch_id="mayrand_laval",
            raw_name="Riz jasmin sac 18 kg",
            price_cents=3299,
        ),
        snapshot_week=week,
    )
    small_2kg = normalize_offer(
        _make_raw(
            item_id="ce_2kg",
            merchant="Club Entrepôt",
            branch_id="club_entrepot_laval",
            raw_name="Riz jasmin sac 2 kg",
            price_cents=549,
        ),
        snapshot_week=week,
    )

    demands = [IngredientDemand(ingredient_id="white_rice_dry", quantity=1000.0, unit="g")]
    summary = optimize_checkout(demands, [], [bulk_18kg, small_2kg], nutrients, cfg, s_date)

    assert len(summary.item_comparisons) == 1
    comp = summary.item_comparisons[0]
    assert comp.lowest_unit_price_banner == "Mayrand"
    assert comp.lowest_unit_price_checkout_cents == 3299
    assert comp.lowest_checkout_banner == "Club Entrepôt"
    assert comp.lowest_checkout_cents == 549
    assert cfg.optimizer.two_store_split_min_savings_cents == 1000
