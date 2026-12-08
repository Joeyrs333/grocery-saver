"""Regression tests for bilingual unit/promo normalization, Flipp deduplication, and catalog adapters."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import pytest

from core.models import BranchConfig, RawOffer, load_nutrients
from core.normalizer import convert_quantity_explicit, normalize_offer
from scrapers.catalogs import MetroCatalogAdapter, MaxiCatalogAdapter, SuperCCatalogAdapter
from scrapers.flipp import deduplicate_flipp_offers, is_offer_active_on_date, parse_flipp_payload
from scrapers.http import PoliteHttpClient
from scrapers.independents import Fruiterie440Adapter, SupermarchePAAdapter, load_csv_baselines


NOW = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
FIXTURES = Path(__file__).resolve().parent.parent / "data" / "fixtures"
NUTRIENTS = load_nutrients(Path(__file__).resolve().parent.parent / "data" / "nutrients.csv")


def _make_raw(name: str, *, cents: int = 499, pre: str | None = None, post: str | None = None, story: str | None = None, cat: str | None = "Food", merchant: str = "Super C") -> RawOffer:
    return RawOffer(
        source_name="test",
        adapter="flipp",
        source_mode="fixture",
        source_item_id="item-1",
        merchant_name=merchant,
        location_scope="regional_fsa:H7X",
        raw_name=name,
        category_hint=cat,
        current_price_cents=cents,
        pre_price_text=pre,
        post_price_text=post,
        sale_story=story,
        observed_at=NOW,
    )


def test_bilingual_units_and_rates() -> None:
    # 454 g butter
    n1 = normalize_offer(_make_raw("Beurre salé Lactantia 454 g", cents=497), "2026-12-10")
    assert n1.canonical_ingredient_id == "butter_salted"
    assert n1.package_qty == pytest.approx(454.0)
    assert n1.package_unit == "g"
    assert not n1.is_variable_weight_rate
    assert n1.package_price_cents == 497
    assert n1.normalized_cents_per_basis == 109  # 497 * 100 / 454 = 109.47 -> 109

    # 1,5 kg comma decimal
    n2 = normalize_offer(_make_raw("Poitrines de poulet désossées 1,5 kg", cents=1650), "2026-12-10")
    assert n2.package_qty == pytest.approx(1500.0)
    assert n2.package_unit == "g"
    assert n2.normalized_cents_per_basis == 110

    # 2 lb bag
    n3 = normalize_offer(_make_raw("Carottes du Québec 2 lb", cents=199), "2026-12-10")
    assert n3.package_qty == pytest.approx(907.18, abs=0.05)
    assert n3.package_unit == "g"
    assert n3.package_price_cents == 199

    # 12 un eggs (ligature Œ!)
    n4 = normalize_offer(_make_raw("Œufs gros Fermes Burnbrae 12 un", cents=299), "2026-12-10")
    assert n4.canonical_ingredient_id == "eggs_whole_raw"
    assert n4.package_qty == pytest.approx(12.0)
    assert n4.package_unit == "count"
    assert n4.unit_basis == "1unit"
    assert n4.normalized_cents_per_basis == 25

    # 3 x 170 g multipack
    n5 = normalize_offer(_make_raw("Yogourt grec nature 0% 3 x 170 g", cents=450), "2026-12-10")
    assert n5.canonical_ingredient_id == "greek_yogurt_plain_0pct"
    assert n5.package_qty == pytest.approx(510.0)
    assert n5.package_unit == "g"

    # 900 ml and 2 L volume
    n6 = normalize_offer(_make_raw("Sauce tomate Primo 900 ml", cents=199), "2026-12-10")
    assert n6.package_qty == pytest.approx(900.0)
    assert n6.package_unit == "ml"
    assert n6.unit_basis == "100ml"

    n7 = normalize_offer(_make_raw("Lait 2% Natrel 2 L", cents=429), "2026-12-10")
    assert n7.package_qty == pytest.approx(2000.0)
    assert n7.package_unit == "ml"
    assert n7.normalized_cents_per_basis == 21

    # $4.99/lb treated strictly as variable-weight rate, NOT fixed pack price
    n8 = normalize_offer(_make_raw("Poitrines de poulet frais désossées", cents=499, post="/lb"), "2026-12-10")
    assert n8.is_variable_weight_rate is True
    assert n8.package_price_cents is None
    assert n8.unit_basis == "100g"
    assert n8.normalized_cents_per_basis == 110  # 499 / 4.5359237 = 110.01

    # $11.00/kg rate
    n9 = normalize_offer(_make_raw("Poitrines de poulet frais désossées", cents=1100, post="/kg"), "2026-12-10")
    assert n9.is_variable_weight_rate is True
    assert n9.package_price_cents is None
    assert n9.normalized_cents_per_basis == 110

    # 2/$5 promo with min_purchase_qty & quantity limit & membership
    n10 = normalize_offer(
        _make_raw("Brocoli 1 un", cents=500, pre="2/", story="2/$5 Lim. 4 avec carte Moi"),
        "2026-12-10",
    )
    assert n10.promo_qty == 2
    assert n10.promo_total_cents == 500
    assert n10.min_purchase_qty == 2
    assert n10.quantity_limit == 4
    assert n10.membership_required == "moi"
    assert n10.normalized_cents_per_basis == 250


def test_non_food_exclusions_cut_distinctions_and_ambiguous_promos() -> None:
    pet = normalize_offer(_make_raw("Nourriture pour chat au poulet Whiskas 1.5 kg", cat="Pet Supplies"), "2026-12-10")
    assert pet.excluded_non_food is True
    assert pet.canonical_ingredient_id is None

    soap = normalize_offer(_make_raw("Savon à vaisselle aux pommes 750 ml", cat="Household"), "2026-12-10")
    assert soap.excluded_non_food is True

    # Bone-in vs boneless chicken distinction
    drum = normalize_offer(_make_raw("Pilons de poulet frais avec os", cents=249, post="/lb"), "2026-12-10")
    breast = normalize_offer(_make_raw("Poitrines de poulet désossées", cents=499, post="/lb"), "2026-12-10")
    assert drum.canonical_ingredient_id == "chicken_drumstick_bone_in_raw"
    assert breast.canonical_ingredient_id == "chicken_breast_boneless_skinless_raw"

    # Dry vs cooked rice distinction
    cooked_rice = normalize_offer(_make_raw("Riz blanc cuit micro-ondes 250 g", cents=249), "2026-12-10")
    assert cooked_rice.review_required is True
    assert cooked_rice.canonical_ingredient_id is None

    # Ambiguous promo excluded from auto savings
    bogo = normalize_offer(_make_raw("Fromage cheddar Black Diamond 400 g", cents=599, story="2e à 50%"), "2026-12-10")
    assert bogo.promo_ambiguous is True
    assert bogo.review_required is True

    # Explicit cross-dimension conversion only when factor exists in nutrients.csv
    milk_g = convert_quantity_explicit("milk_2pct", 1000.0, "ml", "g", NUTRIENTS)
    assert milk_g == pytest.approx(1030.0)
    # No count factor for ground beef -> returns None rather than guessing
    assert convert_quantity_explicit("ground_beef_lean_raw", 2.0, "count", "g", NUTRIENTS) is None


def test_flipp_deduplication_and_expiry_filtering() -> None:
    payload = json.loads((FIXTURES / "flipp_laval_fixture.json").read_text(encoding="utf-8"))
    raw_hits: list[RawOffer] = []
    for q, block in payload["queries"].items():
        raw_hits.extend(parse_flipp_payload(block, query=q, postal_code="H7X 4C9", observed_at=NOW, source_mode="fixture"))

    deduped = deduplicate_flipp_offers(raw_hits)
    chicken_hit = next(o for o in deduped if o.source_item_id == "900101")
    # Appeared under both `poulet` and `chicken` -> deduplicated once with both terms kept
    assert sum(1 for o in deduped if o.source_item_id == "900101") == 1
    assert chicken_hit.matched_queries == ["chicken", "poulet"]
    assert chicken_hit.location_scope == "regional_fsa:H7X"
    assert chicken_hit.branch_eligibility_verified is False

    # Expired ad (valid_to 2026-12-03T04:59:59+00:00) excluded on 2026-12-10
    expired = next(o for o in deduped if o.source_item_id == "900199")
    assert is_offer_active_on_date(expired.valid_from, expired.valid_to, date(2026, 12, 10)) is False
    assert is_offer_active_on_date(chicken_hit.valid_from, chicken_hit.valid_to, date(2026, 12, 10)) is True

    # Future ad (valid_from 2026-12-17T10:00:00Z) excluded on 2026-12-10
    future_from = datetime(2026, 12, 17, 10, 0, tzinfo=timezone.utc)
    future_to = datetime(2026, 12, 24, 4, 59, tzinfo=timezone.utc)
    assert is_offer_active_on_date(future_from, future_to, date(2026, 12, 10)) is False


def test_catalog_branch_verification_and_loyalty_distinction() -> None:
    br_valid = BranchConfig(branch_id="maxi_cure_labelle", banner="Maxi", name="Maxi", store_id="mx-laval-444")
    br_other = BranchConfig(branch_id="maxi_other", banner="Maxi", name="Maxi Other", store_id="mx-wrong-999")
    br_missing = BranchConfig(branch_id="maxi_unverified", banner="Maxi", name="Maxi Unverified", store_id=None)

    adapter = MaxiCatalogAdapter()
    offers_ok, run_ok = adapter.load_fixture(FIXTURES / "maxi_pcexpress_fixture.json", br_valid, observed_at=NOW)
    assert run_ok.status == "success"
    milk = next(o for o in offers_ok if o.source_item_id == "MX2004")
    assert milk.regular_price_cents == 489
    assert milk.loyalty_price_cents == 449
    assert milk.loyalty_program == "pc_optimum"

    # Mismatched branch store_id MUST reject attribution
    offers_bad, run_bad = adapter.load_fixture(FIXTURES / "maxi_pcexpress_fixture.json", br_other, observed_at=NOW)
    assert offers_bad == []
    assert run_bad.status == "unverified_branch"

    # Missing store_id MUST reject attribution
    offers_miss, run_miss = adapter.load_fixture(FIXTURES / "maxi_pcexpress_fixture.json", br_missing, observed_at=NOW)
    assert offers_miss == []
    assert run_miss.status == "unverified_branch"

    # Metro __NEXT_DATA__ loyalty ("Moi") + Super C HTML/JSON-LD
    metro_br = BranchConfig(branch_id="metro_samson", banner="Metro", name="Metro", store_id="met-samson-h7x")
    m_offers, m_run = MetroCatalogAdapter().load_fixture(FIXTURES / "metro_catalog_fixture.html", metro_br, observed_at=NOW)
    assert m_run.status == "success"
    yog = next(o for o in m_offers if o.source_item_id == "MET5003")
    assert yog.loyalty_price_cents == 399
    assert yog.regular_price_cents == 599
    assert yog.loyalty_program == "moi"

    sc_br = BranchConfig(branch_id="superc_ste_dorothee", banner="Super C", name="Super C", store_id="sc-laval-h7x")
    sc_offers, sc_run = SuperCCatalogAdapter().load_fixture(FIXTURES / "superc_catalog_fixture.html", sc_br, observed_at=NOW)
    assert sc_run.status == "success"
    assert len(sc_offers) == 4


def test_independents_pa_fruiterie440_and_stale_csv_baselines() -> None:
    pa_br = BranchConfig(branch_id="pa_samson_laval", banner="Supermarché PA", name="PA Samson", store_id="pa-samson-laval")
    pa_offers, pa_run = SupermarchePAAdapter().load_fixture(
        FIXTURES / "supermarche_pa_index_fixture.html",
        FIXTURES / "supermarche_pa_collection_fixture.html",
        pa_br,
        observed_at=NOW,
    )
    assert pa_run.status == "success"
    chicken = next(o for o in pa_offers if o.source_item_id == "7762034753689")
    norm_c = normalize_offer(chicken, "2026-12-10")
    assert norm_c.package_qty == pytest.approx(1000.0)
    assert norm_c.package_price_cents == 1199
    assert norm_c.is_variable_weight_rate is False

    f440_br = BranchConfig(branch_id="fruiterie_440_terrebonne", banner="Fruiterie 440", name="Fruiterie 440 Terrebonne", store_id="f440-terrebonne")
    f440_offers, f440_run = Fruiterie440Adapter().load_fixture(FIXTURES / "fruiterie_440_fixture.html", f440_br, observed_at=NOW)
    assert f440_run.status == "success"
    cuc = next(o for o in f440_offers if "CONCOMBRE" in o.raw_name)
    assert cuc.current_price_cents == 89
    assert cuc.valid_to is not None and cuc.valid_to.date().isoformat() in ("2026-12-13", "2026-12-14")
    pom = next(o for o in f440_offers if "POMMES" in o.raw_name)
    assert pom.valid_to is not None and pom.valid_to.date().isoformat() in ("2026-12-16", "2026-12-17")

    # Unlisted branch for Fruiterie 440 must NOT get Fruiterie 440 prices
    wrong_f440 = BranchConfig(branch_id="f440_unknown", banner="Fruiterie 440", name="Fruiterie 440 Unknown")
    wrong_offers, wrong_run = Fruiterie440Adapter().load_fixture(FIXTURES / "fruiterie_440_fixture.html", wrong_f440, observed_at=NOW)
    assert wrong_offers == []
    assert wrong_run.status == "unverified_branch"

    # CSV Baselines: 2026-10-15 is > 30 days stale on 2026-12-10
    csv_path = Path(__file__).resolve().parent.parent / "data" / "fruiterie_baselines.csv"
    m440_br = BranchConfig(branch_id="marche_440_laval", banner="Marché 440", name="Marché 440 Laval")
    csv_rows, csv_run = load_csv_baselines(csv_path, [m440_br, pa_br], shopping_date=date(2026, 12, 10), max_age_days=30)
    assert csv_run.status == "success"
    potatoes_row = next((ro, stale) for ro, stale in csv_rows if "Pommes de terre" in ro.raw_name)
    carrots_row = next((ro, stale) for ro, stale in csv_rows if "Carottes" in ro.raw_name)
    assert potatoes_row[1] is True
    assert carrots_row[1] is False


@pytest.mark.parametrize("status_seq", [[429, 200]])
def test_http_retry_after_and_failure_isolation(status_seq: list[int]) -> None:
    import asyncio

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        code = status_seq[min(calls, len(status_seq) - 1)]
        calls += 1
        if code == 429:
            return httpx.Response(429, headers={"Retry-After": "0.1"}, text="rate limited")
        return httpx.Response(200, json={"items": []})

    async def run() -> None:
        transport = httpx.MockTransport(handler)
        async with PoliteHttpClient("TestAgent/0.1", min_interval_per_host=0.0, max_retries=2, transport=transport) as cl:
            res = await cl.get("https://example.test/flipp", expect_json=True)
            assert res.status_code == 200
            assert res.attempts == 2

    asyncio.run(run())
