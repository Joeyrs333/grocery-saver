"""Regression tests for DuckDB idempotency, failed source isolation, and 90-day historical lows."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from threading import Barrier

from core.models import SourceRunRecord, load_config
from core.normalizer import normalize_offer
from core.pipeline import run_fixture_pull
from core.storage import GroceryStorage
from scrapers.flipp import RawOffer


def test_idempotent_second_run_does_not_inflate_counts(tmp_path: Path) -> None:
    cfg = load_config()
    db_file = tmp_path / "test_idemp.duckdb"
    s_date = date(2026, 12, 10)

    with GroceryStorage(db_file) as st:
        offers1, runs1 = run_fixture_pull(cfg, s_date, storage=st)
        st.save_snapshot(
            run_id="demo-2026-12-10",
            started_at=datetime(2026, 12, 10, 11, 0, tzinfo=timezone.utc),
            shopping_date=s_date,
            snapshot_week="2026-12-10",
            postal_code="H7X4C9",
            mode="demo",
            offers=offers1,
            source_runs=runs1,
        )
        c1 = st.count_observations()
        s1_week = st.count_observations("2026-12-10")

        # Run identical fixture ingestion a second time
        offers2, runs2 = run_fixture_pull(cfg, s_date, storage=st)
        st.save_snapshot(
            run_id="demo-2026-12-10",
            started_at=datetime(2026, 12, 10, 11, 5, tzinfo=timezone.utc),
            shopping_date=s_date,
            snapshot_week="2026-12-10",
            postal_code="H7X4C9",
            mode="demo",
            offers=offers2,
            source_runs=runs2,
        )
        assert st.count_observations() == c1
        assert st.count_observations("2026-12-10") == s1_week


def test_concurrent_refreshes_persist_both_runs_without_duplicate_offers(tmp_path: Path) -> None:
    cfg = load_config()
    db_file = tmp_path / "concurrent.duckdb"
    shopping_date = date(2026, 12, 10)
    offers, runs = run_fixture_pull(cfg, shopping_date)
    ready = Barrier(2)

    def save(run_id: str) -> None:
        with GroceryStorage(db_file) as st:
            ready.wait(timeout=5)
            st.save_snapshot(
                run_id=run_id,
                started_at=datetime.now(timezone.utc),
                shopping_date=shopping_date,
                snapshot_week=shopping_date.isoformat(),
                postal_code="H7X4C9",
                mode="fixture",
                offers=offers,
                source_runs=runs,
            )

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(save, ("refresh-1", "refresh-2")))

    with GroceryStorage(db_file) as st:
        assert st.count_observations() == len({offer.observation_key for offer in offers})
        assert st.conn.execute("SELECT COUNT(*) FROM scrape_runs").fetchone() == (2,)


def test_failed_source_does_not_destroy_existing_good_data(tmp_path: Path) -> None:
    db_file = tmp_path / "test_fail_isolation.duckdb"
    s_date = date(2026, 12, 10)
    obs_dt = datetime(2026, 12, 10, 11, 0, tzinfo=timezone.utc)

    good_raw = RawOffer(
        source_name="flipp",
        adapter="flipp",
        source_mode="live",
        source_item_id="good-1",
        merchant_name="Super C",
        location_scope="regional_fsa:H7X",
        raw_name="Œufs gros Fermes Burnbrae 12 un",
        current_price_cents=299,
        valid_from=datetime(2026, 12, 10, 5, 0, tzinfo=timezone.utc),
        valid_to=datetime(2026, 12, 17, 4, 59, tzinfo=timezone.utc),
        observed_at=obs_dt,
    )
    good_norm = [normalize_offer(good_raw, "2026-12-10")]

    with GroceryStorage(db_file) as st:
        st.save_snapshot(
            run_id="run-1",
            started_at=obs_dt,
            shopping_date=s_date,
            snapshot_week="2026-12-10",
            postal_code="H7X4C9",
            mode="live",
            offers=good_norm,
            source_runs=[
                SourceRunRecord(source_name="flipp", adapter="flipp", live_status="live_verified", status="success", items_raw=1, items_kept=1, fetched_at=obs_dt)
            ],
        )
        assert st.count_observations("2026-12-10") == 1

        # Subsequent partial pull where another source failed (0 offers returned from failed source)
        st.save_snapshot(
            run_id="run-2",
            started_at=obs_dt,
            shopping_date=s_date,
            snapshot_week="2026-12-10",
            postal_code="H7X4C9",
            mode="live",
            offers=[],
            source_runs=[
                SourceRunRecord(source_name="supermarche_pa", adapter="supermarche_pa", live_status="live_verified", status="failed", error_message="HTTP 503", fetched_at=obs_dt)
            ],
        )
        assert st.count_observations("2026-12-10") == 1


def test_historical_90d_low_stock_up_and_insufficient_evidence(tmp_path: Path) -> None:
    db_file = tmp_path / "test_hist.duckdb"
    cur_date = date(2026, 12, 10)

    def _chicken(cents: int, d_str: str, snap: str, scope: str = "regional_fsa:H7X", story: str | None = None) -> tuple[str, list]:
        dt = datetime.fromisoformat(f"{d_str}T11:00:00+00:00")
        ro = RawOffer(
            source_name="flipp",
            adapter="flipp",
            source_mode="fixture",
            source_item_id=f"ch-{snap}",
            merchant_name="Super C",
            location_scope=scope,
            raw_name="Poitrines de poulet frais désossées et sans peau",
            current_price_cents=cents,
            post_price_text="/lb",
            sale_story=story,
            valid_from=dt,
            observed_at=dt,
        )
        return snap, [normalize_offer(ro, snap)]

    with GroceryStorage(db_file) as st:
        # 2 prior weeks inside 90d window: $4.88/lb (108c/100g) and $5.99/lb (132c/100g)
        for d_str, cents in [("2026-10-15", 488), ("2026-11-12", 599)]:
            snap, offs = _chicken(cents, d_str, d_str)
            st.save_snapshot(
                run_id=f"r-{snap}",
                started_at=offs[0].observed_at,
                shopping_date=date.fromisoformat(d_str),
                snapshot_week=snap,
                postal_code="H7X4C9",
                mode="fixture",
                offers=offs,
                source_runs=[],
            )
        # Current snapshot: $4.99/lb = 110c/100g <= 110% of 108c (118.8c) -> STOCK UP!
        _, cur_offs = _chicken(499, "2026-12-10", "2026-12-10")
        st.save_snapshot(
            run_id="r-cur",
            started_at=cur_offs[0].observed_at,
            shopping_date=cur_date,
            snapshot_week="2026-12-10",
            postal_code="H7X4C9",
            mode="fixture",
            offers=cur_offs,
            source_runs=[],
        )
        hs = st.compute_historical_low(cur_offs[0], shopping_date=cur_date, current_snapshot_week="2026-12-10")
        assert hs.insufficient_evidence is False
        assert hs.prior_distinct_weeks == 2
        assert hs.prior_low_cents_per_basis == 108
        assert hs.prior_low_dates == ["2026-10-15"]
        assert hs.stock_up_deal is True

        # Membership-scoped or different-unit item with only current snapshot -> insufficient_evidence=True
        _, new_offs = _chicken(399, "2026-12-10", "2026-12-10", scope="branch:other", story="Avec carte Moi")
        hs_none = st.compute_historical_low(new_offs[0], shopping_date=cur_date, current_snapshot_week="2026-12-10")
        assert hs_none.insufficient_evidence is True
        assert hs_none.prior_distinct_weeks == 0
        assert hs_none.stock_up_deal is False
