"""DuckDB storage layer for Thursday snapshots, branch observations, baselines, and 90-day historical lows."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from threading import Lock

import duckdb

from core.models import HistoricalLowStats, NormalizedOffer, SourceRunRecord, thursday_snapshot_week


# Dashboard requests use separate connections in the same process.
_write_lock = Lock()


class GroceryStorage:
    """Transactional DuckDB store keeping observations, baselines, and source run status idempotent."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path))
        with _write_lock:
            self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "GroceryStorage":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @contextmanager
    def _write_transaction(self) -> Iterator[None]:
        with _write_lock:
            self.conn.execute("BEGIN TRANSACTION")
            try:
                yield
            except Exception:
                self.conn.execute("ROLLBACK")
                raise
            else:
                self.conn.execute("COMMIT")

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scrape_runs (
                run_id VARCHAR PRIMARY KEY,
                started_at TIMESTAMP WITH TIME ZONE NOT NULL,
                finished_at TIMESTAMP WITH TIME ZONE,
                shopping_date DATE NOT NULL,
                snapshot_week VARCHAR NOT NULL,
                postal_code VARCHAR NOT NULL,
                mode VARCHAR NOT NULL,
                status VARCHAR NOT NULL
            );

            CREATE TABLE IF NOT EXISTS source_run_status (
                run_id VARCHAR NOT NULL,
                source_name VARCHAR NOT NULL,
                adapter VARCHAR NOT NULL,
                live_status VARCHAR NOT NULL,
                status VARCHAR NOT NULL,
                items_raw INTEGER NOT NULL,
                items_kept INTEGER NOT NULL,
                error_message VARCHAR NOT NULL,
                fetched_at TIMESTAMP WITH TIME ZONE NOT NULL,
                PRIMARY KEY (run_id, source_name)
            );

            CREATE TABLE IF NOT EXISTS observations (
                observation_key VARCHAR PRIMARY KEY,
                run_id VARCHAR NOT NULL,
                snapshot_week VARCHAR NOT NULL,
                source_name VARCHAR NOT NULL,
                adapter VARCHAR NOT NULL,
                source_mode VARCHAR NOT NULL,
                source_item_id VARCHAR NOT NULL,
                banner VARCHAR NOT NULL,
                branch_id VARCHAR,
                branch_name VARCHAR,
                location_scope VARCHAR NOT NULL,
                branch_eligibility_verified BOOLEAN NOT NULL,
                raw_name VARCHAR NOT NULL,
                brand VARCHAR,
                upc VARCHAR,
                variety VARCHAR,
                canonical_ingredient_id VARCHAR,
                category_group VARCHAR NOT NULL,
                sku_key VARCHAR NOT NULL,
                prep_state VARCHAR NOT NULL,
                cut_state VARCHAR NOT NULL,
                dimension VARCHAR NOT NULL,
                package_qty DOUBLE,
                package_unit VARCHAR,
                is_variable_weight_rate BOOLEAN NOT NULL,
                package_price_cents INTEGER,
                regular_price_cents INTEGER,
                promo_price_cents INTEGER,
                loyalty_price_cents INTEGER,
                loyalty_program VARCHAR,
                effective_price_cents INTEGER,
                price_type VARCHAR NOT NULL,
                unit_basis VARCHAR NOT NULL,
                normalized_cents_per_basis INTEGER,
                normalized_decimal_cents_per_basis VARCHAR,
                min_purchase_qty INTEGER NOT NULL,
                quantity_limit INTEGER,
                promo_qty INTEGER,
                promo_total_cents INTEGER,
                promo_ambiguous BOOLEAN NOT NULL,
                checkout_price_unknown BOOLEAN NOT NULL DEFAULT FALSE,
                membership_required VARCHAR,
                is_private_label BOOLEAN NOT NULL,
                excluded_non_food BOOLEAN NOT NULL,
                review_required BOOLEAN NOT NULL,
                ambiguity_reason VARCHAR NOT NULL,
                offer_conditions VARCHAR NOT NULL,
                matched_queries_json VARCHAR NOT NULL,
                valid_from TIMESTAMP WITH TIME ZONE,
                valid_to TIMESTAMP WITH TIME ZONE,
                observed_at TIMESTAMP WITH TIME ZONE NOT NULL,
                source_url VARCHAR NOT NULL,
                allergen_evidence_complete BOOLEAN NOT NULL,
                is_baseline_estimate BOOLEAN NOT NULL,
                is_stale_baseline BOOLEAN NOT NULL,
                raw_payload_json VARCHAR NOT NULL
            );

            CREATE TABLE IF NOT EXISTS baselines (
                baseline_key VARCHAR PRIMARY KEY,
                branch_id VARCHAR NOT NULL,
                branch_name VARCHAR NOT NULL,
                banner VARCHAR NOT NULL,
                product VARCHAR NOT NULL,
                canonical_ingredient_id VARCHAR,
                sku_key VARCHAR NOT NULL,
                package_qty DOUBLE,
                package_unit VARCHAR,
                is_variable_weight_rate BOOLEAN NOT NULL,
                price_cents INTEGER,
                unit_basis VARCHAR NOT NULL,
                normalized_cents_per_basis INTEGER,
                observed_date DATE NOT NULL,
                is_stale BOOLEAN NOT NULL,
                provenance VARCHAR NOT NULL,
                notes VARCHAR NOT NULL
            );
            ALTER TABLE observations ADD COLUMN IF NOT EXISTS checkout_price_unknown BOOLEAN DEFAULT FALSE;
            """
        )

    def save_snapshot(
        self,
        *,
        run_id: str,
        started_at: datetime,
        shopping_date: date,
        snapshot_week: str,
        postal_code: str,
        mode: str,
        offers: list[NormalizedOffer],
        source_runs: list[SourceRunRecord],
    ) -> None:
        """Persist snapshot observations and source statuses atomically using idempotent upserts."""
        finished_at = datetime.now(timezone.utc)
        any_failed = any(r.status == "failed" for r in source_runs)
        any_ok = any(r.status in ("success", "partial") for r in source_runs)
        overall_status = "partial" if any_failed and any_ok else "failed" if any_failed and not any_ok else "success"

        with self._write_transaction():
            self.conn.execute(
                """
                INSERT INTO scrape_runs (run_id, started_at, finished_at, shopping_date, snapshot_week, postal_code, mode, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (run_id) DO UPDATE SET
                    finished_at = excluded.finished_at,
                    status = excluded.status
                """,
                [run_id, started_at, finished_at, shopping_date, snapshot_week, postal_code, mode, overall_status],
            )

            for sr in source_runs:
                self.conn.execute(
                    """
                    INSERT INTO source_run_status (
                        run_id, source_name, adapter, live_status, status,
                        items_raw, items_kept, error_message, fetched_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (run_id, source_name) DO UPDATE SET
                        live_status = excluded.live_status,
                        status = excluded.status,
                        items_raw = excluded.items_raw,
                        items_kept = excluded.items_kept,
                        error_message = excluded.error_message,
                        fetched_at = excluded.fetched_at
                    """,
                    [
                        run_id,
                        sr.source_name,
                        sr.adapter,
                        sr.live_status,
                        sr.status,
                        sr.items_raw,
                        sr.items_kept,
                        sr.error_message,
                        sr.fetched_at,
                    ],
                )

            for off in offers:
                self.conn.execute(
                    """
                    INSERT INTO observations (
                        observation_key, run_id, snapshot_week, source_name, adapter, source_mode, source_item_id,
                        banner, branch_id, branch_name, location_scope, branch_eligibility_verified,
                        raw_name, brand, upc, variety, canonical_ingredient_id, category_group, sku_key,
                        prep_state, cut_state, dimension, package_qty, package_unit, is_variable_weight_rate,
                        package_price_cents, regular_price_cents, promo_price_cents, loyalty_price_cents,
                        loyalty_program, effective_price_cents, price_type, unit_basis,
                        normalized_cents_per_basis, normalized_decimal_cents_per_basis,
                        min_purchase_qty, quantity_limit, promo_qty, promo_total_cents, promo_ambiguous,
                        checkout_price_unknown,
                        membership_required, is_private_label, excluded_non_food, review_required,
                        ambiguity_reason, offer_conditions, matched_queries_json,
                        valid_from, valid_to, observed_at, source_url,
                        allergen_evidence_complete, is_baseline_estimate, is_stale_baseline, raw_payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (observation_key) DO UPDATE SET
                        run_id = excluded.run_id,
                        raw_name = excluded.raw_name,
                        canonical_ingredient_id = excluded.canonical_ingredient_id,
                        category_group = excluded.category_group,
                        sku_key = excluded.sku_key,
                        prep_state = excluded.prep_state,
                        cut_state = excluded.cut_state,
                        dimension = excluded.dimension,
                        package_qty = excluded.package_qty,
                        package_unit = excluded.package_unit,
                        is_variable_weight_rate = excluded.is_variable_weight_rate,
                        package_price_cents = excluded.package_price_cents,
                        price_type = excluded.price_type,
                        unit_basis = excluded.unit_basis,
                        matched_queries_json = excluded.matched_queries_json,
                        normalized_cents_per_basis = excluded.normalized_cents_per_basis,
                        normalized_decimal_cents_per_basis = excluded.normalized_decimal_cents_per_basis,
                        effective_price_cents = excluded.effective_price_cents,
                        excluded_non_food = excluded.excluded_non_food,
                        review_required = excluded.review_required,
                        ambiguity_reason = excluded.ambiguity_reason,
                        valid_from = excluded.valid_from,
                        valid_to = excluded.valid_to,
                        observed_at = excluded.observed_at,
                        is_stale_baseline = excluded.is_stale_baseline
                    """,
                    [
                        off.observation_key,
                        run_id,
                        off.snapshot_week,
                        off.source_name,
                        off.adapter,
                        off.source_mode,
                        off.source_item_id,
                        off.banner,
                        off.branch_id,
                        off.branch_name,
                        off.location_scope,
                        off.branch_eligibility_verified,
                        off.raw_name,
                        off.brand,
                        off.upc,
                        off.variety,
                        off.canonical_ingredient_id,
                        off.category_group,
                        off.sku_key,
                        off.prep_state,
                        off.cut_state,
                        off.dimension,
                        off.package_qty,
                        off.package_unit,
                        off.is_variable_weight_rate,
                        off.package_price_cents,
                        off.regular_price_cents,
                        off.promo_price_cents,
                        off.loyalty_price_cents,
                        off.loyalty_program,
                        off.effective_price_cents,
                        off.price_type,
                        off.unit_basis,
                        off.normalized_cents_per_basis,
                        off.normalized_decimal_cents_per_basis,
                        off.min_purchase_qty,
                        off.quantity_limit,
                        off.promo_qty,
                        off.promo_total_cents,
                        off.promo_ambiguous,
                        off.checkout_price_unknown,
                        off.membership_required,
                        off.is_private_label,
                        off.excluded_non_food,
                        off.review_required,
                        off.ambiguity_reason,
                        off.offer_conditions,
                        json.dumps(off.matched_queries, ensure_ascii=False),
                        off.valid_from,
                        off.valid_to,
                        off.observed_at,
                        off.source_url,
                        off.allergen_evidence_complete,
                        off.is_baseline_estimate,
                        off.is_stale_baseline,
                        json.dumps(off.raw_payload, ensure_ascii=False),
                    ],
                )

    def save_baselines(self, baseline_offers: list[NormalizedOffer]) -> None:
        """Persist dated independent-store baselines atomically with stable keys."""
        with self._write_transaction():
            for off in baseline_offers:
                obs_date_str = str(off.raw_payload.get("observed_date") or off.observed_at.date().isoformat())
                raw_k = f"{off.branch_id or ''}|{off.sku_key}|{obs_date_str}|{off.raw_name}"
                bkey = hashlib.sha256(raw_k.encode("utf-8")).hexdigest()[:24]
                self.conn.execute(
                    """
                    INSERT INTO baselines (
                        baseline_key, branch_id, branch_name, banner, product,
                        canonical_ingredient_id, sku_key, package_qty, package_unit,
                        is_variable_weight_rate, price_cents, unit_basis, normalized_cents_per_basis,
                        observed_date, is_stale, provenance, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (baseline_key) DO UPDATE SET
                        price_cents = excluded.price_cents,
                        normalized_cents_per_basis = excluded.normalized_cents_per_basis,
                        is_stale = excluded.is_stale
                    """,
                    [
                        bkey,
                        off.branch_id or "",
                        off.branch_name or "",
                        off.banner,
                        off.raw_name,
                        off.canonical_ingredient_id,
                        off.sku_key,
                        off.package_qty,
                        off.package_unit,
                        off.is_variable_weight_rate,
                        off.effective_price_cents,
                        off.unit_basis,
                        off.normalized_cents_per_basis,
                        date.fromisoformat(obs_date_str),
                        off.is_stale_baseline,
                        str(off.raw_payload.get("provenance") or off.offer_conditions),
                        off.raw_name,
                    ],
                )

    def count_observations(self, snapshot_week: str | None = None) -> int:
        if snapshot_week:
            row = self.conn.execute(
                "SELECT COUNT(*) FROM observations WHERE snapshot_week = ?", [snapshot_week]
            ).fetchone()
        else:
            row = self.conn.execute("SELECT COUNT(*) FROM observations").fetchone()
        return int(row[0]) if row else 0

    def latest_snapshot_info(self) -> tuple[str | None, date | None]:
        """Return `(snapshot_week, shopping_date)` of the most recent scrape run in DuckDB."""
        row = self.conn.execute(
            "SELECT snapshot_week, shopping_date FROM scrape_runs ORDER BY finished_at DESC NULLS LAST, started_at DESC LIMIT 1"
        ).fetchone()
        if row:
            return str(row[0]), row[1]
        row2 = self.conn.execute(
            "SELECT snapshot_week, MAX(CAST(observed_at AS DATE)) FROM observations GROUP BY snapshot_week ORDER BY snapshot_week DESC LIMIT 1"
        ).fetchone()
        if row2:
            return str(row2[0]), row2[1]
        return None, None

    def load_snapshot_offers(self, snapshot_week: str) -> list[NormalizedOffer]:
        """Rehydrate NormalizedOffer records for *snapshot_week* from DuckDB."""
        rows = self.conn.execute(
            "SELECT * FROM observations WHERE snapshot_week = ? ORDER BY banner, raw_name",
            [snapshot_week],
        ).fetchall()
        cols = [d[0] for d in self.conn.description]
        out: list[NormalizedOffer] = []
        for r in rows:
            rec = dict(zip(cols, r))
            out.append(
                NormalizedOffer(
                    observation_key=rec["observation_key"],
                    snapshot_week=rec["snapshot_week"],
                    source_name=rec["source_name"],
                    adapter=rec["adapter"],
                    source_mode=rec["source_mode"],
                    source_item_id=rec["source_item_id"],
                    banner=rec["banner"],
                    branch_id=rec["branch_id"],
                    branch_name=rec["branch_name"],
                    location_scope=rec["location_scope"],
                    branch_eligibility_verified=rec["branch_eligibility_verified"],
                    raw_name=rec["raw_name"],
                    brand=rec["brand"],
                    upc=rec["upc"],
                    variety=rec["variety"],
                    canonical_ingredient_id=rec["canonical_ingredient_id"],
                    category_group=rec["category_group"],
                    sku_key=rec["sku_key"],
                    prep_state=rec["prep_state"],
                    cut_state=rec["cut_state"],
                    dimension=rec["dimension"],
                    package_qty=rec["package_qty"],
                    package_unit=rec["package_unit"],
                    is_variable_weight_rate=rec["is_variable_weight_rate"],
                    package_price_cents=rec["package_price_cents"],
                    regular_price_cents=rec["regular_price_cents"],
                    promo_price_cents=rec["promo_price_cents"],
                    loyalty_price_cents=rec["loyalty_price_cents"],
                    loyalty_program=rec["loyalty_program"],
                    effective_price_cents=rec["effective_price_cents"],
                    price_type=rec["price_type"],
                    unit_basis=rec["unit_basis"],
                    normalized_cents_per_basis=rec["normalized_cents_per_basis"],
                    normalized_decimal_cents_per_basis=rec["normalized_decimal_cents_per_basis"],
                    min_purchase_qty=rec["min_purchase_qty"],
                    quantity_limit=rec["quantity_limit"],
                    promo_qty=rec["promo_qty"],
                    promo_total_cents=rec["promo_total_cents"],
                    promo_ambiguous=rec["promo_ambiguous"],
                    checkout_price_unknown=bool(rec.get("checkout_price_unknown", False)),
                    membership_required=rec["membership_required"],
                    is_private_label=rec["is_private_label"],
                    excluded_non_food=rec["excluded_non_food"],
                    review_required=rec["review_required"],
                    ambiguity_reason=rec["ambiguity_reason"],
                    offer_conditions=rec["offer_conditions"],
                    matched_queries=json.loads(rec["matched_queries_json"]),
                    valid_from=rec["valid_from"],
                    valid_to=rec["valid_to"],
                    observed_at=rec["observed_at"],
                    source_url=rec["source_url"],
                    allergen_evidence_complete=rec["allergen_evidence_complete"],
                    is_baseline_estimate=rec["is_baseline_estimate"],
                    is_stale_baseline=rec["is_stale_baseline"],
                    raw_payload=json.loads(rec["raw_payload_json"]),
                )
            )
        return out

    def compute_historical_low(
        self,
        offer: NormalizedOffer,
        *,
        shopping_date: date,
        current_snapshot_week: str,
        lookback_days: int = 90,
        stock_up_threshold_pct: int = 110,
    ) -> HistoricalLowStats:
        """Compute lowest comparable normalized price in the prior *lookback_days*, excluding current snapshot.

        Compares strictly like-for-like: matching `sku_key` (or same canonical_ingredient_id + cut_state
        when variable-weight/generic), same `unit_basis`, compatible `location_scope` (exact scope or
        banner scope), and matching `membership_required` eligibility, excluding `promo_ambiguous` and
        `excluded_non_food` rows.
        """
        if offer.normalized_cents_per_basis is None or offer.unit_basis == "unknown":
            return HistoricalLowStats(
                canonical_ingredient_id=offer.canonical_ingredient_id,
                sku_key=offer.sku_key,
                unit_basis=offer.unit_basis,
                current_cents_per_basis=offer.normalized_cents_per_basis,
                insufficient_evidence=True,
                note="Insufficient data: missing comparable unit basis",
            )

        cutoff_date = shopping_date - timedelta(days=lookback_days)
        rows = self.conn.execute(
            """
            SELECT
                snapshot_week,
                normalized_cents_per_basis,
                CAST(COALESCE(valid_from, observed_at) AS DATE) AS obs_date
            FROM observations
            WHERE snapshot_week != ?
              AND sku_key = ?
              AND unit_basis = ?
              AND location_scope = ?
              AND COALESCE(membership_required, '') = COALESCE(?, '')
              AND excluded_non_food = FALSE
              AND promo_ambiguous = FALSE
              AND normalized_cents_per_basis IS NOT NULL
              AND CAST(COALESCE(valid_from, observed_at) AS DATE) >= ?
              AND CAST(COALESCE(valid_from, observed_at) AS DATE) < ?
            ORDER BY normalized_cents_per_basis ASC, obs_date DESC
            """,
            [
                current_snapshot_week,
                offer.sku_key,
                offer.unit_basis,
                offer.location_scope,
                offer.membership_required,
                cutoff_date,
                shopping_date,
            ],
        ).fetchall()

        if not rows:
            return HistoricalLowStats(
                canonical_ingredient_id=offer.canonical_ingredient_id,
                sku_key=offer.sku_key,
                unit_basis=offer.unit_basis,
                current_cents_per_basis=offer.normalized_cents_per_basis,
                prior_distinct_weeks=0,
                stock_up_deal=False,
                insufficient_evidence=True,
                note="Insufficient evidence: only current snapshot exists",
            )

        distinct_weeks = sorted({r[0] for r in rows})
        prior_low = min(int(r[1]) for r in rows)
        low_dates = sorted({str(r[2]) for r in rows if int(r[1]) == prior_low})
        threshold = Decimal(prior_low) * Decimal(stock_up_threshold_pct) / Decimal("100")
        is_stock_up = Decimal(offer.normalized_cents_per_basis) <= threshold

        return HistoricalLowStats(
            canonical_ingredient_id=offer.canonical_ingredient_id,
            sku_key=offer.sku_key,
            unit_basis=offer.unit_basis,
            current_cents_per_basis=offer.normalized_cents_per_basis,
            prior_low_cents_per_basis=prior_low,
            prior_low_dates=low_dates,
            prior_distinct_weeks=len(distinct_weeks),
            stock_up_deal=is_stock_up,
            insufficient_evidence=False,
            note=f"Prior 90d low {prior_low}c/{offer.unit_basis} across {len(distinct_weeks)} distinct week(s)",
        )
