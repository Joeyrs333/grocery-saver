"""Flipp (backflipp.wishabi.com) flyer search scraper and fixture parser for Laval (H7X)."""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any

from core.models import (
    RawOffer,
    SourceRunRecord,
    get_timezone,
    normalize_postal_code,
    round_decimal_to_cents,
)
from scrapers.http import PoliteHttpClient


FLIPP_SEARCH_URL = "https://backflipp.wishabi.com/flipp/items/search"


def parse_iso_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def is_offer_active_on_date(
    valid_from: datetime | None,
    valid_to: datetime | None,
    shopping_date: date,
    tz_name: str = "America/Toronto",
    grace_days: int = 0,
) -> bool:
    """Verify offer validity overlaps the planned shopping date in *tz_name*.

    Future offers (valid_from after shopping_date end-of-day) and expired offers
    (valid_to before shopping_date start-of-day minus grace_days) are excluded.
    """
    tz = get_timezone(tz_name)
    day_start = datetime.combine(shopping_date, time.min, tzinfo=tz) - timedelta(days=grace_days)
    day_end = datetime.combine(shopping_date, time.max, tzinfo=tz)

    if valid_from is not None:
        vf_local = valid_from.astimezone(tz)
        if vf_local > day_end:
            return False
    if valid_to is not None:
        vt_local = valid_to.astimezone(tz)
        # Flipp often ends flyers at 04:59:59+00:00 (= 23:59:59 EST of the previous calendar day).
        # If valid_to is before day_start (00:00:00 of shopping_date), it has already expired.
        if vt_local < day_start:
            return False
    return True


def parse_flipp_payload(
    payload: dict[str, Any],
    *,
    query: str,
    postal_code: str,
    observed_at: datetime,
    source_mode: str = "live",
    source_url: str = FLIPP_SEARCH_URL,
) -> list[RawOffer]:
    """Parse a Flipp `/flipp/items/search` JSON payload into RawOffer items."""
    compact_pc = normalize_postal_code(postal_code)
    fsa = compact_pc[:3]
    location_scope = f"regional_fsa:{fsa}"
    out: list[RawOffer] = []

    for item in payload.get("items", []) or []:
        if not isinstance(item, dict):
            continue
        item_id = item.get("flyer_item_id") or item.get("id")
        if item_id is None:
            continue
        name = str(item.get("name") or "").strip()
        merchant = str(item.get("merchant_name") or "").strip()
        if not name or not merchant:
            continue

        cur_raw = item.get("current_price")
        orig_raw = item.get("original_price")
        cur_cents = round_decimal_to_cents(cur_raw) if cur_raw not in (None, "") else None
        orig_cents = round_decimal_to_cents(orig_raw) if orig_raw not in (None, "") else None

        pre_t = str(item.get("pre_price_text") or "").strip() or None
        post_t = str(item.get("post_price_text") or "").strip() or None
        sale_story = str(item.get("sale_story") or "").strip() or None
        l1 = str(item.get("_L1") or "").strip()
        l2 = str(item.get("_L2") or "").strip()
        cat_hint = " / ".join(x for x in (l1, l2) if x) or None

        raw_desc_parts = [p for p in (pre_t, post_t, sale_story) if p]
        proof_url = str(item.get("clean_image_url") or item.get("clipping_image_url") or "").strip()
        if not proof_url:
            proof_url = f"{source_url}?locale=fr-ca&postal_code={compact_pc}&q={query}"

        out.append(
            RawOffer(
                source_name="flipp",
                adapter="flipp",
                source_mode=source_mode,  # type: ignore[arg-type]
                source_item_id=str(item_id),
                merchant_name=merchant,
                branch_id=None,
                branch_name=None,
                location_scope=location_scope,
                branch_eligibility_verified=False,
                raw_name=name,
                brand=None,
                upc=None,
                category_hint=cat_hint,
                current_price_cents=cur_cents,
                regular_price_cents=orig_cents,
                promo_price_cents=cur_cents if (orig_cents and cur_cents and cur_cents < orig_cents) or sale_story else None,
                loyalty_price_cents=None,
                loyalty_program=None,
                pre_price_text=pre_t,
                post_price_text=post_t,
                sale_story=sale_story,
                raw_description_weight=" ".join(raw_desc_parts),
                offer_conditions=sale_story or "",
                matched_queries=[query] if query else [],
                valid_from=parse_iso_timestamp(item.get("valid_from")),
                valid_to=parse_iso_timestamp(item.get("valid_to")),
                observed_at=observed_at,
                source_url=proof_url,
                allergen_evidence_complete=False,
                raw_payload={
                    "flyer_id": item.get("flyer_id"),
                    "merchant_id": item.get("merchant_id"),
                    "item_type": item.get("item_type"),
                    "pre_price_text": pre_t,
                    "post_price_text": post_t,
                    "sale_story": sale_story,
                    "postal_code": compact_pc,
                },
            )
        )
    return out


def deduplicate_flipp_offers(offers: list[RawOffer]) -> list[RawOffer]:
    """Deduplicate overlapping Flipp hits by `source_item_id`, merging matched query terms."""
    by_id: dict[str, RawOffer] = {}
    for off in offers:
        existing = by_id.get(off.source_item_id)
        if existing is None:
            by_id[off.source_item_id] = off.model_copy(
                update={"matched_queries": sorted(set(off.matched_queries))}
            )
        else:
            merged_queries = sorted(set(existing.matched_queries) | set(off.matched_queries))
            existing.matched_queries = merged_queries
    return list(by_id.values())


async def fetch_flipp_offers(
    client: PoliteHttpClient,
    *,
    postal_code: str,
    queries: list[str],
    observed_at: datetime | None = None,
) -> tuple[list[RawOffer], SourceRunRecord]:
    """Query live Flipp items search across *queries*, isolate per-query errors, and deduplicate by item_id."""
    now = observed_at or datetime.now(timezone.utc)
    compact_pc = normalize_postal_code(postal_code)
    collected: list[RawOffer] = []
    errors: list[str] = []
    success_queries = 0

    for q in queries:
        res = await client.get(
            FLIPP_SEARCH_URL,
            params={"locale": "fr-ca", "postal_code": compact_pc, "q": q},
            headers={"Accept": "application/json"},
            expect_json=True,
        )
        if res.error or not isinstance(res.json_data, dict):
            errors.append(f"q={q!r}: {res.error or 'unexpected payload'}")
            continue
        success_queries += 1
        parsed = parse_flipp_payload(
            res.json_data,
            query=q,
            postal_code=compact_pc,
            observed_at=now,
            source_mode="live",
        )
        collected.extend(parsed)

    deduped = deduplicate_flipp_offers(collected)
    if success_queries == 0 and queries:
        status = "failed"
    elif errors:
        status = "partial"
    elif not deduped:
        status = "zero_result"
    else:
        status = "success"

    run_record = SourceRunRecord(
        source_name="flipp",
        adapter="flipp",
        live_status="live_verified",
        status=status,  # type: ignore[arg-type]
        items_raw=len(collected),
        items_kept=len(deduped),
        error_message="; ".join(errors[:5]),
        fetched_at=now,
    )
    return deduped, run_record


def load_flipp_fixture(
    fixture_path: str | Path,
    *,
    postal_code: str,
    observed_at: datetime | None = None,
) -> tuple[list[RawOffer], SourceRunRecord]:
    """Load and deduplicate a multi-query or single-query Flipp JSON fixture."""
    now = observed_at or datetime.now(timezone.utc)
    with open(fixture_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_offers: list[RawOffer] = []
    if isinstance(data, dict) and "queries" in data and isinstance(data["queries"], dict):
        for q, payload in data["queries"].items():
            raw_offers.extend(
                parse_flipp_payload(
                    payload,
                    query=str(q),
                    postal_code=postal_code,
                    observed_at=now,
                    source_mode="fixture",
                    source_url=f"fixture://{Path(fixture_path).name}?q={q}",
                )
            )
    elif isinstance(data, dict):
        raw_offers.extend(
            parse_flipp_payload(
                data,
                query=str(data.get("normalized_query") or "fixture"),
                postal_code=postal_code,
                observed_at=now,
                source_mode="fixture",
                source_url=f"fixture://{Path(fixture_path).name}",
            )
        )

    deduped = deduplicate_flipp_offers(raw_offers)
    rec = SourceRunRecord(
        source_name="flipp_fixture",
        adapter="flipp",
        live_status="fixture_only",
        status="success" if deduped else "zero_result",
        items_raw=len(raw_offers),
        items_kept=len(deduped),
        fetched_at=now,
    )
    return deduped, rec
