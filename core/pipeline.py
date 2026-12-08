"""End-to-end orchestration, cron locking, fixture loading, and CLI workflows."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import sys
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator

import yaml

from core.models import (
    AppConfig,
    BranchConfig,
    NormalizedOffer,
    RawOffer,
    SourceRunRecord,
    format_cad,
    get_timezone,
    load_config,
    load_nutrients,
    load_pantry,
    thursday_snapshot_week,
)
from core.normalizer import normalize_offer
from core.optimizer import IngredientDemand, OptimizationSummary, optimize_checkout
from core.storage import GroceryStorage
from planner.meal_generator import (
    PlanVerificationResult,
    WeeklyMealPlan,
    atomic_write_text,
    build_value_shortlist,
    load_plan_json_file,
    render_weekly_markdown_report,
    render_weekly_prompt,
    request_local_llm_plan,
    verify_and_price_plan,
)
from scrapers.catalogs import get_catalog_adapter
from scrapers.flipp import fetch_flipp_offers, load_flipp_fixture
from scrapers.http import PoliteHttpClient
from scrapers.independents import (
    Fruiterie440Adapter,
    SupermarchePAAdapter,
    load_csv_baselines,
)


class JobLockError(RuntimeError):
    """Raised when another Grocery Saver job already holds the lock."""


@contextlib.contextmanager
def acquire_job_lock(lock_path: Path) -> Iterator[None]:
    """Acquire non-blocking exclusive flock on *lock_path* to prevent overlapping cron jobs."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise JobLockError(f"Another Grocery Saver run holds lock {lock_path}: {exc}") from exc
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def check_toronto_hour_guard(required_hour: int | None, tz_name: str = "America/Toronto") -> bool:
    """Return True if current hour in *tz_name* matches *required_hour* (or no guard requested)."""
    if required_hour is None:
        return True
    now_local = datetime.now(get_timezone(tz_name))
    return now_local.hour == required_hour


def _normalize_raw_offers(
    raw_offers: list[RawOffer],
    snapshot_week: str,
    stale_flags: dict[str, bool] | None = None,
) -> list[NormalizedOffer]:
    out: list[NormalizedOffer] = []
    for ro in raw_offers:
        no = normalize_offer(ro, snapshot_week=snapshot_week)
        if stale_flags and ro.source_item_id in stale_flags:
            no = no.model_copy(update={"is_stale_baseline": stale_flags[ro.source_item_id]})
        out.append(no)
    return out


async def run_live_pull(
    cfg: AppConfig,
    shopping_date: date,
    *,
    queries: list[str] | None = None,
) -> tuple[list[NormalizedOffer], list[SourceRunRecord]]:
    """Run live Laval pull across Flipp, PA, Fruiterie 440, catalog stubs, and CSV baselines."""
    now = datetime.now(timezone.utc)
    snap_week = thursday_snapshot_week(shopping_date)
    search_queries = queries or cfg.search_terms

    all_raw: list[RawOffer] = []
    source_runs: list[SourceRunRecord] = []
    stale_flags: dict[str, bool] = {}

    async with PoliteHttpClient(
        user_agent=cfg.http.user_agent,
        timeout_seconds=cfg.http.timeout_seconds,
        max_retries=cfg.http.max_retries,
        min_interval_per_host=cfg.http.min_interval_per_host_seconds,
    ) as client:
        # 1. Flipp live pull
        try:
            flipp_offers, flipp_run = await fetch_flipp_offers(
                client,
                postal_code=cfg.location.compact_postal_code,
                queries=search_queries,
                observed_at=now,
            )
            all_raw.extend(flipp_offers)
            source_runs.append(flipp_run)
        except Exception as exc:
            source_runs.append(
                SourceRunRecord(
                    source_name="flipp",
                    adapter="flipp",
                    live_status="live_verified",
                    status="failed",
                    error_message=f"{type(exc).__name__}: {exc}",
                    fetched_at=now,
                )
            )

        # 2. Branch-specific catalog & independent adapters
        pa_adapter = SupermarchePAAdapter()
        f440_adapter = Fruiterie440Adapter()

        for br in cfg.enabled_branches():
            if br.catalog_adapter == "supermarche_pa":
                try:
                    pa_offers, pa_run = await pa_adapter.fetch_branch_specials(br, client, observed_at=now)
                    all_raw.extend(pa_offers)
                    source_runs.append(pa_run)
                except Exception as exc:
                    source_runs.append(
                        SourceRunRecord(
                            source_name=f"supermarche_pa:{br.branch_id}",
                            adapter="supermarche_pa",
                            live_status="live_verified",
                            status="failed",
                            error_message=f"{type(exc).__name__}: {exc}",
                            fetched_at=now,
                        )
                    )
            elif br.catalog_adapter == "fruiterie_440":
                try:
                    f_offers, f_run = await f440_adapter.fetch_branch_specials(br, client, observed_at=now)
                    all_raw.extend(f_offers)
                    source_runs.append(f_run)
                except Exception as exc:
                    source_runs.append(
                        SourceRunRecord(
                            source_name=f"fruiterie_440:{br.branch_id}",
                            adapter="fruiterie_440",
                            live_status="live_verified",
                            status="failed",
                            error_message=f"{type(exc).__name__}: {exc}",
                            fetched_at=now,
                        )
                    )
            elif br.catalog_adapter in ("superc", "metro", "maxi", "provigo"):
                adapter = get_catalog_adapter(br.catalog_adapter)
                if adapter:
                    cat_offers, cat_run = await adapter.fetch_branch_catalog(
                        br, search_queries[:5], client=client, allow_live_probe=False, observed_at=now
                    )
                    all_raw.extend(cat_offers)
                    source_runs.append(cat_run)

    # 3. Manual CSV baselines
    csv_rows, csv_run = load_csv_baselines(
        cfg.path_for("baselines_file"),
        cfg.enabled_branches(),
        shopping_date=shopping_date,
        max_age_days=cfg.freshness.baseline_max_age_days,
        observed_at=now,
    )
    for ro, is_stale in csv_rows:
        all_raw.append(ro)
        stale_flags[ro.source_item_id] = is_stale
    source_runs.append(csv_run)

    normalized = _normalize_raw_offers(all_raw, snap_week, stale_flags)
    return normalized, source_runs


def run_fixture_pull(
    cfg: AppConfig,
    shopping_date: date,
    *,
    storage: GroceryStorage | None = None,
) -> tuple[list[NormalizedOffer], list[SourceRunRecord]]:
    """Load network-free fixture snapshot (plus 90-day history fixtures if storage is provided)."""
    fixtures_dir = cfg.path_for("fixtures_dir")
    snap_week = thursday_snapshot_week(shopping_date)
    now = datetime(2026, 12, 10, 11, 0, tzinfo=timezone.utc)

    # Seed 90-day prior history fixtures into storage if provided
    hist_path = fixtures_dir / "historical_90d_fixture.json"
    if storage is not None and hist_path.exists():
        hist_data = json.loads(hist_path.read_text(encoding="utf-8"))
        for idx, week_block in enumerate(hist_data.get("prior_snapshots", [])):
            w_date = date.fromisoformat(week_block["shopping_date"])
            w_snap = thursday_snapshot_week(w_date)
            w_obs = datetime.fromisoformat(week_block["observed_at"])
            w_raw = load_flipp_fixture_from_dict(week_block, postal_code=cfg.location.compact_postal_code, observed_at=w_obs)
            w_norm = _normalize_raw_offers(w_raw, w_snap)
            storage.save_snapshot(
                run_id=f"hist-seed-{w_snap}",
                started_at=w_obs,
                shopping_date=w_date,
                snapshot_week=w_snap,
                postal_code=cfg.location.compact_postal_code,
                mode="fixture_history",
                offers=w_norm,
                source_runs=[
                    SourceRunRecord(
                        source_name="flipp_history_fixture",
                        adapter="flipp",
                        live_status="fixture_only",
                        status="success",
                        items_raw=len(w_raw),
                        items_kept=len(w_norm),
                        fetched_at=w_obs,
                    )
                ],
            )

    all_raw: list[RawOffer] = []
    source_runs: list[SourceRunRecord] = []
    stale_flags: dict[str, bool] = {}

    # Demo branch overrides so fixture catalog adapters have verified branch store_ids for demo tests
    demo_store_ids = {
        "superc_ste_dorothee": "sc-laval-h7x",
        "metro_samson": "met-samson-h7x",
        "maxi_cure_labelle": "mx-laval-444",
        "provigo_le_corbusier": "prv-laval-1600",
    }
    demo_branches = [
        b.model_copy(update={"store_id": demo_store_ids.get(b.branch_id, b.store_id)})
        for b in cfg.enabled_branches()
    ]

    flipp_path = fixtures_dir / "flipp_laval_fixture.json"
    if flipp_path.exists():
        f_offers, f_run = load_flipp_fixture(
            flipp_path, postal_code=cfg.location.compact_postal_code, observed_at=now
        )
        all_raw.extend(f_offers)
        source_runs.append(f_run)

    catalog_fixtures = {
        "superc": fixtures_dir / "superc_catalog_fixture.html",
        "metro": fixtures_dir / "metro_catalog_fixture.html",
        "maxi": fixtures_dir / "maxi_pcexpress_fixture.json",
        "provigo": fixtures_dir / "provigo_pcexpress_fixture.json",
    }
    for br in demo_branches:
        if br.catalog_adapter in catalog_fixtures:
            fp = catalog_fixtures[br.catalog_adapter]
            adapter = get_catalog_adapter(br.catalog_adapter)
            if adapter and fp.exists():
                co, cr = adapter.load_fixture(fp, br, observed_at=now)
                all_raw.extend(co)
                source_runs.append(cr)
        elif br.catalog_adapter == "supermarche_pa":
            idx_fp = fixtures_dir / "supermarche_pa_index_fixture.html"
            coll_fp = fixtures_dir / "supermarche_pa_collection_fixture.html"
            if idx_fp.exists() and coll_fp.exists():
                po, pr = SupermarchePAAdapter().load_fixture(idx_fp, coll_fp, br, observed_at=now)
                all_raw.extend(po)
                source_runs.append(pr)
        elif br.catalog_adapter == "fruiterie_440":
            f440_fp = fixtures_dir / "fruiterie_440_fixture.html"
            if f440_fp.exists():
                fo, fr = Fruiterie440Adapter().load_fixture(f440_fp, br, observed_at=now)
                all_raw.extend(fo)
                source_runs.append(fr)

    csv_rows, csv_run = load_csv_baselines(
        cfg.path_for("baselines_file"),
        demo_branches,
        shopping_date=shopping_date,
        max_age_days=cfg.freshness.baseline_max_age_days,
        observed_at=now,
    )
    for ro, is_stale in csv_rows:
        all_raw.append(ro)
        stale_flags[ro.source_item_id] = is_stale
    source_runs.append(csv_run)

    normalized = _normalize_raw_offers(all_raw, snap_week, stale_flags)
    return normalized, source_runs


def load_flipp_fixture_from_dict(
    payload_block: dict,
    *,
    postal_code: str,
    observed_at: datetime,
) -> list[RawOffer]:
    from scrapers.flipp import deduplicate_flipp_offers, parse_flipp_payload

    raw = parse_flipp_payload(
        payload_block,
        query=str(payload_block.get("query") or "history"),
        postal_code=postal_code,
        observed_at=observed_at,
        source_mode="fixture",
        source_url="fixture://historical_90d_fixture.json",
    )
    return deduplicate_flipp_offers(raw)


def _persist_run(
    storage: GroceryStorage,
    cfg: AppConfig,
    shopping_date: date,
    mode: str,
    offers: list[NormalizedOffer],
    source_runs: list[SourceRunRecord],
) -> None:
    snap_week = thursday_snapshot_week(shopping_date)
    started = datetime.now(timezone.utc)
    # Stable run_id per mode+snapshot_week for fixture/demo idempotency or timestamped for live
    run_id = f"{mode}-{snap_week}" if mode in ("demo", "fixture") else f"{mode}-{snap_week}-{uuid.uuid4().hex[:8]}"
    storage.save_snapshot(
        run_id=run_id,
        started_at=started,
        shopping_date=shopping_date,
        snapshot_week=snap_week,
        postal_code=cfg.location.compact_postal_code,
        mode=mode,
        offers=offers,
        source_runs=source_runs,
    )
    baselines = [o for o in offers if o.is_baseline_estimate]
    if baselines:
        storage.save_baselines(baselines)


def _load_or_pull_offers(
    cfg: AppConfig,
    storage: GroceryStorage,
    shopping_date: date,
    *,
    use_fixture: bool,
    skip_pull: bool,
) -> tuple[list[NormalizedOffer], list[SourceRunRecord]]:
    snap_week = thursday_snapshot_week(shopping_date)
    if skip_pull:
        existing = storage.load_snapshot_offers(snap_week)
        if not existing:
            latest_week, _ = storage.latest_snapshot_info()
            if latest_week:
                existing = storage.load_snapshot_offers(latest_week)
        if existing:
            return existing, [
                SourceRunRecord(
                    source_name="duckdb_cache",
                    adapter="storage",
                    live_status="fixture_only" if use_fixture else "live_verified",
                    status="success",
                    items_raw=len(existing),
                    items_kept=len(existing),
                    fetched_at=datetime.now(timezone.utc),
                )
            ]
    if use_fixture:
        offers, runs = run_fixture_pull(cfg, shopping_date, storage=storage)
        _persist_run(storage, cfg, shopping_date, "demo", offers, runs)
        return offers, runs
    offers, runs = asyncio.run(run_live_pull(cfg, shopping_date))
    _persist_run(storage, cfg, shopping_date, "live", offers, runs)
    return offers, runs


def cmd_setup(cfg: AppConfig) -> int:
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    pantry = load_pantry(cfg.path_for("pantry_file"))
    cfg.path_for("output_dir").mkdir(parents=True, exist_ok=True)
    with GroceryStorage(cfg.path_for("db_path")) as st:
        count = st.count_observations()
    print(f"Setup OK: DB={cfg.path_for('db_path')} (observations={count})")
    print(f"Loaded {len(nutrients)} CNF nutrient entries from {cfg.path_for('nutrients_file')}")
    print(f"Loaded {len(pantry.items)} pantry items from {cfg.path_for('pantry_file')}")
    print(f"Configured postal_code={cfg.location.postal_code}, shopping_date={cfg.shopping_date()}")
    return 0


def cmd_pull(cfg: AppConfig, *, shopping_date: date, use_fixture: bool = False) -> int:
    db_path = cfg.path_for("demo_db_path") if use_fixture else cfg.path_for("db_path")
    with GroceryStorage(db_path) as st:
        offers, runs = _load_or_pull_offers(cfg, st, shopping_date, use_fixture=use_fixture, skip_pull=False)
        total_obs = st.count_observations(thursday_snapshot_week(shopping_date))
    print(f"Pull completed ({'FIXTURE' if use_fixture else 'LIVE'}) for {shopping_date} (snapshot {thursday_snapshot_week(shopping_date)}):")
    for sr in runs:
        print(f"  - {sr.source_name}: status={sr.status} live_status={sr.live_status} raw={sr.items_raw} kept={sr.items_kept} {sr.error_message}")
    print(f"Total normalized offers stored for snapshot: {total_obs} (current batch: {len(offers)})")
    return 0


def cmd_price_basket(
    cfg: AppConfig,
    *,
    basket_path: Path,
    shopping_date: date,
    use_fixture: bool = False,
    skip_pull: bool = True,
    output_md: Path | None = None,
) -> int:
    basket_data = yaml.safe_load(basket_path.read_text(encoding="utf-8")) or {}
    demands = [IngredientDemand.model_validate(x) for x in basket_data.get("items", [])]
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    pantry = load_pantry(cfg.path_for("pantry_file"))
    db_path = cfg.path_for("demo_db_path") if use_fixture else cfg.path_for("db_path")

    with GroceryStorage(db_path) as st:
        offers, runs = _load_or_pull_offers(cfg, st, shopping_date, use_fixture=use_fixture, skip_pull=skip_pull)

    summary = optimize_checkout(demands, pantry.items, offers, nutrients, cfg, shopping_date)
    print(f"Fixed Basket Pricing ({shopping_date}, {cfg.location.postal_code}, {'FIXTURE' if use_fixture else 'LIVE'}):")
    print("Complete single-store rankings:")
    for idx, res in enumerate(summary.complete_single_store_ranked, start=1):
        print(f"  {idx}. {res.branch_name}: {format_cad(res.total_cents)} [{res.completeness_status}] (PMs={len(res.verified_price_matches)})")
    if summary.incomplete_single_store:
        print("Incomplete single-store subtotals:")
        for res in summary.incomplete_single_store:
            print(f"  - {res.branch_name}: {format_cad(res.total_cents)} missing={res.missing_items}")
    if summary.best_pair:
        bp = summary.best_pair
        sav = format_cad(bp.savings_vs_best_single_cents) if bp.savings_vs_best_single_cents is not None else "unknown"
        print(f"Best 2-store pair: {bp.branch_a.name} + {bp.branch_b.name}: {format_cad(bp.total_cents)} | savings={sav} | recommend_split={bp.recommend_split}")

    if output_md:
        shortlist = build_value_shortlist(offers, pantry.items, nutrients, cfg, shopping_date)
        md = render_weekly_markdown_report(
            shopping_date=shopping_date,
            mode_label="DEMO (OFFLINE FIXTURE)" if use_fixture else "LIVE",
            postal_code=cfg.location.postal_code,
            cfg=cfg,
            source_runs=runs,
            offers=offers,
            shortlist=shortlist,
            plan=None,
            verification=None,
            optimization=summary,
            llm_note="Price-only fixed basket run (LLM not invoked).",
        )
        atomic_write_text(output_md, md)
        print(f"Wrote price report to {output_md}")
    return 0


def cmd_export_prompt(
    cfg: AppConfig,
    *,
    shopping_date: date,
    use_fixture: bool = False,
    skip_pull: bool = True,
) -> Path:
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    pantry = load_pantry(cfg.path_for("pantry_file"))
    db_path = cfg.path_for("demo_db_path") if use_fixture else cfg.path_for("db_path")
    with GroceryStorage(db_path) as st:
        offers, _ = _load_or_pull_offers(cfg, st, shopping_date, use_fixture=use_fixture, skip_pull=skip_pull)
        shortlist = build_value_shortlist(offers, pantry.items, nutrients, cfg, shopping_date, storage=st)
    prompt_text = render_weekly_prompt(shortlist, cfg, shopping_date)
    out_path = cfg.path_for("output_dir") / "weekly_prompt.txt"
    atomic_write_text(out_path, prompt_text)
    print(f"Exported weekly prompt ({len(shortlist.items)} shortlist items) to {out_path}")
    return out_path


def cmd_import_plan(
    cfg: AppConfig,
    *,
    plan_file: Path,
    shopping_date: date,
    use_fixture: bool = False,
    skip_pull: bool = True,
) -> int:
    plan = load_plan_json_file(plan_file)
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    pantry = load_pantry(cfg.path_for("pantry_file"))
    db_path = cfg.path_for("demo_db_path") if use_fixture else cfg.path_for("db_path")

    with GroceryStorage(db_path) as st:
        offers, runs = _load_or_pull_offers(cfg, st, shopping_date, use_fixture=use_fixture, skip_pull=skip_pull)
        shortlist = build_value_shortlist(offers, pantry.items, nutrients, cfg, shopping_date, storage=st)
        ver = verify_and_price_plan(
            plan,
            shortlist=shortlist,
            offers=offers,
            pantry_items=pantry.items,
            nutrients=nutrients,
            cfg=cfg,
            shopping_date=shopping_date,
        )
        opt = ver.optimization or optimize_checkout([], pantry.items, offers, nutrients, cfg, shopping_date)
        md = render_weekly_markdown_report(
            shopping_date=shopping_date,
            mode_label="DEMO (OFFLINE FIXTURE)" if use_fixture else "LIVE",
            postal_code=cfg.location.postal_code,
            cfg=cfg,
            source_runs=runs,
            offers=offers,
            shortlist=shortlist,
            plan=plan,
            verification=ver,
            optimization=opt,
            storage=st,
            llm_note=f"Imported JSON plan from {plan_file.name}.",
        )
    out_md = cfg.path_for("output_dir") / f"weekly_plan_{shopping_date.isoformat()}.md"
    atomic_write_text(out_md, md)
    print(f"Imported plan -> {out_md} (valid_rules={ver.valid_schema_and_rules}, errors={len(ver.errors)}, unresolved={len(ver.unresolved_constraints)})")
    return 0 if ver.valid_schema_and_rules else 2


def cmd_weekly(
    cfg: AppConfig,
    *,
    shopping_date: date,
    use_fixture: bool = False,
    skip_pull: bool = False,
    no_llm: bool = False,
    plan_file: Path | None = None,
    use_lock: bool = True,
) -> int:
    lock_cm = acquire_job_lock(cfg.path_for("lock_path")) if use_lock else contextlib.nullcontext()
    with lock_cm:
        nutrients = load_nutrients(cfg.path_for("nutrients_file"))
        pantry = load_pantry(cfg.path_for("pantry_file"))
        db_path = cfg.path_for("demo_db_path") if use_fixture else cfg.path_for("db_path")

        with GroceryStorage(db_path) as st:
            offers, runs = _load_or_pull_offers(cfg, st, shopping_date, use_fixture=use_fixture, skip_pull=skip_pull)
            shortlist = build_value_shortlist(offers, pantry.items, nutrients, cfg, shopping_date, storage=st)
            prompt_text = render_weekly_prompt(shortlist, cfg, shopping_date)
            prompt_path = cfg.path_for("output_dir") / "weekly_prompt.txt"
            atomic_write_text(prompt_path, prompt_text)

            plan: WeeklyMealPlan | None = None
            ver: PlanVerificationResult | None = None
            llm_note = ""

            if plan_file is not None:
                plan = load_plan_json_file(plan_file)
                ver = verify_and_price_plan(
                    plan,
                    shortlist=shortlist,
                    offers=offers,
                    pantry_items=pantry.items,
                    nutrients=nutrients,
                    cfg=cfg,
                    shopping_date=shopping_date,
                )
                llm_note = f"Offline/imported model plan from {plan_file.name}."
            elif not no_llm:
                plan, ver, llm_err = asyncio.run(
                    request_local_llm_plan(
                        prompt_text,
                        cfg,
                        shortlist=shortlist,
                        offers=offers,
                        pantry_items=pantry.items,
                        nutrients=nutrients,
                        shopping_date=shopping_date,
                    )
                )
                if llm_err:
                    llm_note = f"LLM fallback (price report & exported prompt remain usable): {llm_err}"
                else:
                    llm_note = f"Generated via local endpoint {cfg.llm.resolved_base_url()} ({cfg.llm.resolved_model()})."
            else:
                llm_note = "LLM skipped (--no-llm); exported prompt and store price report generated."

            # Fallback price report using deterministic macro-driven basket if LLM failed or was skipped
            if ver is not None and ver.optimization is not None:
                opt = ver.optimization
            else:
                fallback_demands, realized_avg = build_macro_driven_basket(
                    offers, pantry.items, nutrients, cfg, shopping_date
                )
                opt = optimize_checkout(fallback_demands, pantry.items, offers, nutrients, cfg, shopping_date)
                llm_note += (
                    f" Macro-driven fallback basket: {realized_avg['calories_kcal']:.0f} kcal, "
                    f"P {realized_avg['protein_g']:.0f}g, F {realized_avg['fat_g']:.0f}g, C {realized_avg['carbs_g']:.0f}g."
                )

            md = render_weekly_markdown_report(
                shopping_date=shopping_date,
                mode_label="DEMO (OFFLINE FIXTURE)" if use_fixture else "LIVE",
                postal_code=cfg.location.postal_code,
                cfg=cfg,
                source_runs=runs,
                offers=offers,
                shortlist=shortlist,
                plan=plan,
                verification=ver,
                optimization=opt,
                storage=st,
                llm_note=llm_note,
            )
            out_md = cfg.path_for("output_dir") / f"weekly_plan_{shopping_date.isoformat()}.md"
            atomic_write_text(out_md, md)

    print(f"Prompt written: {prompt_path}")
    print(f"Report written: {out_md}")
    if llm_note:
        print(f"LLM status: {llm_note}")
    return 0


def cmd_demo(cfg: AppConfig, *, shopping_date: date | None = None) -> int:
    demo_date = shopping_date or date(2026, 12, 10)
    demo_plan_path = cfg.path_for("fixtures_dir") / "demo_model_response.json"
    return cmd_weekly(
        cfg,
        shopping_date=demo_date,
        use_fixture=True,
        skip_pull=False,
        no_llm=False,
        plan_file=demo_plan_path,
        use_lock=True,
    )


def parse_freeform_item_spec(spec: str, nutrients: dict[str, "NutrientEntry"]) -> IngredientDemand:
    """Parse `'ingredient_id:qty unit'` or bilingual text like `'poitrine de poulet desossee 1.5kg'`."""
    import re
    from core.normalizer import map_canonical_ingredient, parse_multipack_or_size

    text = spec.strip()
    if not text:
        raise ValueError("Empty item specification")

    # Format 1: `canonical_id:1500g` or `canonical_id:12 count`
    if ":" in text:
        left, right = text.split(":", 1)
        ing_id = left.strip()
        if ing_id in nutrients:
            qty, unit, _ = parse_multipack_or_size(right.strip())
            if qty is not None and unit is not None:
                return IngredientDemand(ingredient_id=ing_id, quantity=qty, unit=unit)
            m_num = re.search(r"(\d+(?:[.,]\d+)?)", right)
            if m_num:
                return IngredientDemand(ingredient_id=ing_id, quantity=float(m_num.group(1).replace(",", ".")), unit="g")

    # Format 2: Bilingual product + quantity (e.g. `poitrine de poulet desossee 1.5kg`, `oeufs 12 un`, `lait 2L`)
    qty, unit, _ = parse_multipack_or_size(text)
    canon_id, _, _, _, _, _ = map_canonical_ingredient(text)
    if canon_id is None:
        # Check if user passed raw canonical_id without colon
        tok = text.split()[0].strip()
        if tok in nutrients:
            canon_id = tok
    if canon_id is None:
        raise ValueError(
            f"Could not map {spec!r} to a known ingredient. Try a canonical ID from data/nutrients.csv (e.g. 'chicken_breast_boneless_skinless_raw:1500g') or a bilingual description (e.g. 'poulet desosse 1.5kg')."
        )
    if qty is None or unit is None:
        entry = nutrients.get(canon_id)
        if entry and entry.grams_per_unit and not entry.grams_per_100ml and entry.prep_state in ("raw", "ready_to_eat") and canon_id in ("eggs_whole_raw", "english_cucumber_raw", "broccoli_raw"):
            return IngredientDemand(ingredient_id=canon_id, quantity=1.0, unit="count")
        if entry and entry.grams_per_100ml:
            return IngredientDemand(ingredient_id=canon_id, quantity=1000.0, unit="ml")
        return IngredientDemand(ingredient_id=canon_id, quantity=500.0, unit="g")
    return IngredientDemand(ingredient_id=canon_id, quantity=qty, unit=unit)


def build_macro_driven_basket(
    offers: list[NormalizedOffer],
    pantry_items: list["PantryItem"],
    nutrients: dict[str, "NutrientEntry"],
    cfg: AppConfig,
    shopping_date: date,
) -> tuple[list[IngredientDemand], dict[str, float]]:
    """Deterministically build a weekly grocery basket hitting household macro targets from value deals (no LLM required)."""
    shortlist = build_value_shortlist(offers, pantry_items, nutrients, cfg, shopping_date, max_items=25)
    scale = cfg.household.total_macro_scale
    tgt = cfg.household.daily_macro_targets_per_person
    days = 7.0

    tgt_kcal = tgt.calories_kcal * scale * days
    tgt_p = tgt.protein_g * scale * days
    tgt_f = tgt.fat_g * scale * days
    tgt_c = tgt.carbs_g * scale * days

    available_ids = set(shortlist.allowed_ingredient_ids)

    def _pick(candidates: list[str]) -> list[str]:
        return [c for c in candidates if c in available_ids and c in nutrients]

    proteins = _pick([
        "chicken_breast_boneless_skinless_raw",
        "eggs_whole_raw",
        "ground_beef_lean_raw",
        "pork_tenderloin_raw",
        "greek_yogurt_plain_0pct",
        "tofu_firm",
        "chicken_drumstick_bone_in_raw",
    ])
    carbs = _pick([
        "white_rice_dry",
        "rolled_oats_dry",
        "pasta_dry",
        "potatoes_raw",
        "whole_wheat_bread",
        "milk_2pct",
        "chickpeas_canned_drained",
        "lentils_dry",
    ])
    produce = _pick([
        "bananas_raw",
        "apples_raw",
        "broccoli_raw",
        "carrots_raw",
        "bell_pepper_red_raw",
    ])
    fats = _pick([
        "olive_oil",
        "butter_salted",
        "cheddar_cheese",
        "mozzarella_cheese",
    ])

    # Fallback to shortlist categories if custom offers used other IDs
    if not proteins:
        proteins = [s.ingredient_id for s in shortlist.items if s.category_group == "protein" and s.ingredient_id in nutrients][:4]
    if not carbs:
        carbs = [s.ingredient_id for s in shortlist.items if s.category_group == "grain_staple" and s.ingredient_id in nutrients][:4]
    if not produce:
        produce = [s.ingredient_id for s in shortlist.items if s.category_group == "produce" and s.ingredient_id in nutrients][:4]
    if not fats:
        fats = [s.ingredient_id for s in shortlist.items if s.category_group == "dairy" and s.ingredient_id in nutrients][:2]

    # Allocate quantities in grams (edible raw/dry) and track macros
    edible_g: dict[str, float] = {}

    def _add_g(ing_id: str, g: float) -> None:
        if g > 0:
            edible_g[ing_id] = edible_g.get(ing_id, 0.0) + g

    def _totals() -> dict[str, float]:
        tot = {"kcal": 0.0, "protein": 0.0, "fat": 0.0, "carbs": 0.0}
        for ing_id, g in edible_g.items():
            nu = nutrients[ing_id]
            f = g / nu.basis_qty
            tot["kcal"] += nu.calories_kcal * f
            tot["protein"] += nu.protein_g * f
            tot["fat"] += nu.fat_g * f
            tot["carbs"] += nu.carbs_g * f
        return tot

    # 1. Baseline produce (~250g/person/day across available produce)
    if produce:
        prod_total_g = 250.0 * scale * days
        per_prod = prod_total_g / len(produce)
        for pid in produce:
            _add_g(pid, per_prod)

    # 2. Baseline dairy/fats (milk if present: ~250ml/person/day)
    if "milk_2pct" in available_ids and "milk_2pct" in nutrients:
        _add_g("milk_2pct", 250.0 * scale * days)

    # 3. Fill carbs first (so grain/legume protein is accounted for before sizing meat/eggs)
    carb_sources = [c for c in carbs if c != "milk_2pct"]
    cur = _totals()
    rem_c = max(0.0, tgt_c - cur["carbs"])
    if carb_sources and rem_c > 0:
        per_c_target = rem_c / min(len(carb_sources), 4)
        for cid in carb_sources[:4]:
            c_per_g = nutrients[cid].carbs_g / 100.0
            if c_per_g > 0:
                _add_g(cid, per_c_target / c_per_g)

    # 4. Fill remaining protein target using top protein staples
    cur = _totals()
    rem_p = max(0.0, tgt_p - cur["protein"])
    if proteins and rem_p > 0:
        per_p_target = rem_p / min(len(proteins), 4)
        for pid in proteins[:4]:
            p_per_g = nutrients[pid].protein_g / 100.0
            if p_per_g > 0:
                _add_g(pid, per_p_target / p_per_g)

    # 5. Fill remaining fat/calorie target using healthy fats/cheese
    cur = _totals()
    rem_f = max(0.0, tgt_f - cur["fat"])
    if fats and rem_f > 5.0:
        fat_pick = fats[0]
        f_per_g = nutrients[fat_pick].fat_g / 100.0
        if f_per_g > 0:
            _add_g(fat_pick, rem_f / f_per_g)

    # Convert edible_g -> as-purchased IngredientDemand matching shopping units
    demands: list[IngredientDemand] = []
    for ing_id, ed_g in sorted(edible_g.items()):
        nu = nutrients[ing_id]
        as_purch_g = ed_g / nu.edible_portion_factor
        if nu.grams_per_unit and ing_id in ("eggs_whole_raw", "english_cucumber_raw", "broccoli_raw"):
            demands.append(
                IngredientDemand(
                    ingredient_id=ing_id,
                    quantity=max(1.0, round(as_purch_g / nu.grams_per_unit, 1)),
                    unit="count",
                )
            )
        elif nu.grams_per_100ml and ing_id in ("milk_2pct", "olive_oil", "chickpeas_canned_drained"):
            demands.append(
                IngredientDemand(
                    ingredient_id=ing_id,
                    quantity=round(as_purch_g / (nu.grams_per_100ml / 100.0), 1),
                    unit="ml",
                )
            )
        else:
            demands.append(IngredientDemand(ingredient_id=ing_id, quantity=round(as_purch_g, 1), unit="g"))

    final_tot = _totals()
    avg_per_person = {
        "calories_kcal": round(final_tot["kcal"] / (scale * days), 1),
        "protein_g": round(final_tot["protein"] / (scale * days), 1),
        "fat_g": round(final_tot["fat"] / (scale * days), 1),
        "carbs_g": round(final_tot["carbs"] / (scale * days), 1),
    }
    return demands, avg_per_person


def cmd_shop(
    cfg: AppConfig,
    *,
    shopping_date: date,
    items: list[str] | None = None,
    use_fixture: bool = False,
    pull_first: bool = False,
    use_llm: bool = False,
    interactive: bool = False,
    output_md: Path | None = None,
) -> int:
    """Shop either from explicit user items OR from target macros (LLM or deterministic macro builder)."""
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    pantry = load_pantry(cfg.path_for("pantry_file"))
    db_path = cfg.path_for("demo_db_path") if use_fixture else cfg.path_for("db_path")

    if interactive and not items:
        print("Choose shopping mode:\n  [1] Enter grocery items you want\n  [2] Shop to hit daily macro targets")
        choice = input("Select 1 or 2 [2]: ").strip() or "2"
        if choice == "1":
            raw_line = input("Enter comma-separated items (e.g. 'poulet desosse 1.5kg, riz blanc 1kg, oeufs 12 un'): ").strip()
            items = [x.strip() for x in raw_line.split(",") if x.strip()]
        else:
            cal_s = input(f"Daily calories per person [{cfg.household.daily_macro_targets_per_person.calories_kcal:.0f}]: ").strip()
            pro_s = input(f"Daily protein g per person [{cfg.household.daily_macro_targets_per_person.protein_g:.0f}]: ").strip()
            fat_s = input(f"Daily fat g per person [{cfg.household.daily_macro_targets_per_person.fat_g:.0f}]: ").strip()
            carb_s = input(f"Daily carbs g per person [{cfg.household.daily_macro_targets_per_person.carbs_g:.0f}]: ").strip()
            if cal_s:
                cfg.household.daily_macro_targets_per_person.calories_kcal = float(cal_s)
            if pro_s:
                cfg.household.daily_macro_targets_per_person.protein_g = float(pro_s)
            if fat_s:
                cfg.household.daily_macro_targets_per_person.fat_g = float(fat_s)
            if carb_s:
                cfg.household.daily_macro_targets_per_person.carbs_g = float(carb_s)

    if items:
        demands = [parse_freeform_item_spec(spec, nutrients) for spec in items]
        with GroceryStorage(db_path) as st:
            offers, runs = _load_or_pull_offers(cfg, st, shopping_date, use_fixture=use_fixture, skip_pull=not pull_first)
        summary = optimize_checkout(demands, pantry.items, offers, nutrients, cfg, shopping_date)
        print(f"Custom Item Basket ({shopping_date}, {cfg.location.postal_code}, {'FIXTURE' if use_fixture else 'LIVE'}):")
        for d in demands:
            print(f"  - Demand: {d.ingredient_id} = {d.quantity:g} {d.unit}")
        _print_optimization_summary(summary)
        if output_md:
            shortlist = build_value_shortlist(offers, pantry.items, nutrients, cfg, shopping_date)
            md = render_weekly_markdown_report(
                shopping_date=shopping_date,
                mode_label="DEMO (OFFLINE FIXTURE)" if use_fixture else "LIVE",
                postal_code=cfg.location.postal_code,
                cfg=cfg,
                source_runs=runs,
                offers=offers,
                shortlist=shortlist,
                plan=None,
                verification=None,
                optimization=summary,
                llm_note="Custom user item list checkout optimization.",
            )
            atomic_write_text(output_md, md)
            print(f"Report written: {output_md}")
        return 0

    # Macro-driven shopping mode
    if use_llm:
        return cmd_weekly(
            cfg,
            shopping_date=shopping_date,
            use_fixture=use_fixture,
            skip_pull=not pull_first,
            no_llm=False,
            use_lock=True,
        )

    with GroceryStorage(db_path) as st:
        offers, runs = _load_or_pull_offers(cfg, st, shopping_date, use_fixture=use_fixture, skip_pull=not pull_first)
    demands, realized_avg = build_macro_driven_basket(offers, pantry.items, nutrients, cfg, shopping_date)
    summary = optimize_checkout(demands, pantry.items, offers, nutrients, cfg, shopping_date)
    tgt = cfg.household.daily_macro_targets_per_person
    print(f"Macro-Driven Basket ({shopping_date}, {cfg.location.postal_code}, {'FIXTURE' if use_fixture else 'LIVE'}):")
    print(
        f"  Target/person/day: {tgt.calories_kcal:.0f} kcal | P {tgt.protein_g:.0f}g | F {tgt.fat_g:.0f}g | C {tgt.carbs_g:.0f}g "
        f"(household scale x{cfg.household.total_macro_scale:.2f})"
    )
    print(
        f"  Realized/person/day: {realized_avg['calories_kcal']:.1f} kcal | P {realized_avg['protein_g']:.1f}g | "
        f"F {realized_avg['fat_g']:.1f}g | C {realized_avg['carbs_g']:.1f}g"
    )
    for d in demands:
        print(f"  - {d.ingredient_id}: {d.quantity:g} {d.unit}")
    _print_optimization_summary(summary)
    if output_md:
        shortlist = build_value_shortlist(offers, pantry.items, nutrients, cfg, shopping_date)
        md = render_weekly_markdown_report(
            shopping_date=shopping_date,
            mode_label="DEMO (OFFLINE FIXTURE)" if use_fixture else "LIVE",
            postal_code=cfg.location.postal_code,
            cfg=cfg,
            source_runs=runs,
            offers=offers,
            shortlist=shortlist,
            plan=None,
            verification=None,
            optimization=summary,
            llm_note=(
                f"Deterministic macro-driven basket (Target: {tgt.calories_kcal:.0f} kcal, "
                f"P {tgt.protein_g:.0f}g, F {tgt.fat_g:.0f}g, C {tgt.carbs_g:.0f}g -> "
                f"Realized: {realized_avg['calories_kcal']:.1f} kcal, P {realized_avg['protein_g']:.1f}g, "
                f"F {realized_avg['fat_g']:.1f}g, C {realized_avg['carbs_g']:.1f}g)."
            ),
        )
        atomic_write_text(output_md, md)
        print(f"Report written: {output_md}")
    return 0


def _print_optimization_summary(summary: OptimizationSummary) -> None:
    if summary.complete_single_store_ranked:
        print("Complete single-store rankings:")
        for idx, res in enumerate(summary.complete_single_store_ranked, start=1):
            print(f"  {idx}. {res.branch_name}: {format_cad(res.total_cents)} [{res.completeness_status}] (PMs={len(res.verified_price_matches)})")
    if summary.incomplete_single_store:
        print("Incomplete single-store subtotals:")
        for res in summary.incomplete_single_store[:5]:
            print(f"  - {res.branch_name}: {format_cad(res.total_cents)} missing={res.missing_items}")
    if summary.best_pair:
        bp = summary.best_pair
        sav = format_cad(bp.savings_vs_best_single_cents) if bp.savings_vs_best_single_cents is not None else "unknown"
        print(f"Best 2-store pair: {bp.branch_a.name} + {bp.branch_b.name}: {format_cad(bp.total_cents)} | savings={sav} | recommend_split={bp.recommend_split}")
