"""Self-hosted local web UI and JSON API for Grocery Saver."""

from __future__ import annotations

import asyncio
import json
import re
from datetime import date
from decimal import Decimal
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import yaml

from core.models import (
    AppConfig,
    PantryConfig,
    PantryItem,
    load_config,
    load_nutrients,
    load_pantry,
    thursday_snapshot_week,
)
from core.optimizer import optimize_checkout
from core.pipeline import (
    _load_or_pull_offers,
    build_macro_driven_basket,
    fetch_on_demand_flipp_for_demands,
    parse_freeform_item_spec,
)
from core.storage import GroceryStorage
from planner.meal_generator import (
    atomic_write_text,
    build_value_shortlist,
    load_plan_json_file,
    render_weekly_markdown_report,
    render_weekly_prompt,
    request_local_llm_plan,
    verify_and_price_plan,
)


UI_DIR = Path(__file__).resolve().parent


def _build_state_payload(cfg: AppConfig) -> dict[str, Any]:
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    pantry = load_pantry(cfg.path_for("pantry_file"))
    out_dir = cfg.path_for("output_dir")
    reports = []
    if out_dir.exists():
        reports = sorted(
            [p.name for p in out_dir.iterdir() if p.is_file() and p.suffix in (".md", ".txt")],
            reverse=True,
        )

    live_db = cfg.path_for("db_path")
    demo_db = cfg.path_for("demo_db_path")
    live_count = 0
    demo_count = 0
    latest_live_week = None
    latest_live_date = None
    if live_db.exists():
        with GroceryStorage(live_db) as st:
            live_count = st.count_observations()
            latest_live_week, latest_live_date = st.latest_snapshot_info()
    if demo_db.exists():
        with GroceryStorage(demo_db) as st:
            demo_count = st.count_observations()

    tgt = cfg.household.daily_macro_targets_per_person
    return {
        "location": {
            "postal_code": cfg.location.postal_code,
            "city": cfg.location.city,
            "province": cfg.location.province,
            "include_montreal": cfg.location.include_montreal,
        },
        "default_shopping_date": cfg.shopping_date().isoformat(),
        "household": {
            "size": cfg.household.size,
            "total_macro_scale": cfg.household.total_macro_scale,
            "cad_budget": float(cfg.household.cad_budget),
            "calories_kcal": tgt.calories_kcal,
            "protein_g": tgt.protein_g,
            "fat_g": tgt.fat_g,
            "carbs_g": tgt.carbs_g,
            "allergies": cfg.household.allergies,
            "dislikes": cfg.household.dislikes,
            "members": [m.model_dump() for m in cfg.household.effective_members],
        },
        "llm": {
            "base_url": cfg.llm.resolved_base_url(),
            "model": cfg.llm.resolved_model(),
            "has_api_key": bool(cfg.llm.resolved_api_key()),
        },
        "db_counts": {
            "live_observations": live_count,
            "demo_observations": demo_count,
            "latest_live_week": latest_live_week,
            "latest_live_date": latest_live_date.isoformat() if latest_live_date else None,
        },
        "pantry": [p.model_dump(mode="json") for p in pantry.items],
        "ingredients": [
            {
                "ingredient_id": k,
                "name_fr": v.cnf_description_fr,
                "name_en": v.cnf_description_en,
                "prep_state": v.prep_state,
            }
            for k, v in sorted(nutrients.items())
        ],
        "reports": reports,
    }


def dispatch_get(raw_path: str, cfg: AppConfig) -> tuple[int, str, bytes]:
    """Handle GET requests and return `(status_code, content_type, body_bytes)`."""
    path = raw_path.split("?", 1)[0]
    if path in ("/", "/index.html"):
        return int(HTTPStatus.OK), "text/html; charset=utf-8", (UI_DIR / "index.html").read_bytes()
    if path == "/api/state":
        body = json.dumps(_build_state_payload(cfg), ensure_ascii=False, default=str).encode("utf-8")
        return int(HTTPStatus.OK), "application/json; charset=utf-8", body
    if path.startswith("/api/reports/"):
        fname = unquote(path[len("/api/reports/") :])
        if not re.fullmatch(r"[A-Za-z0-9._-]+", fname):
            return int(HTTPStatus.BAD_REQUEST), "application/json; charset=utf-8", b'{"error":"Invalid filename"}'
        target = (cfg.path_for("output_dir") / fname).resolve()
        out_root = cfg.path_for("output_dir").resolve()
        if target.parent != out_root or not target.exists():
            return int(HTTPStatus.NOT_FOUND), "application/json; charset=utf-8", b'{"error":"Report not found"}'
        body = json.dumps({"filename": fname, "content": target.read_text(encoding="utf-8")}, ensure_ascii=False).encode("utf-8")
        return int(HTTPStatus.OK), "application/json; charset=utf-8", body
    return int(HTTPStatus.NOT_FOUND), "application/json; charset=utf-8", json.dumps({"error": f"Unknown path {path}"}).encode("utf-8")


def _best_available_deals(
    demands: list[Any],
    offers: list[Any],
    cfg: AppConfig,
    shopping_date: date,
) -> list[dict[str, Any]]:
    """Find best active verified-area deal per demanded item (supporting canonical, broad family, and freeform items)."""
    from core.optimizer import _canonical_banner, filter_eligible_offers_for_branch, offer_matches_demand

    has_flexible = any(getattr(d, "match_mode", "canonical") != "canonical" for d in demands)
    verified_branches = [
        b
        for b in cfg.enabled_branches()
        if cfg.is_branch_in_area(b)
        and (_canonical_banner(b.banner) != "costco" or cfg.household.has_costco_membership)
    ]
    seen_obs: set[str] = set()
    active: list[Any] = []
    for br in verified_branches:
        for o in filter_eligible_offers_for_branch(offers, br, cfg, shopping_date, allow_freeform=has_flexible):
            if o.observation_key not in seen_obs:
                seen_obs.add(o.observation_key)
                active.append(o)

    out: list[dict[str, Any]] = []
    for d in demands:
        mode = getattr(d, "match_mode", "canonical")
        matches = [
            o
            for o in active
            if offer_matches_demand(o, d)
            and not o.is_stale_baseline
            and (mode != "canonical" or (not o.review_required and o.normalized_cents_per_basis is not None))
        ]
        if not matches:
            matches = [
                o
                for o in active
                if offer_matches_demand(o, d)
                and (mode != "canonical" or (not o.review_required and o.normalized_cents_per_basis is not None))
            ]
        matches.sort(
            key=lambda o: (
                o.normalized_cents_per_basis if o.normalized_cents_per_basis is not None else (o.effective_price_cents or 10**9),
                o.effective_price_cents or 10**9,
            )
        )
        if matches:
            top = matches[0]
            out.append({
                "ingredient_id": d.ingredient_id,
                "display_label": getattr(d, "display_label", "") or d.ingredient_id,
                "match_mode": mode,
                "banner": top.banner,
                "raw_name": top.raw_name,
                "effective_price_cents": top.effective_price_cents,
                "normalized_cents_per_basis": top.normalized_cents_per_basis,
                "unit_basis": top.unit_basis,
                "is_estimate": bool(top.is_baseline_estimate or top.is_stale_baseline),
                "valid_to": top.valid_to.date().isoformat() if top.valid_to else "baseline",
            })
        else:
            out.append({
                "ingredient_id": d.ingredient_id,
                "display_label": getattr(d, "display_label", "") or d.ingredient_id,
                "match_mode": mode,
                "banner": None,
                "raw_name": "No active flyer offer for this date",
                "effective_price_cents": None,
                "normalized_cents_per_basis": None,
                "unit_basis": "",
                "is_estimate": False,
                "valid_to": "",
            })
    return out


def dispatch_post(raw_path: str, body: dict[str, Any], cfg: AppConfig) -> tuple[int, dict[str, Any]]:
    """Handle POST API requests and return `(status_code, json_dict)`."""
    path = raw_path.split("?", 1)[0]
    if body.get("include_montreal") is not None:
        cfg = cfg.model_copy(
            update={"location": cfg.location.model_copy(update={"include_montreal": bool(body["include_montreal"])})}
        )
    use_fixture = bool(body.get("use_fixture", True))
    pull_first = bool(body.get("pull_first", False))
    s_date = cfg.shopping_date(body.get("shopping_date") or None)
    nutrients = load_nutrients(cfg.path_for("nutrients_file"))
    pantry = load_pantry(cfg.path_for("pantry_file"))
    db_path = cfg.path_for("demo_db_path") if use_fixture else cfg.path_for("db_path")

    if path == "/api/pull":
        with GroceryStorage(db_path) as st:
            offers, runs = _load_or_pull_offers(cfg, st, s_date, use_fixture=use_fixture, skip_pull=False)
            total_obs = st.count_observations(thursday_snapshot_week(s_date))
        return int(HTTPStatus.OK), {
            "shopping_date": s_date.isoformat(),
            "mode": "fixture" if use_fixture else "live",
            "total_observations": total_obs,
            "offers_count": len(offers),
            "source_runs": [r.model_dump(mode="json") for r in runs],
        }

    if path == "/api/shop/items":
        raw_items = body.get("items") or []
        if isinstance(raw_items, str):
            raw_items = [x.strip() for x in raw_items.split(",") if x.strip()]
        if not raw_items:
            return int(HTTPStatus.BAD_REQUEST), {"error": "Provide at least one grocery item."}
        demands = [parse_freeform_item_spec(str(x), nutrients) for x in raw_items]
        live_fetched_terms: list[str] = []
        with GroceryStorage(db_path) as st:
            offers, runs = _load_or_pull_offers(cfg, st, s_date, use_fixture=use_fixture, skip_pull=not pull_first)
            if not use_fixture:
                offers, live_fetched_terms = fetch_on_demand_flipp_for_demands(cfg, st, demands, offers, s_date)
        summary = optimize_checkout(demands, pantry.items, offers, nutrients, cfg, s_date)
        best_deals = _best_available_deals(demands, offers, cfg, s_date)
        active_count = sum(1 for b in best_deals if b["banner"] is not None)
        notice = ""
        if not use_fixture and active_count == 0 and offers:
            notice = f"0 live offers are valid on {s_date.isoformat()} (current flyers in DB may be from an earlier week — click 'Sync Live' or check your Shopping Date)."
        return int(HTTPStatus.OK), {
            "mode": "fixture" if use_fixture else "live",
            "notice": notice,
            "live_fetched_terms": live_fetched_terms,
            "demands": [d.model_dump(mode="json") for d in demands],
            "best_available_by_item": best_deals,
            "source_runs": [r.model_dump(mode="json") for r in runs],
            "optimization": summary.model_dump(mode="json"),
        }

    if path == "/api/shop/macros":
        if body.get("calories_kcal") is not None:
            cfg.household.daily_macro_targets_per_person.calories_kcal = float(body["calories_kcal"])
        if body.get("protein_g") is not None:
            cfg.household.daily_macro_targets_per_person.protein_g = float(body["protein_g"])
        if body.get("fat_g") is not None:
            cfg.household.daily_macro_targets_per_person.fat_g = float(body["fat_g"])
        if body.get("carbs_g") is not None:
            cfg.household.daily_macro_targets_per_person.carbs_g = float(body["carbs_g"])
        if body.get("cad_budget") is not None:
            cfg.household.cad_budget = Decimal(str(body["cad_budget"]))
        use_llm = bool(body.get("use_llm", False))

        with GroceryStorage(db_path) as st:
            offers, runs = _load_or_pull_offers(cfg, st, s_date, use_fixture=use_fixture, skip_pull=not pull_first)
            shortlist = build_value_shortlist(offers, pantry.items, nutrients, cfg, s_date, storage=st)
            prompt_text = render_weekly_prompt(shortlist, cfg, s_date)
            atomic_write_text(cfg.path_for("output_dir") / "weekly_prompt.txt", prompt_text)

            plan = None
            ver = None
            llm_note = ""
            if use_llm:
                plan, ver, llm_err = asyncio.run(
                    request_local_llm_plan(
                        prompt_text,
                        cfg,
                        shortlist=shortlist,
                        offers=offers,
                        pantry_items=pantry.items,
                        nutrients=nutrients,
                        shopping_date=s_date,
                    )
                )
                if llm_err:
                    llm_note = f"LLM fallback to deterministic basket: {llm_err}"
                else:
                    llm_note = f"Generated via {cfg.llm.resolved_base_url()} ({cfg.llm.resolved_model()})"

            if ver is not None and ver.optimization is not None and plan is not None:
                opt = ver.optimization
                realized_avg = (
                    ver.avg_daily_per_person.model_dump(mode="json") if ver.avg_daily_per_person else {}
                )
                demands = ver.weekly_demands
            else:
                demands, realized_avg = build_macro_driven_basket(offers, pantry.items, nutrients, cfg, s_date)
                opt = optimize_checkout(demands, pantry.items, offers, nutrients, cfg, s_date)
                if not llm_note:
                    llm_note = "Deterministic macro-driven basket (no LLM)."

            md = render_weekly_markdown_report(
                shopping_date=s_date,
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
            rep_name = f"weekly_plan_{s_date.isoformat()}.md"
            atomic_write_text(cfg.path_for("output_dir") / rep_name, md)

        return int(HTTPStatus.OK), {
            "mode": "fixture" if use_fixture else "live",
            "llm_note": llm_note,
            "realized_avg": realized_avg,
            "demands": [d.model_dump(mode="json") for d in demands],
            "plan": plan.model_dump(mode="json") if plan else None,
            "verification": ver.model_dump(mode="json") if ver else None,
            "optimization": opt.model_dump(mode="json"),
            "source_runs": [r.model_dump(mode="json") for r in runs],
            "report_filename": rep_name,
        }

    if path == "/api/demo":
        demo_date = date(2026, 12, 10)
        demo_plan_path = cfg.path_for("fixtures_dir") / "demo_model_response.json"
        plan = load_plan_json_file(demo_plan_path)
        with GroceryStorage(cfg.path_for("demo_db_path")) as st:
            offers, runs = _load_or_pull_offers(cfg, st, demo_date, use_fixture=True, skip_pull=False)
            shortlist = build_value_shortlist(offers, pantry.items, nutrients, cfg, demo_date, storage=st)
            ver = verify_and_price_plan(
                plan,
                shortlist=shortlist,
                offers=offers,
                pantry_items=pantry.items,
                nutrients=nutrients,
                cfg=cfg,
                shopping_date=demo_date,
            )
            opt = ver.optimization or optimize_checkout([], pantry.items, offers, nutrients, cfg, demo_date)
            md = render_weekly_markdown_report(
                shopping_date=demo_date,
                mode_label="DEMO (OFFLINE FIXTURE)",
                postal_code=cfg.location.postal_code,
                cfg=cfg,
                source_runs=runs,
                offers=offers,
                shortlist=shortlist,
                plan=plan,
                verification=ver,
                optimization=opt,
                storage=st,
                llm_note="Offline demo model response (demo_model_response.json).",
            )
            rep_name = f"weekly_plan_{demo_date.isoformat()}.md"
            atomic_write_text(cfg.path_for("output_dir") / rep_name, md)
        return int(HTTPStatus.OK), {
            "mode": "demo",
            "llm_note": "Offline demo model response",
            "realized_avg": ver.avg_daily_per_person.model_dump(mode="json") if ver.avg_daily_per_person else {},
            "demands": [d.model_dump(mode="json") for d in ver.weekly_demands],
            "plan": plan.model_dump(mode="json"),
            "verification": ver.model_dump(mode="json"),
            "optimization": opt.model_dump(mode="json"),
            "source_runs": [r.model_dump(mode="json") for r in runs],
            "report_filename": rep_name,
        }

    if path == "/api/pantry":
        items_raw = body.get("items")
        if not isinstance(items_raw, list):
            return int(HTTPStatus.BAD_REQUEST), {"error": "Expected 'items' list"}
        validated = PantryConfig(items=[PantryItem.model_validate(it) for it in items_raw])
        pantry_path = cfg.path_for("pantry_file")
        atomic_write_text(
            pantry_path,
            yaml.safe_dump(validated.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
        )
        return int(HTTPStatus.OK), {
            "saved": len(validated.items),
            "pantry": [p.model_dump(mode="json") for p in validated.items],
        }

    return int(HTTPStatus.NOT_FOUND), {"error": f"Unknown endpoint {path}"}


def make_handler(config_path: str | Path | None = None) -> type[BaseHTTPRequestHandler]:
    class GroceryUiHandler(BaseHTTPRequestHandler):
        server_version = "GrocerySaverUI/0.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            try:
                cfg = load_config(config_path)
                status, ctype, body = dispatch_get(self.path, cfg)
                self._send_bytes(status, ctype, body)
            except Exception as exc:
                self._send_bytes(
                    int(HTTPStatus.INTERNAL_SERVER_ERROR),
                    "application/json; charset=utf-8",
                    json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode("utf-8"),
                )

        def do_POST(self) -> None:
            try:
                cfg = load_config(config_path)
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                status, data = dispatch_post(self.path, payload, cfg)
                self._send_bytes(
                    status,
                    "application/json; charset=utf-8",
                    json.dumps(data, ensure_ascii=False, default=str).encode("utf-8"),
                )
            except Exception as exc:
                self._send_bytes(
                    int(HTTPStatus.BAD_REQUEST),
                    "application/json; charset=utf-8",
                    json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode("utf-8"),
                )

    return GroceryUiHandler


def run_ui_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    config_path: str | Path | None = None,
) -> None:
    """Start the local Grocery Saver web UI HTTP server."""
    handler_cls = make_handler(config_path)
    server = ThreadingHTTPServer((host, port), handler_cls)
    print(f"Grocery Saver UI listening on http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down UI server.")
    finally:
        server.server_close()
