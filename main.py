"""Grocery Saver CLI entry point (cron-safe paths and job locking)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from core.models import PROJECT_ROOT, load_config, resolve_project_path
from core.pipeline import (
    JobLockError,
    check_toronto_hour_guard,
    cmd_demo,
    cmd_export_prompt,
    cmd_import_plan,
    cmd_price_basket,
    cmd_pull,
    cmd_setup,
    cmd_shop,
    cmd_weekly,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grocery-saver",
        description="Self-hosted grocery price comparison & weekly meal planner for Laval, QC (H7X).",
    )
    parser.add_argument("--config", default=None, help="Path to config.yaml (defaults to project root config.yaml)")
    parser.add_argument("--shopping-date", default=None, help="Override planned shopping date (YYYY-MM-DD)")
    parser.add_argument(
        "--require-toronto-hour",
        type=int,
        default=None,
        help="Cron DST helper: exit cleanly (0) if current America/Toronto hour != value",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="Initialize DuckDB schema and validate config/nutrients/pantry files")

    p_pull = sub.add_parser("pull", help="Pull Laval (H7X) flyers, independent specials, and baselines into DuckDB")
    p_pull.add_argument("--fixture", action="store_true", help="Use offline fixtures instead of live HTTP requests")

    p_price = sub.add_parser("price-basket", help="Price a fixed basket without calling the LLM")
    p_price.add_argument("--basket", default=None, help="Path to fixed basket YAML (defaults to fixtures_dir/fixed_basket.yaml)")
    p_price.add_argument("--fixture", action="store_true", help="Use offline fixture snapshot")
    p_price.add_argument("--pull", action="store_true", help="Pull fresh data before pricing")
    p_price.add_argument("--output", default=None, help="Optional Markdown report path")

    p_exp = sub.add_parser("export-prompt", help="Export shortlist and schema to output/weekly_prompt.txt")
    p_exp.add_argument("--fixture", action="store_true", help="Use offline fixture snapshot")
    p_exp.add_argument("--pull", action="store_true", help="Pull fresh data before exporting")

    p_imp = sub.add_parser("import-plan", help="Validate and price a pasted JSON meal plan file")
    p_imp.add_argument("--plan-file", required=True, help="Path to JSON model response")
    p_imp.add_argument("--fixture", action="store_true", help="Use offline fixture snapshot")
    p_imp.add_argument("--pull", action="store_true", help="Pull fresh data before importing")

    p_wk = sub.add_parser("weekly", help="Run weekly pull, prompt export, local LLM planning, and checkout report")
    p_wk.add_argument("--fixture", action="store_true", help="Use offline fixture snapshot")
    p_wk.add_argument("--skip-pull", action="store_true", help="Reuse cached snapshot in DuckDB")
    p_wk.add_argument("--no-llm", action="store_true", help="Skip LLM call and export prompt + price report only")
    p_wk.add_argument("--plan-file", default=None, help="Optional JSON plan file instead of calling LLM")
    p_wk.add_argument("--no-lock", action="store_true", help="Disable flock job lock")

    sub.add_parser("demo", help="Run full network-free offline demonstration using fixture snapshot & example plan")

    p_shop = sub.add_parser("shop", help="Shop from custom items OR target daily macros (no LLM required)")
    p_shop.add_argument("--items", default=None, help="Comma-separated items (e.g. 'poulet desosse 1.5kg, riz blanc 1kg, oeufs 12 un')")
    p_shop.add_argument("--item", action="append", default=[], help="Repeatable single item spec")
    p_shop.add_argument("--calories", type=float, default=None, help="Override daily kcal per person")
    p_shop.add_argument("--protein", type=float, default=None, help="Override daily protein (g) per person")
    p_shop.add_argument("--fat", type=float, default=None, help="Override daily fat (g) per person")
    p_shop.add_argument("--carbs", type=float, default=None, help="Override daily carbs (g) per person")
    p_shop.add_argument("--budget", type=str, default=None, help="Override weekly CAD budget (e.g. 150.00)")
    p_shop.add_argument("--fixture", action="store_true", help="Use offline fixture snapshot")
    p_shop.add_argument("--pull", action="store_true", help="Pull fresh data before shopping")
    p_shop.add_argument("--use-llm", action="store_true", help="Use local LLM meal planner for macro mode")
    p_shop.add_argument("--interactive", action="store_true", help="Prompt interactively for items or macros")
    p_shop.add_argument("--output", default=None, help="Optional Markdown report path")

    p_ui = sub.add_parser("ui", help="Launch lightweight local web UI (default http://127.0.0.1:8765)")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 only on trusted LAN/Tailscale)")
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (default 8765)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if not check_toronto_hour_guard(args.require_toronto_hour, cfg.location.timezone):
        print(
            f"Skipping run: current {cfg.location.timezone} hour does not match --require-toronto-hour={args.require_toronto_hour}."
        )
        return 0

    s_date = cfg.shopping_date(args.shopping_date)

    try:
        if args.command == "setup":
            return cmd_setup(cfg)
        if args.command == "pull":
            return cmd_pull(cfg, shopping_date=s_date, use_fixture=args.fixture)
        if args.command == "price-basket":
            basket_p = (
                resolve_project_path(args.basket, cfg.base_dir)
                if args.basket
                else cfg.path_for("fixtures_dir") / "fixed_basket.yaml"
            )
            out_p = resolve_project_path(args.output, cfg.base_dir) if args.output else None
            return cmd_price_basket(
                cfg,
                basket_path=basket_p,
                shopping_date=s_date,
                use_fixture=args.fixture,
                skip_pull=not args.pull,
                output_md=out_p,
            )
        if args.command == "export-prompt":
            cmd_export_prompt(cfg, shopping_date=s_date, use_fixture=args.fixture, skip_pull=not args.pull)
            return 0
        if args.command == "import-plan":
            plan_p = resolve_project_path(args.plan_file, cfg.base_dir)
            return cmd_import_plan(
                cfg,
                plan_file=plan_p,
                shopping_date=s_date,
                use_fixture=args.fixture,
                skip_pull=not args.pull,
            )
        if args.command == "weekly":
            plan_p = resolve_project_path(args.plan_file, cfg.base_dir) if args.plan_file else None
            return cmd_weekly(
                cfg,
                shopping_date=s_date,
                use_fixture=args.fixture,
                skip_pull=args.skip_pull,
                no_llm=args.no_llm,
                plan_file=plan_p,
                use_lock=not args.no_lock,
            )
        if args.command == "demo":
            return cmd_demo(cfg, shopping_date=args.shopping_date and s_date or None)
        if args.command == "shop":
            from decimal import Decimal

            if args.calories is not None:
                cfg.household.daily_macro_targets_per_person.calories_kcal = args.calories
            if args.protein is not None:
                cfg.household.daily_macro_targets_per_person.protein_g = args.protein
            if args.fat is not None:
                cfg.household.daily_macro_targets_per_person.fat_g = args.fat
            if args.carbs is not None:
                cfg.household.daily_macro_targets_per_person.carbs_g = args.carbs
            if args.budget is not None:
                cfg.household.cad_budget = Decimal(args.budget)
            item_list = list(args.item or [])
            if args.items:
                item_list.extend([x.strip() for x in args.items.split(",") if x.strip()])
            out_p = resolve_project_path(args.output, cfg.base_dir) if args.output else None
            return cmd_shop(
                cfg,
                shopping_date=s_date,
                items=item_list or None,
                use_fixture=args.fixture,
                pull_first=args.pull,
                use_llm=args.use_llm,
                interactive=args.interactive,
                output_md=out_p,
            )
        if args.command == "ui":
            from ui.server import run_ui_server

            run_ui_server(host=args.host, port=args.port, config_path=args.config)
            return 0
    except JobLockError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
