"""Regression tests for meal-plan validation, raw-vs-cooked macros, LLM fallback/revisions, cron locks, and CLI."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import pytest

import main as cli_main
from core.models import AppConfig, BranchConfig, PantryItem, load_config, load_nutrients, load_pantry
from core.pipeline import JobLockError, acquire_job_lock, run_fixture_pull
from planner.meal_generator import (
    ShortlistBundle,
    ShortlistItem,
    WeeklyMealPlan,
    atomic_write_text,
    build_value_shortlist,
    request_local_llm_plan,
    verify_and_price_plan,
)


FIXTURES = Path(__file__).resolve().parent.parent / "data" / "fixtures"
NUTRIENTS = load_nutrients(Path(__file__).resolve().parent.parent / "data" / "nutrients.csv")
S_DATE = date(2026, 12, 10)


def test_raw_vs_cooked_yield_consistency_and_leftover_no_double_buy() -> None:
    cfg = load_config()
    offers, _ = run_fixture_pull(cfg, S_DATE)
    pantry = load_pantry(cfg.path_for("pantry_file")).items
    shortlist = build_value_shortlist(offers, pantry, NUTRIENTS, cfg, S_DATE)

    demo_raw = json.loads((FIXTURES / "demo_model_response.json").read_text(encoding="utf-8"))
    plan_raw = WeeklyMealPlan.model_validate(demo_raw)
    ver_raw = verify_and_price_plan(
        plan_raw, shortlist=shortlist, offers=offers, pantry_items=pantry, nutrients=NUTRIENTS, cfg=cfg, shopping_date=S_DATE
    )
    assert ver_raw.valid_schema_and_rules is True
    assert ver_raw.unresolved_constraints == []

    # Expressing white_rice_dry as 300g cooked (= 100g dry, yield=3.0) produces identical demand & macros!
    demo_cooked = json.loads(json.dumps(demo_raw))
    # In rec_poulet_riz_brocoli: 650g dry rice -> 650 * 3.0 = 1950g cooked
    demo_cooked["recipes"][0]["ingredients"][1] = {
        "ingredient_id": "white_rice_dry",
        "quantity": 1950.0,
        "unit": "g",
        "weight_basis": "cooked",
    }
    plan_cooked = WeeklyMealPlan.model_validate(demo_cooked)
    ver_cooked = verify_and_price_plan(
        plan_cooked, shortlist=shortlist, offers=offers, pantry_items=pantry, nutrients=NUTRIENTS, cfg=cfg, shopping_date=S_DATE
    )
    assert ver_cooked.avg_daily_per_person is not None and ver_raw.avg_daily_per_person is not None
    assert ver_cooked.avg_daily_per_person.carbs_g == pytest.approx(ver_raw.avg_daily_per_person.carbs_g, abs=0.1)
    rice_dem_raw = sum(d.quantity for d in ver_raw.weekly_demands if d.ingredient_id == "white_rice_dry")
    rice_dem_cooked = sum(d.quantity for d in ver_cooked.weekly_demands if d.ingredient_id == "white_rice_dry")
    assert rice_dem_cooked == pytest.approx(rice_dem_raw, abs=0.1)

    # Exceeding servings_produced (consuming 10 portions of an 8-serving recipe) must fail rules
    bad_portions = json.loads(json.dumps(demo_raw))
    bad_portions["schedule"][0]["lunch"]["portions_consumed"] = 4.0  # total 10 > 8
    ver_bad_p = verify_and_price_plan(
        WeeklyMealPlan.model_validate(bad_portions),
        shortlist=shortlist,
        offers=offers,
        pantry_items=pantry,
        nutrients=NUTRIENTS,
        cfg=cfg,
        shopping_date=S_DATE,
    )
    assert ver_bad_p.valid_schema_and_rules is False
    assert any("exceeding servings_produced" in e for e in ver_bad_p.errors)

    # Disallowed allergen (peanuts) must fail rules
    bad_allergy = json.loads(json.dumps(demo_raw))
    bad_allergy["recipes"][0]["ingredients"].append(
        {"ingredient_id": "peanut_butter", "quantity": 50, "unit": "g", "weight_basis": "as_purchased"}
    )
    ver_bad_a = verify_and_price_plan(
        WeeklyMealPlan.model_validate(bad_allergy),
        shortlist=shortlist,
        offers=offers,
        pantry_items=pantry,
        nutrients=NUTRIENTS,
        cfg=cfg,
        shopping_date=S_DATE,
    )
    assert ver_bad_a.valid_schema_and_rules is False
    assert any("allergy" in e for e in ver_bad_a.errors)


def test_llm_timeout_and_bounded_revision_recovery() -> None:
    cfg = load_config()
    offers, _ = run_fixture_pull(cfg, S_DATE)
    pantry = load_pantry(cfg.path_for("pantry_file")).items
    shortlist = build_value_shortlist(offers, pantry, NUTRIENTS, cfg, S_DATE)
    valid_json_text = (FIXTURES / "demo_model_response.json").read_text(encoding="utf-8")

    # 1. Timeout error handled cleanly without crashing
    def timeout_handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout", request=req)

    p_fail, v_fail, err_fail = asyncio.run(
        request_local_llm_plan(
            "prompt",
            cfg,
            shortlist=shortlist,
            offers=offers,
            pantry_items=pantry,
            nutrients=NUTRIENTS,
            shopping_date=S_DATE,
            transport=httpx.MockTransport(timeout_handler),
        )
    )
    assert p_fail is None
    assert "Local LLM error" in err_fail

    # 2. Invalid JSON on attempt 1 -> fixed JSON on attempt 2 via bounded revision
    attempt = 0

    def revise_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        content = "{not valid json" if attempt == 1 else valid_json_text
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    p_ok, v_ok, err_ok = asyncio.run(
        request_local_llm_plan(
            "prompt",
            cfg,
            shortlist=shortlist,
            offers=offers,
            pantry_items=pantry,
            nutrients=NUTRIENTS,
            shopping_date=S_DATE,
            transport=httpx.MockTransport(revise_handler),
        )
    )
    assert err_ok == ""
    assert p_ok is not None and v_ok is not None
    assert attempt == 2


def test_cli_end_to_end_demo_import_and_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolated config copy in tmp_path so test writes never touch workspace state/output
    cfg_text = (Path(__file__).resolve().parent.parent / "config.yaml").read_text(encoding="utf-8")
    tmp_cfg = tmp_path / "config.yaml"
    tmp_cfg.write_text(cfg_text, encoding="utf-8")
    # Point paths to repo data + tmp output/state
    repo_root = Path(__file__).resolve().parent.parent
    import yaml

    data = yaml.safe_load(tmp_cfg.read_text(encoding="utf-8"))
    data["paths"] = {
        "db_path": str(tmp_path / "state" / "live.duckdb"),
        "demo_db_path": str(tmp_path / "state" / "demo.duckdb"),
        "lock_path": str(tmp_path / "state" / "run.lock"),
        "output_dir": str(tmp_path / "output"),
        "pantry_file": str(repo_root / "data" / "pantry.yaml"),
        "baselines_file": str(repo_root / "data" / "fruiterie_baselines.csv"),
        "nutrients_file": str(repo_root / "data" / "nutrients.csv"),
        "fixtures_dir": str(repo_root / "data" / "fixtures"),
    }
    tmp_cfg.write_text(yaml.safe_dump(data), encoding="utf-8")

    assert cli_main.main(["--config", str(tmp_cfg), "setup"]) == 0
    assert cli_main.main(["--config", str(tmp_cfg), "demo"]) == 0
    assert (tmp_path / "output" / "weekly_prompt.txt").exists()
    assert (tmp_path / "output" / "weekly_plan_2026-12-10.md").exists()

    # Offline prompt export + import-plan + price-basket + LLM failure fallback (--no-llm / unreachable port)
    assert cli_main.main(["--config", str(tmp_cfg), "--shopping-date", "2026-12-10", "export-prompt", "--fixture", "--pull"]) == 0
    assert cli_main.main(["--config", str(tmp_cfg), "--shopping-date", "2026-12-10", "import-plan", "--fixture", "--plan-file", str(FIXTURES / "demo_model_response.json")]) == 0
    assert cli_main.main(["--config", str(tmp_cfg), "--shopping-date", "2026-12-10", "price-basket", "--fixture", "--basket", str(FIXTURES / "fixed_basket.yaml")]) == 0

    # Unreachable LLM endpoint in `weekly --fixture` still leaves prompt & report usable
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:19/v1")
    assert cli_main.main(["--config", str(tmp_cfg), "--shopping-date", "2026-12-10", "weekly", "--fixture"]) == 0

    # Lock prevents overlapping runs
    lock_file = tmp_path / "state" / "overlap.lock"
    with acquire_job_lock(lock_file):
        with pytest.raises(JobLockError):
            with acquire_job_lock(lock_file):
                pass

    # Atomic write
    target = atomic_write_text(tmp_path / "output" / "atomic.txt", "hello")
    assert target.read_text(encoding="utf-8") == "hello"

    # Cron path resolution works from arbitrary CWD (e.g. /tmp)
    monkeypatch.chdir("/tmp")
    assert cli_main.main(["--config", str(tmp_cfg), "--shopping-date", "2026-12-10", "price-basket", "--fixture"]) == 0


def test_per_person_scaling_multipliers_and_max_revisions_cap() -> None:
    from core.models import HouseholdMember
    from core.pipeline import check_toronto_hour_guard

    cfg = load_config()
    cfg.household.members = [
        HouseholdMember(name="Adult A", scale_multiplier=1.4),
        HouseholdMember(name="Adult B", scale_multiplier=1.2),
    ]
    assert cfg.household.total_macro_scale == pytest.approx(2.6)

    offers, _ = run_fixture_pull(cfg, S_DATE)
    pantry = load_pantry(cfg.path_for("pantry_file")).items
    shortlist = build_value_shortlist(offers, pantry, NUTRIENTS, cfg, S_DATE)
    demo_raw = json.loads((FIXTURES / "demo_model_response.json").read_text(encoding="utf-8"))
    plan = WeeklyMealPlan.model_validate(demo_raw)

    # With scale 2.6 instead of 2.0, same total food per-person average drops ~23% -> flagged outside tolerance!
    ver = verify_and_price_plan(
        plan, shortlist=shortlist, offers=offers, pantry_items=pantry, nutrients=NUTRIENTS, cfg=cfg, shopping_date=S_DATE
    )
    assert any("calories_kcal" in u for u in ver.unresolved_constraints)

    # Mock LLM failing budget every time stops cleanly after 1 initial + 2 revisions = 3 calls
    cfg.household.members = [
        HouseholdMember(name="M1", scale_multiplier=1.15),
        HouseholdMember(name="M2", scale_multiplier=0.85),
    ]
    cfg.household.cad_budget = 50  # impossibly low $50 budget -> triggers bounded 2 revisions
    calls = 0

    def over_budget_handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(demo_raw)}}]})

    p_out, v_out, err_out = asyncio.run(
        request_local_llm_plan(
            "prompt",
            cfg,
            shortlist=shortlist,
            offers=offers,
            pantry_items=pantry,
            nutrients=NUTRIENTS,
            shopping_date=S_DATE,
            transport=httpx.MockTransport(over_budget_handler),
        )
    )
    assert calls == 3  # initial + 2 bounded revisions
    assert p_out is not None and v_out is not None
    assert "exceeds weekly budget" in err_out
    assert check_toronto_hour_guard(None) is True


def test_shop_custom_items_and_macro_driven_basket(tmp_path: Path) -> None:
    from core.pipeline import build_macro_driven_basket, parse_freeform_item_spec

    d1 = parse_freeform_item_spec("poitrine de poulet desossee 1.5kg", NUTRIENTS)
    assert d1.ingredient_id == "chicken_breast_boneless_skinless_raw"
    assert d1.quantity == pytest.approx(1500.0)
    assert d1.unit == "g"

    d2 = parse_freeform_item_spec("eggs_whole_raw:12 un", NUTRIENTS)
    assert d2.ingredient_id == "eggs_whole_raw"
    assert d2.quantity == pytest.approx(12.0)
    assert d2.unit == "count"

    cfg = load_config()
    offers, _ = run_fixture_pull(cfg, S_DATE)
    pantry = load_pantry(cfg.path_for("pantry_file")).items
    demands, avg = build_macro_driven_basket(offers, pantry, NUTRIENTS, cfg, S_DATE)
    assert len(demands) >= 8
    assert avg["protein_g"] == pytest.approx(cfg.household.daily_macro_targets_per_person.protein_g, rel=0.12)
    assert avg["carbs_g"] == pytest.approx(cfg.household.daily_macro_targets_per_person.carbs_g, rel=0.12)
    assert avg["fat_g"] == pytest.approx(cfg.household.daily_macro_targets_per_person.fat_g, rel=0.15)


