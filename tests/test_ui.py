"""Regression tests for the lightweight local web UI dispatchers and endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from core.models import load_config
from ui.server import dispatch_get, dispatch_post


def test_ui_endpoints_end_to_end(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg_data = yaml.safe_load((repo_root / "config.yaml").read_text(encoding="utf-8"))
    pantry_copy = tmp_path / "pantry.yaml"
    pantry_copy.write_text((repo_root / "data" / "pantry.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg_data["paths"] = {
        "db_path": str(tmp_path / "state" / "live.duckdb"),
        "demo_db_path": str(tmp_path / "state" / "demo.duckdb"),
        "lock_path": str(tmp_path / "state" / "run.lock"),
        "output_dir": str(tmp_path / "output"),
        "pantry_file": str(pantry_copy),
        "baselines_file": str(repo_root / "data" / "fruiterie_baselines.csv"),
        "nutrients_file": str(repo_root / "data" / "nutrients.csv"),
        "fixtures_dir": str(repo_root / "data" / "fixtures"),
    }
    tmp_cfg = tmp_path / "config.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")
    cfg = load_config(tmp_cfg)

    # 1. HTML page serves cleanly
    status, ctype, html_bytes = dispatch_get("/", cfg)
    assert status == 200
    assert "text/html" in ctype
    assert "Grocery Saver" in html_bytes.decode("utf-8")

    # 2. State endpoint returns Laval H7X config without leaking secrets
    status, _, state_bytes = dispatch_get("/api/state", cfg)
    assert status == 200
    state = json.loads(state_bytes.decode("utf-8"))
    assert state["location"]["postal_code"] == "H7X 4C9"
    assert "api_key" not in state["llm"]

    # 3. Demo endpoint generates report and returns optimization
    status, demo_res = dispatch_post("/api/demo", {}, cfg)
    assert status == 200
    assert demo_res["optimization"]["best_single_store"]["total_cents"] > 0
    rep_name = demo_res["report_filename"]

    # 4. Report preview endpoint reads the generated markdown file & rejects traversal
    status, _, rep_bytes = dispatch_get(f"/api/reports/{rep_name}", cfg)
    assert status == 200
    assert "DEMO (OFFLINE FIXTURE)" in json.loads(rep_bytes.decode("utf-8"))["content"]

    bad_status, _, _ = dispatch_get("/api/reports/../../config.yaml", cfg)
    assert bad_status == 400

    # 5. Shop by custom items endpoint
    status, items_res = dispatch_post(
        "/api/shop/items",
        {
            "items": ["poitrine de poulet desossee 1.5kg", "oeufs 12 un", "lait 2L"],
            "use_fixture": True,
            "shopping_date": "2026-12-10",
        },
        cfg,
    )
    assert status == 200
    assert len(items_res["demands"]) == 3
    assert items_res["optimization"]["best_single_store"] is not None

    # 6. Shop by macros endpoint (no LLM)
    status, macros_res = dispatch_post(
        "/api/shop/macros",
        {
            "calories_kcal": 2200,
            "protein_g": 140,
            "fat_g": 70,
            "carbs_g": 240,
            "use_fixture": True,
            "use_llm": False,
            "shopping_date": "2026-12-10",
        },
        cfg,
    )
    assert status == 200
    assert macros_res["realized_avg"]["protein_g"] > 120
    assert macros_res["optimization"]["best_single_store"] is not None

    # 7. Pantry save endpoint
    status, pantry_res = dispatch_post(
        "/api/pantry",
        {"items": [{"ingredient_id": "olive_oil", "name": "Olive oil", "quantity": 500, "unit": "ml", "usable": True}]},
        cfg,
    )
    assert status == 200
    assert pantry_res["saved"] == 1
