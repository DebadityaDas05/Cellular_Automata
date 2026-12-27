"""Build compact, offline searchable database + visual spacetime explorer for ALL 88x87 = 7,656 directed pairs.

Outputs under results/mode2/explorer/:
  1. ca_database.sqlite       — Indexed SQLite DB (all Mode 1, Mode 2 single, Mode 2 uniform, baselines, async tables).
  2. sheets/m1_base_<A>.png   — 88 compact lossless PNG sprite sheets covering ALL 7,656 directed pairs (Mode 2 m=1).
                                Each tile is (width=128, height=128) RGB-indexed: Pure/Mixed/Diff overlaid cleanly!
                                (Black=both 1, White=both 0, Red=added 1 in mixed, Blue=removed 1 in mixed, Gold=foreign col)
  3. data.js                  — Compact JSON payload (metrics for all 7,656 pairs x 7 layouts + exact seed=0 initial rows).
  4. index.html               — Standalone offline searchable web app (works directly via file:// in Chrome/Edge!).
                                Features instant search/filter/sort, live pixel-exact canvas renderer for ALL 53,592
                                Mode 2 combos (m=1 + d=64,32,16,8,4,2) AND Mode 1 (k=1,3,5,9,15), sprite-sheet browser,
                                and one-click PNG export.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.image import imsave

from .mode2 import MODE1_DIR, MODE2_CFG, MODE2_DIR, evolve_mode2_full, foreign_column_mask
from ..mode1.pipeline import make_init_rows
from ..shared.rules import MINIMAL_RULES, wolfram_class_label
from ..shared.simulator import center_slice


EXPLORER_DIR = MODE2_DIR / "explorer"
SHEETS_DIR = EXPLORER_DIR / "sheets"

# Compact lossless sprite-sheet geometry: 87 foreign rules -> 10 cols x 9 rows = 90 slots
TILE_W = 128
TILE_H = 128
SHEET_COLS = 10
SHEET_ROWS = 9


def _rows_to_hex(bits: np.ndarray) -> str:
    """Pack 1D binary array (length multiple of 8) to compact hex string."""
    return np.packbits(bits.astype(np.uint8)).tobytes().hex()


def build_sqlite_db(out_dir: Path = EXPLORER_DIR) -> Path:
    db_path = out_dir / "ca_database.sqlite"
    if db_path.exists():
        db_path.unlink()

    con = sqlite3.connect(db_path)
    try:
        # Table definitions & imports
        tables = [
            ("baselines_sync_m1", MODE1_DIR / "baselines_sync.parquet"),
            ("mode1_summary", MODE1_DIR / "sync_mode1_summary.parquet"),
            ("async_mode1_summary", MODE1_DIR / "async_robust_summary.parquet"),
            ("baselines_m2_n1024", MODE2_DIR / "baselines_mode2_n1024.parquet"),
            ("baselines_m2_uniform_n1024", MODE2_DIR / "baselines_mode2_uniform_n1024.parquet"),
            ("mode2_single", MODE2_DIR / "mode2_single_col_summary.parquet"),
            ("mode2_uniform", MODE2_DIR / "mode2_uniform_summary.parquet"),
            ("robust_rules_m2", MODE2_DIR / "robust_rules_mode2.parquet"),
            ("async_mode2_summary", MODE2_DIR / "async_mode2_summary.parquet"),
            ("async_mode2_mix_summary", MODE2_DIR / "async_mix" / "async_mode2_mix_summary.parquet"),
            ("async_m1_containment", MODE2_DIR / "async_mix" / "async_m1_containment_summary.parquet"),
            ("async_robust_rules", MODE2_DIR / "async_mix" / "async_robust_rules.parquet"),
        ]
        for tname, ppath in tables:
            if ppath.exists():
                df = pd.read_parquet(ppath)
                df.to_sql(tname, con, index=False, if_exists="replace")

        # Helpful indexes for instant SQL queries
        con.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_m2s_bf ON mode2_single(base_rule, foreign_rule);
            CREATE INDEX IF NOT EXISTS idx_m2u_bfd ON mode2_uniform(base_rule, foreign_rule, spacing_d);
            CREATE INDEX IF NOT EXISTS idx_m2u_regime ON mode2_uniform(regime_tag, spacing_d);
            CREATE INDEX IF NOT EXISTS idx_m1_bfk ON mode1_summary(base_rule, foreign_rule, k);
            CREATE INDEX IF NOT EXISTS idx_r2_rule ON robust_rules_m2(rule);
            """
        )
        con.commit()
    finally:
        con.close()
    return db_path


def build_sprite_sheets(seed_root: int, out_dir: Path = SHEETS_DIR) -> dict[int, list[int]]:
    """
    Save 88 compact lossless PNG sprite sheets covering ALL 7,656 directed Mode 2 (m=1) pairs.
    Color coding (1 pixel = 1 cell, central 128 cells x t=0..127):
      - White (255,255,255): pure=0, mixed=0
      - Dark Gray (35,35,35): pure=1, mixed=1
      - Crimson (215,35,35): pure=0, mixed=1 (defect flipped 0->1)
      - Steel Blue (30,115,215): pure=1, mixed=0 (defect flipped 1->0)
      - Gold border line at center column when foreign rule differs or thin top marker
    Returns mapping base_rule -> ordered list of 87 foreign rules in sheet tile order.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_cells = int(MODE2_CFG["single_col"]["lattice_size"])
    view_sl = center_slice(n_cells, TILE_W)
    col_in_tile = ((n_cells - 1) // 2) - view_sl.start

    sheet_orders: dict[int, list[int]] = {}
    for a in MINIMAL_RULES:
        init_row = make_init_rows(seed_root, 1, a, 1, n_cells, 0.5)[0]
        foreigns = [b for b in MINIMAL_RULES if b != a]
        sheet_orders[a] = foreigns

        canvas = np.full((SHEET_ROWS * (TILE_H + 1), SHEET_COLS * (TILE_W + 1), 3), 210, dtype=np.uint8)

        for idx, b in enumerate(foreigns):
            rr = idx // SHEET_COLS
            cc = idx % SHEET_COLS
            y0 = rr * (TILE_H + 1)
            x0 = cc * (TILE_W + 1)

            pure, mixed, _ = evolve_mode2_full(a, b, init_row, TILE_H - 1, spacing=None)
            pv = pure[:, view_sl]
            mv = mixed[:, view_sl]

            tile = np.full((TILE_H, TILE_W, 3), 255, dtype=np.uint8)
            both1 = (pv == 1) & (mv == 1)
            add1 = (pv == 0) & (mv == 1)
            rem1 = (pv == 1) & (mv == 0)

            tile[both1] = (40, 40, 40)
            tile[add1] = (218, 42, 42)
            tile[rem1] = (32, 118, 214)
            # Tiny amber tick at top row marking persistent foreign column
            tile[0, col_in_tile] = (235, 165, 0)

            canvas[y0 : y0 + TILE_H, x0 : x0 + TILE_W] = tile

        imsave(out_dir / f"m1_base_{a}.png", canvas, format="png")

    return sheet_orders


def build_data_js(sheet_orders: dict[int, list[int]], out_dir: Path = EXPLORER_DIR) -> Path:
    df_s = pd.read_parquet(MODE2_DIR / "mode2_single_col_summary.parquet")
    df_u = pd.read_parquet(MODE2_DIR / "mode2_uniform_summary.parquet")
    df_b = pd.read_parquet(MODE2_DIR / "baselines_mode2_n1024.parquet")
    df_bu = pd.read_parquet(MODE2_DIR / "baselines_mode2_uniform_n1024.parquet")
    df_g2 = pd.read_parquet(MODE2_DIR / "robust_rules_mode2.parquet")

    seed_root = int(MODE2_CFG["seed_root"])

    # Exact seed=0 initial rows so JS <canvas> reproduces Python runs BIT-FOR-BIT!
    init_hex_1024 = {str(r): _rows_to_hex(make_init_rows(seed_root, 1, r, 1, 1024, 0.5)[0]) for r in MINIMAL_RULES}
    init_hex_uni_1024 = {str(r): _rows_to_hex(make_init_rows(seed_root, 2, r, 1, 1024, 0.5)[0]) for r in MINIMAL_RULES}

    # Optional async summary lookup
    async_lookup: dict[str, dict[str, Any]] = {}
    a_path = MODE2_DIR / "async_mode2_summary.parquet"
    if a_path.exists():
        dfa = pd.read_parquet(a_path)
        for r, grp in dfa.groupby("rule"):
            async_lookup[str(int(r))] = {
                row["async_mode"]: [round(float(row["conv_fraction"]), 3), round(float(row["rmst_eff_sweeps"]), 1)]
                for _, row in grp.iterrows()
            }

    # Optional coupled-noise async containment gate lookup (per rule)
    async_gate_lookup: dict[str, dict[str, Any]] = {}
    ag_path = MODE2_DIR / "async_mix" / "async_robust_rules.parquet"
    if ag_path.exists():
        dfag = pd.read_parquet(ag_path)
        for _, row in dfag.iterrows():
            async_gate_lookup[str(int(row["rule"]))] = {
                "cont": round(float(row["async_m1_contained_cond"]), 4) if pd.notna(row["async_m1_contained_cond"]) else None,
                "heal": round(float(row["async_m1_heal_cond"]), 4) if pd.notna(row["async_m1_heal_cond"]) else None,
                "spd": round(float(row["async_m1_spread_speed_cond"]), 4) if pd.notna(row["async_m1_spread_speed_cond"]) else None,
                "bfroz": round(float(row["async_base_only_frozen_frac"]), 4) if pd.notna(row["async_base_only_frozen_frac"]) else None,
                "status": str(row["final_robustness_status"]),
            }

    # Optional per-pair async m=1 containment lookup (alpha=0.5 summary)
    async_pair_lookup: dict[tuple[int, int], list[Any]] = {}
    ap_path = MODE2_DIR / "async_mix" / "async_m1_containment_summary.parquet"
    if ap_path.exists():
        dfap = pd.read_parquet(ap_path)
        for (a, b), grp in dfap.groupby(["base_rule", "foreign_rule"]):
            nt = grp["n_nontrivial"].sum()
            if nt > 0:
                cc = (grp["contained_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt
                sp = (grp["mean_spread_speed_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt
            else:
                cc, sp = np.nan, np.nan
            bf = grp["base_only_frozen_frac"].mean()
            async_pair_lookup[(int(a), int(b))] = [
                None if np.isnan(cc) else round(float(cc), 3),
                None if np.isnan(sp) else round(float(sp), 3),
                round(float(bf), 3),
            ]

    # Rule table
    rules_meta = []
    bu_map = df_bu.set_index("rule").to_dict("index")
    b1024_map = df_b.set_index("rule").to_dict("index")
    for _, row in df_g2.sort_values("rule").iterrows():
        r = int(row["rule"])
        b1 = b1024_map[r]
        b5 = bu_map[r]
        rules_meta.append(
            {
                "r": r,
                "c": wolfram_class_label(r),
                "m1_cont": round(float(row["mode1_contained_cond"]), 4) if pd.notna(row["mode1_contained_cond"]) else None,
                "m2_cont": round(float(row["mode2_contained_cond"]), 4) if pd.notna(row["mode2_contained_cond"]) else None,
                "m2_heal": round(float(row["mode2_heal_cond"]), 4) if pd.notna(row["mode2_heal_cond"]) else None,
                "m2_status": str(row["mode2_status"]),
                "rho": round(float(b1["rho_mean"]), 4),
                "h4": round(float(b1["hL_norm_mean"]), 4),
                "z": round(float(b1["zlib_ratio_mean"]), 4),
                "h4_512": round(float(b5["hL_norm_mean"]), 4),
                "z_512": round(float(b5["zlib_ratio_mean"]), 4),
                "async": async_lookup.get(str(r)),
                "async_gate": async_gate_lookup.get(str(r)),
            }
        )

    # Compact uniform index: keyed by (a, b) -> dict of d -> [h4, z, rho, act, ham_base, dh4_A, dz_A, regime_code]
    regime_codes = {
        "emergent_complex": 0,
        "order_induced": 1,
        "base_dominant": 2,
        "foreign_takeover": 3,
        "intermediate": 4,
    }
    u_map: dict[tuple[int, int], list[list[Any]]] = {}
    spacings = [64, 32, 16, 8, 4, 2]
    sp_idx = {d: i for i, d in enumerate(spacings)}
    for a, b, d, h4, z, rho, act, hb, dh_a, dz_a, reg in zip(
        df_u["base_rule"].to_numpy(),
        df_u["foreign_rule"].to_numpy(),
        df_u["spacing_d"].to_numpy(),
        df_u["mix_hL_norm_mean"].to_numpy(),
        df_u["mix_zlib_ratio_mean"].to_numpy(),
        df_u["mix_rho_mean"].to_numpy(),
        df_u["mix_activity_mean"].to_numpy(),
        df_u["hamming_base_only"].to_numpy(),
        df_u["delta_hL_vs_A"].to_numpy(),
        df_u["delta_zlib_vs_A"].to_numpy(),
        df_u["regime_tag"].to_numpy(),
    ):
        key = (int(a), int(b))
        if key not in u_map:
            u_map[key] = [None] * len(spacings)
        u_map[key][sp_idx[int(d)]] = [
            round(float(h4), 3),
            round(float(z), 3),
            round(float(rho), 3),
            round(float(act), 3),
            round(float(hb), 3),
            round(float(dh_a), 3),
            round(float(dz_a), 3),
            regime_codes.get(str(reg), 4),
        ]

    # Compact array of all 7,656 directed pairs
    # [a, b, tile_idx, cont, heal, spd, h_base, mix_h4, mix_z, abs_dh4, abs_dz, u_array_for_6_spacings]
    pairs_compact = []
    tile_lookup = {(a, b): idx for a, bs in sheet_orders.items() for idx, b in enumerate(bs)}
    for row in df_s.itertuples(index=False):
        a = int(row.base_rule)
        b = int(row.foreign_rule)

        def _r(v: Any, nd: int = 3) -> float | None:
            return None if (v is None or pd.isna(v)) else round(float(v), nd)

        pairs_compact.append(
            [
                a,
                b,
                tile_lookup[(a, b)],
                _r(row.contained_rate_cond, 3),
                _r(row.heal_rate_cond, 3),
                _r(row.mean_spread_speed_cond, 3),
                _r(row.mean_final_hamming_base_win_cond, 3),
                _r(row.mix_hL_norm_mean, 3),
                _r(row.mix_zlib_ratio_mean, 3),
                _r(row.mean_abs_dhL_cond, 3),
                _r(row.mean_abs_dzlib_cond, 3),
                u_map.get((a, b), []),
                async_pair_lookup.get((a, b)),
            ]
        )

    payload = {
        "spacings": spacings,
        "regimes": ["emergent_complex", "order_induced", "base_dominant", "foreign_takeover", "intermediate"],
        "tile": {"w": TILE_W, "h": TILE_H, "cols": SHEET_COLS, "rows": SHEET_ROWS},
        "rules": rules_meta,
        "init_hex_1024": init_hex_1024,
        "init_hex_uni_1024": init_hex_uni_1024,
        "pairs": pairs_compact,
    }
    js_path = out_dir / "data.js"
    with open(js_path, "w", encoding="utf-8") as f:
        f.write("window.CA_DATA = ")
        json.dump(payload, f, separators=(",", ":"))
        f.write(";\n")
    return js_path


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ECA Mode 2 Searchable Spacetime Explorer (All 7,656 Directed Pairs)</title>
<style>
  :root {
    --bg: #0f141b;
    --panel: #161d26;
    --panel2: #1d2632;
    --border: #2a3646;
    --text: #e6edf3;
    --muted: #93a1b1;
    --accent: #38bdf8;
    --good: #22c55e;
    --warn: #f59e0b;
    --bad: #ef4444;
    --purp: #a855f7;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); font-size: 13px; }
  header { padding: 12px 18px; background: var(--panel); border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap; align-items: center; gap: 14px; }
  header h1 { margin: 0; font-size: 16px; font-weight: 650; letter-spacing: 0.2px; }
  .pill { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: var(--panel2); border: 1px solid var(--border); color: var(--muted); }
  .tabs { display: flex; gap: 6px; margin-left: auto; }
  .tab { padding: 6px 12px; border-radius: 6px; border: 1px solid var(--border); background: var(--panel2); color: var(--text); cursor: pointer; font-weight: 550; }
  .tab.active { background: var(--accent); color: #05131f; border-color: var(--accent); }
  .layout { display: grid; grid-template-columns: 440px 1fr; height: calc(100vh - 54px); }
  .sidebar { border-right: 1px solid var(--border); display: flex; flex-direction: column; overflow: hidden; background: var(--panel); }
  .filters { padding: 10px 12px; border-bottom: 1px solid var(--border); display: grid; grid-template-columns: 1fr 1fr; gap: 7px; }
  .filters label { display: flex; flex-direction: column; gap: 3px; font-size: 11px; color: var(--muted); }
  input, select, button { background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 5px; padding: 5px 7px; font-size: 12px; }
  button { cursor: pointer; background: var(--panel2); }
  button:hover { border-color: var(--accent); }
  .countbar { padding: 6px 12px; font-size: 11px; color: var(--muted); border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; }
  .tablewrap { flex: 1; overflow-y: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  thead th { position: sticky; top: 0; background: var(--panel2); border-bottom: 1px solid var(--border); padding: 6px 6px; text-align: left; font-size: 11px; color: var(--muted); cursor: pointer; user-select: none; }
  tbody tr { border-bottom: 1px solid #1e2835; cursor: pointer; }
  tbody tr:hover { background: #1e2938; }
  tbody tr.selected { background: #17344f; }
  td { padding: 5px 6px; white-space: nowrap; }
  .tag { font-size: 10px; padding: 1px 6px; border-radius: 4px; font-weight: 600; }
  .t-0 { background: rgba(168,85,247,0.2); color: #d8b4fe; }
  .t-1 { background: rgba(56,189,248,0.2); color: #7dd3fc; }
  .t-2 { background: rgba(34,197,94,0.18); color: #86efac; }
  .t-3 { background: rgba(239,68,68,0.2); color: #fca5a5; }
  .t-4 { background: rgba(245,158,11,0.18); color: #fcd34d; }
  .main { overflow-y: auto; padding: 14px 18px; display: flex; flex-direction: column; gap: 12px; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; background: var(--panel); padding: 10px 12px; border: 1px solid var(--border); border-radius: 8px; }
  .toolbar strong { font-size: 14px; }
  .canvases { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 8px; }
  .card h3 { margin: 0 0 6px 0; font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
  canvas { width: 100%; image-rendering: pixelated; background: #fff; border-radius: 4px; display: block; border: 1px solid #2b3440; }
  .metrics-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 8px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 7px; padding: 8px 10px; }
  .kpi .k { font-size: 10.5px; color: var(--muted); }
  .kpi .v { font-size: 15px; font-weight: 650; margin-top: 2px; }
  .strip-table { width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  .strip-table th, .strip-table td { padding: 6px 8px; border-bottom: 1px solid var(--border); text-align: right; }
  .strip-table th:first-child, .strip-table td:first-child { text-align: left; }
  .strip-table tr.active-row { background: #17344f; }
  .hidden { display: none !important; }
  .sheet-box { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
  .sheet-box img { max-width: 100%; image-rendering: pixelated; border: 1px solid var(--border); border-radius: 4px; cursor: crosshair; }
  .legend { display: flex; gap: 14px; font-size: 11px; color: var(--muted); flex-wrap: wrap; }
  .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: middle; }
</style>
</head>
<body>
<header>
  <h1>ECA Mode 2 Spacetime Explorer</h1>
  <span class="pill">88 × 87 = 7,656 Directed Pairs</span>
  <span class="pill">Constant N=1024 Across ALL Experiments • 53,592 Combos</span>
  <span class="pill">Offline • Exact Bit-for-Bit</span>
  <div class="tabs">
    <button class="tab active" id="tabPair">Pair Viewer</button>
    <button class="tab" id="tabSheet">Sprite Sheet (All 87 Foreign Rules)</button>
    <button class="tab" id="tabRules">88 Base Rules</button>
  </div>
</header>

<div class="layout">
  <div class="sidebar">
    <div class="filters">
      <label>Base Rule A
        <select id="fBase"><option value="">All (88)</option></select>
      </label>
      <label>Foreign Rule B
        <select id="fForeign"><option value="">All (88)</option></select>
      </label>
      <label>Base Class (ref)
        <select id="fBaseCls"><option value="">All</option><option>I</option><option>II</option><option>III</option><option>IV</option></select>
      </label>
      <label>Foreign Class (ref)
        <select id="fForCls"><option value="">All</option><option>I</option><option>II</option><option>III</option><option>IV</option></select>
      </label>
      <label>Active Layout
        <select id="fLayout">
          <option value="m1">m=1 single col (N=1024)</option>
          <option value="64">d=64 (1.6% B, N=1024)</option>
          <option value="32">d=32 (3.1% B, N=1024)</option>
          <option value="16">d=16 (6.3% B, N=1024)</option>
          <option value="8">d=8 (12.5% B, N=1024)</option>
          <option value="4">d=4 (25.0% B, N=1024)</option>
          <option value="2">d=2 (50.0% B, N=1024)</option>
        </select>
      </label>
      <label>Regime Filter (uniform)
        <select id="fRegime">
          <option value="">All Regimes</option>
          <option value="0">emergent_complex</option>
          <option value="1">order_induced</option>
          <option value="2">base_dominant</option>
          <option value="3">foreign_takeover</option>
          <option value="4">intermediate</option>
        </select>
      </label>
      <label>Sort By
        <select id="fSort">
          <option value="cont_asc">Containment (lowest first)</option>
          <option value="cont_desc">Containment (highest first)</option>
          <option value="spd_desc">Spread speed (highest)</option>
          <option value="dz_desc">Δzlib vs A (highest)</option>
          <option value="dz_asc">Δzlib vs A (lowest)</option>
          <option value="dh_desc">ΔH₄/4 vs A (highest)</option>
          <option value="hb_desc">Hamming (base only)</option>
          <option value="ab">Rule A, then B</option>
        </select>
      </label>
      <label>Quick Search (e.g. 110 184)
        <input id="fSearch" placeholder="e.g. 54 160" />
      </label>
    </div>
    <div class="countbar">
      <span id="matchCount">Loading...</span>
      <span>Showing top 300 sorted rows</span>
    </div>
    <div class="tablewrap">
      <table>
        <thead>
          <tr><th>A → B</th><th>Cls</th><th id="thM1">Cont</th><th id="thM2">Spd / Δz</th><th id="thM3">Regime</th></tr>
        </thead>
        <tbody id="pairTbody"></tbody>
      </table>
    </div>
  </div>

  <div class="main">
    <div id="viewPair">
      <div class="toolbar">
        <strong id="selTitle">Select a pair</strong>
        <button id="btnSwap">Swap A ↔ B</button>
        <label style="display:flex;align-items:center;gap:4px;">Mode
          <select id="vMode">
            <option value="mode2">Sync Mode 2 (Persistent)</option>
            <option value="mode1">Sync Mode 1 (One-Shot)</option>
            <option value="async_0.2">Async Mode 2 (α = 0.2)</option>
            <option value="async_0.5">Async Mode 2 (α = 0.5)</option>
            <option value="async_0.8">Async Mode 2 (α = 0.8)</option>
            <option value="async_seq">Async Mode 2 (random_seq)</option>
          </select>
        </label>
        <button id="btnSeed" class="hidden" title="Re-roll stochastic async coin-flip seed">Seed: 0 ↻</button>
        <label id="lblK" class="hidden" style="display:flex;align-items:center;gap:4px;">k
          <select id="vK"><option>1</option><option>3</option><option selected>5</option><option>9</option><option>15</option></select>
        </label>
        <label style="display:flex;align-items:center;gap:4px;">Steps
          <select id="vSteps"><option>150</option><option selected>250</option><option>400</option></select>
        </label>
        <label style="display:flex;align-items:center;gap:4px;"><input type="checkbox" id="vMark" checked /> Mark B cols</label>
        <button id="btnDownload">Download Combined PNG</button>
        <span id="cliCmd" class="pill" style="font-family:monospace;margin-left:auto;"></span>
      </div>

      <div class="metrics-grid" id="kpiGrid" style="margin-top:10px;"></div>

      <div class="canvases" style="margin-top:10px;">
        <div class="card"><h3><span>Pure Base Rule A</span><span id="capPure"></span></h3><canvas id="cPure" width="256" height="250"></canvas></div>
        <div class="card"><h3><span>Mixed (A + Foreign B)</span><span id="capMix"></span></h3><canvas id="cMix" width="256" height="250"></canvas></div>
        <div class="card"><h3><span>Diff |Mixed − Pure|</span><span id="capDiff"></span></h3><canvas id="cDiff" width="256" height="250"></canvas></div>
      </div>

      <div class="legend" style="margin-top:6px;">
        <span><span class="sw" style="background:#282828"></span>Both 1</span>
        <span><span class="sw" style="background:#ffffff;border:1px solid #555"></span>Both 0</span>
        <span><span class="sw" style="background:#da2a2a"></span>Added 1 (0→1)</span>
        <span><span class="sw" style="background:#2076d6"></span>Removed 1 (1→0)</span>
        <span><span class="sw" style="background:#eba500"></span>Foreign B col (top tick)</span>
      </div>

      <div class="card" style="margin-top:10px;">
        <h3><span>Spacing Sweep Summary (d = 64 → 2 on constant N = 1024, click any row to render!)</span></h3>
        <table class="strip-table">
          <thead><tr><th>Layout</th><th>B cols</th><th>B share</th><th>H₄/4</th><th>zlib</th><th>ρ</th><th>Activity</th><th>Hamming (base)</th><th>ΔH₄ vs A</th><th>Δzlib vs A</th><th>Regime</th></tr></thead>
          <tbody id="sweepTbody"></tbody>
        </table>
      </div>
    </div>

    <div id="viewSheet" class="sheet-box hidden">
      <div style="display:flex;align-items:center;gap:12px;margin-bottom:10px;flex-wrap:wrap;">
        <strong id="sheetTitle">Sprite Sheet</strong>
        <span class="pill">Saved lossless PNG covering all 87 foreign rules (central 128×128, red=0→1, blue=1→0)</span>
        <span id="sheetHover" class="pill" style="margin-left:auto;">Click any tile to open full viewer</span>
      </div>
      <img id="sheetImg" src="" alt="Mode 2 sprite sheet" />
    </div>

    <div id="viewRules" class="sheet-box hidden">
      <h3 style="margin-top:0;">88 Minimal Representative Rules — Mode 1 vs. Mode 2 Robustness & Equalized Async</h3>
      <div style="overflow:auto;max-height:74vh;">
        <table class="strip-table" id="rulesTable">
          <thead><tr><th>Rule</th><th>Class</th><th>M1 Cont</th><th>M2 Cont</th><th>Async Cont</th><th>Base-Frozen</th><th>Final Status</th><th>α=0.2 conv</th><th>α=0.5 conv</th><th>α=0.8 conv</th><th>rand_seq conv</th></tr></thead>
          <tbody id="rulesTbody"></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script src="data.js"></script>
<script>
(() => {
  const D = window.CA_DATA;
  const RULE_MAP = Object.fromEntries(D.rules.map(r => [r.r, r]));
  const PAIR_MAP = new Map();
  for (const p of D.pairs) PAIR_MAP.set(`${p[0]}_${p[1]}`, p);

  let selectedPair = PAIR_MAP.get("110_184") || D.pairs[0];
  let currentLayout = "m1"; // "m1" or "64","32","16","8","4","2"
  let activeTab = "pair";
  let asyncSeed = 0;

  // Deterministic PRNG (Mulberry32) for coupled-noise (CRN) async visualization
  function mulberry32(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Populate dropdowns
  const fBase = document.getElementById("fBase");
  const fForeign = document.getElementById("fForeign");
  for (const r of D.rules) {
    const o1 = new Option(`Rule ${r.r} (${r.c})`, r.r);
    const o2 = new Option(`Rule ${r.r} (${r.c})`, r.r);
    fBase.add(o1); fForeign.add(o2);
  }

  function hexToBits(hex, n) {
    const out = new Uint8Array(n);
    for (let i = 0; i < n / 8; i++) {
      const byte = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
      for (let b = 0; b < 8; b++) out[i * 8 + b] = (byte >> (7 - b)) & 1;
    }
    return out;
  }

  function makeLut(rule) {
    const lut = new Uint8Array(8);
    for (let i = 0; i < 8; i++) lut[i] = (rule >> i) & 1;
    return lut;
  }

  function simulate(a, b, layout, steps, mode, kVal) {
    const isSingle = layout === "m1";
    const N = 1024;
    const init = hexToBits(isSingle ? D.init_hex_1024[String(a)] : D.init_hex_uni_1024[String(a)], N);
    const lutA = makeLut(a), lutB = makeLut(b);
    const fmask = new Uint8Array(N);
    if (isSingle) {
      if (mode === "mode1") {
        const s0 = Math.floor((N - kVal) / 2);
        for (let i = s0; i < s0 + kVal; i++) fmask[i] = 1;
      } else {
        fmask[Math.floor((N - 1) / 2)] = 1;
      }
    } else {
      const d = Number(layout);
      for (let i = 0; i < N; i += d) fmask[i] = 1;
    }

    const pure = new Uint8Array((steps + 1) * N);
    const mixed = new Uint8Array((steps + 1) * N);
    pure.set(init, 0);
    mixed.set(init, 0);

    if (mode === "async_seq") {
      // Coupled-noise random sequential (1 row snapshot saved per sweep = N single-cell updates)
      const curP = init.slice(), curM = init.slice();
      const rng = mulberry32(20261222 ^ (a * 73856093) ^ (b * 19349663) ^ (asyncSeed * 83492791));
      for (let sw = 1; sw <= steps; sw++) {
        for (let m = 0; m < N; m++) {
          const i = Math.floor(rng() * N);
          const l = i === 0 ? N - 1 : i - 1;
          const r = i === N - 1 ? 0 : i + 1;
          curP[i] = lutA[(curP[l] << 2) | (curP[i] << 1) | curP[r]];
          const idxM = (curM[l] << 2) | (curM[i] << 1) | curM[r];
          curM[i] = fmask[i] ? lutB[idxM] : lutA[idxM];
        }
        pure.set(curP, sw * N);
        mixed.set(curM, sw * N);
      }
      return { N, pure, mixed, fmask };
    }

    if (mode.startsWith("async_")) {
      // Coupled-noise (Common Random Numbers) alpha-asynchronous Mode 2
      const alpha = Number(mode.slice(6));
      const rng = mulberry32(20261222 ^ (a * 73856093) ^ (b * 19349663) ^ (asyncSeed * 83492791) ^ Math.round(alpha * 1000));
      for (let t = 1; t <= steps; t++) {
        const pPrev = (t - 1) * N, pCur = t * N;
        for (let i = 0; i < N; i++) {
          if (rng() < alpha) {
            const l = i === 0 ? N - 1 : i - 1;
            const r = i === N - 1 ? 0 : i + 1;
            const idxP = (pure[pPrev + l] << 2) | (pure[pPrev + i] << 1) | pure[pPrev + r];
            pure[pCur + i] = lutA[idxP];
            const idxM = (mixed[pPrev + l] << 2) | (mixed[pPrev + i] << 1) | mixed[pPrev + r];
            mixed[pCur + i] = fmask[i] ? lutB[idxM] : lutA[idxM];
          } else {
            pure[pCur + i] = pure[pPrev + i];
            mixed[pCur + i] = mixed[pPrev + i];
          }
        }
      }
      return { N, pure, mixed, fmask };
    }

    for (let t = 1; t <= steps; t++) {
      const pPrev = (t - 1) * N, pCur = t * N;
      const useB = (mode === "mode2") || (t === 1);
      for (let i = 0; i < N; i++) {
        const l = i === 0 ? N - 1 : i - 1;
        const r = i === N - 1 ? 0 : i + 1;
        const idxP = (pure[pPrev + l] << 2) | (pure[pPrev + i] << 1) | pure[pPrev + r];
        pure[pCur + i] = lutA[idxP];
        const idxM = (mixed[pPrev + l] << 2) | (mixed[pPrev + i] << 1) | mixed[pPrev + r];
        mixed[pCur + i] = (useB && fmask[i]) ? lutB[idxM] : lutA[idxM];
      }
    }
    return { N, pure, mixed, fmask };
  }

  function drawPanel(canvas, data, N, steps, viewW, kind, fmask, markCols, pureRef, centerCrop) {
    const startX = centerCrop ? Math.floor((N - viewW) / 2) : 0;
    const W = viewW;
    const H = steps + 1;
    canvas.width = W; canvas.height = H;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(W, H);
    const px = img.data;
    for (let t = 0; t < H; t++) {
      const rowOff = t * N + startX;
      for (let x = 0; x < W; x++) {
        const idx = (t * W + x) * 4;
        const v = data[rowOff + x];
        let r = 255, g = 255, bl = 255;
        if (kind === "diff") {
          const pv = pureRef[rowOff + x];
          if (pv === 1 && v === 1) { r = 40; g = 40; bl = 40; }
          else if (pv === 0 && v === 1) { r = 218; g = 42; bl = 42; }
          else if (pv === 1 && v === 0) { r = 32; g = 118; bl = 214; }
        } else {
          if (v === 1) { r = 18; g = 22; bl = 28; }
        }
        if (markCols && t < 4 && fmask[startX + x]) { r = 235; g = 165; bl = 0; }
        px[idx] = r; px[idx + 1] = g; px[idx + 2] = bl; px[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  function renderSelected() {
    if (!selectedPair) return;
    const [a, b, tileIdx, cont, heal, spd, hbase, mh4, mz, dh4, dz, uArr, aPair] = selectedPair;
    const ra = RULE_MAP[a], rb = RULE_MAP[b];
    const mode = document.getElementById("vMode").value;
    const isAsync = mode.startsWith("async_");
    const kVal = Number(document.getElementById("vK").value);
    const steps = Number(document.getElementById("vSteps").value);
    const mark = document.getElementById("vMark").checked;

    document.getElementById("lblK").classList.toggle("hidden", !(mode === "mode1" && currentLayout === "m1"));
    document.getElementById("btnSeed").classList.toggle("hidden", !isAsync);
    document.getElementById("btnSeed").textContent = `Seed: ${asyncSeed} ↻`;
    document.getElementById("selTitle").textContent = `Base A=${a} (${ra.c})  ←  Foreign B=${b} (${rb.c})  [${currentLayout === "m1" ? "m=1 centered" : "d=" + currentLayout}]`;
    document.getElementById("cliCmd").textContent = mode === "mode1"
      ? `python -m src.mode1.visualize --pair ${a} ${b} --k ${kVal}`
      : isAsync
        ? `Coupled-noise ${mode} (CRN, seed=${asyncSeed})`
        : `Sync Mode 2 (${currentLayout}, seed=0)`;

    const { N, pure, mixed, fmask } = simulate(a, b, currentLayout, steps, mode, kVal);
    const isSingleView = currentLayout === "m1";
    const viewW = Math.min(280, N);
    drawPanel(document.getElementById("cPure"), pure, N, steps, viewW, "bin", fmask, false, pure, isSingleView);
    drawPanel(document.getElementById("cMix"), mixed, N, steps, viewW, "bin", fmask, mark, pure, isSingleView);
    drawPanel(document.getElementById("cDiff"), mixed, N, steps, viewW, "diff", fmask, mark, pure, isSingleView);
    document.getElementById("capPure").textContent = `N=${N}, T=${steps}`;
    document.getElementById("capMix").textContent = currentLayout === "m1" ? `1 B col` : `${N / Number(currentLayout)} B cols`;
    let diffLast = 0;
    for (let i = 0; i < N; i++) if (pure[steps * N + i] !== mixed[steps * N + i]) diffLast++;
    document.getElementById("capDiff").textContent = `t=${steps} diff=${diffLast}/${N}`;

    // KPIs
    const kpis = currentLayout === "m1"
      ? [
          ["Containment (cond)", cont ?? "—"],
          ["Exact Heal (cond)", heal ?? "—"],
          ["Spread Speed", spd ?? "—"],
          ["Hamming (base only)", hbase ?? "—"],
          ["Mixed H₄/4", mh4 ?? "—"],
          ["Mixed zlib", mz ?? "—"],
          ["Async m=1 Cont", aPair ? (aPair[0] ?? "—") : "—"],
          ["Async Base-Froz", aPair ? (aPair[2] ?? "—") : "—"],
        ]
      : (() => {
          const si = D.spacings.indexOf(Number(currentLayout));
          const u = uArr[si] || [];
          return [
            ["Regime", D.regimes[u[7]] ?? "—"],
            ["Mixed H₄/4", u[0] ?? "—"],
            ["Mixed zlib", u[1] ?? "—"],
            ["Mixed ρ", u[2] ?? "—"],
            ["Activity", u[3] ?? "—"],
            ["Hamming (base)", u[4] ?? "—"],
            ["ΔH₄/4 vs A", u[5] ?? "—"],
            ["Δzlib vs A", u[6] ?? "—"],
          ];
        })();
    document.getElementById("kpiGrid").innerHTML = kpis.map(([k, v]) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");

    // Sweep table
    const swRows = [];
    swRows.push(`<tr class="${currentLayout === "m1" ? "active-row" : ""}" data-lay="m1" style="cursor:pointer;"><td>m=1 (N=1024)</td><td>1</td><td>0.10%</td><td>${mh4 ?? "—"}</td><td>${mz ?? "—"}</td><td>—</td><td>—</td><td>${hbase ?? "—"}</td><td>${dh4 ?? "—"}</td><td>${dz ?? "—"}</td><td><span class="tag ${cont >= 0.9 ? "t-2" : "t-3"}">cont=${cont ?? "—"}</span></td></tr>`);
    D.spacings.forEach((d, i) => {
      const u = uArr[i]; if (!u) return;
      swRows.push(`<tr class="${String(d) === currentLayout ? "active-row" : ""}" data-lay="${d}" style="cursor:pointer;"><td>d=${d} (N=1024)</td><td>${1024/d}</td><td>${(100/d).toFixed(2)}%</td><td>${u[0]}</td><td>${u[1]}</td><td>${u[2]}</td><td>${u[3]}</td><td>${u[4]}</td><td>${u[5]}</td><td>${u[6]}</td><td><span class="tag t-${u[7]}">${D.regimes[u[7]]}</span></td></tr>`);
    });
    const swBody = document.getElementById("sweepTbody");
    swBody.innerHTML = swRows.join("");
    swBody.querySelectorAll("tr").forEach(tr => tr.onclick = () => {
      currentLayout = tr.dataset.lay;
      document.getElementById("fLayout").value = currentLayout;
      renderSelected();
    });

    // Update sprite sheet too
    document.getElementById("sheetTitle").textContent = `Base Rule A=${a} (${ra.c}) — All 87 Foreign Rules (Mode 2, m=1, t=0..127)`;
    document.getElementById("sheetImg").src = `sheets/m1_base_${a}.png`;
  }

  function filterAndRenderList() {
    const ba = fBase.value, fo = fForeign.value;
    const bc = document.getElementById("fBaseCls").value;
    const fc = document.getElementById("fForCls").value;
    currentLayout = document.getElementById("fLayout").value;
    const reg = document.getElementById("fRegime").value;
    const sortKey = document.getElementById("fSort").value;
    const q = document.getElementById("fSearch").value.trim().split(/[\s,]+/).filter(Boolean);
    const si = currentLayout === "m1" ? -1 : D.spacings.indexOf(Number(currentLayout));

    let list = D.pairs.filter(p => {
      const a = p[0], b = p[1];
      if (ba && a !== Number(ba)) return false;
      if (fo && b !== Number(fo)) return false;
      if (bc && RULE_MAP[a].c !== bc) return false;
      if (fc && RULE_MAP[b].c !== fc) return false;
      if (q.length === 1 && !(String(a) === q[0] || String(b) === q[0])) return false;
      if (q.length >= 2 && !(String(a) === q[0] && String(b) === q[1])) return false;
      if (reg !== "") {
        const uIdx = si >= 0 ? si : 5; // default d=2 if m1 selected with regime filter
        const u = p[11][uIdx];
        if (!u || String(u[7]) !== reg) return false;
      }
      return true;
    });

    const getNum = (v, fallback) => (v === null || v === undefined) ? fallback : v;
    const cmp = {
      cont_asc: (x, y) => getNum(x[3], 9) - getNum(y[3], 9),
      cont_desc: (x, y) => getNum(y[3], -1) - getNum(x[3], -1),
      spd_desc: (x, y) => getNum(y[5], -1) - getNum(x[5], -1),
      dz_desc: (x, y) => getNum((y[11][si >= 0 ? si : 5] || [])[6], -9) - getNum((x[11][si >= 0 ? si : 5] || [])[6], -9),
      dz_asc: (x, y) => getNum((x[11][si >= 0 ? si : 5] || [])[6], 9) - getNum((y[11][si >= 0 ? si : 5] || [])[6], 9),
      dh_desc: (x, y) => getNum((y[11][si >= 0 ? si : 5] || [])[5], -9) - getNum((x[11][si >= 0 ? si : 5] || [])[5], -9),
      hb_desc: (x, y) => (si >= 0 ? getNum((y[11][si] || [])[4], -1) - getNum((x[11][si] || [])[4], -1) : getNum(y[6], -1) - getNum(x[6], -1)),
      ab: (x, y) => x[0] - y[0] || x[1] - y[1],
    }[sortKey];
    list.sort(cmp);

    document.getElementById("matchCount").textContent = `${list.length.toLocaleString()} matches`;
    const uShowIdx = si >= 0 ? si : 5;
    const tb = document.getElementById("pairTbody");
    const rowsHtml = list.slice(0, 300).map(p => {
      const [a, b, , cont, , spd, , , , , , uArr] = p;
      const u = uArr[uShowIdx] || [];
      const isSel = selectedPair && selectedPair[0] === a && selectedPair[1] === b;
      const col2 = si >= 0 ? (u[4] ?? "—") : (cont ?? "—");
      const col3 = si >= 0 ? (u[6] ?? "—") : (spd ?? "—");
      const rtag = u.length ? `<span class="tag t-${u[7]}">${D.regimes[u[7]].replace("_"," ")}</span>` : "—";
      return `<tr data-k="${a}_${b}" class="${isSel ? "selected" : ""}"><td><b>${a}</b> → ${b}</td><td>${RULE_MAP[a].c}/${RULE_MAP[b].c}</td><td>${col2}</td><td>${col3}</td><td>${rtag}</td></tr>`;
    }).join("");
    tb.innerHTML = rowsHtml;
    document.getElementById("thM1").textContent = si >= 0 ? "Ham(B)" : "Cont";
    document.getElementById("thM2").textContent = si >= 0 ? "Δzlib" : "Speed";
    document.getElementById("thM3").textContent = si >= 0 ? `Regime (d=${currentLayout})` : "Regime (d=2)";
    tb.querySelectorAll("tr").forEach(tr => tr.onclick = () => {
      selectedPair = PAIR_MAP.get(tr.dataset.k);
      tb.querySelectorAll("tr").forEach(x => x.classList.remove("selected"));
      tr.classList.add("selected");
      renderSelected();
    });
  }

  // Click on sprite sheet selects the exact foreign rule tile!
  document.getElementById("sheetImg").addEventListener("click", (ev) => {
    const img = ev.currentTarget;
    const rect = img.getBoundingClientRect();
    const px = ((ev.clientX - rect.left) / rect.width) * img.naturalWidth;
    const py = ((ev.clientY - rect.top) / rect.height) * img.naturalHeight;
    const cc = Math.floor(px / (D.tile.w + 1));
    const rr = Math.floor(py / (D.tile.h + 1));
    const idx = rr * D.tile.cols + cc;
    const a = selectedPair[0];
    const foreigns = D.rules.map(r => r.r).filter(r => r !== a);
    if (idx >= 0 && idx < foreigns.length) {
      selectedPair = PAIR_MAP.get(`${a}_${foreigns[idx]}`);
      currentLayout = "m1";
      document.getElementById("fLayout").value = "m1";
      switchTab("pair");
      renderSelected();
    }
  });

  // Rules tab
  const rtBody = document.getElementById("rulesTbody");
  rtBody.innerHTML = D.rules.map(r => {
    const as = r.async || {};
    const ag = r.async_gate || {};
    const fmt = (m) => as[m] ? `${as[m][0]} (${as[m][1]})` : "—";
    return `<tr style="cursor:pointer" data-r="${r.r}"><td><b>${r.r}</b></td><td>${r.c}</td><td>${r.m1_cont ?? "—"}</td><td>${r.m2_cont ?? "—"}</td><td>${ag.cont ?? "—"}</td><td>${ag.bfroz ?? "—"}</td><td style="text-align:left">${ag.status || r.m2_status}</td><td>${fmt("alpha_0.2")}</td><td>${fmt("alpha_0.5")}</td><td>${fmt("alpha_0.8")}</td><td>${fmt("random_seq")}</td></tr>`;
  }).join("");
  rtBody.querySelectorAll("tr").forEach(tr => tr.onclick = () => {
    fBase.value = tr.dataset.r;
    switchTab("sheet");
    filterAndRenderList();
    const first = D.pairs.find(p => p[0] === Number(tr.dataset.r));
    if (first) { selectedPair = first; renderSelected(); }
  });

  function switchTab(t) {
    activeTab = t;
    document.getElementById("viewPair").classList.toggle("hidden", t !== "pair");
    document.getElementById("viewSheet").classList.toggle("hidden", t !== "sheet");
    document.getElementById("viewRules").classList.toggle("hidden", t !== "rules");
    document.getElementById("tabPair").classList.toggle("active", t === "pair");
    document.getElementById("tabSheet").classList.toggle("active", t === "sheet");
    document.getElementById("tabRules").classList.toggle("active", t === "rules");
  }
  document.getElementById("tabPair").onclick = () => switchTab("pair");
  document.getElementById("tabSheet").onclick = () => switchTab("sheet");
  document.getElementById("tabRules").onclick = () => switchTab("rules");

  document.getElementById("btnSwap").onclick = () => {
    const sw = PAIR_MAP.get(`${selectedPair[1]}_${selectedPair[0]}`);
    if (sw) { selectedPair = sw; renderSelected(); }
  };
  document.getElementById("btnSeed").onclick = () => {
    asyncSeed = (asyncSeed + 1) % 1000;
    renderSelected();
  };
  document.getElementById("btnDownload").onclick = () => {
    const c1 = document.getElementById("cPure"), c2 = document.getElementById("cMix"), c3 = document.getElementById("cDiff");
    const gap = 8;
    const out = document.createElement("canvas");
    out.width = c1.width + c2.width + c3.width + gap * 2;
    out.height = c1.height;
    const ctx = out.getContext("2d");
    ctx.fillStyle = "#161d26"; ctx.fillRect(0, 0, out.width, out.height);
    ctx.drawImage(c1, 0, 0);
    ctx.drawImage(c2, c1.width + gap, 0);
    ctx.drawImage(c3, c1.width + c2.width + gap * 2, 0);
    const link = document.createElement("a");
    link.download = `ECA_${selectedPair[0]}_${selectedPair[1]}_${currentLayout}.png`;
    link.href = out.toDataURL("image/png");
    link.click();
  };

  ["fBase","fForeign","fBaseCls","fForCls","fLayout","fRegime","fSort"].forEach(id => document.getElementById(id).onchange = () => { filterAndRenderList(); renderSelected(); });
  document.getElementById("fSearch").oninput = filterAndRenderList;
  ["vMode","vK","vSteps","vMark"].forEach(id => document.getElementById(id).onchange = renderSelected);

  filterAndRenderList();
  renderSelected();
})();
</script>
</body>
</html>
"""


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Build SQLite DB, sprite sheets, and offline HTML explorer")
    parser.add_argument("--skip-sheets", action="store_true", help="Reuse existing 88 lossless PNG sprite sheets")
    args = parser.parse_args()

    t0 = time.perf_counter()
    EXPLORER_DIR.mkdir(parents=True, exist_ok=True)
    print("[Explorer] Building SQLite database...")
    db_path = build_sqlite_db(EXPLORER_DIR)
    print(f"  Saved {db_path} ({db_path.stat().st_size / 1024:.1f} KB)")

    if args.skip_sheets and SHEETS_DIR.exists() and len(list(SHEETS_DIR.glob("*.png"))) == 88:
        print("[Explorer] Reusing existing 88 lossless sprite sheets...")
        orders = {a: [b for b in MINIMAL_RULES if b != a] for a in MINIMAL_RULES}
    else:
        print("[Explorer] Rendering 88 lossless Mode-2 m=1 sprite sheets (all 7,656 pairs)...")
        t1 = time.perf_counter()
        orders = build_sprite_sheets(int(MODE2_CFG["seed_root"]), SHEETS_DIR)
        sheet_bytes = sum(p.stat().st_size for p in SHEETS_DIR.glob("*.png"))
        print(f"  Saved 88 sheets in {time.perf_counter() - t1:.1f}s ({sheet_bytes / (1024*1024):.2f} MB)")

    print("[Explorer] Writing compact data.js + standalone index.html...")
    js_path = build_data_js(orders, EXPLORER_DIR)
    html_path = EXPLORER_DIR / "index.html"
    html_path.write_text(INDEX_HTML, encoding="utf-8")
    print(f"  Saved {js_path} ({js_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  Saved {html_path} ({html_path.stat().st_size / 1024:.1f} KB)")
    print(f"[Explorer] COMPLETE in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
