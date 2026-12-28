"""Build a 100% offline, self-contained interactive visual explorer for the
multi-class sequential ECA study at multiclass/results/explorer/index.html.

Zero external CDNs, zero stored PNGs: embeds curated verified rows from
multiclass/results/ and simulates ANY (A, B, C) or (A, B, C, D) cascade live
on HTML <canvas> with exact infinite-lattice interior windows (N=1280 / 1792).
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import yaml

from multiclass.src.rules import MULTICLASS_ROOT, load_robust_rules, wolfram_class


def _round_val(v, nd=3):
    if v is None or pd.isna(v):
        return None
    return round(float(v), nd)


def collect_presets(cfg: dict) -> list[dict]:
    """Pull curated verified discovery rows across all stages & analyses."""
    ana = MULTICLASS_ROOT / "results" / "analysis"
    presets: list[dict] = []

    def add_df(path: Path, cat: str, layout: str, stage: str, view: str, limit: int, fn):
        if not path.exists():
            return
        df = pd.read_csv(path).head(limit)
        for _, r in df.iterrows():
            item = fn(r)
            item.update({"cat": cat, "layout": layout, "stage": stage, "view": view})
            presets.append(item)

    # 1. Top emergent d8_nested
    add_df(
        ana / "top_emergent_d8_nested.csv", "emergent", "d8_nested", "ternary", "single", 35,
        lambda r: {
            "a": int(r.rule_a), "b": int(r.rule_b), "c": int(r.rule_c), "d": -1,
            "cls": str(r.class_combo), "tier": str(r.tier_combo),
            "m_prev": _round_val(r.m1_zlib), "m_cur": _round_val(r.m2_zlib),
            "delta": _round_val(r.delta_zlib), "cont": _round_val(r.contained_cond),
            "note": f"h4 {float(r.m1_h4):.2f}→{float(r.m2_h4):.2f}"
        },
    )

    # 2. Top quenched d8_nested
    add_df(
        ana / "top_quenched_d8_nested.csv", "quenched", "d8_nested", "ternary", "single", 35,
        lambda r: {
            "a": int(r.rule_a), "b": int(r.rule_b), "c": int(r.rule_c), "d": -1,
            "cls": str(r.class_combo), "tier": str(r.tier_combo),
            "m_prev": _round_val(r.m1_zlib), "m_cur": _round_val(r.m2_zlib),
            "delta": _round_val(r.delta_zlib), "cont": _round_val(r.contained_cond),
            "note": f"h4 {float(r.m1_h4):.2f}→{float(r.m2_h4):.2f}"
        },
    )

    # 3. Synergistic collapses m1_adj (Rule 73)
    add_df(
        ana / "synergistic_collapses_m1_adj.csv", "synergy", "m1_adj", "ternary", "single", 40,
        lambda r: {
            "a": int(r.rule_a), "b": int(r.rule_b), "c": int(r.rule_c), "d": -1,
            "cls": str(r.class_combo), "tier": str(r.tier_combo),
            "m_prev": _round_val(r.m1_zlib), "m_cur": _round_val(r.m2_zlib),
            "delta": _round_val(r.delta_zlib), "cont": _round_val(r.contained_cond),
            "note": f"bin AB={float(r.bin_ab_cont):.2f}, AC={float(r.bin_ac_cont):.2f}, w={float(r.width_final_cond):.1f}"
        },
    )

    # 4. Path-order hysteresis d8_nested
    add_df(
        ana / "ordering_impact_d8_nested.csv", "hysteresis", "d8_nested", "ternary", "compare", 40,
        lambda r: {
            "a": int(r.rule_a), "b": int(r.rule_b), "c": int(r.rule_c), "d": -1,
            "cls": str(r.class_combo), "tier": str(r.tier_combo),
            "m_prev": _round_val(r.m2_zlib), "m_cur": _round_val(r.m2_zlib_sw),
            "delta": _round_val(r.abs_dzlib_ord), "cont": _round_val(r.contained_cond),
            "note": f"ACB cont={_round_val(r.cont_sw)} (|Δcont|={float(r.abs_dcont_ord):.2f})"
        },
    )

    # 5. Chiral ordering m1_adj
    add_df(
        ana / "ordering_impact_m1_adj.csv", "chiral", "m1_adj", "ternary", "compare", 25,
        lambda r: {
            "a": int(r.rule_a), "b": int(r.rule_b), "c": int(r.rule_c), "d": -1,
            "cls": str(r.class_combo), "tier": str(r.tier_combo),
            "m_prev": _round_val(r.m2_zlib), "m_cur": _round_val(r.m2_zlib_sw),
            "delta": _round_val(r.abs_dzlib_ord), "cont": _round_val(r.contained_cond),
            "note": f"|Δcont|={float(r.abs_dcont_ord):.2f}"
        },
    )

    # 6. Stage 3 quaternary emergent rebounds & quenches
    add_df(
        ana / "top_emergent_stage3_quaternary.csv", "q_emergent", "d8_nested_d", "quaternary", "single", 25,
        lambda r: {
            "a": int(r.rule_a), "b": int(r.rule_b), "c": int(r.rule_c), "d": int(r.rule_d),
            "cls": str(r.class_combo), "tier": str(r.tier_combo),
            "m_prev": _round_val(r.m2_zlib), "m_cur": _round_val(r.m3_zlib),
            "delta": _round_val(r.delta_zlib), "cont": _round_val(r.contained_cond),
            "note": f"from {r.cohort_tag}"
        },
    )
    add_df(
        ana / "top_quenched_stage3_quaternary.csv", "q_quenched", "d8_nested_d", "quaternary", "single", 25,
        lambda r: {
            "a": int(r.rule_a), "b": int(r.rule_b), "c": int(r.rule_c), "d": int(r.rule_d),
            "cls": str(r.class_combo), "tier": str(r.tier_combo),
            "m_prev": _round_val(r.m2_zlib), "m_cur": _round_val(r.m3_zlib),
            "delta": _round_val(r.delta_zlib), "cont": _round_val(r.contained_cond),
            "note": f"from {r.cohort_tag}"
        },
    )

    # 7. d8_local invaded rows straight from parquet (Rule 73)
    s2_pq = MULTICLASS_ROOT / "results" / "stage2_ternary" / "ternary_cascade_summary.parquet"
    if s2_pq.exists():
        s2 = pd.read_parquet(s2_pq)
        inv = s2[(s2["layout"] == "d8_local") & (s2["regime"] == "invaded")].sort_values("contained_cond").head(25)
        for _, r in inv.iterrows():
            presets.append({
                "cat": "d8_local_inv", "layout": "d8_local", "stage": "ternary", "view": "single",
                "a": int(r.rule_a), "b": int(r.rule_b), "c": int(r.rule_c), "d": -1,
                "cls": str(r.class_combo), "tier": str(r.tier_combo),
                "m_prev": _round_val(r.m1_zlib), "m_cur": _round_val(r.m2_zlib),
                "delta": _round_val(r.delta_zlib), "cont": _round_val(r.contained_cond),
                "note": f"speed={float(r.spread_speed_cond):.3f}, w={float(r.width_final_cond):.1f}"
            })

    # 8. Async CRN fragile highlights (α = 0.5)
    s4_pq = MULTICLASS_ROOT / "results" / "async" / "async_cascade_summary.parquet"
    if s4_pq.exists():
        s4 = pd.read_parquet(s4_pq)
        frag = s4[(s4["stage"] == "ternary") & (s4["layout"] == "m1_adj") & (s4["alpha"] == 0.5) & (s4["n_nontrivial"] > 0)].sort_values("contained_cond").head(20)
        for _, r in frag.iterrows():
            presets.append({
                "cat": "async_fragile", "layout": "m1_adj", "stage": "ternary", "view": "single",
                "a": int(r.rule_a), "b": int(r.rule_b), "c": int(r.rule_c), "d": -1,
                "cls": str(r.class_combo), "tier": str(r.tier_combo),
                "m_prev": _round_val(r.ctrl_conv_frac), "m_cur": _round_val(r.test_conv_frac),
                "delta": _round_val(r.delta_conv_frac), "cont": _round_val(r.contained_cond),
                "asyncAlpha": 0.5,
                "note": f"α=0.5 CRN, A-froz={float(r.a_only_frozen):.2f}"
            })

    return presets


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Multi-Class Sequential ECA Explorer</title>
<style>
  :root {
    --bg: #f6f7f9;
    --card: #ffffff;
    --border: #d9dde4;
    --text: #18202c;
    --muted: #5a6577;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --red: #dc2626;
    --indigo: #4f46e5;
    --green: #059669;
    --amber: #d97706;
    --ruleA: #e2e8f0;
    --ruleB: #2563eb;
    --ruleC: #dc2626;
    --ruleD: #059669;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    font-size: 13.5px;
    line-height: 1.4;
  }
  header {
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 12px 20px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  header h1 {
    margin: 0;
    font-size: 16.5px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }
  header .sub {
    color: var(--muted);
    font-size: 12px;
    margin-top: 2px;
  }
  .badge {
    display: inline-block;
    font-size: 11px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 999px;
    background: #eef2ff;
    color: #3730a3;
    border: 1px solid #c7d2fe;
  }
  .badge.ok { background: #ecfdf5; color: #065f46; border-color: #a7f3d0; }
  .badge.warn { background: #fef3c7; color: #92400e; border-color: #fde68a; }
  .badge.bad { background: #fef2f2; color: #991b1b; border-color: #fecaca; }

  main {
    max-width: 1460px;
    margin: 0 auto;
    padding: 14px 18px 36px;
    display: grid;
    gap: 14px;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 13px 15px;
    box-shadow: var(--shadow);
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 14px;
    align-items: end;
  }
  .ctrl {
    display: flex;
    flex-direction: column;
    gap: 3px;
  }
  .ctrl label {
    font-size: 11px;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }
  select, input[type="number"], input[type="text"] {
    height: 31px;
    padding: 0 8px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: #fff;
    color: var(--text);
    font-size: 12.5px;
    font-family: inherit;
  }
  input[type="number"] { width: 72px; font-variant-numeric: tabular-nums; }
  button {
    height: 31px;
    padding: 0 11px;
    border: 1px solid var(--border);
    border-radius: 6px;
    background: #fff;
    color: var(--text);
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover { background: #f1f5f9; border-color: #94a3b8; }
  button.primary {
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }
  button.primary:hover { background: #1d4ed8; }
  button.active {
    background: var(--accent-soft);
    color: var(--accent);
    border-color: #93c5fd;
  }
  .btn-group { display: flex; gap: 4px; align-items: center; }

  .rule-tag-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 14px;
    align-items: center;
    margin-top: 10px;
    padding-top: 9px;
    border-top: 1px solid #eef0f4;
    font-size: 12px;
  }
  .swatch {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 2px;
    margin-right: 4px;
    vertical-align: -1px;
    border: 1px solid rgba(0,0,0,0.15);
  }

  .metrics-bar {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(128px, 1fr));
    gap: 8px;
  }
  .metric {
    background: #f8fafc;
    border: 1px solid #e5e9f0;
    border-radius: 7px;
    padding: 7px 10px;
  }
  .metric .k {
    font-size: 10.5px;
    color: var(--muted);
    font-weight: 600;
    letter-spacing: 0.02em;
  }
  .metric .v {
    font-size: 15px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    margin-top: 1px;
  }
  .metric .d {
    font-size: 11px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }

  .canvas-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
  }
  @media (max-width: 980px) {
    .canvas-grid { grid-template-columns: 1fr; }
  }
  .panel {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .panel-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 12px;
    font-weight: 700;
  }
  .panel-head span.meta { font-weight: 400; color: var(--muted); font-size: 11px; }
  .rule-strip {
    width: 100%;
    height: 10px;
    display: block;
    border: 1px solid #cbd5e1;
    border-bottom: none;
    image-rendering: pixelated;
  }
  canvas.spacetime {
    width: 100%;
    height: auto;
    display: block;
    border: 1px solid #cbd5e1;
    background: #fff;
    image-rendering: pixelated;
    cursor: crosshair;
  }
  .axis-row {
    display: flex;
    justify-content: space-between;
    font-size: 10.5px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }
  .hover-info {
    font-size: 12px;
    color: var(--muted);
    margin-top: 6px;
    min-height: 18px;
    font-variant-numeric: tabular-nums;
  }

  /* Browser Table */
  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 10px;
  }
  .tab {
    height: 28px;
    padding: 0 10px;
    font-size: 12px;
    border-radius: 999px;
  }
  .table-toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
  }
  .table-wrap {
    max-height: 360px;
    overflow: auto;
    border: 1px solid #e2e8f0;
    border-radius: 7px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }
  thead th {
    position: sticky;
    top: 0;
    background: #f1f5f9;
    text-align: left;
    padding: 6px 8px;
    border-bottom: 1px solid #cbd5e1;
    font-size: 11px;
    text-transform: uppercase;
    color: #334155;
    cursor: pointer;
    user-select: none;
    white-space: nowrap;
  }
  tbody td {
    padding: 5px 8px;
    border-bottom: 1px solid #eef2f6;
    white-space: nowrap;
  }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: #eff6ff; }
  tbody tr.selected { background: #dbeafe; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 11.5px; }
  .pos { color: var(--red); font-weight: 600; }
  .neg { color: var(--indigo); font-weight: 600; }
  .check-inline { display: flex; align-items: center; gap: 5px; font-size: 12px; color: var(--text); height: 31px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Multi-Class Sequential ECA Explorer <span class="badge ok">100% Offline • Exact Infinite-Lattice Window</span></h1>
    <div class="sub">Live rule-map cascade simulator (<code>M1 = A+B</code> → <code>M2 = +C</code> → <code>M3 = +D</code>) with interior <code>W_obs = 256</code> window — zero boundary contact, zero stored PNGs.</div>
  </div>
  <div id="sizingBadge" class="badge">N = 1280 • [512:768] • Margin 512 ≥ 500</div>
</header>

<main>
  <!-- Controls -->
  <section class="card">
    <div class="controls">
      <div class="ctrl">
        <label>Layout / Stage</label>
        <select id="layoutSel">
          <option value="d8_nested">Stage 2: d8_nested (B@0::8, C@4::8)</option>
          <option value="m1_adj">Stage 2: m1_adj (B@639, C@640)</option>
          <option value="d8_local">Stage 2: d8_local (B@0::8, C@644)</option>
          <option value="d8_nested_d">Stage 3: d8_nested_d (+D@2::8)</option>
          <option value="m1_adj_d">Stage 3: m1_adj_d (B,C,D @ 895–897)</option>
        </select>
      </div>

      <div class="ctrl"><label>Base A</label><select id="ruleA"></select></div>
      <div class="ctrl"><label>Rule B</label><select id="ruleB"></select></div>
      <div class="ctrl"><label>Rule C</label><select id="ruleC"></select></div>
      <div class="ctrl" id="ruleDWrap" style="display:none;"><label>Rule D</label><select id="ruleD"></select></div>

      <div class="ctrl">
        <label>Update Mode</label>
        <select id="updateMode">
          <option value="sync">Synchronous (α = 1.0)</option>
          <option value="async">Async CRN (α &lt; 1)</option>
        </select>
      </div>
      <div class="ctrl" id="alphaWrap" style="display:none;">
        <label>Alpha (α)</label>
        <select id="alphaSel">
          <option value="0.2">0.2</option>
          <option value="0.5" selected>0.5</option>
          <option value="0.8">0.8</option>
        </select>
      </div>

      <div class="ctrl">
        <label>Seed</label>
        <div class="btn-group">
          <button id="seedPrev" title="Previous seed">−</button>
          <input id="seedInput" type="number" value="0" min="0" max="9999" />
          <button id="seedNext" title="Next seed">+</button>
          <button id="seedRand" title="Random seed">🎲</button>
        </div>
      </div>

      <div class="ctrl">
        <label>View</label>
        <div class="btn-group">
          <button id="viewSingle" class="active">Ctrl / Test / Diff</button>
          <button id="viewCompare">A→B→C vs A→C→B</button>
        </div>
      </div>

      <div class="ctrl">
        <label>&nbsp;</label>
        <div class="btn-group">
          <button id="swapBC" title="Swap B and C">⇄ Swap B↔C</button>
          <button id="runBtn" class="primary">Run</button>
          <button id="exportBtn" title="Export PNG snapshot">PNG</button>
        </div>
      </div>
    </div>

    <div class="rule-tag-row">
      <span><span class="swatch" style="background:var(--ruleA);"></span><strong>A</strong> (base)</span>
      <span><span class="swatch" style="background:var(--ruleB);"></span><strong>B</strong> (1st foreign)</span>
      <span><span class="swatch" style="background:var(--ruleC);"></span><strong>C</strong> (2nd foreign)</span>
      <span><span class="swatch" style="background:var(--ruleD);"></span><strong>D</strong> (3rd foreign)</span>
      <label class="check-inline" style="margin-left:auto;"><input type="checkbox" id="showFullTimeline" /> Show full burn-in timeline (dashed line = injection)</label>
      <label class="check-inline"><input type="checkbox" id="unlockAllRules" /> Unlock all 0–255 rules (incl. III/IV)</label>
    </div>
  </section>

  <!-- Live Metrics -->
  <section class="metrics-bar" id="metricsBar"></section>

  <!-- Canvases -->
  <section class="card">
    <div class="canvas-grid">
      <div class="panel">
        <div class="panel-head"><span id="title0">Control</span><span class="meta" id="meta0"></span></div>
        <canvas id="strip0" class="rule-strip" width="256" height="1"></canvas>
        <canvas id="cv0" class="spacetime" width="256" height="250"></canvas>
        <div class="axis-row"><span id="ax0L">512</span><span id="ax0M">640</span><span id="ax0R">767</span></div>
      </div>
      <div class="panel">
        <div class="panel-head"><span id="title1">Injected</span><span class="meta" id="meta1"></span></div>
        <canvas id="strip1" class="rule-strip" width="256" height="1"></canvas>
        <canvas id="cv1" class="spacetime" width="256" height="250"></canvas>
        <div class="axis-row"><span id="ax1L">512</span><span id="ax1M">640</span><span id="ax1R">767</span></div>
      </div>
      <div class="panel">
        <div class="panel-head"><span id="title2">Pointwise Diff |Test − Ctrl|</span><span class="meta" id="meta2"></span></div>
        <canvas id="strip2" class="rule-strip" width="256" height="1"></canvas>
        <canvas id="cv2" class="spacetime" width="256" height="250"></canvas>
        <div class="axis-row"><span id="ax2L">512</span><span id="ax2M">640</span><span id="ax2R">767</span></div>
      </div>
    </div>
    <div class="hover-info" id="hoverInfo">Hover over any spacetime diagram to inspect exact (column, timestep, assigned rule, cell value). Click any preset below to load.</div>
  </section>

  <!-- Verified Results Browser -->
  <section class="card">
    <div class="table-toolbar">
      <div class="tabs" id="catTabs"></div>
      <input id="searchBox" type="text" placeholder="Search rule, class (I+II+II), tier (A+B+C)..." style="width:270px;" />
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th data-col="cat">Category</th>
            <th data-col="layout">Layout</th>
            <th data-col="seq">Cascade</th>
            <th data-col="cls">Class Mix</th>
            <th data-col="tier">Tier</th>
            <th data-col="m_prev">Prev Metric</th>
            <th data-col="m_cur">New Metric</th>
            <th data-col="delta">Δ / Gap</th>
            <th data-col="cont">Cont.</th>
            <th>Details</th>
          </tr>
        </thead>
        <tbody id="presetBody"></tbody>
      </table>
    </div>
  </section>
</main>

<script>
const ROBUST_RULES = __ROBUST_RULES_JSON__;
const PRESETS = __PRESETS_JSON__;

const CAT_LABELS = {
  all: "All Highlights",
  emergent: "Top Emergent (M2)",
  quenched: "Top Quenched (M2)",
  synergy: "Synergistic Collapse (m1_adj)",
  d8_local_inv: "d8_local Invaded",
  hysteresis: "Path-Order Hysteresis",
  chiral: "Chiral Ordering (m1_adj)",
  q_emergent: "Stage-3 Emergent (+D)",
  q_quenched: "Stage-3 Quenched (+D)",
  async_fragile: "Async Fragile (α=0.5)"
};

const TIER_SHORT = { convergent_25: "C", active_11: "A", async_broken_3: "B" };
const RULE_META = new Map(ROBUST_RULES.map(r => [r.rule, r]));

// Build 256x8 LUT
const LUT = new Uint8Array(256 * 8);
for (let r = 0; r < 256; r++) {
  for (let i = 0; i < 8; i++) LUT[(r << 3) | i] = (r >> i) & 1;
}

// Fast deterministic PRNG (Mulberry32)
function makeRng(seed) {
  let a = seed >>> 0;
  return function() {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function hashSeed(...nums) {
  let h = 2166136261 >>> 0;
  for (const n of nums) {
    h ^= (n + 0x9e3779b9) >>> 0;
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function stepSync(cur, nxt, ruleMap, N) {
  let left = cur[N - 1];
  for (let i = 0; i < N; i++) {
    const c = cur[i];
    const right = (i + 1 === N) ? cur[0] : cur[i + 1];
    nxt[i] = LUT[(ruleMap[i] << 3) | (left << 2) | (c << 1) | right];
    left = c;
  }
}

function stepAsyncCRN(curA, nxtA, curB, nxtB, rmA, rmB, N, alpha, rng) {
  let lA = curA[N - 1], lB = curB[N - 1];
  for (let i = 0; i < N; i++) {
    const cA = curA[i], rA = (i + 1 === N) ? curA[0] : curA[i + 1];
    const cB = curB[i], rB = (i + 1 === N) ? curB[0] : curB[i + 1];
    const fire = rng() < alpha;
    if (fire) {
      nxtA[i] = LUT[(rmA[i] << 3) | (lA << 2) | (cA << 1) | rA];
      nxtB[i] = LUT[(rmB[i] << 3) | (lB << 2) | (cB << 1) | rB];
    } else {
      nxtA[i] = cA;
      nxtB[i] = cB;
    }
    lA = cA; lB = cB;
  }
}

function stepAsyncSingle(cur, nxt, rm, N, alpha, rng) {
  let l = cur[N - 1];
  for (let i = 0; i < N; i++) {
    const c = cur[i], r = (i + 1 === N) ? cur[0] : cur[i + 1];
    nxt[i] = (rng() < alpha) ? LUT[(rm[i] << 3) | (l << 2) | (c << 1) | r] : c;
    l = c;
  }
}

function buildConfig(layout) {
  const isQuat = (layout === "d8_nested_d" || layout === "m1_adj_d");
  const N = isQuat ? 1792 : 1280;
  const W = 256;
  const center = N >> 1;
  const x0 = center - (W >> 1);
  const x1 = x0 + W;
  const tBurn1 = 250, tBurn2 = isQuat ? 250 : 0, tEval = 250;
  const tTotal = tBurn1 + tBurn2 + tEval;
  return { N, W, center, x0, x1, tBurn1, tBurn2, tEval, tTotal, isQuat };
}

function buildRuleMaps(layout, a, b, c, d) {
  const cfg = buildConfig(layout);
  const { N, center } = cfg;
  const rm1 = new Uint8Array(N).fill(a);
  const rm2 = new Uint8Array(N);
  const rm3 = new Uint8Array(N);
  const roleCtrl = new Uint8Array(N); // 0=A, 1=B, 2=C, 3=D
  const roleTest = new Uint8Array(N);

  if (layout === "m1_adj") {
    rm1[center - 1] = b; roleCtrl[center - 1] = 1;
    rm2.set(rm1); roleTest.set(roleCtrl);
    rm2[center] = c; roleTest[center] = 2;
    return { cfg, maps: [rm1, rm2], ctrlMap: rm1, testMap: rm2, roleCtrl, roleTest, centerCol: center, isLocal: true };
  }
  if (layout === "d8_local") {
    for (let i = 0; i < N; i += 8) { rm1[i] = b; roleCtrl[i] = 1; }
    rm2.set(rm1); roleTest.set(roleCtrl);
    rm2[center + 4] = c; roleTest[center + 4] = 2;
    return { cfg, maps: [rm1, rm2], ctrlMap: rm1, testMap: rm2, roleCtrl, roleTest, centerCol: center + 4, isLocal: true };
  }
  if (layout === "d8_nested") {
    for (let i = 0; i < N; i += 8) { rm1[i] = b; roleCtrl[i] = 1; }
    rm2.set(rm1); roleTest.set(roleCtrl);
    for (let i = 4; i < N; i += 8) { rm2[i] = c; roleTest[i] = 2; }
    return { cfg, maps: [rm1, rm2], ctrlMap: rm1, testMap: rm2, roleCtrl, roleTest, centerCol: center, isLocal: false };
  }
  if (layout === "m1_adj_d") {
    rm1[center - 1] = b;
    rm2.set(rm1); rm2[center] = c;
    roleCtrl[center - 1] = 1; roleCtrl[center] = 2;
    rm3.set(rm2); roleTest.set(roleCtrl);
    rm3[center + 1] = d; roleTest[center + 1] = 3;
    return { cfg, maps: [rm1, rm2, rm3], ctrlMap: rm2, testMap: rm3, roleCtrl, roleTest, centerCol: center + 1, isLocal: true };
  }
  // d8_nested_d
  for (let i = 0; i < N; i += 8) rm1[i] = b;
  rm2.set(rm1);
  for (let i = 0; i < N; i += 8) roleCtrl[i] = 1;
  for (let i = 4; i < N; i += 8) { rm2[i] = c; roleCtrl[i] = 2; }
  rm3.set(rm2); roleTest.set(roleCtrl);
  for (let i = 2; i < N; i += 8) { rm3[i] = d; roleTest[i] = 3; }
  return { cfg, maps: [rm1, rm2, rm3], ctrlMap: rm2, testMap: rm3, roleCtrl, roleTest, centerCol: center, isLocal: false };
}

function simulateCascade(layout, a, b, c, d, seedIdx, mode, alpha, showFull) {
  const info = buildRuleMaps(layout, a, b, c, d);
  const { cfg, maps, ctrlMap, testMap, centerCol, isLocal } = info;
  const { N, W, x0, tBurn1, tBurn2, tEval, isQuat } = cfg;

  const initRng = makeRng(hashSeed(20261227, isQuat ? 300 : 200, a, seedIdx));
  const init = new Uint8Array(N);
  for (let i = 0; i < N; i++) init[i] = initRng() < 0.5 ? 1 : 0;

  const crnRng = makeRng(hashSeed(20261227, 777, a, b, c, d, seedIdx, Math.round(alpha * 100)));
  const isAsync = (mode === "async" && alpha < 0.999);
  const scale = isAsync ? Math.round(1 / alpha) : 1; // display 1 row per effective sweep

  const rows = showFull ? (tBurn1 + tBurn2 + tEval) : tEval;
  const ctrlGrid = new Uint8Array(rows * W);
  const testGrid = new Uint8Array(rows * W);
  const evalCtrlFullEnd = new Uint8Array(N);
  const evalTestFullEnd = new Uint8Array(N);

  let cur1 = init.slice(), nxt1 = new Uint8Array(N);
  let rowPtr = 0;
  function writeRow(srcCtrl, srcTest) {
    const base = rowPtr * W;
    for (let j = 0; j < W; j++) {
      ctrlGrid[base + j] = srcCtrl[x0 + j];
      testGrid[base + j] = srcTest[x0 + j];
    }
    rowPtr++;
  }

  // Burn 1: M1
  for (let t = 0; t < tBurn1; t++) {
    for (let s = 0; s < scale; s++) {
      if (isAsync) stepAsyncSingle(cur1, nxt1, maps[0], N, alpha, crnRng);
      else stepSync(cur1, nxt1, maps[0], N);
      const tmp = cur1; cur1 = nxt1; nxt1 = tmp;
    }
    if (showFull) writeRow(cur1, cur1);
  }
  // Burn 2: M2 (if quaternary)
  if (isQuat) {
    for (let t = 0; t < tBurn2; t++) {
      for (let s = 0; s < scale; s++) {
        if (isAsync) stepAsyncSingle(cur1, nxt1, maps[1], N, alpha, crnRng);
        else stepSync(cur1, nxt1, maps[1], N);
        const tmp = cur1; cur1 = nxt1; nxt1 = tmp;
      }
      if (showFull) writeRow(cur1, cur1);
    }
  }

  // Branch: Control vs Test with CRN
  let cCur = cur1.slice(), cNxt = new Uint8Array(N);
  let tCur = cur1.slice(), tNxt = new Uint8Array(N);
  for (let t = 0; t < tEval; t++) {
    for (let s = 0; s < scale; s++) {
      if (isAsync) stepAsyncCRN(cCur, cNxt, tCur, tNxt, ctrlMap, testMap, N, alpha, crnRng);
      else { stepSync(cCur, cNxt, ctrlMap, N); stepSync(tCur, tNxt, testMap, N); }
      let tmp = cCur; cCur = cNxt; cNxt = tmp;
      tmp = tCur; tCur = tNxt; tNxt = tmp;
    }
    writeRow(cCur, tCur);
  }
  evalCtrlFullEnd.set(cCur);
  evalTestFullEnd.set(tCur);

  // Metrics on final 50 rows of eval window (interior W=256)
  const tailStart = rows - Math.min(50, tEval);
  const metrics = computeWindowMetrics(testGrid, ctrlGrid, W, rows, tailStart, evalCtrlFullEnd, evalTestFullEnd, ctrlMap, testMap, N, centerCol, isLocal, tEval);
  return { info, rows, ctrlGrid, testGrid, metrics, injLines: showFull ? (isQuat ? [tBurn1, tBurn1 + tBurn2] : [tBurn1]) : [] };
}

function computeWindowMetrics(testGrid, ctrlGrid, W, rows, tailStart, ctrlEnd, testEnd, ctrlMap, testMap, N, centerCol, isLocal, tEval) {
  let onesT = 0, onesC = 0, actT = 0, actPairs = 0, diffTail = 0;
  const counts4T = new Float64Array(16);
  const counts3T = new Float64Array(8);
  const counts4C = new Float64Array(16);
  let tot4 = 0, tot3 = 0;

  for (let r = tailStart; r < rows; r++) {
    const off = r * W;
    for (let j = 0; j < W; j++) {
      const tv = testGrid[off + j], cv = ctrlGrid[off + j];
      onesT += tv; onesC += cv;
      if (tv !== cv) diffTail++;
      if (r > tailStart && tv !== testGrid[off - W + j]) actT++;
      if (j <= W - 4) {
        counts4T[(tv << 3) | (testGrid[off + j + 1] << 2) | (testGrid[off + j + 2] << 1) | testGrid[off + j + 3]]++;
        counts4C[(cv << 3) | (ctrlGrid[off + j + 1] << 2) | (ctrlGrid[off + j + 2] << 1) | ctrlGrid[off + j + 3]]++;
        tot4++;
      }
      if (j <= W - 3) {
        counts3T[(tv << 2) | (testGrid[off + j + 1] << 1) | testGrid[off + j + 2]]++;
        tot3++;
      }
    }
    if (r > tailStart) actPairs += W;
  }
  const nTail = (rows - tailStart) * W;
  const entropy = (arr, tot) => {
    let h = 0;
    for (let i = 0; i < arr.length; i++) {
      if (arr[i] > 0) { const p = arr[i] / tot; h -= p * Math.log2(p); }
    }
    return h;
  };
  const H4T = entropy(counts4T, tot4);
  const H4C = entropy(counts4C, tot4);
  const H3T = entropy(counts3T, tot3);
  const rhoT = onesT / nTail, rhoC = onesC / nTail;

  // Circularly unwrapped final diff span
  const half = N >> 1;
  let first = -1, last = -1, diffCnt = 0, nonInjDiff = 0, nonInjTot = 0;
  for (let i = 0; i < N; i++) {
    const idx = ((centerCol - half) + i + N * 4) % N;
    const d = ctrlEnd[idx] !== testEnd[idx];
    if (d) {
      diffCnt++;
      if (first === -1) first = i;
      last = i;
    }
    if (ctrlMap[idx] === testMap[idx]) {
      nonInjTot++;
      if (d) nonInjDiff++;
    }
  }
  const width = diffCnt > 0 ? (last - first + 1) : 0;
  const speed = Math.max(0, (width - 1) / (2 * Math.max(1, tEval - 1)));
  const contained = isLocal ? (width <= 13 || speed <= 0.05) : (nonInjDiff / Math.max(1, nonInjTot) <= 0.08);
  const healed = (width === 0);

  return {
    rhoT, rhoC,
    h4T: H4T / 4, h4C: H4C / 4,
    dhT: Math.max(0, H4T - H3T),
    actT: actPairs > 0 ? actT / actPairs : 0,
    diffTailFrac: diffTail / nTail,
    nonInjHam: nonInjDiff / Math.max(1, nonInjTot),
    width, speed, contained, healed, isLocal, diffCnt
  };
}

function drawRuleStrip(canvasId, roleArr, x0, W) {
  const cv = document.getElementById(canvasId);
  cv.width = W; cv.height = 1;
  const ctx = cv.getContext("2d");
  const img = ctx.createImageData(W, 1);
  const palette = [[226,232,240], [37,99,235], [220,38,38], [5,150,105]];
  for (let j = 0; j < W; j++) {
    const col = palette[roleArr[x0 + j]] || palette[0];
    const p = j * 4;
    img.data[p] = col[0]; img.data[p+1] = col[1]; img.data[p+2] = col[2]; img.data[p+3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

function drawBinary(canvasId, grid, W, rows, injLines) {
  const cv = document.getElementById(canvasId);
  cv.width = W; cv.height = rows;
  const ctx = cv.getContext("2d");
  const img = ctx.createImageData(W, rows);
  const d = img.data;
  for (let i = 0; i < W * rows; i++) {
    const v = grid[i] ? 20 : 252;
    const p = i * 4;
    d[p] = v; d[p+1] = v; d[p+2] = v; d[p+3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  if (injLines && injLines.length) {
    ctx.strokeStyle = "rgba(220,38,38,0.85)";
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1;
    for (const y of injLines) {
      ctx.beginPath(); ctx.moveTo(0, y + 0.5); ctx.lineTo(W, y + 0.5); ctx.stroke();
    }
    ctx.setLineDash([]);
  }
}

function drawDiff(canvasId, gridA, gridB, W, rows, injLines) {
  const cv = document.getElementById(canvasId);
  cv.width = W; cv.height = rows;
  const ctx = cv.getContext("2d");
  const img = ctx.createImageData(W, rows);
  const d = img.data;
  for (let i = 0; i < W * rows; i++) {
    const diff = gridA[i] !== gridB[i];
    const p = i * 4;
    if (diff) { d[p] = 250; d[p+1] = 204; d[p+2] = 21; }
    else { d[p] = 15; d[p+1] = 23; d[p+2] = 42; }
    d[p+3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  if (injLines && injLines.length) {
    ctx.strokeStyle = "rgba(248,113,113,0.9)";
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1;
    for (const y of injLines) {
      ctx.beginPath(); ctx.moveTo(0, y + 0.5); ctx.lineTo(W, y + 0.5); ctx.stroke();
    }
    ctx.setLineDash([]);
  }
}

// State & UI
let currentView = "single";
let currentCat = "all";
let sortCol = "delta";
let sortDesc = true;
let lastSim = null;
let selectedRowIdx = -1;

function populateRuleSelects(unlockAll) {
  const ids = ["ruleA", "ruleB", "ruleC", "ruleD"];
  const prev = ids.map(id => parseInt(document.getElementById(id).value, 10));
  const defaults = [73, 32, 33, 160];
  for (let k = 0; k < ids.length; k++) {
    const sel = document.getElementById(ids[k]);
    sel.innerHTML = "";
    if (!unlockAll) {
      for (const r of ROBUST_RULES) {
        const opt = document.createElement("option");
        opt.value = r.rule;
        opt.textContent = `${r.rule} (${r.cls}, ${TIER_SHORT[r.tier]})`;
        sel.appendChild(opt);
      }
    } else {
      for (let r = 0; r <= 255; r++) {
        const m = RULE_META.get(r);
        const opt = document.createElement("option");
        opt.value = r;
        opt.textContent = m ? `${r} (${m.cls}, ${TIER_SHORT[m.tier]})` : `${r}`;
        sel.appendChild(opt);
      }
    }
    const want = (!isNaN(prev[k]) && [...sel.options].some(o => +o.value === prev[k])) ? prev[k] : defaults[k];
    sel.value = want;
  }
}

function syncControlVisibility() {
  const layout = document.getElementById("layoutSel").value;
  const isQuat = (layout === "d8_nested_d" || layout === "m1_adj_d");
  document.getElementById("ruleDWrap").style.display = isQuat ? "flex" : "none";
  document.getElementById("alphaWrap").style.display = document.getElementById("updateMode").value === "async" ? "flex" : "none";
  const cfg = buildConfig(layout);
  const margin = (cfg.N - cfg.W) >> 1;
  document.getElementById("sizingBadge").textContent = `N = ${cfg.N} • [${cfg.x0}:${cfg.x1}] • Margin ${margin} ≥ ${cfg.tTotal}`;
  for (let i = 0; i < 3; i++) {
    document.getElementById(`ax${i}L`).textContent = cfg.x0;
    document.getElementById(`ax${i}M`).textContent = cfg.center;
    document.getElementById(`ax${i}R`).textContent = cfg.x1 - 1;
  }
}

function renderMetrics(m, extraHtml = "") {
  const statusBadge = m.healed
    ? `<span class="badge ok">Healed (w=0)</span>`
    : (m.contained ? `<span class="badge ok">Contained</span>` : `<span class="badge bad">Invaded</span>`);
  document.getElementById("metricsBar").innerHTML = `
    <div class="metric"><div class="k">Status</div><div class="v">${statusBadge}</div><div class="d">${m.isLocal ? "localized" : "periodic"}</div></div>
    <div class="metric"><div class="k">Density ρ</div><div class="v">${m.rhoT.toFixed(3)}</div><div class="d">ctrl ${m.rhoC.toFixed(3)}</div></div>
    <div class="metric"><div class="k">Block Ent. h₄</div><div class="v">${m.h4T.toFixed(3)}</div><div class="d">Δ ${(m.h4T - m.h4C >= 0 ? "+" : "")}${(m.h4T - m.h4C).toFixed(3)}</div></div>
    <div class="metric"><div class="k">Ent. Rate Δh</div><div class="v">${m.dhT.toFixed(3)}</div><div class="d">bits/cell</div></div>
    <div class="metric"><div class="k">Activity a</div><div class="v">${m.actT.toFixed(3)}</div><div class="d">flip frac</div></div>
    <div class="metric"><div class="k">Non-Inj. d</div><div class="v">${m.nonInjHam.toFixed(3)}</div><div class="d">tail ${(m.diffTailFrac*100).toFixed(1)}%</div></div>
    <div class="metric"><div class="k">Span / Speed</div><div class="v">${m.isLocal ? `${m.width} / ${m.speed.toFixed(3)}` : "periodic"}</div><div class="d">${m.diffCnt} final diffs</div></div>
    ${extraHtml}
  `;
}

function run() {
  syncControlVisibility();
  const layout = document.getElementById("layoutSel").value;
  const a = parseInt(document.getElementById("ruleA").value, 10);
  const b = parseInt(document.getElementById("ruleB").value, 10);
  const c = parseInt(document.getElementById("ruleC").value, 10);
  const d = parseInt(document.getElementById("ruleD").value, 10);
  const seed = parseInt(document.getElementById("seedInput").value, 10) || 0;
  const mode = document.getElementById("updateMode").value;
  const alpha = mode === "async" ? parseFloat(document.getElementById("alphaSel").value) : 1.0;
  const showFull = document.getElementById("showFullTimeline").checked;
  const isQuat = (layout === "d8_nested_d" || layout === "m1_adj_d");

  const t0 = performance.now();
  const s1 = simulateCascade(layout, a, b, c, d, seed, mode, alpha, showFull);
  const { cfg } = s1.info;

  if (currentView === "single") {
    drawRuleStrip("strip0", s1.info.roleCtrl, cfg.x0, cfg.W);
    drawRuleStrip("strip1", s1.info.roleTest, cfg.x0, cfg.W);
    drawRuleStrip("strip2", s1.info.roleTest, cfg.x0, cfg.W);
    drawBinary("cv0", s1.ctrlGrid, cfg.W, s1.rows, s1.injLines);
    drawBinary("cv1", s1.testGrid, cfg.W, s1.rows, s1.injLines);
    drawDiff("cv2", s1.ctrlGrid, s1.testGrid, cfg.W, s1.rows, s1.injLines);
    document.getElementById("title0").textContent = isQuat ? `M2 Control (${a}→${b}→${c})` : `M1 Control (${a}→${b})`;
    document.getElementById("title1").textContent = isQuat ? `M3 Injected (+D=${d})` : `M2 Injected (+C=${c})`;
    document.getElementById("title2").textContent = "Pointwise Diff |Test − Ctrl|";
    const dt = (performance.now() - t0).toFixed(1);
    document.getElementById("meta0").textContent = `h₄=${s1.metrics.h4C.toFixed(3)}`;
    document.getElementById("meta1").textContent = `h₄=${s1.metrics.h4T.toFixed(3)}`;
    document.getElementById("meta2").textContent = `${dt} ms`;
    renderMetrics(s1.metrics);
    lastSim = { s1, s2: null, layout, view: "single" };
  } else {
    const s2 = simulateCascade(layout, a, c, b, d, seed, mode, alpha, showFull);
    drawRuleStrip("strip0", s1.info.roleTest, cfg.x0, cfg.W);
    drawRuleStrip("strip1", s2.info.roleTest, cfg.x0, cfg.W);
    drawRuleStrip("strip2", s1.info.roleTest, cfg.x0, cfg.W);
    drawBinary("cv0", s1.testGrid, cfg.W, s1.rows, s1.injLines);
    drawBinary("cv1", s2.testGrid, cfg.W, s2.rows, s2.injLines);
    drawDiff("cv2", s1.testGrid, s2.testGrid, cfg.W, s2.rows, s1.injLines);
    let diffOrd = 0;
    for (let i = 0; i < s1.testGrid.length; i++) if (s1.testGrid[i] !== s2.testGrid[i]) diffOrd++;
    const ordFrac = diffOrd / s1.testGrid.length;
    const dt = (performance.now() - t0).toFixed(1);
    document.getElementById("title0").textContent = `Order 1: ${a}→${b}→${c}${isQuat ? "→"+d : ""}`;
    document.getElementById("title1").textContent = `Order 2: ${a}→${c}→${b}${isQuat ? "→"+d : ""}`;
    document.getElementById("title2").textContent = `Order Diff |ABC − ACB|`;
    document.getElementById("meta0").textContent = `h₄=${s1.metrics.h4T.toFixed(3)}, ρ=${s1.metrics.rhoT.toFixed(3)}`;
    document.getElementById("meta1").textContent = `h₄=${s2.metrics.h4T.toFixed(3)}, ρ=${s2.metrics.rhoT.toFixed(3)}`;
    document.getElementById("meta2").textContent = `${(ordFrac*100).toFixed(1)}% diff • ${dt} ms`;
    renderMetrics(s1.metrics, `<div class="metric"><div class="k">Order Diff</div><div class="v">${(ordFrac*100).toFixed(1)}%</div><div class="d">Δh₄ ${(s1.metrics.h4T - s2.metrics.h4T).toFixed(3)}</div></div>`);
    lastSim = { s1, s2, layout, view: "compare" };
  }
}

function attachHover(cvId, panelIdx) {
  const cv = document.getElementById(cvId);
  cv.addEventListener("mousemove", e => {
    if (!lastSim) return;
    const rect = cv.getBoundingClientRect();
    const x = Math.max(0, Math.min(cv.width - 1, Math.floor((e.clientX - rect.left) / rect.width * cv.width)));
    const y = Math.max(0, Math.min(cv.height - 1, Math.floor((e.clientY - rect.top) / rect.height * cv.height)));
    const { s1, s2 } = lastSim;
    const col = s1.info.cfg.x0 + x;
    const rm = (panelIdx === 0 && lastSim.view === "single") ? s1.info.ctrlMap
             : (panelIdx === 1 && lastSim.view === "compare" && s2) ? s2.info.testMap
             : s1.info.testMap;
    const roleArr = (panelIdx === 0 && lastSim.view === "single") ? s1.info.roleCtrl
                  : (panelIdx === 1 && lastSim.view === "compare" && s2) ? s2.info.roleTest
                  : s1.info.roleTest;
    const rNames = ["A", "B", "C", "D"];
    const tDisp = document.getElementById("showFullTimeline").checked ? y : (y + s1.info.cfg.tBurn1 + s1.info.cfg.tBurn2);
    const val = (panelIdx === 0) ? s1.ctrlGrid[y * cv.width + x]
              : (panelIdx === 1 && lastSim.view === "single") ? s1.testGrid[y * cv.width + x]
              : (panelIdx === 1 && s2) ? s2.testGrid[y * cv.width + x]
              : (s1.testGrid[y * cv.width + x] !== ((lastSim.view === "compare" && s2) ? s2.testGrid[y * cv.width + x] : s1.ctrlGrid[y * cv.width + x]) ? 1 : 0);
    document.getElementById("hoverInfo").textContent =
      `Panel ${panelIdx+1}  •  col = ${col}  •  t = ${tDisp}  •  role = ${rNames[roleArr[col]]} (Rule ${rm[col]})  •  state/diff = ${val}`;
  });
}

function buildTabs() {
  const wrap = document.getElementById("catTabs");
  wrap.innerHTML = "";
  for (const [key, label] of Object.entries(CAT_LABELS)) {
    const cnt = key === "all" ? PRESETS.length : PRESETS.filter(p => p.cat === key).length;
    if (cnt === 0) continue;
    const btn = document.createElement("button");
    btn.className = "tab" + (currentCat === key ? " active" : "");
    btn.textContent = `${label} (${cnt})`;
    btn.onclick = () => { currentCat = key; buildTabs(); renderTable(); };
    wrap.appendChild(btn);
  }
}

function renderTable() {
  const q = document.getElementById("searchBox").value.trim().toLowerCase();
  let rows = PRESETS.map((p, idx) => ({ ...p, _idx: idx, seq: p.d >= 0 ? `${p.a}→${p.b}→${p.c}→${p.d}` : `${p.a}→${p.b}→${p.c}` }));
  if (currentCat !== "all") rows = rows.filter(r => r.cat === currentCat);
  if (q) rows = rows.filter(r => `${r.cat} ${r.layout} ${r.seq} ${r.cls} ${r.tier} ${r.note}`.toLowerCase().includes(q));
  rows.sort((x, y) => {
    const vx = x[sortCol], vy = y[sortCol];
    if (vx == null && vy == null) return 0;
    if (vx == null) return 1;
    if (vy == null) return -1;
    const cmp = (typeof vx === "number" && typeof vy === "number") ? vx - vy : String(vx).localeCompare(String(vy));
    return sortDesc ? -cmp : cmp;
  });

  const tb = document.getElementById("presetBody");
  tb.innerHTML = "";
  for (const r of rows) {
    const tr = document.createElement("tr");
    if (r._idx === selectedRowIdx) tr.className = "selected";
    const dCls = r.delta > 0.05 ? "pos" : (r.delta < -0.05 ? "neg" : "");
    const dTxt = r.delta == null ? "—" : `${r.delta > 0 ? "+" : ""}${r.delta.toFixed(3)}`;
    tr.innerHTML = `
      <td>${CAT_LABELS[r.cat] || r.cat}</td>
      <td class="mono">${r.layout}</td>
      <td class="mono"><strong>${r.seq}</strong></td>
      <td class="mono">${r.cls}</td>
      <td class="mono">${r.tier}</td>
      <td class="mono">${r.m_prev == null ? "—" : r.m_prev.toFixed(3)}</td>
      <td class="mono">${r.m_cur == null ? "—" : r.m_cur.toFixed(3)}</td>
      <td class="mono ${dCls}">${dTxt}</td>
      <td class="mono">${r.cont == null ? "—" : r.cont.toFixed(3)}</td>
      <td style="color:#5a6577">${r.note || ""}</td>
    `;
    tr.onclick = () => {
      selectedRowIdx = r._idx;
      document.getElementById("layoutSel").value = r.layout;
      if (document.getElementById("unlockAllRules").checked) document.getElementById("unlockAllRules").checked = false, populateRuleSelects(false);
      document.getElementById("ruleA").value = r.a;
      document.getElementById("ruleB").value = r.b;
      document.getElementById("ruleC").value = r.c;
      if (r.d >= 0) document.getElementById("ruleD").value = r.d;
      if (r.asyncAlpha) {
        document.getElementById("updateMode").value = "async";
        document.getElementById("alphaSel").value = String(r.asyncAlpha);
      } else {
        document.getElementById("updateMode").value = "sync";
      }
      setView(r.view || "single");
      renderTable();
      run();
      window.scrollTo({ top: 0, behavior: "smooth" });
    };
    tb.appendChild(tr);
  }
}

function setView(v) {
  currentView = v;
  document.getElementById("viewSingle").classList.toggle("active", v === "single");
  document.getElementById("viewCompare").classList.toggle("active", v === "compare");
}

function exportPng() {
  const cv0 = document.getElementById("cv0"), cv1 = document.getElementById("cv1"), cv2 = document.getElementById("cv2");
  const gap = 10, pad = 12, head = 28;
  const out = document.createElement("canvas");
  out.width = pad * 2 + cv0.width * 3 + gap * 2;
  out.height = pad * 2 + head + cv0.height;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#ffffff"; ctx.fillRect(0, 0, out.width, out.height);
  ctx.fillStyle = "#111827"; ctx.font = "bold 12px sans-serif";
  [cv0, cv1, cv2].forEach((c, i) => {
    const x = pad + i * (cv0.width + gap);
    ctx.fillText(document.getElementById(`title${i}`).textContent, x, pad + 16);
    ctx.drawImage(c, x, pad + head);
  });
  const a = document.createElement("a");
  a.download = `multiclass_${document.getElementById("layoutSel").value}_${document.getElementById("ruleA").value}_${document.getElementById("ruleB").value}_${document.getElementById("ruleC").value}.png`;
  a.href = out.toDataURL("image/png");
  a.click();
}

// Wiring
populateRuleSelects(false);
["layoutSel", "ruleA", "ruleB", "ruleC", "ruleD", "updateMode", "alphaSel", "showFullTimeline"].forEach(id => {
  document.getElementById(id).addEventListener("change", run);
});
document.getElementById("unlockAllRules").addEventListener("change", e => {
  populateRuleSelects(e.target.checked);
  run();
});
document.getElementById("seedPrev").onclick = () => { const el = document.getElementById("seedInput"); el.value = Math.max(0, (+el.value||0) - 1); run(); };
document.getElementById("seedNext").onclick = () => { const el = document.getElementById("seedInput"); el.value = (+el.value||0) + 1; run(); };
document.getElementById("seedRand").onclick = () => { document.getElementById("seedInput").value = Math.floor(Math.random() * 10000); run(); };
document.getElementById("seedInput").addEventListener("change", run);
document.getElementById("swapBC").onclick = () => {
  const b = document.getElementById("ruleB"), c = document.getElementById("ruleC");
  const t = b.value; b.value = c.value; c.value = t; run();
};
document.getElementById("viewSingle").onclick = () => { setView("single"); run(); };
document.getElementById("viewCompare").onclick = () => { setView("compare"); run(); };
document.getElementById("runBtn").onclick = run;
document.getElementById("exportBtn").onclick = exportPng;
document.getElementById("searchBox").addEventListener("input", renderTable);
document.querySelectorAll("thead th[data-col]").forEach(th => {
  th.onclick = () => {
    const c = th.dataset.col;
    if (sortCol === c) sortDesc = !sortDesc;
    else { sortCol = c; sortDesc = true; }
    renderTable();
  };
});
attachHover("cv0", 0); attachHover("cv1", 1); attachHover("cv2", 2);

buildTabs();
renderTable();
run();
</script>
</body>
</html>
"""


def main() -> None:
    cfg = yaml.safe_load((MULTICLASS_ROOT / "config.yaml").read_text(encoding="utf-8"))
    robust_df = load_robust_rules(cfg)
    robust_list = [
        {"rule": int(r.rule), "cls": str(r.wolfram_ref), "tier": str(r.tier)}
        for r in robust_df.itertuples(index=False)
    ]
    presets = collect_presets(cfg)

    out_dir = MULTICLASS_ROOT / "results" / "explorer"
    out_dir.mkdir(parents=True, exist_ok=True)
    html = (
        HTML_TEMPLATE
        .replace("__ROBUST_RULES_JSON__", json.dumps(robust_list))
        .replace("__PRESETS_JSON__", json.dumps(presets))
    )
    out_path = out_dir / "index.html"
    out_path.write_text(html, encoding="utf-8")
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB) with {len(presets)} curated verified presets.")


if __name__ == "__main__":
    main()
