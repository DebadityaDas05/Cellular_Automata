"""Unit verification for light-cone exactness, Mode 1 worker shortcut equivalence, and O(1) async fixed points."""

import numpy as np

from src.shared.metrics import diff_span_stats, kaplan_meier_curve, restricted_mean_time, spatial_block_metrics
from src.mode1.pipeline import _sync_worker_for_base_rule, load_config, make_init_rows
from src.shared.rules import MINIMAL_RULES, build_directed_pairs, rule_lut
from src.shared.simulator import (
    center_slice,
    evolve_async_alpha,
    evolve_async_sequential_single,
    evolve_sync_mode1_full,
    step_sync_batch,
)


def main() -> None:
    # 1. Rules & directed pairs
    assert len(MINIMAL_RULES) == 88
    assert len(build_directed_pairs()) == 7656

    # 2. Infinite-lattice light-cone exactness check (Rule 30, chaotic speed c=1)
    rng = np.random.default_rng(42)
    row_big = (rng.random(2048) < 0.5).astype(np.uint8)
    row_1024 = row_big[512:1536].copy()
    p_big, m_big = evolve_sync_mode1_full(30, 90, row_big, k=15, steps=250)
    p_1024, m_1024 = evolve_sync_mode1_full(30, 90, row_1024, k=15, steps=250)
    sl_big = center_slice(2048, 515)
    sl_1024 = center_slice(1024, 515)
    assert np.array_equal(p_big[:, sl_big], p_1024[:, sl_1024]), "Pure cone wrap mismatch!"
    assert np.array_equal(m_big[:, sl_big], m_1024[:, sl_1024]), "Mixed cone wrap mismatch!"

    # Also verify difference NEVER reaches outer margin of N=1024
    diff_1024 = (p_1024 != m_1024)
    assert not diff_1024[:, :250].any() and not diff_1024[:, -250:].any(), "Diff leaked into wrap margin!"

    # 3. Shortcut equivalence check: worker summary vs naive full evolution (multiple rule classes)
    cfg = load_config()
    cfg["sync"]["num_seeds"] = 4
    obs = center_slice(1024, 256)
    for base_r, foreign_r in [(110, 184), (232, 30), (108, 90), (0, 150)]:
        _, rows = _sync_worker_for_base_rule((base_r, [foreign_r], cfg))
        init = make_init_rows(int(cfg["seed_root"]), 1, base_r, 4, 1024, 0.5)
        for row in rows:
            k = row["k"]
            widths, h_wins, dhLs, init_flips = [], [], [], []
            for s in range(4):
                pu, mx = evolve_sync_mode1_full(base_r, foreign_r, init[s], k, 250)
                d1 = (pu[1] != mx[1]).sum()
                init_flips.append(int(d1))
                d = (pu[-1] != mx[-1]).astype(np.uint8)
                w, _ = diff_span_stats(d)
                widths.append(int(w))
                h_wins.append(d[obs].mean())
                _, _, hl_p, _ = spatial_block_metrics(pu[201:, obs], 4)
                _, _, hl_m, _ = spatial_block_metrics(mx[201:, obs], 4)
                dhLs.append(abs(hl_m - hl_p))
            assert np.isclose(row["mean_init_flips"], np.mean(init_flips)), f"init_flips mismatch ({base_r},{foreign_r},k={k})"
            assert np.isclose(row["mean_final_width_all"], np.mean(widths)), f"width mismatch ({base_r},{foreign_r},k={k})"
            assert np.isclose(row["mean_final_hamming_win_all"], np.mean(h_wins)), f"ham mismatch ({base_r},{foreign_r},k={k})"
            assert np.isclose(row["mean_abs_dhL_all"], np.mean(dhLs), atol=1e-6), f"dhL mismatch ({base_r},{foreign_r},k={k})"

    # 4. Async sequential O(1) active-site check against brute-force fixed-point check
    for r in [0, 4, 30, 108, 184, 232]:
        init_a = (rng.random(64) < 0.5).astype(np.uint8)
        res = evolve_async_sequential_single(r, init_a, 500, np.random.default_rng(7), 20)
        lut = rule_lut(r)
        fs = res["final_state"]
        is_fp = np.array_equal(step_sync_batch(fs, lut), fs)
        assert res["converged"] == is_fp, f"Async FP mismatch seq rule {r}: conv={res['converged']}, is_fp={is_fp}"

    # 5. Async alpha check against brute-force fixed-point check
    for r in [0, 4, 108, 232]:
        init_a = (rng.random((6, 64)) < 0.5).astype(np.uint8)
        res = evolve_async_alpha(r, init_a, 0.5, 500, np.random.default_rng(11), 20)
        lut = rule_lut(r)
        for i in range(6):
            fs = res["final_states"][i]
            is_fp = np.array_equal(step_sync_batch(fs, lut), fs)
            assert bool(res["converged"][i]) == is_fp, f"Async alpha FP mismatch rule {r} seed {i}"

    # 6. Kaplan-Meier & RMST sanity check
    times = np.array([10.0, 20.0, 30.0, 30.0])
    events = np.array([True, True, False, False])
    t_km, s_km = kaplan_meier_curve(times, events)
    assert np.isclose(s_km[-1], 0.5)
    rmst = restricted_mean_time(times, events, horizon=30.0)
    assert np.isclose(rmst, 10 * 1.0 + 10 * 0.75 + 10 * 0.5)

    print("ALL RIGOROUS UNIT CHECKS PASSED!")


if __name__ == "__main__":
    main()
