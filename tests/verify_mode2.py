"""Verification suite for Mode 2 persistent single-column and uniform multi-column simulations."""

import numpy as np

from src.shared.metrics import diff_span_stats, spatial_block_metrics
from src.mode2.mode2 import (
    MODE2_CFG,
    _mode2_single_worker,
    _mode2_uniform_worker,
    compute_pure_baselines_n512,
    evolve_mode2_full,
    foreign_column_mask,
)
from src.mode1.pipeline import make_init_rows
from src.shared.simulator import center_slice, step_sync_batch
from src.shared.rules import rule_lut


def main() -> None:
    import copy
    cfg = copy.deepcopy(MODE2_CFG)
    cfg["single_col"]["num_seeds"] = 4
    cfg["uniform"]["num_seeds"] = 4

    # 1. Exact infinite-lattice light-cone check for Mode 2 single persistent column (Rule 30 + Rule 90)
    rng = np.random.default_rng(123)
    row_big = (rng.random(2048) < 0.5).astype(np.uint8)
    row_1024 = row_big[512:1536].copy()
    p_big, m_big, fm_big = evolve_mode2_full(30, 90, row_big, steps=250, spacing=None)
    p_1024, m_1024, fm_1024 = evolve_mode2_full(30, 90, row_1024, steps=250, spacing=None)
    sl_big = center_slice(2048, 501)
    sl_1024 = center_slice(1024, 501)
    assert np.array_equal(fm_big[sl_big], fm_1024[sl_1024]), "Foreign mask center mismatch!"
    assert np.array_equal(p_big[:, sl_big], p_1024[:, sl_1024]), "Pure Mode 2 cone mismatch!"
    assert np.array_equal(m_big[:, sl_big], m_1024[:, sl_1024]), "Mixed Mode 2 cone mismatch!"
    diff_1024 = p_1024 != m_1024
    assert not diff_1024[:, :250].any() and not diff_1024[:, -250:].any(), "Mode 2 diff hit periodic margin!"

    # 2. Verify foreign column mask exactness for all spacings
    for d in [64, 32, 16, 8, 4, 2]:
        fm = foreign_column_mask(512, d)
        assert int(fm.sum()) == 512 // d
        idxs = np.nonzero(fm)[0]
        assert np.all(np.diff(idxs) == d)

    # 3. Verify _mode2_single_worker matches naive evolve_mode2_full bit-for-bit
    obs = center_slice(1024, 256)
    col_idx = int(np.nonzero(foreign_column_mask(1024, None))[0][0])
    for a, b in [(0, 30), (1, 90), (110, 184), (232, 30)]:
        _, rows = _mode2_single_worker((a, [b], cfg))
        row = rows[0]
        init = make_init_rows(int(cfg["seed_root"]), 1, a, 4, 1024, 0.5)
        nt_w, nt_hb, nt_dh = [], [], []
        for s in range(4):
            pu, mx, _ = evolve_mode2_full(a, b, init[s], 250, spacing=None)
            any_diff = (pu[1:] != mx[1:]).any()
            if not any_diff:
                continue
            d_last = (pu[-1] != mx[-1]).astype(np.uint8)
            w, _ = diff_span_stats(d_last)
            nt_w.append(int(w))
            d_obs = d_last[obs]
            c_in = col_idx - obs.start
            hb = (d_obs.sum() - d_obs[c_in]) / 255.0
            nt_hb.append(hb)
            _, _, hl_p, _ = spatial_block_metrics(pu[201:, obs], 4)
            _, _, hl_m, _ = spatial_block_metrics(mx[201:, obs], 4)
            nt_dh.append(abs(hl_m - hl_p))
        assert row["n_nontrivial"] == len(nt_w), f"nt mismatch ({a},{b})"
        if nt_w:
            assert np.isclose(row["mean_final_width_cond"], np.mean(nt_w)), f"width mismatch ({a},{b})"
            assert np.isclose(row["mean_final_hamming_base_win_cond"], np.mean(nt_hb), atol=1e-6), f"hb mismatch ({a},{b})"
            assert np.isclose(row["mean_abs_dhL_cond"], np.mean(nt_dh), atol=1e-6), f"dh mismatch ({a},{b})"

    # 4. Verify _mode2_uniform_worker matches naive evolve_mode2_full for d=8 and d=2
    n_u = int(cfg["uniform"]["lattice_size"])
    pb = compute_pure_baselines_n512(cfg, [108, 184])
    urows = _mode2_uniform_worker((108, [184], cfg, pb))
    init_u = make_init_rows(int(cfg["seed_root"]), 2, 108, 4, n_u, 0.5)
    for d_check in [8, 2]:
        ur = [r for r in urows if r["spacing_d"] == d_check][0]
        h_bases, z_mix = [], []
        fmask = foreign_column_mask(n_u, d_check)
        bmask = ~fmask
        import zlib
        for s in range(4):
            pu, mx, _ = evolve_mode2_full(108, 184, init_u[s], 250, spacing=d_check)
            h_bases.append((pu[-1, bmask] != mx[-1, bmask]).mean())
            packed = np.packbits(mx[201:])
            z_mix.append(len(zlib.compress(packed.tobytes(), level=1)) / packed.size)
        assert np.isclose(ur["hamming_base_only"], np.mean(h_bases), atol=1e-6), f"uniform hb mismatch d={d_check}"
        assert np.isclose(ur["mix_zlib_ratio_mean"], np.mean(z_mix), atol=1e-6), f"uniform zlib mismatch d={d_check}"

    print("ALL MODE 2 VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
