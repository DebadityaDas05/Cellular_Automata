"""Exactness and invariant verification tests for the multi-class sequential mixing engine."""

from __future__ import annotations

import numpy as np
import yaml

from multiclass.src.rules import load_robust_rules, MULTICLASS_ROOT
from multiclass.src.engine import (
    build_rule_map_m1,
    build_rule_map_periodic,
    interior_obs_slice,
    inject_column,
    inject_periodic,
    evolve_sync_with_tail,
    evolve_sync_branch_single_injection_batch,
    evolve_sync_branch_single_rule,
    evolve_async_alpha_crn_branch,
)
from multiclass.src.metrics import circular_span_width, spatial_block_metrics

# Read-only exactness comparison against Approach 2's untouched binary simulator
from src.shared.rules import rule_lut
from src.shared.simulator import step_sync_batch


def test_robust_tiers_loaded() -> None:
    cfg = yaml.safe_load((MULTICLASS_ROOT / "config.yaml").read_text(encoding="utf-8"))
    df = load_robust_rules(cfg)
    assert len(df) == 39
    counts = df["tier"].value_counts().to_dict()
    assert counts == {"convergent_25": 25, "active_11": 11, "async_broken_3": 3}, counts
    print("[PASS] test_robust_tiers_loaded:", counts)


def test_exact_match_with_approach2_binary() -> None:
    rng = np.random.default_rng(12345)
    n = 1024
    init = rng.integers(0, 2, size=(4, n), dtype=np.uint8)
    for base, foreign in [(29, 164), (110, 184), (0, 204), (73, 51)]:
        # Periodic d=8
        rm = build_rule_map_periodic(n, base, foreign, period=8, offset=0)
        f_mask = np.zeros(n, dtype=bool)
        f_mask[0::8] = True
        lut_a, lut_b = rule_lut(base), rule_lut(foreign)
        s_new = init.copy()
        s_old = init.copy()
        for _ in range(30):
            s_new, _ = evolve_sync_with_tail(s_new, rm, steps=1, tail_window=1)
            s_old = np.where(f_mask[None, :], step_sync_batch(s_old, lut_b), step_sync_batch(s_old, lut_a))
        assert np.array_equal(s_new, s_old), f"Mismatch for ({base}, {foreign})!"
    print("[PASS] test_exact_match_with_approach2_binary (bit-for-bit identical)")


def test_batch_matches_single_branch() -> None:
    rng = np.random.default_rng(999)
    n = 128
    s_count = 5
    init = rng.integers(0, 2, size=(s_count, n), dtype=np.uint8)
    rm1 = build_rule_map_periodic(n, base=36, foreign_b=29, period=8, offset=0)
    burn, _ = evolve_sync_with_tail(init, rm1, steps=25, tail_window=10)
    inj_cols = np.arange(4, n, 8, dtype=np.intp)
    c_rules = [0, 4, 29, 51, 164, 178]
    ctrl_f, ctrl_t = evolve_sync_with_tail(burn, rm1, steps=30, tail_window=10)
    tf, tt, nt, fds = evolve_sync_branch_single_injection_batch(
        burn, rm1, ctrl_f, ctrl_t, inj_cols, c_rules, steps=30, tail_window=10, obs_slice=None
    )
    for k, c in enumerate(c_rules):
        rm2 = inject_periodic(rm1, c, period=8, offset=4, forbid_overwrite=(29,))
        cf_s, tf_s, ct_s, tt_s, nt_s, fds_s = evolve_sync_branch_single_rule(
            burn, rm1, rm2, steps=30, tail_window=10, obs_slice=None
        )
        assert np.array_equal(tf[k], tf_s), f"Final mismatch for C={c}"
        assert np.array_equal(tt[k], tt_s), f"Tail mismatch for C={c}"
        assert np.array_equal(nt[k], nt_s), f"Nontrivial mismatch for C={c}"
        assert np.array_equal(fds[k], fds_s), f"First-diff mismatch for C={c}"
    print("[PASS] test_batch_matches_single_branch (exact match across 6 C rules)")


def test_no_overwrite_protection() -> None:
    rm1 = build_rule_map_m1(1024, base=0, foreign_b=29, b_col=511)
    try:
        inject_column(rm1, 164, col=511, forbid_overwrite=(29,))
        raise AssertionError("Should have rejected overwrite of B!")
    except ValueError:
        pass
    rm2 = inject_column(rm1, 164, col=512, forbid_overwrite=(29,))
    rm3 = inject_column(rm2, 51, col=513, forbid_overwrite=(29, 164))
    assert rm3[511] == 29 and rm3[512] == 164 and rm3[513] == 51 and rm3[510] == 0

    p1 = build_rule_map_periodic(1024, base=4, foreign_b=29, period=8, offset=0)
    try:
        inject_periodic(p1, 164, period=8, offset=0, forbid_overwrite=(29,))
        raise AssertionError("Should have rejected periodic overwrite of B!")
    except ValueError:
        pass
    p2 = inject_periodic(p1, 164, period=8, offset=4, forbid_overwrite=(29,))
    p3 = inject_periodic(p2, 51, period=8, offset=2, forbid_overwrite=(29, 164))
    assert int((p3 == 29).sum()) == 128
    assert int((p3 == 164).sum()) == 128
    assert int((p3 == 51).sum()) == 128
    assert int((p3 == 4).sum()) == 640
    print("[PASS] test_no_overwrite_protection (m=1 & d=8 nested layering exact)")


def test_crn_zero_noise_divergence() -> None:
    rng_init = np.random.default_rng(7)
    init = rng_init.integers(0, 2, size=(6, 128), dtype=np.uint8)
    rm1 = build_rule_map_m1(128, base=28, foreign_b=29, b_col=63)
    # Inject same rule A=28 at col 64 -> rule map identical -> diff MUST be identically zero under CRN!
    res = evolve_async_alpha_crn_branch(
        init, rm1, rm1.copy(), alpha=0.5, h_burn=40, h_eval=40, rng=np.random.default_rng(42)
    )
    assert np.array_equal(res["ctrl_final"], res["test_final"]), "CRN leaked noise!"
    assert not res["nontrivial"].any(), "Null injection flagged nontrivial!"

    # Circular span width wrapping check around index 0
    d = np.zeros((2, 16), dtype=np.uint8)
    d[0, 15] = 1
    d[0, 1] = 1
    w, c = circular_span_width(d, center=0)
    assert w[0] == 3 and c[0] == 2 and w[1] == 0 and c[1] == 0
    print("[PASS] test_crn_zero_noise_divergence & circular_span_width")


def test_infinite_lattice_exactness() -> None:
    """Prove W_obs=256 inside N=1280 after T=500 steps is bit-for-bit identical to N=4096."""
    rng = np.random.default_rng(2026)
    n_small, n_huge = 1280, 4096
    w_obs, t_burn, t_eval = 256, 250, 250
    t_total = t_burn + t_eval
    sl_small = interior_obs_slice(n_small, w_obs, t_total, check_infinite=True)
    sl_huge = interior_obs_slice(n_huge, w_obs, t_total, check_infinite=True)
    assert sl_small == slice(512, 768)

    # Confirm violation check rejects N=1024 for T_total=500, W_obs=256
    try:
        interior_obs_slice(1024, 256, 500, check_infinite=True)
        raise AssertionError("Should reject N=1024 for T_total=500!")
    except ValueError:
        pass

    # Build a chaotic-ish boundary-sensitive rule (Rule 30) and embed identical initial window
    # spanning [center - 500 : center + 500] inside completely DIFFERENT random outsides!
    init_small = rng.integers(0, 2, size=(2, n_small), dtype=np.uint8)
    init_huge = rng.integers(0, 2, size=(2, n_huge), dtype=np.uint8)
    c_s, c_h = n_small // 2, n_huge // 2
    half_cone = w_obs // 2 + t_total  # 628 — wait: clamp to 640 inside N=1280 (full exact backward cone!)
    span = min(c_s, half_cone)
    init_huge[:, c_h - span : c_h + span] = init_small[:, c_s - span : c_s + span]

    # Periodic nested d8 rule map (73, 32, 33) — completely different outside past backward cone!
    rm_s = build_rule_map_periodic(n_small, 73, 32, period=8, offset=0)
    rm_s = inject_periodic(rm_s, 33, period=8, offset=4, forbid_overwrite=(32,))
    rm_h = build_rule_map_periodic(n_huge, 73, 32, period=8, offset=0)
    rm_h = inject_periodic(rm_h, 33, period=8, offset=4, forbid_overwrite=(32,))

    out_s, _ = evolve_sync_with_tail(init_small, rm_s, steps=t_total, tail_window=1)
    out_h, _ = evolve_sync_with_tail(init_huge, rm_h, steps=t_total, tail_window=1)
    assert np.array_equal(out_s[:, sl_small], out_h[:, sl_huge]), "Boundary leaked into W_obs=256!"

    # Also verify Stage 3 sizing (N=1792, T_total=750)
    sl3 = interior_obs_slice(1792, 256, 750, check_infinite=True)
    assert sl3 == slice(768, 1024)
    print("[PASS] test_infinite_lattice_exactness (N=1280 bit-for-bit == N=4096 after T=500; N=1792 verified for T=750)")


def main() -> None:
    test_robust_tiers_loaded()
    test_exact_match_with_approach2_binary()
    test_batch_matches_single_branch()
    test_no_overwrite_protection()
    test_crn_zero_noise_divergence()
    test_infinite_lattice_exactness()
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
