"""Soundness, tier-coverage, and real-schedule tests for Timsort ISL fast paths."""

from __future__ import annotations

import random
import subprocess
import sys

import islpy as isl
import pytest
from lanky.ledger import Status

import loopty.verify.isl_fastpaths as fp
from loopty import Arr, Fin, Real, Schedule, kernel
from loopty.verify.oracle import (
    ENV_ISL_FASTPATHS,
    Empty,
    Subset,
    clear_oracle_fastpath_cache,
    decide,
    fastpaths_enabled,
    is_bijection_on,
    is_bijective,
    is_empty,
    is_monotone,
    is_subset,
    oracle_fastpath_stats,
    reset_oracle_fastpath_stats,
)


def _exact_is_empty(obj: isl.Set | isl.Map, monkeypatch: pytest.MonkeyPatch) -> bool:
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "0")
    return is_empty(obj)


def _exact_is_subset(
    small: isl.Set, large: isl.Set, monkeypatch: pytest.MonkeyPatch
) -> bool:
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "0")
    return bool(is_subset(small, large))


def _exact_is_bijective(a_map: isl.Map, monkeypatch: pytest.MonkeyPatch) -> bool:
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "0")
    return bool(is_bijective(a_map))


def _exact_is_bijection_on(
    a_map: isl.Map, domain: isl.Set, monkeypatch: pytest.MonkeyPatch
) -> bool:
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "0")
    return bool(is_bijection_on(a_map, domain))


def _exact_is_monotone(
    schedule: isl.Map, deps: isl.Map, monkeypatch: pytest.MonkeyPatch
) -> bool:
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "0")
    return bool(is_monotone(schedule, deps))


def _point_in_set(a_set: isl.Set, point: tuple[int, ...]) -> bool:
    coords = ", ".join(str(c) for c in point)
    pt_set = isl.Set.read_from_str(a_set.get_ctx(), f"{{ [{coords}] }}")
    return not a_set.intersect(pt_set).is_empty()


# {{{ Lazy import, env toggle, and telemetry


def test_fastpaths_module_is_strictly_lazy_import_friendly() -> None:
    """Importing ``loopty.verify.isl_fastpaths`` must not pull in
    islpy/loopy/lanky/numpy."""
    probe = """import sys
import loopty.verify.isl_fastpaths as fp
assert fp.fastpaths_enabled() is True
stats = fp.oracle_fastpath_stats()
assert stats["total"] == 0
fp.reset_oracle_fastpath_stats(clear_cache=True)
forbidden = ("islpy", "loopy", "lanky", "numpy", "pyopencl")
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"unexpected eager imports: {loaded}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_env_toggle_and_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ENV_ISL_FASTPATHS, raising=False)
    assert fastpaths_enabled() is True

    for tok in ("1", "true", "YES", " on "):
        monkeypatch.setenv(ENV_ISL_FASTPATHS, tok)
        assert fastpaths_enabled() is True

    for tok in ("0", "false", "NO", " off "):
        monkeypatch.setenv(ENV_ISL_FASTPATHS, tok)
        assert fastpaths_enabled() is False

    monkeypatch.setenv(ENV_ISL_FASTPATHS, "maybe")
    with pytest.raises(ValueError, match=ENV_ISL_FASTPATHS):
        fastpaths_enabled()

    # With LOOPTY_ISL_FASTPATHS=0, every query goes straight to Tier 4 exact ISL.
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "0")
    reset_oracle_fastpath_stats(clear_cache=True)
    s = isl.Set("{ [i] : 0 <= i < 8 }")
    assert not is_empty(s)
    assert is_subset(s, s)
    assert is_bijective(isl.Map("{ [i] -> [i] : 0 <= i < 8 }"))
    st = oracle_fastpath_stats()
    assert st["tier0"] == 0
    assert st["tier1"] == 0
    assert st["tier2"] == 0
    assert st["tier3"] == 0
    assert st["tier4_isl"] == 3
    assert st["total"] == 3
    assert st["hit_rate"] == 0.0


# }}}


# {{{ Targeted per-tier verification (Tiers 0, 1, 2, 3, 4)


def test_tier0_identity_trivial_and_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "1")
    reset_oracle_fastpath_stats(clear_cache=True)

    empty = isl.Set("{ [i] : 1 = 0 }")
    univ = isl.Set("{ [i] }")
    box = isl.Set("{ [i] : 0 <= i < 16 }")
    perm = isl.Map("{ [i, j] -> [j, i] : 0 <= i < 16 and 0 <= j < 16 }")
    empty_dep = isl.Map("{ [i] -> [j] : 1 = 0 }")

    assert is_empty(empty) is True
    assert is_empty(univ) is False
    assert is_subset(box, box)
    assert is_subset(empty, box)
    assert is_subset(box, univ)
    assert is_bijective(perm)
    assert is_monotone(perm, empty_dep)

    st = oracle_fastpath_stats()
    assert st["tier0"] == 7
    assert st["tier4_isl"] == 0

    # Structural cache hit on a coupled skew query that first ran in Tier 4.
    skew_a = isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and i + j < n }")
    skew_b = isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and i + j < n + 2 }")
    assert is_subset(skew_a, skew_b)
    st1 = oracle_fastpath_stats()
    assert st1["tier4_isl"] == 1

    # Second identical query (fresh copies) hits Tier 0 structural cache!
    assert is_subset(skew_a.copy(), skew_b.copy())
    st2 = oracle_fastpath_stats()
    assert st2["tier0"] == st1["tier0"] + 1
    assert st2["tier4_isl"] == st1["tier4_isl"]


def test_tier1_box_and_affine_fastpaths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "1")
    reset_oracle_fastpath_stats(clear_cache=True)

    # Constant & symbolic boxes
    b_small = isl.Set(
        "[b, h, m, n] -> { [bi, hi, i, j] : "
        "0 <= bi < b and 0 <= hi < h and 0 <= i < m and 0 <= j < n }"
    )
    b_large = isl.Set(
        "[b, h, m, n] -> { [bi, hi, i, j] : "
        "0 <= bi < b and 0 <= hi < h and 0 <= i < m + 2 and 0 <= j < n + 4 }"
    )
    assert is_empty(b_small) is False
    assert is_subset(b_small, b_large)

    # Non-parametric refuted box returns an exact witness directly in Tier 1!
    c_small = isl.Set("{ [i, j] : 0 <= i < 10 and 0 <= j < 12 }")
    c_large = isl.Set("{ [i, j] : 0 <= i < 10 and 0 <= j < 8 }")
    v_ref = is_subset(c_small, c_large)
    assert not v_ref
    assert v_ref.witness is not None
    assert _point_in_set(c_small, v_ref.witness)
    assert not _point_in_set(c_large, v_ref.witness)

    # Multi-statement Euclidean split bijectivity & bijection_on
    split_map = isl.Map(
        "[n] -> { "
        "[s = 2, x0] -> [s_ = 2, y0, y1 = x0 - 4*y0] : "
        "2 <= x0 < n and -3 + x0 <= 4*y0 <= x0; "
        "[s = 1, x0] -> [s_ = 1, y0, y1 = x0 - 4*y0] : "
        "0 <= x0 < n and -3 + x0 <= 4*y0 <= x0 }"
    )
    assert is_bijective(split_map)

    step = isl.Map(
        "{ [s, x0] -> [s_ = s, y0 = x0] : 0 <= s <= 1; "
        "[s = 2, x0] -> [s_ = 2, y0 = 1 + x0] }"
    )
    dom = isl.Set("[n] -> { [s, x0] : 0 < s <= 2 and -1 + s <= x0 <= n - s }")
    assert is_bijection_on(step, dom)

    # Affine & tiled schedule monotonicity
    sched = isl.Map(
        "[n] -> { [i, j] -> [io, jo, ii, ji] : "
        "io = floord(i, 4) and ii = i - 4*io and "
        "jo = floord(j, 4) and ji = j - 4*jo and 0 <= i < n and 0 <= j < n }"
    )
    dep = isl.Map(
        "[n] -> { [i, j] -> [i + 1, j + 1] : 0 <= i < n - 1 and 0 <= j < n - 1 }"
    )
    assert is_monotone(sched, dep)

    st = oracle_fastpath_stats()
    assert st["tier1"] >= 6
    assert st["tier4_isl"] == 0


def test_tier2_dbm_triangular_and_sliding_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "1")
    reset_oracle_fastpath_stats(clear_cache=True)

    # FlashAttention causal + sliding window inside causal inside full square
    window = isl.Set(
        "[b, h, n] -> { [bi, hi, i, j] : "
        "0 <= bi < b and 0 <= hi < h and 0 <= i < n and 0 <= j <= i and i - 64 < j }"
    )
    causal = isl.Set(
        "[b, h, n] -> { [bi, hi, i, j] : "
        "0 <= bi < b and 0 <= hi < h and 0 <= i < n and 0 <= j <= i }"
    )
    square = isl.Set(
        "[b, h, n] -> { [bi, hi, i, j] : "
        "0 <= bi < b and 0 <= hi < h and 0 <= i < n and 0 <= j < n }"
    )
    infeasible_cycle = isl.Set(
        "[n] -> { [i, j, k] : 0 <= i < j and j < k and k < i and k < n }"
    )

    assert is_empty(window) is False
    assert is_empty(infeasible_cycle) is True
    assert is_subset(window, causal)
    assert is_subset(causal, square)

    # Non-parametric refuted DBM subset returns a provably valid counterexample
    tri_a = isl.Set("{ [i, j] : 0 <= i < 16 and 0 <= j <= i }")
    win_b = isl.Set("{ [i, j] : 0 <= i < 16 and 0 <= j <= i and i - 4 < j }")
    v_ref = is_subset(tri_a, win_b)
    assert not v_ref
    assert v_ref.witness is not None
    assert _point_in_set(tri_a, v_ref.witness)
    assert not _point_in_set(win_b, v_ref.witness)

    # Inequality dependence monotonicity via Tier 2 DBM
    sched_id = isl.Map("[n] -> { [i, j] -> [i, j] : 0 <= i < n and 0 <= j < n }")
    dep_lt = isl.Map(
        "[n] -> { [i, j] -> [i', j'] : 0 <= i < i' < n and 0 <= j < n and j' = j }"
    )
    assert is_monotone(sched_id, dep_lt)

    st = oracle_fastpath_stats()
    # Note: ISL simplifies the impossible 3-cycle at parse time so Tier 0/1 catches it;
    # the remaining 5 DBM queries all hit Tier 2 directly.
    assert st["tier2"] >= 5
    assert st["fastpath_hits"] == 6
    assert st["tier4_isl"] == 0

    # Also directly exercise Tier 2 negative-cycle detection on a raw DBM graph.
    cyclic_dbm = fp._DBM(
        ("__zero__", "i", "j", "k"),
        0,
        3,
        ((1, 2, -1), (2, 3, -1), (3, 1, -1)),
    )
    assert fp._dbm_is_empty(cyclic_dbm) is True


def test_tier3_separable_product_decomposition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "1")
    reset_oracle_fastpath_stats(clear_cache=True)

    # 6D domain: (b, h) box + (i, j) coupled skew i + j < m + (k, l) triangular
    # Neither Tier 1 (box) nor Tier 2 (DBM) can handle `i + j < m`, so Tier 3
    # factors the 6D polyhedron into independent 1D/2D sub-problems!
    s_small = isl.Set(
        "[b, h, m, n] -> { [bi, hi, i, j, k, l] : "
        "0 <= bi < b and 0 <= hi < h and "
        "0 <= i < m and 0 <= j < m and i + j < m and "
        "0 <= k < n and 0 <= l <= k }"
    )
    s_large = isl.Set(
        "[b, h, m, n] -> { [bi, hi, i, j, k, l] : "
        "0 <= bi < b and 0 <= hi < h and "
        "0 <= i < m and 0 <= j < m and i + j < m + 2 and "
        "0 <= k < n and 0 <= l < n }"
    )
    assert is_empty(s_small) is False
    assert is_subset(s_small, s_large)

    # Non-parametric refuted 6D separable subset constructs a valid 6D witness
    c_small = isl.Set(
        "{ [bi, hi, i, j, k, l] : "
        "0 <= bi < 4 and 0 <= hi < 4 and "
        "0 <= i < 8 and 0 <= j < 8 and i + j < 8 and "
        "0 <= k < 8 and 0 <= l <= k }"
    )
    c_large = isl.Set(
        "{ [bi, hi, i, j, k, l] : "
        "0 <= bi < 4 and 0 <= hi < 4 and "
        "0 <= i < 8 and 0 <= j < 8 and i + j < 6 and "
        "0 <= k < 8 and 0 <= l < 8 }"
    )
    v_ref = is_subset(c_small, c_large)
    assert not v_ref
    assert v_ref.witness is not None and len(v_ref.witness) == 6
    assert _point_in_set(c_small, v_ref.witness)
    assert not _point_in_set(c_large, v_ref.witness)

    # 6D separable map where one block is a non-trivial affine skew (2*k + l, k + l)
    # and another is a Euclidean split (tier 0 plain_* returns False on split).
    sep_map = isl.Map(
        "{ [bi, hi, i, k, l] -> [bi, hi, io, ii, 2*k + l, k + l] : "
        "0 <= bi < 4 and 0 <= hi < 4 and "
        "0 <= i < 16 and io = floord(i, 4) and ii = i - 4*io and "
        "0 <= k < 8 and 0 <= l < 8 }"
    )
    assert is_bijective(sep_map)

    st = oracle_fastpath_stats()
    assert st["tier3"] >= 3
    assert st["tier4_isl"] == 0

    # Adversarial shared-parameter trap: each 1D block is individually non-empty,
    # yet the joint set is EMPTY because n >= 5 and n <= 3!
    shared_trap = isl.Set("[n] -> { [i, j] : i = n and n >= 5 and j = n and n <= 3 }")
    assert is_empty(shared_trap) is True
    assert _exact_is_empty(shared_trap, monkeypatch) is True


# }}}


# {{{ Exhaustive randomized + adversarial differential fuzzing (300+ cases)


def _generate_fuzz_sets(rng: random.Random) -> list[isl.Set]:
    """Generate a diverse corpus of 120+ sets spanning all Presburger shapes."""
    sets: list[isl.Set] = [
        # Adversarial edge cases
        isl.Set("{ [i] : 1 = 0 }"),
        isl.Set("{ [i] }"),
        isl.Set("{ [] }"),
        isl.Set("[n] -> { [] : n >= 0 }"),
        isl.Set("[n] -> { [] : n >= 5 and n <= 3 }"),
        isl.Set("{ [i] : 2*i >= 3 and 2*i <= 5 }"),
        isl.Set("{ [i] : 2*i = 3 }"),
        isl.Set("{ [i] : 2*i = 4 }"),
        isl.Set("{ [i] : (i) mod 2 = 0 and 0 <= i < 10 }"),
        isl.Set("{ [i] : (i) mod 2 = 0 and (i) mod 2 = 1 }"),
        isl.Set("{ [i, j] : 0 <= i < 8 and 0 <= j < 8 and (i + j) mod 3 = 0 }"),
        isl.Set("[n] -> { [i, j] : i = n and n >= 5 and j = n and n <= 3 }"),
        isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and i + j < n }"),
        isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j <= i and i - 4 < j }"),
        isl.Set("[n] -> { [i, j, k] : 0 <= i < j and j < k and k < i and k < n }"),
        isl.Set("{ [i, j] : (0 <= i < 4 or 8 <= i < 12) and 0 <= j < 4 }"),
        isl.Set("[n, m] -> { [i, j] : 0 <= i < n and 0 <= j < m and n <= 0 }"),
        isl.Set(
            "[n] -> { [bi, hi, i, j] : 0 <= bi < 4 and 0 <= hi < 4 and "
            "0 <= i < n and 0 <= j <= i and i + j < 10 }"
        ),
    ]

    # Random 1D-4D constant boxes (including empty and degenerate)
    for _ in range(30):
        d = rng.randint(1, 4)
        dims = ", ".join(f"x{k}" for k in range(d))
        cs = []
        for k in range(d):
            lo = rng.randint(-4, 6)
            hi = rng.randint(-2, 8)
            cs.append(f"{lo} <= x{k} <= {hi}")
        sets.append(isl.Set(f"{{ [{dims}] : {' and '.join(cs)} }}"))

    # Random parametric boxes
    for _ in range(25):
        d = rng.randint(1, 3)
        dims = ", ".join(f"x{k}" for k in range(d))
        cs = []
        if rng.random() < 0.5:
            cs.append(f"n >= {rng.randint(-1, 4)}")
        if rng.random() < 0.3:
            cs.append(f"n <= {rng.randint(0, 6)}")
        for k in range(d):
            lo = rng.choice(["0", "1", "-2", "n - 3", "n + 1"])
            hi = rng.choice(["n - 1", "n", "n + 2", "5", "0"])
            cs.append(f"{lo} <= x{k} <= {hi}")
        sets.append(isl.Set(f"[n] -> {{ [{dims}] : {' and '.join(cs)} }}"))

    # Random DBM / triangular / sliding-window domains
    for _ in range(30):
        d = rng.randint(2, 4)
        dims = ", ".join(f"x{k}" for k in range(d))
        parametric = rng.random() < 0.5
        cs = []
        for k in range(d):
            if parametric:
                cs.append(f"0 <= x{k} < n")
            else:
                cs.append(f"0 <= x{k} < {rng.randint(4, 16)}")
        for _e in range(rng.randint(1, d + 1)):
            a, b = rng.sample(range(d), 2)
            w = rng.randint(-3, 5)
            cs.append(f"x{a} - x{b} <= {w}")
        pfx = "[n] -> " if parametric else ""
        sets.append(isl.Set(f"{pfx}{{ [{dims}] : {' and '.join(cs)} }}"))

    # Random separable 4D/6D sets mixing box + DBM + coupled skew
    for _ in range(20):
        w1 = rng.randint(1, 6)
        w2 = rng.randint(2, 10)
        b_hi = rng.randint(2, 5)
        skew_rhs = rng.randint(3, 12)
        if rng.random() < 0.5:
            sets.append(
                isl.Set(
                    f"{{ [b, h, i, j, k, l] : 0 <= b < {b_hi} and 0 <= h < 4 and "
                    f"0 <= i < {w2} and 0 <= j < {w2} and i + j < {skew_rhs} and "
                    f"0 <= k < {w2} and 0 <= l <= k and k - {w1} < l }}"
                )
            )
        else:
            sets.append(
                isl.Set(
                    f"[m, n] -> {{ [b, h, i, j, k, l] : 0 <= b < {b_hi} and "
                    f"0 <= h < 4 and 0 <= i < m and 0 <= j < m and i + j < m + {w1} "
                    f"and 0 <= k < n and 0 <= l <= k }}"
                )
            )

    # Random unions & strided sets
    for _ in range(15):
        a0, a1 = rng.randint(0, 4), rng.randint(5, 10)
        b0, b1 = rng.randint(6, 12), rng.randint(13, 18)
        if rng.random() < 0.5:
            sets.append(
                isl.Set(
                    f"{{ [i, j] : ({a0} <= i < {a1} or {b0} <= i < {b1}) "
                    f"and 0 <= j < 6 }}"
                )
            )
        else:
            m = rng.choice([2, 3])
            r = rng.randint(0, m - 1)
            sets.append(isl.Set(f"{{ [i] : {a0} <= i < {b1} and (i) mod {m} = {r} }}"))

    return sets


def _generate_fuzz_subset_pairs(rng: random.Random) -> list[tuple[isl.Set, isl.Set]]:
    """Generate 120+ diverse (small, large) subset pairs (both True and False)."""
    pairs: list[tuple[isl.Set, isl.Set]] = [
        # Swapped dim names, param mismatches, empty, universe
        (
            isl.Set("{ [i, j] : 0 <= i < 4 and 0 <= j < 8 }"),
            isl.Set("{ [j, i] : 0 <= j < 4 and 0 <= i < 8 }"),
        ),
        (isl.Set("[n] -> { [i] : i = n }"), isl.Set("[m] -> { [i] : i = m }")),
        (
            isl.Set("[n] -> { [i] : 0 <= i < n }"),
            isl.Set("[n] -> { [i] : n > 0 and 0 <= i < n + 1 }"),
        ),
        (
            isl.Set("[n] -> { [i] : 0 <= i <= n }"),
            isl.Set("[n] -> { [i] : 0 <= i < n }"),
        ),
        (
            isl.Set("[n] -> { [i] : 0 <= i < n and n <= 0 }"),
            isl.Set("[n] -> { [i] : 1 = 0 }"),
        ),
        (isl.Set("{ [i] : 2*i = 4 }"), isl.Set("{ [i] : 0 <= i <= 2 }")),
        (
            isl.Set("{ [i] : (i) mod 2 = 0 and 0 <= i < 8 }"),
            isl.Set("{ [i] : 0 <= i < 8 }"),
        ),
        (
            isl.Set("{ [i] : 0 <= i < 8 }"),
            isl.Set("{ [i] : (i) mod 2 = 0 and 0 <= i < 8 }"),
        ),
        (
            isl.Set("{ [i, j] : (0 <= i < 4 or 6 <= i < 8) and 0 <= j < 4 }"),
            isl.Set("{ [i, j] : 0 <= i < 8 and 0 <= j < 4 }"),
        ),
        (
            isl.Set("{ [i, j] : 0 <= i < 8 and 0 <= j < 4 }"),
            isl.Set("{ [i, j] : (0 <= i < 4 or 6 <= i < 8) and 0 <= j < 4 }"),
        ),
        # Adversarial shared param across separable blocks
        (
            isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j < n and i + j >= 0 }"),
            isl.Set("[n] -> { [i, j] : 0 <= i < n + 1 and 0 <= j < n + 1 }"),
        ),
        (
            isl.Set("[n] -> { [i, j] : i = n and n >= 5 and j = n and n <= 3 }"),
            isl.Set("[n] -> { [i, j] : 1 = 0 }"),
        ),
    ]

    # Random constant box pairs
    for _ in range(30):
        d = rng.randint(1, 4)
        dims = ", ".join(f"x{k}" for k in range(d))
        cs1, cs2 = [], []
        for k in range(d):
            a0, a1 = rng.randint(-2, 6), rng.randint(-1, 9)
            b0 = a0 + rng.randint(-2, 2)
            b1 = a1 + rng.randint(-2, 2)
            cs1.append(f"{a0} <= x{k} <= {a1}")
            cs2.append(f"{b0} <= x{k} <= {b1}")
        pairs.append(
            (
                isl.Set(f"{{ [{dims}] : {' and '.join(cs1)} }}"),
                isl.Set(f"{{ [{dims}] : {' and '.join(cs2)} }}"),
            )
        )

    # Random symbolic box pairs
    for _ in range(25):
        d = rng.randint(1, 3)
        dims = ", ".join(f"x{k}" for k in range(d))
        cs1, cs2 = [], []
        for k in range(d):
            lo1 = rng.randint(0, 3)
            lo2 = rng.randint(0, 3)
            off1 = rng.randint(-2, 2)
            off2 = rng.randint(-2, 3)
            cs1.append(f"{lo1} <= x{k} <= n + {off1}")
            cs2.append(f"{lo2} <= x{k} <= n + {off2}")
        pairs.append(
            (
                isl.Set(f"[n] -> {{ [{dims}] : {' and '.join(cs1)} }}"),
                isl.Set(f"[n] -> {{ [{dims}] : {' and '.join(cs2)} }}"),
            )
        )

    # Random DBM / triangular / sliding-window pairs
    for _ in range(30):
        parametric = rng.random() < 0.5
        pfx = "[n] -> " if parametric else ""
        bound = "n" if parametric else str(rng.randint(6, 16))
        w1 = rng.randint(1, 8)
        w2 = rng.randint(1, 8)
        d1 = rng.randint(-1, 2)
        d2 = rng.randint(-1, 2)
        s1 = isl.Set(
            f"{pfx}{{ [i, j] : 0 <= i < {bound} and 0 <= j <= i + {d1} "
            f"and i - {w1} < j }}"
        )
        s2 = isl.Set(
            f"{pfx}{{ [i, j] : 0 <= i < {bound} and 0 <= j <= i + {d2} "
            f"and i - {w2} < j }}"
        )
        pairs.append((s1, s2))

    # Random 4D/6D separable pairs (box + coupled skew + triangle)
    for _ in range(25):
        b1, b2 = rng.randint(2, 5), rng.randint(2, 6)
        k1, k2 = rng.randint(4, 10), rng.randint(4, 10)
        w1, w2 = rng.randint(2, 6), rng.randint(2, 6)
        parametric = rng.random() < 0.5
        if parametric:
            s1 = isl.Set(
                f"[m, n] -> {{ [b, h, i, j, k, l] : 0 <= b < {b1} and 0 <= h < 4 "
                f"and 0 <= i < m and 0 <= j < m and i + j < m + {w1} "
                f"and 0 <= k < n and 0 <= l <= k }}"
            )
            s2 = isl.Set(
                f"[m, n] -> {{ [b, h, i, j, k, l] : 0 <= b < {b2} and 0 <= h < 4 "
                f"and 0 <= i < m and 0 <= j < m and i + j < m + {w2} "
                f"and 0 <= k < n and 0 <= l < n }}"
            )
        else:
            s1 = isl.Set(
                f"{{ [b, h, i, j, k, l] : 0 <= b < {b1} and 0 <= h < 4 "
                f"and 0 <= i < 8 and 0 <= j < 8 and i + j < {k1} "
                f"and 0 <= k < 8 and 0 <= l <= k and k - {w1} < l }}"
            )
            s2 = isl.Set(
                f"{{ [b, h, i, j, k, l] : 0 <= b < {b2} and 0 <= h < 4 "
                f"and 0 <= i < 8 and 0 <= j < 8 and i + j < {k2} "
                f"and 0 <= k < 8 and 0 <= l <= k and k - {w2} < l }}"
            )
        pairs.append((s1, s2))

    return pairs


def _generate_fuzz_maps(rng: random.Random) -> list[isl.Map]:
    """Generate 65+ diverse maps for bijectivity fuzzing."""
    maps: list[isl.Map] = [
        isl.Map("{ [i] -> [j] : 1 = 0 }"),
        isl.Map("{ [i] -> [i] : 0 <= i < 8 }"),
        isl.Map("{ [i, j] -> [j, i] : 0 <= i < 8 and 0 <= j < 8 }"),
        isl.Map("{ [i] -> [2*i + 3] : 0 <= i < 10 }"),
        isl.Map("{ [i] -> [-i + 7] : 0 <= i < 8 }"),
        isl.Map("{ [i, j] -> [i] : 0 <= i < 4 and 0 <= j < 4 }"),
        isl.Map("{ [i] -> [i, j] : 0 <= i < 4 and 0 <= j < 2 }"),
        isl.Map("{ [i] -> [0] : 0 <= i < 4 }"),
        isl.Map("{ [i] -> [0] : i = 2 }"),
        isl.Map("{ [0] -> [i] : 0 <= i < 4 }"),
        isl.Map("{ [0] -> [i] : i = 3 }"),
        isl.Map("{ [i] -> [j] : 0 <= i < 4 and 0 <= j < 4 }"),
        isl.Map("{ [i] -> [j] : i = 1 and j = 2 }"),
        isl.Map("{ [i] -> [o, k] : o = floord(i, 4) and k = i - 4*o and 0 <= i < 16 }"),
        isl.Map(
            "{ [i] -> [o, k] : o = floord(i, 4) and k = i - 4*o "
            "and 0 <= i < 16 and 0 <= o < 2 }"
        ),
        isl.Map("{ [i] -> [o] : o = floord(i, 4) and 0 <= i < 16 }"),
        isl.Map("{ [i, j] -> [i + j, j] : 0 <= i < 8 and 0 <= j < 8 }"),
        isl.Map("{ [i, j] -> [2*i + j, i + j] : 0 <= i < 8 and 0 <= j < 8 }"),
        isl.Map("{ [i, j] -> [i + j, i + j] : 0 <= i < 8 and 0 <= j < 8 }"),
        isl.Map("{ [i] -> [j] : (i) mod 2 = 0 and j = i }"),
        # Multi-statement disjoint tags (bijective)
        isl.Map(
            "[n] -> { [s = 1, i] -> [s_ = 1, j = i + 1] : 0 <= i < n; "
            "[s = 2, i] -> [s_ = 2, j = -i] : 0 <= i < n }"
        ),
        # Multi-statement colliding output tags (NOT injective!)
        isl.Map(
            "[n] -> { [s = 1, i] -> [s_ = 1, j = i] : 0 <= i < n; "
            "[s = 2, i] -> [s_ = 1, j = i] : 0 <= i < n }"
        ),
        # Multi-statement colliding input tags (NOT single-valued!)
        isl.Map(
            "[n] -> { [s = 1, i] -> [s_ = 1, j = i] : 0 <= i < n; "
            "[s = 1, i] -> [s_ = 2, j = i] : 0 <= i < n }"
        ),
        # Separable map: block 0 non-bijective BUT block 1 EMPTY -> bijective!
        isl.Map("{ [i, j, k] -> [i, k] : 0 <= i < 4 and 0 <= j < 4 and 5 <= k <= 3 }"),
        # Separable map: block 0 non-bijective and block 1 non-empty -> False!
        isl.Map("{ [i, j, k] -> [i, k] : 0 <= i < 4 and 0 <= j < 4 and 0 <= k < 4 }"),
        # Separable 5D -> 6D map mixing identity + Euclidean split + skew
        isl.Map(
            "{ [b, h, i, k, l] -> [b, h, io, ii, 2*k + l, k + l] : "
            "0 <= b < 4 and 0 <= h < 4 and 0 <= i < 16 and "
            "io = floord(i, 4) and ii = i - 4*io and 0 <= k < 6 and 0 <= l < 6 }"
        ),
    ]

    # Random affine, split, collapsing, and multi-statement maps
    for _ in range(40):
        kind = rng.choice(["perm", "scale", "split", "collapse", "spread", "tagged"])
        hi = rng.randint(1, 12)
        if kind == "perm":
            c0, c1 = rng.randint(-5, 5), rng.randint(-5, 5)
            s0, s1 = rng.choice([-1, 1]), rng.choice([-1, 1])
            maps.append(
                isl.Map(
                    f"{{ [i, j] -> [{s0}*j + {c0}, {s1}*i + {c1}] : "
                    f"0 <= i < {hi} and 0 <= j < {hi} }}"
                )
            )
        elif kind == "scale":
            a = rng.choice([-3, -2, -1, 0, 1, 2, 3])
            b = rng.randint(-4, 4)
            maps.append(isl.Map(f"{{ [i] -> [{a}*i + {b}] : 0 <= i < {hi} }}"))
        elif kind == "split":
            B = rng.choice([2, 3, 4, 8])
            maps.append(
                isl.Map(
                    f"{{ [i] -> [o, r] : o = floord(i, {B}) and r = i - {B}*o "
                    f"and 0 <= i < {hi} }}"
                )
            )
        elif kind == "collapse":
            jb = rng.randint(1, 4)
            maps.append(
                isl.Map(f"{{ [i, j] -> [i] : 0 <= i < {hi} and 0 <= j < {jb} }}")
            )
        elif kind == "spread":
            jb = rng.randint(1, 4)
            maps.append(
                isl.Map(f"{{ [i] -> [i, j] : 0 <= i < {hi} and 0 <= j < {jb} }}")
            )
        else:
            t1, t2 = rng.randint(0, 2), rng.randint(0, 2)
            o1, o2 = rng.randint(0, 2), rng.randint(0, 2)
            B = rng.choice([2, 4])
            maps.append(
                isl.Map(
                    f"[n] -> {{ [s = {t1}, x] -> [s_ = {o1}, y = x + 1] : 0 <= x < n; "
                    f"[s = {t2}, x] -> [s_ = {o2}, y = -x] : 0 <= x < n }}"
                )
            )
    return maps


def _generate_fuzz_bijection_on_pairs(
    rng: random.Random,
) -> list[tuple[isl.Map, isl.Set]]:
    pairs: list[tuple[isl.Map, isl.Set]] = [
        (isl.Map("{ [i] -> [i] : 0 <= i < 3 }"), isl.Set("{ [i] : 0 <= i < 4 }")),
        (isl.Map("{ [i] -> [2*i] }"), isl.Set("{ [i] : 0 <= i < 8 }")),
        (isl.Map("{ [i] -> [0] }"), isl.Set("{ [i] : 0 <= i < 4 }")),
        (isl.Map("{ [i] -> [0] }"), isl.Set("{ [i] : i = 2 }")),
        (isl.Map("{ [i] -> [i] : 1 = 0 }"), isl.Set("{ [i] : 1 = 0 }")),
        (
            isl.Map("{ [i] -> [j] : j = i and 0 <= j < 3 }"),
            isl.Set("{ [i] : 0 <= i < 4 }"),
        ),
        (
            isl.Map(
                "{ [s, x0] -> [s_ = s, y0 = x0] : 0 <= s <= 1; "
                "[s = 2, x0] -> [s_ = 2, y0 = 1 + x0] }"
            ),
            isl.Set("[n] -> { [s, x0] : 0 < s <= 2 and 0 <= x0 < n }"),
        ),
        (
            isl.Map(
                "{ [s = 0, x0] -> [s_ = 0, y0 = x0]; "
                "[s = 2, x0] -> [s_ = 2, y0 = 1 + x0] }"
            ),
            isl.Set("[n] -> { [s, x0] : 0 <= s <= 2 and 0 <= x0 < n }"),
        ),
    ]
    for _ in range(30):
        lo_m, hi_m = rng.randint(0, 3), rng.randint(4, 10)
        lo_d, hi_d = rng.randint(0, 3), rng.randint(4, 10)
        a = rng.choice([-1, 0, 1, 2])
        m = isl.Map(f"{{ [i] -> [{a}*i + 1] : {lo_m} <= i < {hi_m} }}")
        d = isl.Set(f"{{ [i] : {lo_d} <= i < {hi_d} }}")
        pairs.append((m, d))
    return pairs


def _generate_fuzz_monotone_pairs(
    rng: random.Random,
) -> list[tuple[isl.Map, isl.Map]]:
    pairs: list[tuple[isl.Map, isl.Map]] = [
        # Empty / self-dependence
        (isl.Map("{ [i] -> [i] }"), isl.Map("{ [i] -> [j] : 1 = 0 }")),
        (isl.Map("{ [i] -> [i] }"), isl.Map("{ [i] -> [i] : 0 <= i < 8 }")),
        (isl.Map("{ [i] -> [i] }"), isl.Map("{ [i] -> [i'] : 0 <= i <= i' < 8 }")),
        (isl.Map("{ [i] -> [i] }"), isl.Map("{ [i] -> [i'] : 0 <= i < i' < 8 }")),
        (isl.Map("{ [i] -> [-i] }"), isl.Map("{ [i] -> [i'] : 0 <= i < i' < 8 }")),
        # Jacobi tiling (illegal without skew, legal with skew!)
        (
            isl.Map(
                "{ [t, i] -> [to, io, ti, ii] : "
                "to = floord(t, 4) and ti = t - 4*to and "
                "io = floord(i, 4) and ii = i - 4*io }"
            ),
            isl.Map("{ [t, i] -> [t + 1, i - 1] : 0 <= t < 16 and 1 <= i < 16 }"),
        ),
        (
            isl.Map(
                "{ [t, i] -> [to, io, ti, ii] : "
                "to = floord(t, 4) and ti = t - 4*to and "
                "io = floord(i + t, 4) and ii = i + t - 4*io }"
            ),
            isl.Map("{ [t, i] -> [t + 1, i - 1] : 0 <= t < 16 and 1 <= i < 16 }"),
        ),
        # Multi-statement schedule (valid and invalid)
        (
            isl.Map(
                "[n] -> { [s = 1, x] -> [1, x, 0] : 0 <= x < n; "
                "[s = 2, x] -> [1, x + 1, 1] : 0 < x < n }"
            ),
            isl.Map(
                "[n] -> { [s = 1, x] -> [s' = 2, x' = x + 1] : 0 <= x < n - 2; "
                "[s = 1, x] -> [s' = 2, x' = x - 1] : 2 <= x < n }"
            ),
        ),
        (
            isl.Map(
                "[n] -> { [s = 1, x] -> [1, x, 1] : 0 <= x < n; "
                "[s = 2, x] -> [1, x + 1, 0] : 0 < x < n }"
            ),
            isl.Map("[n] -> { [s = 1, x] -> [s' = 2, x' = x - 1] : 2 <= x < n }"),
        ),
    ]

    for _ in range(45):
        dt = rng.randint(-1, 2)
        di = rng.randint(-2, 2)
        sched_kind = rng.choice(["id", "swap", "rev", "tile", "skew"])
        if sched_kind == "id":
            s = isl.Map("[n] -> { [t, i] -> [t, i] : 0 <= t < n and 0 <= i < n }")
        elif sched_kind == "swap":
            s = isl.Map("[n] -> { [t, i] -> [i, t] : 0 <= t < n and 0 <= i < n }")
        elif sched_kind == "rev":
            s = isl.Map("[n] -> { [t, i] -> [-t, i] : 0 <= t < n and 0 <= i < n }")
        elif sched_kind == "tile":
            s = isl.Map(
                "[n] -> { [t, i] -> [to, io, ti, ii] : "
                "to = floord(t, 4) and ti = t - 4*to and "
                "io = floord(i, 4) and ii = i - 4*io and 0 <= t < n and 0 <= i < n }"
            )
        else:
            s = isl.Map("[n] -> { [t, i] -> [t, i + t] : 0 <= t < n and 0 <= i < n }")
        if rng.random() < 0.7:
            d = isl.Map(
                f"[n] -> {{ [t, i] -> [t + {dt}, i + {di}] : "
                f"2 <= t < n - 2 and 2 <= i < n - 2 }}"
            )
        else:
            d = isl.Map(
                f"[n] -> {{ [t, i] -> [t', i'] : "
                f"0 <= t < n and 0 <= i < n and t' >= t + {dt} and i' >= i + {di} "
                f"and t' < n and i' < n }}"
            )
        pairs.append((s, d))
    return pairs


def test_differential_fuzzing_zero_disagreements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """350+ randomized & adversarial queries: 0 disagreements vs Tier 4 ISL."""
    rng = random.Random(20261220)
    total_checked = 0

    # 1. is_empty (both public oracle & direct tier solvers)
    for s in _generate_fuzz_sets(rng):
        exact = _exact_is_empty(s, monkeypatch)
        monkeypatch.setenv(ENV_ISL_FASTPATHS, "1")
        clear_oracle_fastpath_cache()
        fast = is_empty(s)
        assert fast == exact, f"is_empty mismatch on {s}: fast={fast}, exact={exact}"
        for tier_fn in (fp._tier1_is_empty, fp._tier2_is_empty, fp._tier3_is_empty):
            dec = tier_fn(s)
            if dec is not None:
                assert dec.value == exact, (
                    f"{tier_fn.__name__} mismatch on {s}: {dec.value} != {exact}"
                )
        total_checked += 1

    # 2. is_subset (both public oracle & direct tier solvers + witness validity)
    for small, large in _generate_fuzz_subset_pairs(rng):
        exact = _exact_is_subset(small, large, monkeypatch)
        monkeypatch.setenv(ENV_ISL_FASTPATHS, "1")
        clear_oracle_fastpath_cache()
        verdict = is_subset(small, large)
        assert bool(verdict) == exact, (
            f"is_subset mismatch on ({small}, {large}): fast={verdict}, exact={exact}"
        )
        if (
            not verdict
            and not verdict.parameters
            and small.dim(isl.dim_type.param) == 0
        ):
            assert verdict.witness is not None
            assert _point_in_set(small, verdict.witness), (
                f"witness {verdict.witness} not in {small}"
            )
            assert not _point_in_set(large, verdict.witness), (
                f"witness {verdict.witness} unexpectedly in {large}"
            )
        for tier_fn in (fp._tier1_is_subset, fp._tier2_is_subset, fp._tier3_is_subset):
            dec = tier_fn(small, large)
            if dec is not None:
                assert dec.value == exact, (
                    f"{tier_fn.__name__} mismatch on ({small}, {large}): "
                    f"{dec.value} != {exact}"
                )
        total_checked += 1

    # 3. is_bijective
    for a_map in _generate_fuzz_maps(rng):
        exact = _exact_is_bijective(a_map, monkeypatch)
        monkeypatch.setenv(ENV_ISL_FASTPATHS, "1")
        clear_oracle_fastpath_cache()
        fast = bool(is_bijective(a_map))
        assert fast == exact, f"is_bijective mismatch on {a_map}: {fast} != {exact}"
        for tier_fn in (fp._tier1_is_bijective, fp._tier3_is_bijective):
            dec = tier_fn(a_map)
            if dec is not None:
                assert dec.value == exact, (
                    f"{tier_fn.__name__} mismatch on {a_map}: {dec.value} != {exact}"
                )
        total_checked += 1

    # 4. is_bijection_on
    for a_map, dom in _generate_fuzz_bijection_on_pairs(rng):
        exact = _exact_is_bijection_on(a_map, dom, monkeypatch)
        monkeypatch.setenv(ENV_ISL_FASTPATHS, "1")
        clear_oracle_fastpath_cache()
        fast = bool(is_bijection_on(a_map, dom))
        assert fast == exact, (
            f"is_bijection_on mismatch on ({a_map}, {dom}): {fast} != {exact}"
        )
        total_checked += 1

    # 5. is_monotone
    for sched, deps in _generate_fuzz_monotone_pairs(rng):
        exact = _exact_is_monotone(sched, deps, monkeypatch)
        monkeypatch.setenv(ENV_ISL_FASTPATHS, "1")
        clear_oracle_fastpath_cache()
        fast = bool(is_monotone(sched, deps))
        assert fast == exact, (
            f"is_monotone mismatch on ({sched}, {deps}): {fast} != {exact}"
        )
        total_checked += 1

    assert total_checked >= 300, f"expected >= 300 fuzz cases, ran {total_checked}"


# }}}


# {{{ Real Loopty schedule verification & fast-path hit rate


def test_real_loopty_schedules_high_hit_rate_and_exact_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real Loopty schedules verify identically with high Timsort fast-path hit rate."""
    # An answer from an earlier run's disk cache would count as a miss here.
    monkeypatch.setenv("LOOPTY_NO_DISK_CACHE", "1")

    @kernel
    def gemm(
        A: Arr[Fin[m], Fin[k], Real],  # noqa: F821
        B: Arr[Fin[k], Fin[n], Real],  # noqa: F821
        C: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in C.dom[0]:
            for j in C.dom[1]:
                for t in A.dom[1]:
                    C[i, j] += A[i, t] * B[t, j]

    @kernel
    def stencil_3d(
        u: Arr[Fin[nx], Fin[ny], Fin[nz], Real],  # noqa: F821
        out: Arr[Fin[nx], Fin[ny], Fin[nz], Real],  # noqa: F821
    ) -> None:
        for ix, iy, iz in out.dom:
            if (
                (ix > 0)
                & (ix + 1 < out.dom[0].size)
                & (iy > 0)
                & (iy + 1 < out.dom[1].size)
                & (iz > 0)
                & (iz + 1 < out.dom[2].size)
            ):
                out[ix, iy, iz] = (
                    u[ix - 1, iy, iz]
                    + u[ix + 1, iy, iz]
                    + u[ix, iy - 1, iz]
                    + u[ix, iy + 1, iz]
                    + u[ix, iy, iz - 1]
                    + u[ix, iy, iz + 1]
                )

    def run_schedules() -> list[tuple[str, str]]:
        s1 = (
            Schedule(gemm)
            .tile(gemm.i, gemm.j, 16, 16)
            .split(gemm.t, 8)
            .interchange(gemm.i.inner, gemm.t.outer)
            .parallel(gemm.i.outer)
        )
        s2 = (
            Schedule(stencil_3d)
            .tile(stencil_3d.ix, stencil_3d.iy, 8, 8)
            .split(stencil_3d.iz, 4)
            .parallel(stencil_3d.ix.outer)
        )
        assert s1.buildable[0], s1.buildable[1]
        assert s2.buildable[0], s2.buildable[1]
        # Also verify symbolic FlashAttention causal/window & FMM triangular obligations
        causal = isl.Set(
            "[b, h, n] -> { [bi, hi, i, j] : "
            "0 <= bi < b and 0 <= hi < h and 0 <= i < n and 0 <= j <= i }"
        )
        window = isl.Set(
            "[b, h, n] -> { [bi, hi, i, j] : "
            "0 <= bi < b and 0 <= hi < h and "
            "0 <= i < n and 0 <= j <= i and i - 64 < j }"
        )
        square = isl.Set(
            "[b, h, n] -> { [bi, hi, i, j] : "
            "0 <= bi < b and 0 <= hi < h and 0 <= i < n and 0 <= j < n }"
        )
        assert decide(Subset(window, causal)).ok
        assert decide(Subset(causal, square)).ok
        assert not decide(Empty(window)).ok
        return [(f.kind, f.status.value) for s in (s1, s2) for f in s.facts()]

    # Exact baseline (Tier 4 only)
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "0")
    reset_oracle_fastpath_stats(clear_cache=True)
    baseline_facts = run_schedules()
    baseline_stats = oracle_fastpath_stats()
    assert baseline_stats["fastpath_hits"] == 0
    assert baseline_stats["tier4_isl"] > 0

    # Timsort fast paths (Tiers 0-3)
    monkeypatch.setenv(ENV_ISL_FASTPATHS, "1")
    reset_oracle_fastpath_stats(clear_cache=True)
    fast_facts = run_schedules()
    fast_stats = oracle_fastpath_stats()

    assert fast_facts == baseline_facts
    assert not any(status == Status.REFUTED.value for _, status in fast_facts)
    assert fast_stats["total"] > 0
    assert fast_stats["hit_rate"] >= 0.70, f"low hit rate: {fast_stats}"


# }}}
