"""LOC counting, ULP distance, tolerance checks, formal obligations, and cost gates."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

_RunnerFn = Callable[
    [Mapping[str, Any], Mapping[str, int], Sequence[str]],
    tuple[dict[str, np.ndarray], float],
]



def _count_loc(text: str, *, comment_prefix: str = "#") -> int:
    return sum(
        1
        for line in text.splitlines()
        if (s := line.strip()) and not s.startswith(comment_prefix)
    )


def _source_loc(obj: Any) -> int:
    try:
        return _count_loc(inspect.getsource(obj))
    except Exception:  # noqa: BLE001
        return 0


def _ulp_distance_real(a: np.ndarray, b: np.ndarray) -> int:
    """Exact IEEE-754 ULP distance between two real float16/float32/float64 arrays."""
    if a.size == 0:
        return 0
    dt = np.result_type(a.dtype, b.dtype)
    if dt == np.dtype(np.float64):
        ia = a.astype(np.float64, copy=False).view(np.int64)
        ib = b.astype(np.float64, copy=False).view(np.int64)
        sign_mask = np.int64(-1) << np.int64(63)
        oa = np.where(ia < 0, sign_mask - ia, ia)
        ob = np.where(ib < 0, sign_mask - ib, ib)
        return int(np.max(np.abs(oa.astype(np.int64) - ob.astype(np.int64))))
    for ftype, itype, shift in ((np.float32, np.int32, 31), (np.float16, np.int16, 15)):
        if dt == np.dtype(ftype):
            ia = a.astype(ftype, copy=False).view(itype).astype(np.int64)
            ib = b.astype(ftype, copy=False).view(itype).astype(np.int64)
            sign_val = 1 << shift
            oa = np.where(ia < 0, sign_val - ia, ia)
            ob = np.where(ib < 0, sign_val - ib, ib)
            return int(np.max(np.abs(oa - ob)))
    return 0


def _ulp_distance(got: np.ndarray, want: np.ndarray) -> int:
    if got.size == 0:
        return 0
    dt = np.result_type(got.dtype, want.dtype)
    if dt.kind == "f":
        if not (np.all(np.isfinite(got)) and np.all(np.isfinite(want))):
            return (1 << 53) if dt == np.dtype(np.float64) else (1 << 24)
        return _ulp_distance_real(got, want)
    if dt.kind == "c":
        if not (np.all(np.isfinite(got)) and np.all(np.isfinite(want))):
            return 1 << 53
        return max(
            _ulp_distance_real(got.real, want.real),
            _ulp_distance_real(got.imag, want.imag),
        )
    if dt.kind in ("i", "u", "b"):
        return int(np.max(np.abs(got.astype(np.int64) - want.astype(np.int64))))
    return 0


def _default_tolerances(dtype: np.dtype) -> tuple[float, float]:
    if dtype in (np.dtype(np.float64), np.dtype(np.complex128)):
        return 1e-11, 1e-12
    if dtype in (np.dtype(np.float32), np.dtype(np.complex64)):
        return 1e-5, 1e-5
    if dtype == np.dtype(np.float16):
        return 1e-2, 1e-2
    return 0.0, 0.0



def _check_formal_obligations(kern: Any, sched: Any) -> dict[str, int]:
    from lanky.ledger import Status

    from loopty.verify.oracle import settle
    from loopty.verify.typing import decided_facts

    summary = {"decided": 0, "tested": 0, "assumed": 0, "refuted": 0, "open": 0}
    all_facts = decided_facts(kern.term)
    if sched is not None:
        all_facts.extend(settle(f) for f in sched.facts())
        if getattr(sched, "buildable", True) is False and not any(
            f.status is Status.REFUTED for f in all_facts
        ):
            summary["refuted"] += 1

    status_keys = {
        Status.DECIDED: "decided",
        Status.TESTED: "tested",
        Status.ASSUMED: "assumed",
        Status.REFUTED: "refuted",
    }
    for fact in all_facts:
        st = getattr(fact, "status", None)
        key = status_keys.get(st)
        if key is None:
            val = getattr(st, "value", str(st)).lower()
            key = val if val in summary else "open"
        summary[key] += 1
    return summary



def _compare_outputs(
    got_map: Mapping[str, np.ndarray],
    want_map: Mapping[str, np.ndarray],
    sizes: Mapping[str, int],
    *,
    rtol: float | None,
    atol: float | None,
) -> tuple[bool, float, float, int, str | None]:
    max_abs = max_rel = 0.0
    max_ulp = 0

    for name in sorted(want_map):
        got, want = np.asarray(got_map[name]), np.asarray(want_map[name])
        if got.shape != want.shape:
            return (
                False,
                float("inf"),
                float("inf"),
                1 << 53,
                f"sizes={dict(sizes)} output={name!r}: shape mismatch "
                f"got={got.shape} vs want={want.shape}",
            )
        if want.size == 0:
            continue

        common = np.result_type(got.dtype, want.dtype)
        g, w = got.astype(common, copy=False), want.astype(common, copy=False)
        if common.kind in ("f", "c"):
            g_nan, w_nan = np.isnan(g), np.isnan(w)
            if not np.array_equal(g_nan, w_nan):
                idx = tuple(int(i) for i in np.argwhere(g_nan != w_nan)[0])
                return (
                    False,
                    float("inf"),
                    float("inf"),
                    1 << 53,
                    f"sizes={dict(sizes)} output={name}{list(idx)}: NaN mismatch "
                    f"(got={g[idx]!r}, want={w[idx]!r})",
                )
            diff = np.where(g_nan & w_nan, 0.0, np.abs(g - w))
            rel = np.where(g_nan & w_nan, 0.0, diff / np.maximum(np.abs(w), 1e-30))
            worst_flat = int(np.argmax(diff))
            cur_abs = float(diff.reshape(-1)[worst_flat])
            cur_rel = float(np.max(rel))
            cur_ulp = _ulp_distance(g, w)
        else:
            diff = np.abs(g.astype(np.int64) - w.astype(np.int64))
            worst_flat = int(np.argmax(diff))
            cur_abs = float(diff.reshape(-1)[worst_flat])
            cur_rel = cur_abs / max(abs(float(w.reshape(-1)[worst_flat])), 1.0)
            cur_ulp = int(cur_abs)
        worst_idx = tuple(int(i) for i in np.unravel_index(worst_flat, diff.shape))

        max_abs = max(max_abs, cur_abs)
        max_rel = max(max_rel, cur_rel)
        max_ulp = max(max_ulp, cur_ulp)
        def_rtol, def_atol = _default_tolerances(common)
        eff_rtol = def_rtol if rtol is None else rtol
        eff_atol = def_atol if atol is None else atol
        ok = (
            bool(np.allclose(g, w, rtol=eff_rtol, atol=eff_atol, equal_nan=True))
            if common.kind in ("f", "c")
            else bool(np.array_equal(g, w))
        )
        if not ok:
            witness = (
                f"sizes={dict(sizes)} output={name}{list(worst_idx)}: "
                f"got={g[worst_idx]!r}, want={w[worst_idx]!r}, "
                f"abs_err={cur_abs:.3e}, rel_err={cur_rel:.3e}, ulp_err={cur_ulp} "
                f"(tol: rtol={eff_rtol:.1e}, atol={eff_atol:.1e})"
            )
            return False, max_abs, max_rel, max_ulp, witness

    return True, max_abs, max_rel, max_ulp, None



def _run_cost_gate(sched: Any, *, device: str) -> dict[str, Any] | None:
    if sched is None or getattr(sched, "target", None) != "opencl":
        return None
    from loopty.perf.cost_model import analyze_schedule

    rep = analyze_schedule(sched, device=device)
    return {
        "device": rep.device.name,
        "wg": rep.wg_size,
        "occupancy_pct": rep.estimated_occupancy_pct,
        "local_bytes": rep.local_mem_bytes,
        "private_bytes": rep.private_mem_bytes,
        "est_regs": rep.estimated_registers_per_item,
        "barriers": rep.barrier_count,
        "score": rep.score,
        "high_warnings": [str(w) for w in rep.high_warnings],
    }


