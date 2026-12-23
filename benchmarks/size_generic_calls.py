"""Time a compiled call's first call at a new set of sizes against a steady call.

A compiled C call (``Schedule(k).compiled()``) is built once, and then called.
A workload whose sizes depend on its input, an iteration on an active set that
shrinks from step to step, or rows whose lengths the data decides, calls each
kernel at many sizes, most of them once. This driver reproduces that pattern
with small synthetic kernels and says what a call at a new size costs beside
a call at a size already seen:

``newton``
    one Newton step of a polynomial root on an active set of ``na`` pairs:
    a three-term recurrence into scratch arrays of the set's length, then two
    sums read through an index array into the targets (``Fin[nt]``).
``curve``
    a larger step of the same kind: the complex Newton step for the point of
    a space curve nearest a target, with twelve sums through two levels of
    index arrays, as an iteration's kernel in a real code is.
``ragged``
    a gathered row sum through a ragged column list: ``cnt`` is data, the
    rows' extents are its values, and each entry indexes ``x``.
``chain``
    a program of two kernels joined by an array the program makes, so that
    the lowering keeps it as a temporary of the one kernel.
``dense``
    an elementwise kernel over plain real arrays, with no index argument and
    nothing a call checks by value.

Subcommands:

``calls``
    In one process: build each kernel, then for each one

    * ``steady``: one size, the same arrays, ``--repeat`` calls (after the
      first call at that size, which is reported apart);
    * ``fresh``: the same size, new arrays at every call;
    * ``sweep``: ``--sizes`` new sizes, each called once, on new arrays;
    * ``revisit``: the same sizes again, in the same order, on new arrays.

    ``sweep`` against ``revisit`` is what a new size costs; ``revisit``
    against ``fresh`` is what new arrays cost. ``--breakdown`` wraps the
    phases of a call (``loopty.backends.compiled.Compiled``'s checks, its per-size
    record and its parts, the loopy executor's run) and sums the time inside
    each by stage. ``--profile DIR`` runs cProfile over each stage instead
    and writes one ``.prof`` file per kernel and stage, with a text summary.
``build``
    The per-process costs: the wall of the imports, then per kernel the
    schedule (trace, checks, lowering) and ``compiled()`` (code generation
    and the compiler), with ``--profile FILE`` for cProfile over all of it.

Each run prints one JSON object. The numbers describe the machine that ran
them; none is kept in the repository.

Example::

    python benchmarks/size_generic_calls.py build
    python benchmarks/size_generic_calls.py calls --sizes 60 --repeat 50 --breakdown
    python benchmarks/size_generic_calls.py calls --sizes 60 --profile prof/
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

T_START = time.perf_counter()

#: The order of the Newton step's recurrence and of the chain's scratch.
ORDER = 8


# {{{ the kernels, defined on first use


def define() -> dict[str, Any]:
    """The kernels and programs, traced lazily by loopty when built.

    Defined here and not at the top of the file so that ``build`` can time
    the imports; the names a kernel's signature and body read are bound as
    the module's globals, where loopty reads them, as in a kernel file.
    """
    global Arr, Fin, Nat, Real, reduce_sum, where
    from lanky.prelude import Nat, Real

    from loopty import Arr, Fin, kernel, program, reduce_sum
    from loopty.math import where

    @kernel
    def newton_step(
        pt: Arr[Fin[na], Fin[nt]],  # noqa: F821
        coef: Arr[Fin[nt], Fin[8], Real],  # noqa: F821
        lca: Arr[Fin[8], Real],  # noqa: F821
        t: Arr[Fin[na], Real],  # noqa: F821
        P: Arr[Fin[8], Fin[na], Real],  # noqa: F821, N803
        D: Arr[Fin[8], Fin[na], Real],  # noqa: F821, N803
        tn: Arr[Fin[na], Real],  # noqa: F821
        dt: Arr[Fin[na], Real],  # noqa: F821
    ):
        """One Newton step of sum_j coef[p, j] P_j(t) = 0 per active pair."""
        for j, a in P.dom:
            if j == 0:
                P[j, a] = 1.0
                D[j, a] = 0.0
            elif j == 1:
                P[j, a] = t[a]
                D[j, a] = 1.0
            else:
                P[j, a] = lca[j - 1] * t[a] * P[j - 1, a] - P[j - 2, a]
                D[j, a] = lca[j - 1] * (P[j - 1, a] + t[a] * D[j - 1, a]) - D[j - 2, a]
        for a in tn.dom:
            f = reduce_sum(coef[pt[a], j] * P[j, a] for j in lca.dom)
            g = reduce_sum(coef[pt[a], j] * D[j, a] for j in lca.dom)
            step = f * g / where(g * g < 1e-300, 1e-300, g * g)
            tn[a] = t[a] - step
            dt[a] = step * step

    @kernel
    def curve_newton(
        pe: Arr[Fin[na], Fin[3]],  # noqa: F821
        pt: Arr[Fin[na], Fin[nt]],  # noqa: F821
        tp: Arr[Fin[nt], Fin[npan]],  # noqa: F821
        tx: Arr[Fin[3], Fin[nt], Real],  # noqa: F821
        xh: Arr[Fin[npan], Fin[3], Fin[3], Fin[14], Real],  # noqa: F821
        lca: Arr[Fin[14], Real],  # noqa: F821
        lcb: Arr[Fin[14], Real],  # noqa: F821
        tr: Arr[Fin[na], Real],  # noqa: F821
        ti: Arr[Fin[na], Real],  # noqa: F821
        Pr: Arr[Fin[14], Fin[na], Real],  # noqa: F821, N803
        Pi: Arr[Fin[14], Fin[na], Real],  # noqa: F821, N803
        Dr: Arr[Fin[14], Fin[na], Real],  # noqa: F821, N803
        Di: Arr[Fin[14], Fin[na], Real],  # noqa: F821, N803
        nr: Arr[Fin[na], Real],  # noqa: F821
        ni: Arr[Fin[na], Real],  # noqa: F821
        da: Arr[Fin[na], Real],  # noqa: F821
    ):
        """A complex Newton step for the nearest point of a curve to a target.

        Each active pair is a target (through ``pt``), a panel (through the
        target's ``tp``) and one of the panel's three curves (``pe``), given
        by its Legendre coefficients ``xh``; the step solves
        ``(r(t) - x) . (r(t) - x) = 0`` at complex ``t``, in real pairs.
        """
        for j, a in Pr.dom:
            if j == 0:
                Pr[j, a] = 1.0
                Pi[j, a] = 0.0
                Dr[j, a] = 0.0
                Di[j, a] = 0.0
            elif j == 1:
                Pr[j, a] = tr[a]
                Pi[j, a] = ti[a]
                Dr[j, a] = 1.0
                Di[j, a] = 0.0
            else:
                Pr[j, a] = (
                    lca[j - 1] * (tr[a] * Pr[j - 1, a] - ti[a] * Pi[j - 1, a])
                    - lcb[j - 1] * Pr[j - 2, a]
                )
                Pi[j, a] = (
                    lca[j - 1] * (tr[a] * Pi[j - 1, a] + ti[a] * Pr[j - 1, a])
                    - lcb[j - 1] * Pi[j - 2, a]
                )
                Dr[j, a] = (
                    lca[j - 1]
                    * (Pr[j - 1, a] + tr[a] * Dr[j - 1, a] - ti[a] * Di[j - 1, a])
                    - lcb[j - 1] * Dr[j - 2, a]
                )
                Di[j, a] = (
                    lca[j - 1]
                    * (Pi[j - 1, a] + tr[a] * Di[j - 1, a] + ti[a] * Dr[j - 1, a])
                    - lcb[j - 1] * Di[j - 2, a]
                )
        for a in nr.dom:
            p = tp[pt[a]]
            e = pe[a]
            cxr = reduce_sum(xh[p, e, 0, j] * Pr[j, a] for j in lca.dom) - tx[0, pt[a]]
            cxi = reduce_sum(xh[p, e, 0, j] * Pi[j, a] for j in lca.dom)
            cyr = reduce_sum(xh[p, e, 1, j] * Pr[j, a] for j in lca.dom) - tx[1, pt[a]]
            cyi = reduce_sum(xh[p, e, 1, j] * Pi[j, a] for j in lca.dom)
            czr = reduce_sum(xh[p, e, 2, j] * Pr[j, a] for j in lca.dom) - tx[2, pt[a]]
            czi = reduce_sum(xh[p, e, 2, j] * Pi[j, a] for j in lca.dom)
            dxr = reduce_sum(xh[p, e, 0, j] * Dr[j, a] for j in lca.dom)
            dxi = reduce_sum(xh[p, e, 0, j] * Di[j, a] for j in lca.dom)
            dyr = reduce_sum(xh[p, e, 1, j] * Dr[j, a] for j in lca.dom)
            dyi = reduce_sum(xh[p, e, 1, j] * Di[j, a] for j in lca.dom)
            dzr = reduce_sum(xh[p, e, 2, j] * Dr[j, a] for j in lca.dom)
            dzi = reduce_sum(xh[p, e, 2, j] * Di[j, a] for j in lca.dom)
            fr = cxr * cxr - cxi * cxi + cyr * cyr - cyi * cyi + czr * czr - czi * czi
            fi = 2.0 * (cxr * cxi + cyr * cyi + czr * czi)
            gr = 2.0 * (
                cxr * dxr - cxi * dxi + cyr * dyr - cyi * dyi + czr * dzr - czi * dzi
            )
            gi = 2.0 * (
                cxr * dxi + cxi * dxr + cyr * dyi + cyi * dyr + czr * dzi + czi * dzr
            )
            gg = where(gr * gr + gi * gi < 1e-300, 1e-300, gr * gr + gi * gi)
            dtr = -(fr * gr + fi * gi) / gg
            dti = -(fi * gr - fr * gi) / gg
            nr[a] = tr[a] + dtr
            ni[a] = ti[a] + dti
            da[a] = dtr * dtr + dti * dti

    @kernel
    def gathered_rows(
        cnt: Arr[Fin[n], Nat],  # noqa: F821
        col: Arr[Fin[n], Fin[cnt], Fin[m]],  # noqa: F821
        val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
        x: Arr[Fin[m], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        """Each row's sum of val times x at its columns."""
        for r in y.dom:
            y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])

    @kernel
    def square(u: Arr[Fin[n], Real], f: Arr[Fin[n], Real]):  # noqa: F821
        for j in u.dom:
            f[j] = u[j] * u[j]

    @kernel
    def smooth(f: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):  # noqa: F821
        for i in out.dom:
            if i > 0 and i + 1 < out.dom.size:
                out[i] = 0.25 * f[i - 1] + 0.5 * f[i] + 0.25 * f[i + 1]

    @program
    def smoothed_square(u, out):
        f = Arr.zeros_like(u)
        square(u, f)
        smooth(f, out)

    @kernel
    def blend(
        a: Arr[Fin[n], Real],  # noqa: F821
        b: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in out.dom:
            out[i] = 0.75 * a[i] + 0.25 * b[i] * b[i]

    return {
        "newton": newton_step,
        "curve": curve_newton,
        "ragged": gathered_rows,
        "chain": smoothed_square,
        "dense": blend,
    }


def inputs(name: str, size: int, rng: Any, call: Any) -> dict[str, Any]:
    """Arguments of kernel ``name`` at ``size``, in the dtypes ``call`` reads."""
    import numpy as np

    from loopty import Rows

    dt = call.dtypes

    def real(*shape: int, key: str) -> Any:
        return np.ascontiguousarray(rng.standard_normal(shape), dtype=dt[key])

    if name == "newton":
        na = size
        nt = max(4, size // 3)
        return {
            "pt": rng.integers(0, nt, na).astype(dt["pt"]),
            "coef": real(nt, ORDER, key="coef"),
            "lca": np.array(
                [(2 * k + 1) / (k + 1) for k in range(ORDER)], dtype=dt["lca"]
            ),
            "t": real(na, key="t"),
            "P": np.zeros((ORDER, na), dt["P"]),
            "D": np.zeros((ORDER, na), dt["D"]),
            "tn": np.zeros(na, dt["tn"]),
            "dt": np.zeros(na, dt["dt"]),
        }
    if name == "curve":
        na = size
        nt = max(4, size // 6)
        npan = max(2, nt // 4)
        lca = np.array([(2 * k + 1) / (k + 1) for k in range(14)], dtype=dt["lca"])
        lcb = np.array([k / (k + 1) for k in range(14)], dtype=dt["lcb"])
        return {
            "pe": rng.integers(0, 3, na).astype(dt["pe"]),
            "pt": rng.integers(0, nt, na).astype(dt["pt"]),
            "tp": rng.integers(0, npan, nt).astype(dt["tp"]),
            "tx": real(3, nt, key="tx"),
            "xh": real(npan, 3, 3, 14, key="xh"),
            "lca": lca,
            "lcb": lcb,
            "tr": real(na, key="tr"),
            "ti": real(na, key="ti"),
            **{k: np.zeros((14, na), dt[k]) for k in ("Pr", "Pi", "Dr", "Di")},
            **{k: np.zeros(na, dt[k]) for k in ("nr", "ni", "da")},
        }
    if name == "ragged":
        n = size
        m = max(4, size // 2)
        counts = rng.integers(0, 9, n)
        offsets = np.zeros(n + 1, dtype=call.offsets_dtypes["col"])
        offsets[1:] = np.cumsum(counts)
        nnz = int(offsets[-1])
        return {
            "cnt": counts.astype(dt["cnt"]),
            "col": Rows(rng.integers(0, m, nnz).astype(dt["col"]), offsets=offsets),
            "val": Rows(real(nnz, key="val"), offsets=offsets.copy()),
            "x": real(m, key="x"),
            "y": np.zeros(n, dt["y"]),
        }
    if name == "chain":
        return {"u": real(size, key="u"), "out": np.zeros(size, dt["out"])}
    if name == "dense":
        return {
            "a": real(size, key="a"),
            "b": real(size, key="b"),
            "out": np.zeros(size, dt["out"]),
        }
    raise ValueError(name)


def sweep_sizes(count: int, steady: int, seed: int) -> list[int]:
    """``count`` distinct sizes, none equal to ``steady``: shrinking active sets.

    Several chunks, each a geometric decay from a starting size the chunk
    draws, as an iteration on an active set gives; repeated sizes dropped.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    out: list[int] = []
    seen = {steady}
    while len(out) < count:
        start = int(rng.integers(400, 4000))
        size = start
        while size > 8 and len(out) < count:
            if size not in seen:
                seen.add(size)
                out.append(size)
            size = int(size * float(rng.uniform(0.55, 0.9)))
    return out


# }}}


# {{{ the phases of a call, timed by wrapping


class Phases:
    """Inclusive wall time and count per phase, by the stage that is running."""

    def __init__(self) -> None:
        self.stage = "build"
        self.total: dict[str, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self.count: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._undo: list[tuple[Any, str, Any]] = []

    def wrap(self, owner: Any, attribute: str, label: str) -> None:
        original = (
            owner.__dict__[attribute]
            if isinstance(owner, type)
            else getattr(owner, attribute)
        )
        phases = self

        def timed(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                phases.total[phases.stage][label] += time.perf_counter() - start
                phases.count[phases.stage][label] += 1

        timed.__wrapped__ = original  # type: ignore[attr-defined]
        setattr(owner, attribute, timed)
        self._undo.append((owner, attribute, original))

    def install(self) -> None:
        import loopy

        import loopty.backends.compiled as compiled
        import loopty.backends.executor as executor
        import loopty.backends.lower as lower
        import loopty.ir.contract as contract
        import loopty.verify.refusal as refusal

        C = compiled.Compiled  # noqa: N806
        self.wrap(C, "__call__", "call (whole)")
        self.wrap(C, "_supplied", "call/_supplied")
        self.wrap(C, "_layout_key", "call/_layout_key")
        self.wrap(C, "_require_layout", "call/_require_layout")
        self.wrap(contract, "check_arguments", "call/check_arguments")
        self.wrap(contract, "resolve_sizes", "call/resolve_sizes")
        self.wrap(C, "_sized_at", "call/_sized_at")
        self.wrap(C, "_make_sized", "call/_sized_at/_make_sized")
        self.wrap(
            executor,
            "_check_assumptions",
            "call/_sized_at/_make_sized/_check_assumptions",
        )
        self.wrap(contract, "made_fibers", "call/_sized_at/_make_sized/made_fibers")
        self.wrap(contract, "made_extents", "call/_sized_at/_make_sized/made_extents")
        self.wrap(
            refusal,
            "refuse_where_native_does",
            "call/_sized_at/_make_sized/refuse_where_native_does",
        )
        self.wrap(
            executor,
            "_declared_layouts",
            "call/_sized_at/_make_sized/_declared_layouts",
        )
        self.wrap(
            executor.ArgumentPlan,
            "sized",
            "call/_sized_at/_make_sized/ArgumentPlan.sized",
        )
        self.wrap(
            executor, "_off_the_stack", "call/_sized_at/_make_sized/_off_the_stack"
        )
        self.wrap(
            lower,
            "heap_temporaries",
            "call/_sized_at/_make_sized/_off_the_stack/heap_temporaries",
        )
        self.wrap(loopy.TranslationUnit, "executor", "TranslationUnit.executor")
        self.wrap(C, "_build", "Compiled._build (code generation)")
        self.wrap(C, "_refuse_on_values", "call/_refuse_on_values (body replay)")
        self.wrap(C, "_call", "call/_call (argument list)")
        from loopy.target.c.c_execution import CExecutor

        self.wrap(
            CExecutor, "__call__", "call/executor run (loopy invoker and the C kernel)"
        )

    def uninstall(self) -> None:
        while self._undo:
            owner, attribute, original = self._undo.pop()
            setattr(owner, attribute, original)

    def report(self) -> dict[str, Any]:
        return {
            stage: {
                label: {"s": round(seconds, 6), "n": self.count[stage][label]}
                for label, seconds in sorted(per.items())
            }
            for stage, per in self.total.items()
        }


# }}}


# {{{ calls


def _time(call: Any, args: dict[str, Any]) -> float:
    start = time.perf_counter()
    call(**args)
    return time.perf_counter() - start


def _summary(times: list[float]) -> dict[str, Any]:
    if not times:
        return {"n": 0}
    return {
        "n": len(times),
        "sum_s": round(sum(times), 6),
        "median_ms": round(1e3 * statistics.median(times), 4),
        "min_ms": round(1e3 * min(times), 4),
        "max_ms": round(1e3 * max(times), 4),
    }


def build_one(definition: Any) -> tuple[Any, float, float]:
    from loopty import Schedule

    start = time.perf_counter()
    schedule = Schedule(definition).with_host_isa()
    made = time.perf_counter()
    call = schedule.compiled()
    return call, made - start, time.perf_counter() - made


def cmd_calls(a: argparse.Namespace) -> dict[str, Any]:
    import numpy as np

    imported = time.perf_counter()
    import loopy  # noqa: F401

    import loopty.backends.compiled  # noqa: F401

    defs = define()
    imports = time.perf_counter() - imported
    names = a.kernels.split(",")
    phases = Phases() if a.breakdown else None
    if phases is not None:
        phases.install()
    profile_dir = Path(a.profile) if a.profile else None
    if profile_dir is not None:
        profile_dir.mkdir(parents=True, exist_ok=True)
    sizes = sweep_sizes(a.sizes, a.steady_size, a.seed)
    out: dict[str, Any] = {
        "imports_s": round(imports, 4),
        "steady_size": a.steady_size,
        "sweep_sizes": sizes,
        "kernels": {},
    }

    @contextlib.contextmanager
    def stage(kernel_name: str, label: str):
        if phases is not None:
            phases.stage = f"{kernel_name}:{label}"
        profiler = None
        if profile_dir is not None:
            import cProfile

            profiler = cProfile.Profile()
            profiler.enable()
        try:
            yield
        finally:
            if profiler is not None:
                profiler.disable()
                path = profile_dir / f"{kernel_name}-{label}.prof"
                profiler.dump_stats(path)

    for name in names:
        rng = np.random.default_rng(a.seed + 1)
        record: dict[str, Any] = {}
        with stage(name, "build"):
            call, schedule_s, compiled_s = build_one(defs[name])
        record["schedule_s"] = round(schedule_s, 4)
        record["compiled_s"] = round(compiled_s, 4)

        args = inputs(name, a.steady_size, rng, call)
        with stage(name, "first"):
            record["first_call_ms"] = round(1e3 * _time(call, args), 4)
        with stage(name, "steady"):
            record["steady"] = _summary([_time(call, args) for _ in range(a.repeat)])
        fresh = [inputs(name, a.steady_size, rng, call) for _ in range(a.repeat)]
        with stage(name, "fresh"):
            record["fresh"] = _summary([_time(call, f) for f in fresh])
        sweep_args = [inputs(name, s, rng, call) for s in sizes]
        with stage(name, "sweep"):
            record["sweep"] = _summary([_time(call, f) for f in sweep_args])
        revisit_args = [inputs(name, s, rng, call) for s in sizes]
        with stage(name, "revisit"):
            record["revisit"] = _summary([_time(call, f) for f in revisit_args])
        record["sized_records_kept"] = len(call._sized)
        out["kernels"][name] = record
        del sweep_args, revisit_args, fresh

    if phases is not None:
        phases.uninstall()
        out["phases"] = phases.report()
    if profile_dir is not None:
        out["profiles"] = sorted(p.name for p in profile_dir.glob("*.prof"))
    return out


# }}}


# {{{ build


def cmd_build(a: argparse.Namespace) -> dict[str, Any]:
    marks: dict[str, float] = {"process_to_main": time.perf_counter() - T_START}
    start = time.perf_counter()
    import numpy  # noqa: F401

    marks["numpy"] = time.perf_counter() - start
    start = time.perf_counter()
    import lanky.prelude  # noqa: F401

    marks["lanky.prelude"] = time.perf_counter() - start
    start = time.perf_counter()
    import loopty  # noqa: F401
    from loopty import Arr, Schedule, kernel  # noqa: F401

    marks["loopty (names used by a kernel file)"] = time.perf_counter() - start
    start = time.perf_counter()
    import loopy  # noqa: F401

    marks["loopy"] = time.perf_counter() - start
    start = time.perf_counter()
    import loopty.backends.compiled  # noqa: F401
    import loopty.schedule  # noqa: F401

    marks["loopty.schedule and loopty.backends.compiled"] = time.perf_counter() - start
    start = time.perf_counter()
    defs = define()
    marks["define the kernels"] = time.perf_counter() - start

    profiler = None
    if a.profile:
        import cProfile

        profiler = cProfile.Profile()
        profiler.enable()
    builds = {}
    for name in a.kernels.split(","):
        _call, schedule_s, compiled_s = build_one(defs[name])
        builds[name] = {
            "schedule_s": round(schedule_s, 4),
            "compiled_s": round(compiled_s, 4),
        }
    if profiler is not None:
        profiler.disable()
        profiler.dump_stats(a.profile)
    return {
        "imports": {k: round(v, 4) for k, v in marks.items()},
        "builds": builds,
        "build_total_s": round(
            sum(b["schedule_s"] + b["compiled_s"] for b in builds.values()), 4
        ),
    }


# }}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    calls = sub.add_parser(
        "calls", help="first calls at new sizes against steady calls"
    )
    calls.add_argument("--kernels", default="newton,curve,ragged,chain,dense")
    calls.add_argument(
        "--sizes", type=int, default=60, help="distinct sizes in the sweep"
    )
    calls.add_argument("--steady-size", type=int, default=1000)
    calls.add_argument("--repeat", type=int, default=50)
    calls.add_argument("--seed", type=int, default=0)
    calls.add_argument("--breakdown", action="store_true")
    calls.add_argument("--profile", default=None, help="a directory for cProfile files")
    build = sub.add_parser("build", help="imports and builds, once per process")
    build.add_argument("--kernels", default="newton,curve,ragged,chain,dense")
    build.add_argument("--profile", default=None, help="a cProfile file")
    a = parser.parse_args(argv)
    result = cmd_calls(a) if a.command == "calls" else cmd_build(a)
    json.dump(result, sys.stdout)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
