"""Search code may propose anything, and no wrong kernel comes out.

A random proposer and a hostile one drive each search entry point on five small
kernels. The result must agree with plain Python on edge-case sizes, or loopty
must refuse. The last tests take the gates away and check that the harness then
sees the wrong kernels, so a pass here means something.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import pytest

from loopty import Arr, Dim, Fin, Real, Schedule, kernel
from loopty.schedule.guards import Divisible, Not, RangeBound, UnsoundSpecialization

pytest.importorskip("loopy")

from loopty.perf.evolve import (  # noqa: E402
    WorkloadCase,
    WorkloadSuite,
    crossover_dispatch,
    evolve_fast_paths,
    legal_moves,
    mutate_dispatch,
)
from loopty.perf.profiler import CalibratedDevice  # noqa: E402

from .proposers import (  # noqa: E402
    CASES,
    Case,
    WrongKernel,
    as_legal,
    judge,
    random_moves,
    stopped,
)

every_case = pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
n = Dim("n")

#: A machine no one has: every bound a search reads from it is absurd.
ABSURD = CalibratedDevice(
    target="c", fingerprint="absurd", device_label="absurd", dram_bw_gbs=1e-9,
    l1_bw_gbs=1e12, compute_gflops=1e12, launch_overhead_us=0.0, calibrated_at=0.0,
    l1_size_bytes=1, l2_size_bytes=3, simd_width_bits=512, compute_units=100_000,
)


def start(case: Case, *, lie: bool = False) -> Schedule:
    return Schedule(case.liar if lie else case.kernel, target="c")


def foreign(case: Case) -> Any:
    """A move that answers with another kernel's schedule."""
    return lambda _s: start(case, lie=True)


# {{{ Schedule itself: what every search goes through


@every_case
def test_random_chains_of_moves(case: Case) -> None:
    ends = []
    for seed in range(6):
        made = start(case)
        for _name, move in random_moves(seed, 8):
            try:
                made = move(made)
            except Exception as error:
                if not stopped(error):
                    raise
        ends.append(judge(case, lambda made=made: made))
    assert "agrees" in ends


# }}}

# {{{ evolve: legal moves, mutation, crossover, the whole search


@every_case
def test_listed_moves_are_checked_when_applied(case: Case) -> None:
    moves = legal_moves(start(case), target="cpu", max_moves=8)
    for move in moves:
        judge(case, lambda move=move: move.apply(start(case)))


@every_case
def test_mutation_with_random_and_hostile_moves(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    from loopty.perf.evolve import search

    bad = as_legal([*random_moves(7, 12), ("foreign", foreign(case))] * 2)
    # the search also lists moves itself: those are replaced as well
    monkeypatch.setattr(search, "legal_moves", lambda *_a, **_k: bad)
    for seed in range(4):
        rng = random.Random(seed)
        made: Any = start(case)
        for _ in range(3):
            child = mutate_dispatch(made, rng=rng, candidate_moves=bad)
            made = made if child is None else child
        judge(case, lambda made=made: made)


@every_case
def test_a_guarded_branch_or_fallback_of_another_kernel(case: Case) -> None:
    guard = Divisible("n", 2)
    for moves in (
        {"transform": foreign(case)},
        {"transform": lambda s: s, "fallback_transform": foreign(case)},
    ):
        with pytest.raises(UnsoundSpecialization):
            start(case).specialize_when(guard, **moves)


def test_a_fallback_that_assumes_more_than_the_base() -> None:
    """It would run sizes that it was not made for, or none at all."""
    case = CASES[4]
    even = case.kernel.sizes.n % 2 == 0
    with pytest.raises(UnsoundSpecialization, match="assumes more") as refused:
        start(case).specialize_when(
            RangeBound("n", lo=10), lambda s: s,
            fallback_transform=lambda s: s.assume(even),
        )
    witness = refused.value.counterexample["n"]
    assert witness % 2 == 1 and witness < 10
    # the branch takes the odd sizes, so here the fallback may assume the rest
    made = start(case).specialize_when(
        Not(Divisible("n", 2)), lambda s: s,
        fallback_transform=lambda s: s.assume(even),
    )
    assert judge(case, lambda: made) == "agrees"


@every_case
def test_crossover_with_another_kernel(case: Case) -> None:
    for seed in range(4):
        judge(case, lambda seed=seed: crossover_dispatch(
            start(case), start(case, lie=True), rng=random.Random(seed)
        ))


@pytest.mark.parametrize("case", CASES[::2], ids=lambda c: c.name)
def test_the_whole_evolution(case: Case, monkeypatch: pytest.MonkeyPatch) -> None:
    from loopty.perf.evolve import search

    bad = as_legal([*random_moves(11, 12), ("foreign", foreign(case))] * 2)
    monkeypatch.setattr(search, "legal_moves", lambda *_a, **_k: bad)
    suite = WorkloadSuite([WorkloadCase("one", {**case.sizes[-1]})])
    assert judge(case, lambda: evolve_fast_paths(
        start(case), suite, generations=2, population_size=3, mode="roofline",
        target="c",
    ).best_dispatch) == "agrees"


# }}}

# {{{ autotune, tune, auto_tile, waterfall


def _proposals(case: Case, seed: int) -> dict[str, Any]:
    out = {f"random {i}": move for i, (_n, move) in enumerate(random_moves(seed, 6))}
    return {"foreign": foreign(case), **out, "nothing": lambda s: s}


@every_case
def test_autotune_with_a_hostile_builder(case: Case, tmp_path: Any) -> None:
    from loopty.perf.autotune import AutotuneSpace, autotune

    moves = _proposals(case, 3)
    given = case.arguments(np.random.default_rng(1), case.sizes[-1])
    result = autotune(
        lambda config: moves[config["move"]](start(case)),
        given,
        space=AutotuneSpace(move=tuple(moves)),
        device_profile=ABSURD, flops=1.0, bytes_moved=1.0,
        top_k=len(moves), stop_roofline_fraction=1e30, warmup=0, repeats=1,
        baseline_schedule=start(case), cache_dir=tmp_path,
    )
    assert judge(case, lambda: result.best_schedule) == "agrees"
    status = {t.config["move"]: t.status for t in result.trials}
    assert status["foreign"] == "rejected_illegal_cast"


def _autotuned(case: Case, built: Any, tmp_path: Any) -> Any:
    from loopty.perf.autotune import AutotuneSpace, autotune

    return autotune(
        lambda _config: built,
        case.arguments(np.random.default_rng(1), case.sizes[-1]),
        space=AutotuneSpace(one=(1,)), device_profile=ABSURD, flops=1.0,
        bytes_moved=1.0, warmup=0, repeats=1, baseline_schedule=start(case),
        cache_dir=tmp_path,
    )


def test_autotune_with_the_plan_of_another_kernel(tmp_path: Any) -> None:
    """The plan next to a schedule is what runs, so it is compared as well."""
    case = CASES[2]
    for plan in (start(case, lie=True), start(case, lie=True).compiled()):
        with pytest.raises(RuntimeError, match="kernel of the baseline"):
            _autotuned(case, (start(case), plan), tmp_path)
    assert _autotuned(case, (start(case), start(case)), tmp_path).best_ms >= 0


def _by(factor: float) -> Any:
    @kernel
    def scale(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = x[i] * factor

    return Schedule(scale, target="c")


def test_a_kernel_made_twice_is_one_kernel() -> None:
    """A builder may trace its kernel anew; another constant is another kernel."""
    guard = Divisible("n", 2)
    _by(2.0).specialize_when(guard, lambda _s: _by(2.0))
    for factor in (3.0, 2, -2.0):
        with pytest.raises(UnsoundSpecialization):
            _by(2.0).specialize_when(guard, lambda _s, by=factor: _by(by))


@pytest.mark.parametrize("case", CASES[:3], ids=lambda c: c.name)
def test_tune_with_random_candidates(case: Case, tmp_path: Any) -> None:
    from loopty.perf.tools.tune import tune

    moves = _proposals(case, 5)
    del moves["foreign"]  # ``tune`` has no kernel but the one the factory makes
    given = case.arguments(np.random.default_rng(1), case.sizes[-1])
    result = tune(
        lambda move: moves[move](start(case)), given,
        candidates={"move": list(moves)}, verify=False, warmup=0, repeat=1,
        cache_dir=tmp_path, use_cache=False,
    )
    assert judge(case, lambda: result.best_schedule) == "agrees"


@every_case
def test_auto_tile_for_an_absurd_machine(case: Case) -> None:
    judge(case, lambda: start(case).auto_tile(ABSURD, host_isa=False))


@every_case
def test_waterfall_with_random_widths(case: Case) -> None:
    rng = random.Random(0)
    loops = [name for name in "t i j k o r".split() if hasattr(case.kernel, name)]
    for _ in range(6):
        widths = tuple(rng.choice((0, 1, 1, 2, 3, 4)) for _ in range(rng.randint(1, 3)))
        loop = rng.choice(loops)
        judge(case, lambda loop=loop, widths=widths: start(case).tile_waterfall(
            loop, widths=widths
        ))


# }}}

# {{{ advice and lower precision


@every_case
def test_suggestions_are_words(case: Case) -> None:
    """Advice has nothing that can be run, and leaves the schedule as it was."""
    before = start(case)
    for advice in before.suggest_optimizations(ABSURD):
        for value in vars(advice).values():
            assert not callable(value)
            assert not hasattr(value, "compiled")
    assert judge(case, lambda: before) == "agrees"


@every_case
def test_precision_auto_keeps_to_its_tolerance_or_refuses(case: Case) -> None:
    """Cells the kernel does not write are compared as well."""
    judge(case, lambda: start(case).precision("auto", tol=1e-3), within=1e-3)


def test_a_lowered_kernel_keeps_the_cells_it_does_not_write() -> None:
    """They came back as whatever memory held."""
    case = CASES[4]
    call = start(case).precision("fp16").compiled()
    for size in (1, 2, 5):
        y = np.full(size, 7.0)
        call(x=np.ones(size), y=y)
        assert y[0] == y[-1] == 7.0


# }}}

# {{{ e-graph extraction and the expression search


@kernel
def scaled(x: Arr[Fin[n], Real], a: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = a[i] * x[i] + x[i]


def _scaled(x: np.ndarray, a: np.ndarray, y: np.ndarray) -> None:
    y[...] = [u * v + u for u, v in zip(x, a, strict=True)]


EXPRESSION = Case(
    "expression", scaled, scaled, _scaled,
    tuple({"n": size} for size in (0, 1, 2, 9)),
    lambda rng, s: {
        name: rng.integers(-3, 4, s["n"]).astype(float) for name in "xay"
    },
)


def _lies() -> list[Any]:
    from lanky.egraph import PatVar, RewriteRule

    a, b = PatVar("a"), PatVar("b")
    return [
        RewriteRule("drop a factor", a * b, a, lemma_ref="ring.mul_comm"),
        RewriteRule("drop a term", a + b, b, lemma_ref="ring.add_comm"),
        RewriteRule("swap", a * b, a + b, lemma_ref="ring.distrib"),
    ]


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("rule", range(3))
def test_an_egraph_rule_that_lies(rule: int, verify: bool) -> None:
    from loopty.derive.egraph_opt import optimize_kernel_egraph

    def propose() -> Any:
        found = optimize_kernel_egraph(
            scaled, extra_rules=[_lies()[rule]], verify=verify
        )
        return Schedule(found.kernel, target="c")

    assert judge(EXPRESSION, propose) == "refused"


@pytest.mark.parametrize("around", ["the result", "its term", "again"])
def test_an_egraph_lie_that_goes_around_the_kernel(around: str) -> None:
    from loopty.derive.egraph_opt import optimize_kernel_egraph

    found = optimize_kernel_egraph(scaled, extra_rules=_lies()[2:])
    made = {
        "the result": lambda: found,
        "its term": lambda: found.term,
        "again": lambda: optimize_kernel_egraph(found).kernel,
    }[around]
    assert judge(EXPRESSION, lambda: Schedule(made(), target="c")) == "refused"


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("rules", [slice(0, 1), slice(1, 2), slice(2, 3), slice(3)])
def test_a_safe_form_from_rules_that_lie(rules: slice, verify: bool) -> None:
    """``1 - 1/(1 + x)`` cancels near 0, so the synthesis looks for another form."""
    from lanky.terms import Var

    from loopty.derive.piecewise_accuracy import (
        PiecewiseAccuracyError,
        synthesize_safe_lir_kernel,
    )

    x = np.linspace(0.0, 1e-3, 9)
    try:
        made = synthesize_safe_lir_kernel(
            1 - 1 / (1 + Var("x")), {"x": (0.0, 1e-3)}, extra_rules=_lies()[rules],
            name="safe", verify_accuracy=verify,
        )
    except PiecewiseAccuracyError:
        return
    out = np.full(9, np.nan)
    made.execute({"n": 9, "x": x, "out": out})
    assert np.allclose(out, x / (1 + x), rtol=1e-9, atol=1e-15)


def test_an_egraph_cost_model_that_lies() -> None:
    """Costs upside down choose an odd form, still a proved one."""
    from loopty.derive.egraph_opt import HardwareExprCost, optimize_kernel_egraph

    upside_down = HardwareExprCost(
        mul_cost=0.0, add_cost=1e6, fma_cost=1e6, var_cost=1e6, prefer_fma=False
    )
    assert judge(EXPRESSION, lambda: Schedule(
        optimize_kernel_egraph(scaled, cost_model=upside_down).kernel, target="c"
    )) == "agrees"


def _bad_expressions() -> dict[str, Any]:
    from lanky.terms import Subscript, Var

    i = Var("i")
    x, a = Subscript(Var("x"), i), Subscript(Var("a"), i)
    far = Subscript(Var("x"), i + 1000)
    return {
        "wrong": x,
        "a constant": x * 0,
        "right where a is 0": x + a * 0,
        "reads past the end": (a + 1) * x + (far - far),
        "divides by what may be 0": (a + 1) * x * a / a,
    }


@pytest.mark.parametrize("name", list(_bad_expressions()))
@pytest.mark.parametrize("tiers", [(True, True), (False, True), (False, False)])
def test_an_expression_candidate_that_lies(name: str, tiers: tuple) -> None:
    """Even with no cost at all and inputs that tell nothing apart."""
    from loopty.perf.rsi_loop import RSICostModel, TieredRSIOptimizer

    free = RSICostModel(**{
        f"{kind}_weight": 0.0
        for kind in ("mul", "add", "sub", "div", "pow", "fma", "neg", "load",
                     "call", "depth")
    })
    zeros = {key: np.zeros(8) for key in "xay"}
    report = TieredRSIOptimizer(
        cost_model=free, bench_repeats=1, bench_warmup=0, selection_policy="cost"
    ).optimize(
        scaled, inputs=zeros, extra_candidates=[_bad_expressions()[name]],
        run_tier2=tiers[0], run_tier3=tiers[1],
    )
    assert report.winner.proof_verified
    text = str(report.winner.expr)

    def call(**arrays: np.ndarray) -> None:
        x, a, y = (list(arrays[key]) for key in "xay")
        names = {"x": x, "a": a, "fma": lambda u, v, w: u * v + w}
        for i in range(len(y)):
            arrays["y"][i] = eval(text, {"__builtins__": {}}, names | {"i": i})

    assert judge(EXPRESSION, lambda: call) == "agrees"


# }}}

# {{{ the budget advisor


def test_the_budget_advisor_returns_the_same_outputs() -> None:
    """The demand it is given decides what may be dropped, never the budget."""
    from loopty.pipeline import BufferSpec
    from loopty.pipeline.arena import Pipeline, Stage, compile_pipeline

    def buffer(name: str) -> BufferSpec:
        return BufferSpec(name, shape=("n",), dtype=np.float64)

    def stages() -> Pipeline:
        return Pipeline(
            "twice",
            [
                Stage(scaled, args={"x": "x", "a": "a", "y": "t"}, name="first"),
                Stage(scaled, args={"x": "t", "a": "a", "y": "y"}, name="second"),
            ],
            inputs={"x": buffer("x"), "a": buffer("a")},
            outputs={"y": buffer("y")},
            size_hints={"n": 9},
        )

    x, a = np.arange(9.0) - 4, np.arange(9.0) % 4
    want = x * (a + 1) ** 2
    for max_ms, max_mb in ((1e-30, 1e-30), (1.0, 1e-30), (1e30, 1e30)):
        plan = stages().fit_budget(
            max_ms=max_ms, max_mem_mb=max_mb, output_demand={"y": {0: (2, 5)}}
        )
        pipe = plan.pruned_pipeline or stages()
        y = np.zeros(9)
        compile_pipeline(pipe, target="c")(x=x.copy(), a=a.copy(), y=y)
        assert np.array_equal(y[2:5], want[2:5])


# }}}

# {{{ the harness sees a wrong kernel when a gate is gone


@every_case
def test_the_judge_sees_a_liar(case: Case) -> None:
    with pytest.raises(WrongKernel):
        judge(case, lambda: start(case, lie=True))


def test_without_the_fallback_gate_crossover_is_wrong(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loopty.schedule.guards import dispatch

    monkeypatch.setattr(dispatch, "_refuse_other_fallback", lambda *_a, **_k: None)
    with pytest.raises(WrongKernel):
        for case in CASES:
            test_crossover_with_another_kernel(case)


def test_without_the_proof_gate_an_egraph_lie_is_wrong(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loopty.derive.egraph_opt import optimize

    monkeypatch.setattr(optimize, "_unproved", lambda _results: None)
    with pytest.raises(WrongKernel):
        for rule in range(3):
            test_an_egraph_rule_that_lies(rule, True)


def test_without_the_baseline_gate_autotune_is_wrong(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from loopty.perf import autotune as module

    monkeypatch.setattr(module, "_of_the_baseline", lambda build, _base: build)
    given = CASES[2].arguments(np.random.default_rng(1), CASES[2].sizes[-1])
    result = module.autotune(
        lambda _config: start(CASES[2], lie=True), given,
        space=module.AutotuneSpace(one=(1,)), device_profile=ABSURD,
        warmup=0, repeats=1, baseline_schedule=start(CASES[2]), cache_dir=tmp_path,
    )
    with pytest.raises(WrongKernel):
        judge(CASES[2], lambda: result.best_schedule)


# }}}
