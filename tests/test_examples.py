"""The demos, run the three ways the project promises they run.

Each file in ``examples/`` is exercised as a subprocess under plain ``python``,
under ``lanky check``, and under ``loopty run``, because that is what a reader
will do with it and because the three paths share almost nothing: the first is
numpy alone, the second is the typing rules and the oracles, the third is loopy
and a C compiler. The ledgers are read back as JSON rather than scraped from the
rendered table, so an assertion here is about a fact's status and its decider
and not about column widths.

The commands are cached per file, so each subprocess runs once however many
assertions read it. Sizes in the demos are tiny on purpose; the whole module is
a few seconds once the compiler cache is warm.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import islpy as isl
import numpy as np
import pytest

from lines import said, where

pytest.importorskip("loopy")

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

#: Every demo. A demo whose ledger has an ``assumed`` fact is not a failure: a
#: postcondition nobody can decide yet is exactly what the ledger is for. A
#: ``refuted`` one is, and every demo here is meant to come out clean.
NAMES = (
    "spmv",
    "stencil_skew",
    "wavefront_acoustic",
    "reshape_layouts",
    "p2p",
    "pairs",
    "composition",
    "travel",
    "fusion",
    "quadrature",
    "layer_potential",
    "sum_factorization",
    "calls",
    "assembly",
    "storage_layouts",
    "l2p",
    "hexahedra",
    "advection",
    "gaussian_pairs",
    "typed_gemm",
)

_RESULTS: dict[tuple[str, str], tuple[Any, list[dict]]] = {}
_MODULES: dict[str, Any] = {}


def _path(name: str) -> Path:
    _needs_this_lanky(name)
    return EXAMPLES / f"{name}.py"


#: The demos that cite a fact of ``lanky.known``, which lanky has after 0.4.0.
CITES_LANKY_KNOWN = frozenset({"layer_potential"})

#: The demos with a tabulation, whose coefficients mpmath computes: the
#: precision extra, which the released-lanky CI job does not install.
TABULATES = frozenset({"gaussian_pairs"})


def _needs_this_lanky(name: str) -> None:
    """Skip a demo that cites ``lanky.known`` where the lanky installed has none.

    CI also tests loopty against the released lanky, which has no library of
    known facts yet; ``layer_potential.py``'s proof of ``log_of_the_modulus``
    cites two of them. That job installs no extra either, so a demo that
    tabulates, which needs mpmath, is skipped there too.
    """
    import importlib.util

    if name in CITES_LANKY_KNOWN and importlib.util.find_spec("lanky.known") is None:
        pytest.skip(f"{name}.py cites lanky.known, which this lanky does not have")
    if name in TABULATES and importlib.util.find_spec("mpmath") is None:
        pytest.skip(f"{name}.py tabulates and needs mpmath (loopty's precision extra)")


def _invoke(name: str, verb: str) -> tuple[Any, list[dict]]:
    """Run one command on one demo, once, and return the process and its facts."""
    key = (name, verb)
    if key in _RESULTS:
        return _RESULTS[key]

    with tempfile.TemporaryDirectory() as directory:
        ledger = Path(directory) / "ledger.json"
        if verb == "python":
            command = [sys.executable, str(_path(name))]
        elif verb == "check":
            command = [
                sys.executable,
                "-m",
                "lanky.cli",
                "check",
                str(_path(name)),
                "--json",
                str(ledger),
            ]
        elif verb == "run":
            command = [
                sys.executable,
                "-m",
                "loopty.cli",
                "run",
                str(_path(name)),
                "--json",
                str(ledger),
            ]
        else:  # pragma: no cover - a typo in a test
            raise ValueError(verb)
        result = subprocess.run(command, capture_output=True, text=True, timeout=300)
        facts = json.loads(ledger.read_text()) if ledger.exists() else []

    output = f"{result.stdout}\n{result.stderr}"
    if result.returncode != 0 and (
        "compil" in output.lower() or "cc1" in output or "gcc" in output.lower()
    ):  # pragma: no cover - depends on the local toolchain
        pytest.skip(f"the C toolchain path is unusable here:\n{output[-2000:]}")
    _RESULTS[key] = (result, facts)
    return _RESULTS[key]


def _module(name: str) -> Any:
    """Import a demo in this process, for the parts a ledger does not show."""
    if name not in _MODULES:
        from lanky.check import import_path

        _MODULES[name] = import_path(str(_path(name)))
    return _MODULES[name]


def _statuses(facts: list[dict], **fields: Any) -> list[str]:
    """The statuses of the facts matching every given field."""
    return [
        fact["status"]
        for fact in facts
        if all(fact.get(key) == value for key, value in fields.items())
    ]


# {{{ every demo, the three commands


@pytest.mark.parametrize("name", NAMES)
def test_a_demo_runs_under_plain_python(name: str) -> None:
    result, _ = _invoke(name, "python")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip(), "a demo that prints nothing demonstrates nothing"


@pytest.mark.parametrize("name", NAMES)
def test_a_demo_states_obligations_and_none_is_refuted(name: str) -> None:
    result, facts = _invoke(name, "check")
    assert result.returncode == 0, result.stdout + result.stderr
    assert facts, "a kernel file with no obligations is not checking anything"
    assert "refuted" not in {fact["status"] for fact in facts}
    # Every fact that was settled says who settled it, which is the whole point
    # of the ledger: a status with no decider is a status nobody can audit.
    for fact in facts:
        if fact["status"] != "assumed":
            assert fact["decided_by"], fact


#: The kernels of each demo, each of which owes one faithfulness fact.
#: The kernels and the programs of each demo, each of which has a
#: ``trace-faithful`` fact.
KERNELS = {
    "spmv": {"scan", "spmv", "solve"},
    "stencil_skew": {"jacobi"},
    "wavefront_acoustic": {"acoustic"},
    "reshape_layouts": {"rows_of", "cols_of", "transpose"},
    "p2p": {"p2p"},
    "pairs": {"pairs"},
    "composition": {"flux", "divergence", "burgers_rhs"},
    "fusion": {"flux", "divergence", "burgers_rhs"},
    "quadrature": {"mass_action"},
    "layer_potential": {"single_layer", "double_layer"},
    "sum_factorization": {"along_r", "along_s", "weak_derivative"},
    "calls": {"dot", "matvec", "csr", "integrate", "element_mass", "mass_matrices"},
    "assembly": {"mass_ffc", "mass_action"},
    "storage_layouts": {"stored_table", "unflatten"},
    "l2p": {"unpack", "reconstruct", "evaluate", "l2p"},
    "hexahedra": {
        "metric",
        "contravariant",
        "along_r",
        "along_s",
        "gradient_along_t",
        "divergence_along_t",
        "weak_grad",
        "passes",
        "weak_div",
        "div_passes",
        "metric_along_r",
        "contravariant_along_r",
        "rs_pair",
    },
    "advection": {
        "reference_velocity",
        "normal_velocity",
        "upwind",
        "volume",
        "lift",
        "lift_on_faces",
        "weak_rhs",
        "advection_rhs",
        "folded_rhs",
        "surface",
        "volume_and_lift",
    },
    "gaussian_pairs": {"pairs", "pairs_irregular"},
    "typed_gemm": {"matmul", "linear"},
    "travel": {
        "number",
        "number_quiet",
        "gather",
        "permuted",
        "checked",
        "scan",
        "rowsums",
        "through",
        "scan_flat",
        "weigh",
        "flat",
    },
}


#: The kernels whose drawn inputs the body may refuse. ``weigh`` reads a flat
#: buffer of ``nnz`` cells through offsets of ``Fin[nnz + 1]``, and counts
#: drawn from their type can sum past ``nnz``: its contract refuses the
#: offsets they give, and an input the body refuses says nothing either way.
REFUSES_DRAWS = {("travel", "weigh"), ("travel", "flat")}

#: Kernels whose drawn inputs are too large for the interpreter: advection's
#: dense operator adds n**6 terms at every node, which at the drawn sizes is
#: more than the interpreter runs; its example inputs are one small element.
TOO_LARGE_TO_DRAW = {("advection", "weak_rhs")}


@pytest.mark.parametrize("name", NAMES)
def test_every_kernel_of_a_demo_computes_what_its_body_computes(name: str) -> None:
    # The traced term, interpreted, against the native body: on the demo's
    # own example inputs first, then on inputs drawn from the declared types.
    # A program's term is composed from its calls, and it has the fact too.
    _result, facts = _invoke(name, "check")
    faithful = [fact for fact in facts if fact["kind"] == "trace-faithful"]
    assert {fact["owner"] for fact in faithful} == KERNELS[name]
    for fact in faithful:
        assert fact["status"] == "tested", fact
        assert fact["decided_by"] == "interpreter"
        inputs = fact["provenance"]["inputs"]
        assert inputs[0] == {"input": "example_inputs()", "outcome": "agreed"}
        outcomes = [entry["outcome"] for entry in inputs]
        if (name, fact["owner"]) in REFUSES_DRAWS:
            assert len(outcomes) == 4
            assert all(
                outcome == "agreed" or outcome.startswith("skipped: the body raised")
                for outcome in outcomes
            ), outcomes
            continue
        if (name, fact["owner"]) in TOO_LARGE_TO_DRAW:
            assert len(outcomes) == 4
            assert all(
                outcome == "agreed"
                or outcome.startswith("skipped: too large to interpret")
                for outcome in outcomes
            ), outcomes
            continue
        assert outcomes == ["agreed"] * 4


@pytest.mark.parametrize("name", NAMES)
def test_a_demo_compiles_and_agrees_with_the_native_run(name: str) -> None:
    result, facts = _invoke(name, "run")
    assert result.returncode == 0, result.stdout + result.stderr
    agreements = [fact for fact in facts if fact["kind"] == "agreement"]
    assert agreements, "nothing was compiled and compared"
    for fact in agreements:
        assert fact["status"] == "tested", fact
        assert fact["decided_by"] == "loopy"
        for output, detail in fact["provenance"]["outputs"].items():
            assert detail["agree"], (output, detail)
            assert detail["difference"] <= detail["tolerance"], (output, detail)


# }}}


# {{{ spmv


def test_the_spmv_ledger_has_both_deciders_and_the_accumulations_class() -> None:
    _result, facts = _invoke("spmv", "check")
    deciders = {fact["decided_by"] for fact in facts}
    assert "isl" in deciders, "no affine obligation was decided"
    # The indirection through the column array is the one obligation isl cannot
    # decide, and the one the index type discharges outright.
    by_type = [fact for fact in facts if fact["decided_by"] == "type"]
    assert any("x[col[r, j]]" in fact["statement"] for fact in by_type), by_type

    # The class is read off what is summed: ``val`` and ``x`` are ``Real``, so
    # the sum is ``approx``. ``reassoc`` is not something a trace may assume;
    # it is what a schedule lowers an accumulation to when it reorders one, and
    # that fact is emitted by the schedule, below.
    # lanky check lists the casts of the file's schedule too (#191), among
    # them the reassociation realize() makes; the kernel's own is approx
    exactness = [
        fact
        for fact in facts
        if fact["kind"] == "exactness" and not fact["id"].startswith("cast:")
    ]
    assert exactness, "the accumulation's exactness class was never stated"
    assert all("is approx" in fact["statement"] for fact in exactness), exactness
    assert all(fact["status"] == "decided" for fact in exactness)


def test_realizing_the_spmv_accumulation_records_the_reassociation() -> None:
    _result, facts = _invoke("spmv", "run")
    reassociated = [
        fact
        for fact in facts
        if fact["kind"] == "exactness" and "reassociated" in fact["statement"]
    ]
    assert reassociated, [fact["statement"] for fact in facts]
    assert all(fact["status"] == "decided" for fact in reassociated)


def test_the_scan_postcondition_and_its_theorem_are_in_the_ledger() -> None:
    _result, facts = _invoke("spmv", "check")
    post = _statuses(facts, kind="postcondition", owner="scan")
    # Decided from the term (#113): every cell of off is stored once, and read
    # after its store, so what each statement stores is what the kernel leaves;
    # proved where Lean is installed.
    assert post and set(post) <= {"decided", "proved"}, post

    theorem = _statuses(facts, owner="scan_monotone")
    assert theorem and set(theorem) <= {"tested", "proved", "certified"}, theorem


def test_the_spmv_demo_prints_the_agreement_it_found() -> None:
    result, _ = _invoke("spmv", "python")
    assert "-> tested" in result.stdout
    assert "device schedule" in result.stdout


def test_the_device_schedule_of_spmv_is_legal_and_not_buildable() -> None:
    # Every cast is decided: the transformation preserves the meaning of the
    # program. What it does not survive is code generation, on a device as much
    # as on C, which the schedule now reports instead of leaving to loopy.
    from loopty.backends.executor import LoopyExecutor
    from loopty.schedule import UnbuildableSchedule

    module = _module("spmv")
    schedule = module.device_schedule()
    assert schedule.tags == {"r": "g.0", "j_inner": "l.0"}
    assert schedule.reassociated == frozenset({"y"})

    casts = [fact for fact in schedule.facts() if fact.kind != "buildable"]
    assert casts and all(fact.status.value == "decided" for fact in casts)

    buildable = [fact for fact in schedule.facts() if fact.kind == "buildable"]
    assert [fact.status.value for fact in buildable] == ["refuted"]
    assert buildable[0].decided_by == "loopy-target"
    ok, reason = schedule.buildable
    assert not ok and "ragged fiber" in reason

    # And asking it to run says so, rather than throwing from inside loopy.
    with pytest.raises(UnbuildableSchedule, match="ragged fiber"):
        LoopyExecutor().run(schedule, **module.example_inputs()["spmv"])


def test_one_row_per_group_is_the_schedule_that_does_build(plain_opencl) -> None:
    # The same product with only the rows parallel: the ragged loop stays
    # sequential, so nothing asks for a hardware axis inside it. It builds for
    # a device (loopy's plain OpenCL target stands in for one here), and not
    # for C, which has no hardware axes at all (#47).
    from loopty.verify.isl_reading import declining

    module = _module("spmv")
    schedule = module.rows_parallel()
    assert schedule.target == "opencl"
    assert schedule.buildable == (True, "")
    assert [fact.status.value for fact in schedule.facts()] == ["decided"] * 2
    with declining():
        code = plain_opencl.generate_code_v2(schedule.kernel).device_code()
    assert "get_group_id" in code

    on_c = module.rows_parallel(target="c")
    ok, reason = on_c.buildable
    assert not ok
    assert reason.startswith("the loop spmv.r on g.0 is on a hardware axis")
    assert "Retarget to opencl" in reason


# }}}


# {{{ the stencil


def test_the_rectangular_tiling_is_refuted_with_a_witness_pair() -> None:
    module = _module("stencil_skew")
    refused = module.rejected_tiling()
    message, witness = str(refused), refused.witness
    assert "illegal" in message
    assert "scheduled earlier" in message

    (source_id, source), (sink_id, sink), params = witness
    assert source_id == sink_id
    # the pair as the message names it, each statement by its text and line
    stmt = said(
        module.jacobi,
        "u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2",
        "u[t + 1, i] = (",
    )
    assert refused.instances == (
        f"{stmt} at t={source['t']}, i={source['i']}",
        f"the same statement at t={sink['t']}, i={sink['i']}",
    )
    assert all(instance in message for instance in refused.instances)
    # The two instances are one time step apart and one space step apart: the
    # (1, 1) and (1, -1) dependences a rectangular tile cuts.
    assert sink["t"] == source["t"] + 1
    assert abs(sink["i"] - source["i"]) == 1
    assert params["nt"] > 0 and params["nx"] > 0


def test_the_refused_tiling_leaves_a_refuted_fact_behind() -> None:
    module = _module("stencil_skew")
    from loopty.schedule import IllegalCast, Schedule

    schedule = Schedule(module.jacobi, target="c", sizes={"nt": 16, "nx": 16})
    with pytest.raises(IllegalCast) as refused:
        schedule.tile(module.jacobi.t, module.jacobi.i, 8, 8)
    assert refused.value.fact.status.value == "refuted"
    assert refused.value.fact.kind == "monotone"
    assert refused.value.fact.provenance["witness"] == refused.value.witness
    assert "not ordered forward" in refused.value.fact.provenance["detail"]
    # The schedule the cast was asked of is untouched.
    assert schedule.history == ()


def test_skewing_first_makes_the_same_tiling_decided() -> None:
    module = _module("stencil_skew")
    schedule = module.skewed()
    assert schedule.history == (
        "skew(jacobi.i, by=jacobi.t)",
        "tile(jacobi.t, jacobi.i, 8, 8)",
    )
    assert [fact.status.value for fact in schedule.facts()] == ["decided"] * 4
    assert schedule.order == ("t_outer", "i_outer", "t_inner", "i_inner")


def test_the_stencil_demo_prints_the_rejection_then_the_agreement() -> None:
    result, _ = _invoke("stencil_skew", "python")
    assert "IllegalCast" in result.stdout
    assert "witness:" in result.stdout
    assert "-> tested" in result.stdout
    assert "matches the hand-written sweep: True" in result.stdout


def test_the_stencil_in_diamond_coordinates_agrees_with_the_native_run() -> None:
    # The README's answer for the stencil, against the traced kernel's own
    # body rather than a numpy reference: the diamond, and rectangles in it,
    # which are the diamonds of diamond tiling. The approx tolerance allows
    # rounding; the difference is none.
    from loopty.backends.executor import LoopyExecutor
    from loopty.schedule import Schedule

    module = _module("stencil_skew")
    diamond = Schedule(module.jacobi, sizes={"nt": 16, "nx": 16}).affine(
        "{ [t, i] -> [a, b] : a = t + i and b = t - i }"
    )
    loops = diamond.loops
    for schedule in (diamond, diamond.tile(loops.a, loops.b, 4, 4)):
        assert [f.status.value for f in schedule.facts()] == ["decided"] * len(
            schedule.facts()
        )
        fact = LoopyExecutor().differential(
            module.jacobi, schedule, module.example_inputs()
        )
        assert fact.status.value == "tested", schedule
        assert fact.provenance["outputs"]["u"]["difference"] == 0.0, schedule


# }}}


# {{{ the coupled wavefront stencil


def test_the_wave_example_has_cross_instruction_time_dependence() -> None:
    module = _module("wavefront_acoustic")
    assert [stmt.id for stmt in module.acoustic.term.stmts] == ["S0", "S1"]

    refused = module.rejected_tiling()
    message, witness = str(refused), refused.witness
    assert "illegal" in message
    assert "writes pressure[" in message
    (source_id, source), (sink_id, sink), params = witness
    pressure, velocity = (
        said(module.acoustic, f"{array}[t + 1, i] = ...", f"{array}[t + 1, i] =")
        for array in ("pressure", "velocity")
    )
    assert refused.instances == (
        f"{pressure} at t={source['t']}, i={source['i']}",
        f"{velocity} at t={sink['t']}, i={sink['i']}",
    )

    # Unlike stencil_skew, the cut dependence crosses the two instructions:
    # pressure from S1 at the previous time level feeds velocity in S0. It is
    # the only dependence with a negative space distance, (1, -1).
    assert source_id != sink_id
    assert source_id == "S1"
    assert sink_id == "S0"
    assert sink["t"] == source["t"] + 1
    assert source["i"] == sink["i"] + 1
    assert params["nt"] > 0 and params["nx"] > 0


@pytest.mark.parametrize(
    ("sizes", "tile", "hinted"),
    [
        ((16, 32), (2, 2), True),
        ((9, 33), (3, 5), True),
        ((64, 64), (4, 16), True),
        ((5, 7), (4, 8), False),
    ],
)
def test_every_rectangular_wave_tile_cuts_the_same_dependence(
    sizes: tuple[int, int], tile: tuple[int, int], hinted: bool
) -> None:
    # The pair the demo prints is not an accident of where isl happened to
    # look. Whatever the tile and the sizes, the witness is S1 and then S0, one
    # step later in time and one back in space, because that is the only
    # dependence a rectangle cuts. The last case has no space-tile boundary at
    # the hinted sizes, so isl chooses the sizes as well, and the pair is the
    # same.
    from loopty.schedule import IllegalCast, Schedule

    module = _module("wavefront_acoustic")
    nt, nx = sizes
    schedule = Schedule(module.acoustic, target="c", sizes={"nt": nt, "nx": nx})
    with pytest.raises(IllegalCast) as refused:
        schedule.tile(module.acoustic.t, module.acoustic.i, *tile)
    assert ("as hinted" in str(refused.value)) is hinted
    (source_id, source), (sink_id, sink), _params = refused.value.witness
    assert (source_id, sink_id) == ("S1", "S0")
    assert (sink["t"] - source["t"], sink["i"] - source["i"]) == (1, -1)


def test_skewing_the_coupled_wave_makes_the_tile_legal() -> None:
    module = _module("wavefront_acoustic")
    schedule = module.wavefront_schedule()
    assert schedule.history == (
        "skew(acoustic.i, by=acoustic.t)",
        "tile(acoustic.t, acoustic.i, 4, 8)",
    )
    assert [fact.status.value for fact in schedule.facts()] == ["decided"] * 4
    assert schedule.order == ("t_outer", "i_outer", "t_inner", "i_inner")


def test_the_wave_schedules_emit_one_text_whatever_the_hash_seed(tmp_path) -> None:
    # loopy's assumptions of a kernel it was given none took the sizes from a
    # frozenset, so the order isl writes them in, in every bound of the
    # wavefront and diamond schedules, followed the process's hash seed:
    # seeds 0 and 2 printed -4 + nx + nt and -4 + nt + nx (#125). Each seed
    # runs in a process of its own with no code cache to serve another's.
    script = (
        "from lanky.check import import_path\n"
        "from loopty.backends.executor import emit_code\n"
        f"module = import_path({str(_path('wavefront_acoustic'))!r})\n"
        "for make in (module.wavefront_schedule, module.diamond_schedule,\n"
        "             module.offset_diamond_schedule):\n"
        "    print(emit_code(make()))\n"
    )
    texts = []
    for seed in ("0", "2"):
        cache = tmp_path / f"cache{seed}"
        environment = {
            **os.environ,
            "PYTHONHASHSEED": seed,
            "XDG_CACHE_HOME": str(cache),
            "LOOPY_NO_CACHE": "1",
        }
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=300,
            env=environment,
        )
        assert result.returncode == 0, result.stderr[-2000:]
        texts.append(result.stdout)
    assert "-4 + nt + nx" in texts[0]
    assert texts[0] == texts[1]


def test_the_wave_demo_prints_the_rejections_then_every_agreement() -> None:
    # Three schedules, the wavefront block, the diamond and the diamond
    # tiling, and two fields each.
    result, _ = _invoke("wavefront_acoustic", "python")
    assert result.stdout.count("  IllegalCast: ") == 3
    assert result.stdout.count("Error: IllegalCast") == 3
    # the witness as the refusal names it, and not by the statements' ids
    pressure = said(
        _module("wavefront_acoustic").acoustic,
        "pressure[t + 1, i] = ...",
        "pressure[t + 1, i] =",
    )
    assert f"witness: {pressure} at t=" in result.stdout
    assert "witness: S" not in result.stdout
    assert "pressure: difference" in result.stdout
    assert "velocity: difference" in result.stdout
    assert result.stdout.count("-> tested") == 6
    assert "[a, b_step]" in result.stdout
    assert (
        "S1[t, i] -> [a = t + i, b = 1 + t - i] })"
        ".tile(acoustic.loops.a, acoustic.loops.b, 4, 4)"
    ) in result.stdout
    assert "matches the hand-written recurrence: True" in result.stdout


def test_loopty_run_keeps_the_facts_of_every_wave_schedule() -> None:
    # The block, the diamond and the diamond tiling are three schedules of one
    # kernel. Their facts used to share ids, so the diamond was left out of
    # the file's schedules.
    _result, facts = _invoke("wavefront_acoustic", "run")
    agreements = [fact for fact in facts if fact["kind"] == "agreement"]
    assert [fact["provenance"]["schedule"] for fact in agreements] == [
        ["skew(acoustic.i, by=acoustic.t)", "tile(acoustic.t, acoustic.i, 4, 8)"],
        ["affine({ [t, i] -> [a = t + i, b = t - i] })"],
        [
            "affine({ S0[t, i] -> [a = t + i, b = t - i]; "
            "S1[t, i] -> [a = t + i, b = 1 + t - i] })",
            "tile(acoustic.loops.a, acoustic.loops.b, 4, 4)",
        ],
    ]
    assert {fact["status"] for fact in agreements} == {"tested"}
    casts = [fact for fact in facts if fact["kind"] in ("bijective", "monotone")]
    assert len(casts) == 10
    assert len({fact["id"] for fact in facts}) == len(facts)


def test_the_space_first_diamond_runs_the_cross_statement_dependence_backwards():
    # a = i + t and b = i - t: S1 at (t, i) feeds S0 at (t + 1, i - 1), which
    # has the same a and a b two lower, so the order runs it the wrong way.
    module = _module("wavefront_acoustic")
    refused = module.rejected_diamond()
    message, witness = str(refused), refused.witness
    assert message.startswith("affine(")
    assert "writes pressure[" in message
    (source_id, source), (sink_id, sink), _params = witness
    assert (source_id, sink_id) == ("S1", "S0")
    assert (sink["t"] - source["t"], sink["i"] - source["i"]) == (1, -1)


def test_the_time_first_diamond_is_accepted_and_agrees_bit_for_bit() -> None:
    # The question the spike asked: loopy, given the image with its holes,
    # generates code that computes what the native body computes. The
    # differential compares at the approx tolerance; the hand recurrence is
    # compared exactly, at sizes of both parities.
    from loopty.backends.executor import LoopyExecutor

    module = _module("wavefront_acoustic")
    schedule = module.diamond_schedule()
    assert schedule.order == ("a", "b")
    assert [fact.status.value for fact in schedule.facts()] == ["decided"] * 2
    for nt, nx in [(3, 4), (5, 7), (9, 33), (16, 32)]:
        data = module.initial(nt, nx)
        pressure = data["pressure"].numpy().copy()
        velocity = data["velocity"].numpy().copy()
        out = LoopyExecutor().run(
            module.diamond_schedule(nt, nx),
            pressure=pressure.copy(),
            velocity=velocity.copy(),
            courant=module.COURANT,
        )
        want_pressure, want_velocity = module.reference(pressure, velocity)
        assert np.array_equal(out["pressure"], want_pressure), (nt, nx)
        assert np.array_equal(out["velocity"], want_velocity), (nt, nx)


def test_the_wave_diamond_compiles_to_loops_with_no_parity_test() -> None:
    # The image of the diamond is the points where a + b is even. loopy looped
    # over every b and tested the parity inside the innermost loop,
    # "if (-b - a + 2 * ((b + a) / 2) == 0)", so half of its iterations did
    # nothing. The kernel now counts b's steps, b = 2*b_step - a: its domain
    # has no holes, the code has no parity test, and it still agrees with the
    # hand recurrence bit for bit, at sizes of both parities (the test above).
    from loopty.backends.executor import emit_code
    from loopty.verify.named import as_isl_set, domains_of

    module = _module("wavefront_acoustic")
    for nt, nx in [(3, 4), (5, 7), (16, 32)]:
        schedule = module.diamond_schedule(nt, nx)
        assert schedule.strides == {"b": "2*b_step - a"}
        (domain,) = domains_of(schedule.kernel.default_entrypoint)
        assert domain.get_var_names(isl.dim_type.set) == ["a", "b_step"]
        pieces = as_isl_set(domain).get_basic_sets()
        assert all(b.dim(isl.dim_type.div) == 0 for b in pieces)
        assert "== 0" not in emit_code(schedule)


def test_tiling_the_wave_diamond_cuts_the_same_step_dependence() -> None:
    # What the docstring predicted: S0 at (t, i) writes the velocity S1 at
    # (t, i + 1) reads, a distance of (0, 1), which t - i runs backwards. A
    # diamond tiling of this pair needs a time offset between the statements.
    module = _module("wavefront_acoustic")
    refused = module.rejected_diamond_tiling()
    message, witness = str(refused), refused.witness
    assert message.startswith("tile(acoustic.loops.a, acoustic.loops.b, 4, 4) illegal")
    assert "writes velocity[" in message
    (source_id, source), (sink_id, sink), _params = witness
    assert (source_id, sink_id) == ("S0", "S1")
    assert (sink["t"] - source["t"], sink["i"] - source["i"]) == (0, 1)


def test_the_offset_diamond_tiles_the_pair_and_agrees_bit_for_bit() -> None:
    # The time offset the refusal above asks for, as a map per statement: S1
    # sits half a step after S0 along the diamond, every dependence becomes
    # (0, 1), (1, 0) or (1, 1) in (a, b), and the rectangles are legal. affine
    # refused a map per statement before (#46).
    from loopty.backends.executor import LoopyExecutor
    from loopty.schedule import Schedule
    from loopty.verify.named import as_isl_set, domains_of

    module = _module("wavefront_acoustic")
    schedule = module.offset_diamond_schedule()
    assert schedule.order == ("a_outer", "b_outer", "a_inner", "b_inner")
    assert [fact.status.value for fact in schedule.facts()] == ["decided"] * 4
    # Against the native run, the fields differ by nothing at all, though the
    # fact only asks for the approx tolerance.
    fact = LoopyExecutor().differential(module.acoustic, schedule, module.initial())
    assert fact.status.value == "tested"
    outputs = fact.provenance["outputs"]
    assert {name: outputs[name]["difference"] for name in outputs} == {
        "pressure": 0,
        "velocity": 0,
    }
    # The two images are the points where a + b is even and those where it is
    # odd: together, every point of the loops, each of them one statement's.
    untiled = Schedule(module.acoustic, sizes={"nt": 16, "nx": 32}).affine(
        module.OFFSET_DIAMOND
    )
    (domain,) = domains_of(untiled.kernel.default_entrypoint)
    pieces = as_isl_set(domain).get_basic_sets()
    assert all(b.dim(isl.dim_type.div) == 0 for b in pieces)
    for nt, nx in [(2, 3), (3, 4), (5, 7), (9, 33), (16, 32), (17, 9)]:
        rng = np.random.default_rng(100 * nt + nx)
        pressure = rng.standard_normal((nt, nx))
        velocity = rng.standard_normal((nt, nx))
        want_pressure, want_velocity = module.reference(pressure, velocity)
        for built in (module.offset_diamond_schedule(nt, nx), untiled):
            out = LoopyExecutor().run(
                built,
                pressure=pressure.copy(),
                velocity=velocity.copy(),
                courant=module.COURANT,
            )
            assert np.array_equal(out["pressure"], want_pressure), (nt, nx)
            assert np.array_equal(out["velocity"], want_velocity), (nt, nx)


@pytest.mark.parametrize(("nt", "nx", "side"), ((5, 8, 4), (6, 9, 7)))
def test_acoustic_source_order_diamond_preserves_both_fields(nt, nx, side):
    from loopty.backends.executor import LoopyExecutor

    wave = _module("wavefront_acoustic")
    tiled = wave.source_order_diamond_schedule(nt, nx, side)
    rng = np.random.default_rng(100 * nt + nx)
    pressure = rng.standard_normal((nt, nx))
    velocity = rng.standard_normal((nt, nx))
    expected = wave.reference(pressure, velocity)
    out = LoopyExecutor().run(
        tiled, pressure=pressure.copy(), velocity=velocity.copy(), courant=wave.COURANT
    )
    for field, values in zip(("pressure", "velocity"), expected, strict=True):
        np.testing.assert_array_equal(out[field], values)


# }}}


# {{{ reshape and layouts


def test_the_layout_questions_are_all_decided_by_isl() -> None:
    module = _module("reshape_layouts")
    ledger = module.layout_ledger()
    statuses = {fact.status.value for fact in ledger}
    assert statuses == {"decided"}
    assert {fact.decided_by for fact in ledger} == {"isl"}


def test_the_product_index_type_normalizes_into_two_axes() -> None:
    from pymbolic.primitives import Variable

    from loopty.ir.idx import Fin, normalize

    axes = normalize((Fin[Variable("n") * Variable("m")],))
    assert [str(axis) for axis in axes] == ["Fin(n)", "Fin(m)"]


def test_a_linearized_access_is_in_bounds_by_isl() -> None:
    _result, facts = _invoke("reshape_layouts", "check")
    linearized = [
        fact
        for fact in facts
        if fact["owner"] == "rows_of" and "flat[" in fact["statement"]
    ]
    assert linearized, [fact["statement"] for fact in facts]
    for fact in linearized:
        assert fact["status"] == "decided"
        assert fact["decided_by"] == "isl"


def test_the_two_layouts_read_the_same_buffer_differently() -> None:
    result, _ = _invoke("reshape_layouts", "python")
    assert "read row-major:" in result.stdout
    assert "read column-major:" in result.stdout


# }}}


# {{{ the point-to-point stretch demo


def test_the_interaction_list_indirection_is_in_bounds_by_type() -> None:
    _result, facts = _invoke("p2p", "check")
    by_type = [fact for fact in facts if fact["decided_by"] == "type"]
    assert any("lst[t, j] : Fin(n)" in fact["statement"] for fact in by_type), by_type


def test_the_guarded_self_interaction_is_left_out_of_the_sum() -> None:
    module = _module("p2p")
    data = module.scene()
    module.p2p(
        data["cnt"],
        data["lst"],
        data["x"],
        data["y"],
        data["q"],
        data["contribution"],
        data["pot"],
    )

    # The direct sum skips the self pair with a Python ``if``; the kernel skips
    # it with ``when``, which masks the write. The two have to agree, or the
    # mask is not doing what the guard says.
    assert np.allclose(data["pot"].numpy(), module.direct(data))
    lists = data["lst"].numpy()
    offsets = data["lst"].offsets
    assert any(
        int(lists[a]) == target
        for target in range(len(offsets) - 1)
        for a in range(offsets[target], offsets[target + 1])
    ), "the demo is pointless unless some list contains its own target"


# }}}


# {{{ the pair interactions over the triangle


def test_every_in_bounds_obligation_of_the_pairs_is_decided_by_isl() -> None:
    # Over the exact triangle: the row f[p, j], and the column f[k, p] read
    # under k > p, which only the domain, and not its box, makes a point.
    _result, facts = _invoke("pairs", "check")
    in_bounds = [fact for fact in facts if fact["kind"] == "in-bounds"]
    assert in_bounds
    assert {fact["status"] for fact in in_bounds} == {"decided"}
    assert {fact["decided_by"] for fact in in_bounds} == {"isl"}
    statements = {fact["statement"] for fact in in_bounds}
    summed = said(
        _module("pairs").pairs,
        "e[p] = reduce_sum(...) + reduce_sum(...)",
        "e[p] = reduce_sum(",
    )
    assert f"f[k, p] is in bounds for every instance of {summed}" in statements


def test_the_pairs_run_in_both_layouts_and_both_agree() -> None:
    result, facts = _invoke("pairs", "run")
    assert result.returncode == 0, result.stdout + result.stderr
    agreements = sorted(
        fact["id"] for fact in facts if fact["kind"] == "agreement"
    )
    # Named by the kernel's definition, then the target and the steps.
    (definition,) = {fact_id.split(":")[1] for fact_id in agreements}
    assert definition.startswith("pairs.pairs@")
    assert agreements == [
        f"agreement:{definition}:[c]",
        f"agreement:{definition}:[c].pack(pairs.f)",
    ]


def test_the_packed_pairs_keep_the_triangle_and_no_more() -> None:
    module = _module("pairs")
    boxed = module.scene()["f"]
    packed = module.scene(storage="packed")["f"]
    particles = module.PARTICLES
    assert boxed.numpy().size == particles * particles
    assert packed.numpy().size == particles * (particles - 1) // 2
    data = module.scene(storage="packed")
    module.pairs(**data)
    assert np.allclose(data["e"].numpy(), module.dense(data))


# }}}


# {{{ programs


def test_loopty_run_compiles_each_program_as_one_kernel() -> None:
    # A program is run like a kernel: its term lowered, compiled, and compared
    # with its native run, in the ledger as an agreement of its own.
    for name, program in (("spmv", "solve"), ("composition", "burgers_rhs")):
        result, facts = _invoke(name, "run")
        assert f"{program}: Schedule({program}, target='c')" in result.stdout
        (fact,) = [
            fact
            for fact in facts
            if fact["kind"] == "agreement" and fact["owner"] == program
        ]
        assert fact["status"] == "tested", fact


def test_the_composed_program_keeps_its_intermediate_to_itself() -> None:
    module = _module("composition")
    term = module.burgers_rhs.term
    assert term.param_names == ("u", "rhs")
    assert [name for name, _ in term.temporaries] == ["f"]
    assert [stmt.id for stmt in term.stmts] == [
        "f.zeros",
        "flux.S0",
        "divergence.S0",
    ]
    result, _ = _invoke("composition", "python")
    # The executor allocates it on the heap and passes it after the program's
    # own arguments, where it was a variable-length array on the stack (#62).
    assert "double *__restrict__ f)" in result.stdout
    assert "double f[n];" not in result.stdout
    assert "-> tested" in result.stdout


def test_the_composed_program_reads_only_what_its_producer_stored() -> None:
    _result, facts = _invoke("composition", "check")
    (fact,) = [fact for fact in facts if fact["kind"] == "definedness"]
    assert fact["status"] == "decided"
    assert fact["decided_by"] == "isl"
    assert fact["statement"] == (
        "every cell of f that divergence reads, flux stored before it"
    )


# }}}


# {{{ fusion (#13)


def test_the_fusion_demo_decides_the_fusion_the_substitution_and_the_window() -> None:
    result, facts = _invoke("fusion", "run")
    assert result.returncode == 0, result.stdout + result.stderr
    casts = [
        (fact["kind"], fact["status"], fact["decided_by"])
        for fact in facts
        if fact["owner"] == "burgers_rhs" and fact["kind"] != "agreement"
    ]
    # every schedule of the program runs without the zeros of f, which no
    # read sees, and the substitution and the window rest on that fact
    # (#290)
    assert casts == [
        ("definedness", "decided", "isl"),
        ("bijective", "decided", "isl"),
        ("monotone", "decided", "isl"),
        ("bijective", "decided", "isl"),
        ("monotone", "decided", "isl"),
        ("no-clobber", "decided", "isl"),
    ]
    agreements = [
        fact
        for fact in facts
        if fact["owner"] == "burgers_rhs" and fact["kind"] == "agreement"
    ]
    assert [fact["status"] for fact in agreements] == ["tested"] * 3


def test_the_fusion_demo_prints_the_refusals_and_three_kernels() -> None:
    result, _ = _invoke("fusion", "python")
    assert result.returncode == 0, result.stdout + result.stderr
    module = _module("fusion")
    flux = where(module.flux, "f[j] = 0.5 * u[j] * u[j]")
    divergence = where(module.divergence, "rhs[i] = -(f[i + 1] - f[i - 1]) / 2")
    assert (
        "refused: fuse(burgers_rhs.flux.j, burgers_rhs.divergence.i) illegal: "
        f"f[j] = 0.5 * u[j] * u[j] ({flux}) at j=2 writes f[2], read by "
        f"rhs[i] = -(f[i + 1] - f[i - 1]) / 2 ({divergence}) at i=1, scheduled "
        "earlier (at n=16, as hinted); fuse(burgers_rhs.flux.j, "
        "burgers_rhs.divergence.i, shift=1) runs every dependence between them "
        "forward"
    ) in result.stdout
    assert (
        "refused: contract(burgers_rhs.f, lambda j: j % 2) illegal: rhs[i] = "
        f"-(f[i + 1] - f[i - 1]) / 2 ({divergence}) at i=14 reads f[13], which "
        f"f[j] = 0.5 * u[j] * u[j] ({flux}) at j=13 stored in slot 1, after "
        "the same statement at j=15 stored f[15] there (at n=16, as hinted)"
    ) in result.stdout
    fused, substituted, windowed = result.stdout.split("accepted: ")[1:]
    # Fused, f is stored, and the executor allocates it (#62), with no loop
    # that zeroes it, since no read sees the zeros (#290); substituted, it
    # is gone; kept in a window, it is three cells on the stack (#132).
    assert "double *__restrict__ f)" in fused
    assert "__restrict__ f" not in substituted
    assert "double f[" not in substituted
    assert "0.5 * u[j] * u[j]" in substituted
    assert "double f_window[3];" in windowed
    assert "__restrict__ f" not in windowed
    assert fused.count("for (") == 1
    assert substituted.count("for (") == 1
    assert windowed.count("for (") == 1
    assert result.stdout.count("-> tested") == 3


def test_the_fusion_demo_states_the_definedness_of_its_intermediate() -> None:
    _result, facts = _invoke("fusion", "check")
    # the substitution's own definedness, a cast of the file's schedule, was
    # listed too (#191); it is the one the schedules are made with now, which
    # they run without the zeros of f on (#290)
    (fact,) = [
        fact
        for fact in facts
        if fact["kind"] == "definedness"
        and not fact["id"].startswith("cast:")
        and not fact["id"].endswith(":zeros:f")
    ]
    assert (fact["status"], fact["decided_by"]) == ("decided", "isl")
    assert fact["owner"] == "burgers_rhs"


# }}}


# {{{ storage layouts


def test_the_storage_layouts_demo_decides_every_layout_fact() -> None:
    result, facts = _invoke("storage_layouts", "check")
    assert result.returncode == 0, result.stdout + result.stderr
    layouts = [
        (fact["owner"], fact["kind"], fact["status"])
        for fact in facts
        if fact["kind"].startswith("layout")
    ]
    assert layouts == [
        ("storage_index", "layout-in-bounds", "decided"),
        ("storage_index", "layout-one-for-one", "decided"),
        ("storage_index", "layout-onto", "decided"),
        ("dof_array", "layout-in-bounds", "decided"),
        ("dof_array", "layout-one-for-one", "decided"),
        ("dof_array", "layout-onto", "decided"),
        ("as_dim_tags", "layout-same", "decided"),
    ]


def test_the_storage_layouts_demo_refutes_the_wrong_nesting() -> None:
    result, _ = _invoke("storage_layouts", "python")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "(1, 3) -> 8" in result.stdout
    assert "is modepy's reshape: True" in result.stdout
    assert (
        "refuted: dof_array stores every cell where dim_tags N3,N2,N1,N0 does"
    ) in result.stdout


# }}}


# {{{ hexahedra


def test_deeper_hexahedra_fusion_after_metric_reports_the_reversed_access() -> None:
    from loopty import IllegalCast, Schedule

    passes = _module("hexahedra").passes
    first = Schedule(passes).fuse(passes.metric.j, passes.along_r.j)
    with pytest.raises(IllegalCast) as caught:
        first.fuse(passes.along_r.i, passes.along_s.i)
    refusal = caught.value
    assert refusal.fact.kind == "monotone"
    (producer, _), (consumer, _), _sizes = refusal.witness
    assert (producer, consumer) == ("along_r.S0", "along_s.S0")
    message = str(refusal)
    assert "v[" in message
    # metric.k and along_r.k now name the same fused loop.
    accepted = f"fuse({passes.metric.k!r}, {passes.along_s.k!r})"
    assert accepted in message
    assert first.fuse(passes.metric.k, passes.along_s.k).buildable[0]


def test_the_hexahedra_demo_decides_its_layouts_and_its_programs() -> None:
    result, facts = _invoke("hexahedra", "check")
    assert result.returncode == 0, result.stdout + result.stderr
    layouts = [
        (fact["owner"], fact["kind"], fact["status"])
        for fact in facts
        if fact["kind"].startswith("layout")
    ]
    # at every order: isl decides each at n from 1 to 6, and without Lean
    # that is what the fact is, tested
    assert layouts == [
        ("dof_array", "layout-in-bounds", "tested"),
        ("dof_array", "layout-one-for-one", "tested"),
        ("dof_array", "layout-onto", "tested"),
        ("as_dim_tags", "layout-same", "tested"),
        ("row_major", "layout-in-bounds", "tested"),
        ("row_major", "layout-one-for-one", "tested"),
        ("row_major", "layout-onto", "tested"),
        ("as_row_major", "layout-same", "tested"),
    ]
    # every intermediate a program makes is read where its producer stored it
    # (and the dense kernels' w, and the arrays their schedules keep)
    defined = [fact for fact in facts if fact["kind"] == "definedness"]
    assert {fact["owner"] for fact in defined} == {
        "weak_grad",
        "passes",
        "weak_div",
        "div_passes",
        "metric_along_r",
        "contravariant_along_r",
        "rs_pair",
    }
    assert all(fact["status"] == "decided" for fact in defined), defined
    # each operator states what it leaves, the dense Kronecker operators:
    # tested on its runs, and proved by Lean where Mathlib is
    posts = {
        fact["owner"]: fact for fact in facts if fact["kind"] == "postcondition"
    }
    assert set(posts) == {"passes", "div_passes"}
    for post in posts.values():
        assert (post["status"], post["decided_by"]) in (
            ("tested", "native"),
            ("proved", "lean"),
        ), post
    assert posts["passes"]["statement"].startswith(
        "forall x in Fin(3), e in Fin(ne), k in Fin(n), j in Fin(n), i in Fin(n). "
        "grad[x, e, k, j, i] == sum(Ft[3*x + d, k, c]*Fs[3*x + d, j, b]"
    )
    # what each call stores, once per cell, which the proof rests on
    stored = [
        (fact["owner"], fact["statement"].split(" stores")[0])
        for fact in facts
        if fact["kind"] == "single-assignment"
        and fact["owner"] not in ("weak_grad", "weak_div")
    ]
    assert stored == [
        ("passes", call)
        for call in ("metric", "along_r", "along_s", "gradient_along_t")
    ] + [
        ("div_passes", call)
        for call in ("contravariant", "along_r", "along_s", "divergence_along_t")
    ]
    # nothing in the file is left to an assumption
    assert "assumed" not in {fact["status"] for fact in facts}
    # the sums over Fin[3] are stated once over their binder, as written
    # (#181): one row for each access and one for the sums over c
    along_t = [
        fact["statement"] for fact in facts if fact["owner"] == "gradient_along_t"
    ]
    module = _module("hexahedra")
    summed = said(
        module.gradient_along_t,
        "grad[x, e, k, j, i] = reduce_sum(...)",
        "grad[x, e, k, j, i] = reduce_sum(",
    )
    assert (
        "Ft[3*x + d, k, c] is in bounds for every d in Fin(3) and every instance "
        f"of {summed}"
    ) in along_t
    assert not [line for line in along_t if "3*x + 0" in line]
    assert [line for line in along_t if line.startswith("the accumulation")] == [
        "the accumulation into grad[x, e, k, j, i] over c is approx for every d "
        "in Fin(3)"
    ]
    contravariant = [
        fact["statement"] for fact in facts if fact["owner"] == "contravariant"
    ]
    summed = said(
        module.contravariant,
        "w[d, e, k, j, i] = reduce_sum(...)",
        "w[d, e, k, j, i] = reduce_sum(",
    )
    assert (
        "G[3*x + d, e, k, j, i] is in bounds for every x in Fin(3) and every "
        f"instance of {summed}"
    ) in contravariant


def test_the_hexahedra_layouts_are_loopys_strides_and_modepys_reshape() -> None:
    # The layout facts are about loopty's reading of the dim_tags and of the
    # DOFArray. This ties each reading to the code it stands for: the strides
    # loopy itself computes for N3,N0,N1,N2, modepy's F-order reshape of an
    # element's row, and numpy's row-major u[e, k, j, i], at several orders.
    import loopy as lp

    module = _module("hexahedra")
    ne = 3
    for n in (2, module.N, 5):
        kernel = lp.make_kernel(
            f"{{[e, a, b, c]: 0 <= e < {ne} and 0 <= a, b, c < {n}}}",
            "out[e, a, b, c] = 1",
            [
                lp.GlobalArg(
                    "out", np.float64, shape=(ne, n, n, n), dim_tags="N3,N0,N1,N2"
                )
            ],
            target=lp.CTarget(),
            lang_version=(2018, 2),
        )
        tags = kernel.default_entrypoint.arg_dict["out"].dim_tags
        strides = [tag.stride for tag in tags]
        address = " + ".join(f"{stride}*c{axis}" for axis, stride in enumerate(strides))
        loopys = isl.Map(
            f"[ne] -> {{ [c0, c1, c2, c3] -> [{address}] : "
            f"0 <= c0 < ne and 0 <= c1, c2, c3 < {n} }}"
        )
        ours = module.as_dim_tags.second.at(n=n).relation()
        assert loopys.is_equal(ours), strides
        dof_array = np.arange(ne * n**3).reshape(ne, n**3)
        row_major = np.arange(ne * n**3).reshape(ne, n, n, n)
        for e, i, j, k in np.ndindex(ne, n, n, n):
            stored = module.dof_array(e, i, j, k, n=n)
            assert stored == dof_array[e].reshape(n, n, n, order="F")[i, j, k]
            assert stored == row_major[e, k, j, i] == module.row_major(e, i, j, k, n=n)


def test_the_hexahedra_theorem_holds_at_exact_matrices() -> None:
    from fractions import Fraction

    module = _module("hexahedra")
    rng = np.random.default_rng(0)
    n = 3

    def exact(*shape: int) -> Any:
        return np.vectorize(Fraction)(rng.integers(-4, 5, size=shape)).tolist()

    Fr, Fs, Ft, u = exact(n, n), exact(n, n), exact(n, n), exact(n, n, n)
    for k in range(n):
        for j in range(n):
            for i in range(n):
                # a claim called at values answers True or False (lanky 0.6)
                assert module.sum_factorization(
                    n=n, Fr=Fr, Fs=Fs, Ft=Ft, u=u, k=k, j=j, i=i
                ), (k, j, i)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6])
def test_the_hexahedra_factors_are_the_stiffness_and_the_mass(order: int) -> None:
    # sum_j S^T[i, j] is the integral of the i-th basis function's derivative,
    # its value at 1 minus its value at -1; the mass integrates 1 to 2
    module = _module("hexahedra")
    stiffness_t, mass = module.factors(order)
    ends = np.zeros(order + 1)
    ends[0], ends[-1] = -1.0, 1.0
    assert np.allclose(stiffness_t.sum(axis=1), ends, atol=1e-12)
    assert np.isclose(mass.sum(), 2.0)
    assert np.allclose(mass, mass.T)
    assert np.all(np.linalg.eigvalsh(mass) > 0)


def test_the_hexahedra_demo_refuses_the_deeper_fusion_and_keeps_the_windows() -> None:
    result, _ = _invoke("hexahedra", "python")
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout
    assert (
        "the dense kernels and the passes are the dense Kronecker operators, "
        "to 1e-13 of the largest value: True"
    ) in out
    assert "the divergence, derived the same way: Schedule(weak_div" in out
    # each pass's statement by its text and line, at the names its loops have
    module = _module("hexahedra")
    along_r = where(module.along_r, "v[q, e, k, j, i] = reduce_sum(")
    along_s = where(module.along_s, "vs[q, e, k, j, i] = reduce_sum(")
    assert (
        "refused: fuse(passes.along_r.i, passes.along_s.i) illegal: "
        f"v[q, e, k, j, i] = reduce_sum(...) ({along_r}) at q="
    ) in out
    assert f"read by vs[q, e, k, j, i] = reduce_sum(...) ({along_s}) at q=" in out
    assert (
        "fuse(passes.along_r.k, passes.along_s.k) runs every dependence" in out
    )
    assert "w kept in n cells" in out
    assert "v kept in n*n cells" in out
    assert "grad: difference" in out and "-> tested" in out
    assert out.count("all decided by isl") == 3


def test_the_hexahedra_demo_derives_the_passes_from_the_dense_kernel() -> None:
    """``factored``, ``fused`` and ``contracted``: design 1.4, the passes from the math.

    The rewrite by ``sum_factorization`` keeps the pass along r and the pass
    along s, folded over the three directions into one nest each; the row
    says what the passes leave in ``grad``, the kept arrays' facts are
    decided, and the compiled schedule agrees with the native dense kernel.
    """
    module = _module("hexahedra")
    (rewritten,) = module.factored.rewrites
    assert [(kept.name, kept.spelled) for kept in rewritten.kept] == [
        ("r_pass", ("x", "d", "e", "c", "b", "i")),
        ("s_pass", ("x", "d", "e", "c", "j", "i")),
    ]
    facts = module.factored.facts()
    (row,) = [fact for fact in facts if fact.kind == "rewrite"]
    assert row.statement == (
        "rewrite(grad, by=sum_factorization, keep=(r_pass, s_pass)): over the "
        "reals, the passes leave in grad what weak_grad's statement says, unfolded "
        "through r_pass and s_pass; sum_factorization at Fr := Fr[d], Fs := Fs[d], "
        "Ft := Ft[d], u := w[x, d, e], for d = 0, 1 and 2"
    )
    assert row.status.value in ("tested", "proved"), row.provenance
    assert not row.term.lean_obligation().declined
    kept = [fact for fact in facts if fact.id.split(":")[-3:-2] == ["kept"]]
    assert kept and {fact.status.value for fact in kept} == {"decided"}
    (compared,) = [fact for fact in facts if fact.kind == "rewrite-compared"]
    assert compared.status.value == "tested"
    assert compared.statement.startswith(
        "the compiled factored agrees with the native weak_grad in grad at approx"
    )
    assert repr(module.contracted) == (
        "Schedule(weak_grad, target='c').rewrite(weak_grad.grad, "
        "by=sum_factorization, keep=('r_pass', 's_pass'))"
        ".fuse(weak_grad.r_pass.c, weak_grad.s_pass.c)"
        ".contract(factored.r_pass, lambda x, d, e, c, b, i: (b, i))"
    )


def test_the_hexahedra_demo_derives_the_divergences_passes_from_its_math() -> None:
    """``factored_div``: the divergence's passes, by the gradient's rewrite.

    ``weak_div`` sums the metric terms into the flux along each direction
    first, ``w[d]``, and applies the direction's Kronecker product to it; the
    rewrite keeps the two passes over ``(d, e, ...)``, with no ``x``, and the
    row says what they leave in ``div``.
    """
    module = _module("hexahedra")
    (rewritten,) = module.factored_div.rewrites
    assert [(kept.name, kept.spelled) for kept in rewritten.kept] == [
        ("r_pass", ("d", "e", "c", "b", "i")),
        ("s_pass", ("d", "e", "c", "j", "i")),
    ]
    facts = module.factored_div.facts()
    (row,) = [fact for fact in facts if fact.kind == "rewrite"]
    assert row.statement == (
        "rewrite(div, by=sum_factorization, keep=(r_pass, s_pass)): over the "
        "reals, the passes leave in div what weak_div's statement says, unfolded "
        "through r_pass and s_pass; sum_factorization at Fr := Fr[d], Fs := Fs[d], "
        "Ft := Ft[d], u := w[d, e], for d = 0, 1 and 2"
    )
    assert row.status.value in ("tested", "proved"), row.provenance
    assert not row.term.lean_obligation().declined
    (compared,) = [fact for fact in facts if fact.kind == "rewrite-compared"]
    assert compared.status.value == "tested"
    assert compared.statement.startswith(
        "the compiled factored_div agrees with the native weak_div in div at approx"
    )


def test_the_hexahedra_launches_are_legal_and_build_on_opencl(plain_opencl) -> None:
    module = _module("hexahedra")
    for operator in ("grad", "div"):
        launches = module.passes_on_a_device(operator)
        assert len(launches) == 3
        for schedule in launches:
            on_device = schedule.retarget("opencl")
            assert on_device.buildable == (True, ""), on_device.buildable
            statuses = {fact.status.value for fact in on_device.facts()}
            assert statuses == {"decided"}, [
                (fact.statement, fact.status.value) for fact in on_device.facts()
            ]


# }}}


# {{{ advection


def test_the_advection_demo_decides_every_access_and_every_launch() -> None:
    result, facts = _invoke("advection", "check")
    assert result.returncode == 0, result.stdout + result.stderr
    # the face gathers: the neighbor's node by type, this element's by type
    # on the node and by isl on the element
    gathers = {
        fact["statement"]: (fact["status"], fact["decided_by"])
        for fact in facts
        if fact["owner"] == "upwind" and fact["statement"].startswith("u[")
    }
    flux = said(
        _module("advection").upwind,
        "flux[e, f, a, b] = upwind_flux(...)",
        "flux[e, f, a, b] = upwind_flux(",
    )
    assert gathers == {
        "u[e, inside[f, a, b, 0], inside[f, a, b, 1], inside[f, a, b, 2]] is in "
        f"bounds for every instance of {flux} (inside[f, a, b, 0] : Fin(n), "
        "inside[f, a, b, 1] : Fin(n), inside[f, a, b, 2] : Fin(n), by type)": (
            "decided",
            "isl",
        ),
        "u[nbr[e, f], outside[f, a, b, 0], outside[f, a, b, 1], outside[f, a, b, "
        "2]] is in bounds by type (nbr[e, f] : Fin(ne), outside[f, a, b, 0] : "
        "Fin(n), outside[f, a, b, 1] : Fin(n), outside[f, a, b, 2] : Fin(n))": (
            "decided",
            "type",
        ),
    }
    # every array a program makes is read where its producer stored it
    defined = [fact for fact in facts if fact["kind"] == "definedness"]
    assert {fact["owner"] for fact in defined} == {
        "weak_rhs",
        "advection_rhs",
        "folded_rhs",
        "surface",
    }
    assert all(fact["status"] == "decided" for fact in defined), defined
    assert "assumed" not in {fact["status"] for fact in facts}


def test_volume_and_lift_are_derived_from_grudges_operator() -> None:
    """The math-first form (#285, #342): a dense kernel, rewritten by the claims.

    ``M^-1 M`` is the identity only for the tables a run is given: a
    condition on tables, tested at their digits; ``D`` and ``L``, sums of
    tables, computed once; the mass, cancelled, set aside.
    """
    module = _module("advection")
    (rewritten,) = module.derived.rewrites
    assert [kept.name for kept in rewritten.kept] == ["D", "L"]
    assert rewritten.tables
    assert module.derived.term.set_aside == ("M",)
    assert [len(step.matches) for step in rewritten.steps] == [3, 6]
    _result, facts = _invoke("advection", "check")
    owned = [
        fact
        for fact in facts
        if fact["owner"] == "weak_rhs" and fact["kind"].startswith("rewrite")
    ]
    statements = {fact["kind"]: [] for fact in owned}
    for fact in owned:
        statements[fact["kind"]].append(fact)
    first, second, kept = statements["rewrite"]
    # both claims hold under the file's condition inverse_of_the_mass, and
    # their rows say so after the claim's name
    assert first["statement"].startswith(
        "rewrite(rhs, by=inverse_mass_inward), under inverse_of_the_mass: over the "
        "reals, what rhs stores is unchanged wherever"
    )
    assert first["statement"].endswith(", in 3 places")
    assert second["statement"].startswith(
        "rewrite(rhs, by=lift_inward), under inverse_of_the_mass: "
    )
    assert second["statement"].endswith(", in 6 places")
    assert kept["statement"] == (
        "keep=(D, L): D and L are computed once, before rhs, over the indices each "
        "reads, and rhs reads them where their sums were (D in 3 places and L in 6 "
        "places): what rhs stores is unchanged"
    )
    for fact in (first, second, kept):
        assert fact["status"] in ("tested", "proved"), fact
    (inverse,) = [
        fact
        for fact in statements["rewrite-condition"]
        if fact["provenance"]["hypothesis"] == "inverse"
    ]
    assert inverse["status"] == "tested", inverse
    assert inverse["statement"].endswith(
        "which inverse_mass_inward and lift_inward need, at the tables' digits, on "
        "the example inputs"
    )
    assert inverse["id"] in first["rests_on"]
    assert inverse["id"] in second["rests_on"]
    (compared,) = statements["rewrite-compared"]
    assert compared["status"] == "tested", compared


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6])
def test_the_advection_tables_are_grudges_operators_with_the_inverse_mass_in(
    order: int,
) -> None:
    # D and the lift's columns against grudge's operators as dense matrices,
    # the inverse mass applied last, on random fields: the rearrangement the
    # two theorems state, at the tables' values
    module = _module("advection")
    stiffness_t, mass = module.factors(order)
    inverse = np.linalg.inv(mass)
    D, L = module.tables(order)
    n = order + 1
    rng = np.random.default_rng(order)
    w = rng.normal(size=(n, n, n))  # [t, s, r]
    weak = np.einsum("ct,bs,ar,tsr->cba", mass, mass, stiffness_t, w)
    pushed = np.einsum("kc,jb,ia,cba->kji", inverse, inverse, inverse, weak)
    assert np.allclose(pushed, np.einsum("ia,kja->kji", D, w), atol=1e-11)
    g = rng.normal(size=(n, n))  # a face's sJ * flux, [t, s]
    for side, end in enumerate((np.eye(n)[0], np.eye(n)[-1])):
        face = np.einsum("a,ct,bs,ts->cba", end, mass, mass, g)
        lifted = np.einsum("kc,jb,ia,cba->kji", inverse, inverse, inverse, face)
        assert np.allclose(lifted, np.einsum("i,kj->kji", L[side], g), atol=1e-11)


@pytest.mark.parametrize("order", [1, 3, 6])
def test_the_gll_tables_are_the_quadratures_and_conserve(order: int) -> None:
    module = _module("advection")
    _nodes, weights = module.gll(order)
    D, L = module.tables(order, mass="gll")
    n = order + 1
    # the lift is a face node's own weight, and nothing else
    assert np.allclose(L[0], np.eye(n)[0] / weights[0])
    assert np.allclose(L[1], np.eye(n)[-1] / weights[-1])
    # W D is S^T with the GLL quadrature: its columns sum to the ends, the
    # integral of each basis function's derivative
    ends = np.zeros(n)
    ends[0], ends[-1] = -1.0, 1.0
    assert np.allclose((weights[:, None] * D).sum(axis=1), ends, atol=1e-11)
    assert np.isclose(weights.sum(), 2.0)


def test_the_lift_onto_the_face_nodes_is_the_lift_with_the_gll_tables() -> None:
    from loopty import Arr

    module = _module("advection")
    inputs = module.example_inputs()["lift_on_faces"]
    _D, L = module.tables(mass="gll")
    dense = {
        name: Arr.from_numpy(inputs[name].numpy().copy())
        for name in ("invJ", "flux", "rhs")
    }
    module.lift(Arr.from_numpy(L), **dense)
    module.lift_on_faces(**inputs)
    expected = dense["rhs"].numpy()
    gap = np.abs(inputs["rhs"].numpy() - expected).max()
    assert gap <= 1e-14 * np.abs(expected).max()


def test_the_face_maps_are_modepys_faces_and_the_box_is_periodic() -> None:
    module = _module("advection")
    n = module.N
    inside, outside = module.face_maps()
    # modepy's faces of the hypercube: t, r, s, each at -1 and then at +1
    assert module.FACES == ((2, -1), (2, 1), (0, -1), (0, 1), (1, -1), (1, 1))
    for f, (axis, side) in enumerate(module.FACES):
        position = 2 - axis  # (k, j, i)
        here, there = (0, n - 1) if side < 0 else (n - 1, 0)
        assert (inside[f, ..., position] == here).all()
        assert (outside[f, ..., position] == there).all()
        others = [p for p in range(3) if p != position]
        assert (inside[f][..., others] == outside[f][..., others]).all()
        # the face's nodes, each once
        assert len({tuple(node) for node in inside[f].reshape(-1, 3)}) == n * n
    nbr = module.box(3)
    for f in range(6):
        across = nbr[:, f]
        assert (nbr[across, f ^ 1] == np.arange(27)).all()


def test_the_advection_right_hand_side_conserves_on_the_periodic_box() -> None:
    # integrated with the mass, the right-hand side of a periodic problem is
    # zero: what leaves an element through a face enters its neighbor
    module = _module("advection")
    data = module.inputs(elements=3)
    module.advection_rhs(**data)
    _nodes, weights = module.gll(module.ORDER)
    J = 1 / data["invJ"].numpy()
    rhs = data["rhs"].numpy()
    total = np.einsum("ekji,k,j,i->", J * rhs, weights, weights, weights)
    scale = np.einsum("ekji,k,j,i->", J * np.abs(rhs), weights, weights, weights)
    assert abs(total) <= 1e-13 * scale


def test_the_advection_demo_refuses_the_deeper_fusion_and_runs_every_split() -> None:
    result, _ = _invoke("advection", "python")
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout
    assert "inverse mass and all, to 1e-13 of the largest value: True" in out
    assert "M^-1 M is the identity: True" in out
    assert "the transpose of the face gather on these maps: True" in out
    assert (
        "derived: Schedule(weak_rhs, target='c').rewrite(weak_rhs.rhs, "
        "by=(inverse_mass_inward, lift_inward), keep=('D', 'L'))"
    ) in out
    assert (
        "the compiled derived rhs is volume and lift's, from the same fluxes, to "
        "1e-13 of the largest value: True"
    ) in out
    assert (
        "refused: fuse(advection_rhs.upwind.b, advection_rhs.volume.i) illegal: "
        "flux[e, f, a, b] = upwind_flux(...) (advection.py:"
    ) in out
    assert (
        "fuse(advection_rhs.upwind.f, advection_rhs.volume.k, shift=(0, 5)) runs "
        "every dependence"
    ) in out
    assert "flux kept in lambda" in out and "-> tested" in out
    # libParanumal's lift onto the face nodes races on an edge without its
    # barriers, and is legal once the updates are atomic
    # each update by its statement, shortened to what it writes into
    assert (
        "refused: tag({lift_on_faces.e: 'g.0', lift_on_faces.a: 'l.1', "
        "lift_on_faces.b: 'l.0'}) illegal: rhs[e, "
    ) in out
    assert " -= ... (advection.py:" in out
    assert "both update rhs[" in out and "atomic(lift_on_faces.rhs)" in out
    assert "accepted: atomic(lift_on_faces.rhs).tag(" in out
    for split in _module("advection").SPLITS:
        assert f"  {split}: " in out, split
    assert "all decided" in out and "refuted" not in out


def test_the_advection_launches_are_legal_and_build_on_opencl(plain_opencl) -> None:
    module = _module("advection")
    for split in module.SPLITS:
        for schedule in module.launches(split):
            on_device = schedule.retarget("opencl")
            assert on_device.buildable == (True, ""), (split, on_device.buildable)
            statuses = {fact.status.value for fact in on_device.facts()}
            assert statuses == {"decided"}, [
                (fact.statement, fact.status.value) for fact in on_device.facts()
            ]


# }}}


# {{{ travel


def test_the_travel_demo_decides_its_requirements_or_checks_them() -> None:
    _result, facts = _invoke("travel", "check")
    requirements = {
        (fact["owner"], fact["provenance"]["requirement"]): fact
        for fact in facts
        if fact["kind"] == "requirement"
    }
    assert set(requirements) == {
        ("permuted", "element"),
        ("checked", "element"),
        ("through", "layout"),
        ("flat", "layout"),
        ("flat", "element"),
    }
    # gather's requirement after number is number's postcondition, and the
    # rows read through a scan's offsets are the scan's.
    for key in (("permuted", "element"), ("through", "layout"), ("flat", "layout")):
        requirement = requirements[key]
        assert requirement["status"] == "decided"
        assert requirement["effective"] == "tested"
        restated, faithful = requirement["rests_on"]
        assert restated.startswith(f"postcondition-in-scope:travel.{key[0]}@")
        assert faithful.startswith("trace-faithful:travel.")
    preserved = requirements["checked", "element"]
    assert preserved["status"] == "decided"
    (stored, faithful) = preserved["rests_on"]
    assert stored.startswith("element-sort:travel.number_quiet@")
    assert faithful.startswith("trace-faithful:travel.number_quiet@")
    # The scan's table-driven writes do not establish a bound below nnz.
    assert requirements["flat", "element"]["status"] == "assumed"
    assert "checked" in requirements["flat", "element"]["provenance"]
    post = [
        fact
        for fact in facts
        if fact["kind"] == "postcondition"
        and fact["owner"] in ("number", "scan", "scan_flat")
    ]
    # decided from the term, and tested on the native runs all the same (#113)
    assert [fact["status"] for fact in post] == ["decided", "decided", "decided"]
    assert [fact["provenance"]["native"] for fact in post] == ["tested"] * 3


def test_the_travel_demo_decides_a_flat_access_where_the_scan_was_called() -> None:
    _result, facts = _invoke("travel", "check")
    (alone,) = [
        fact
        for fact in facts
        if fact["owner"] == "weigh"
        and fact["kind"] == "in-bounds"
        and fact["statement"].startswith("val[off[r] + j]")
    ]
    assert alone["status"] == "assumed"
    (scoped,) = [
        fact
        for fact in facts
        if fact["owner"] == "flat" and fact["kind"] == "in-bounds"
    ]
    assert scoped["status"] == "decided"
    assert scoped["decided_by"] == "isl"
    # Under the scan's postcondition, which is tested, and the element type of
    # off, which the program checks: that is the assumption it is decided under.
    (element,) = [
        fact
        for fact in facts
        if fact["owner"] == "flat"
        and fact["kind"] == "requirement"
        and fact["provenance"]["requirement"] == "element"
    ]
    from lanky.ledger import Status

    assert scoped["provenance"]["passed_runtime_checks"] == [element["id"]]
    assert element["id"] in scoped["rests_on"]
    if hasattr(Status, "CHECKED"):
        assert scoped["under"] == []
        assert scoped["effective"] == "tested"
    else:
        assert scoped["under"] == [element["id"]]


def test_the_travel_demo_prints_the_permutation_without_a_second_scan() -> None:
    result, _ = _invoke("travel", "python")
    assert "checked when it runs" in result.stdout
    assert "void checked(" in result.stdout
    assert "gather_perm_ok" not in result.stdout


# }}}


# {{{ calls.py


def test_the_calls_demo_owes_what_each_call_owes_and_compiles_its_rules() -> None:
    """A row in bounds, a gather by type, the postcondition after each call."""
    _result, facts = _invoke("calls", "check")
    statements = {fact["statement"]: fact for fact in facts}
    row = next(s for s in statements if s.startswith("A[i], the row passed to dot"))
    assert statements[row]["status"] == "decided"
    gathers = [s for s in statements if s.startswith("the cells X[cell[c]] picks")]
    assert [statements[s]["decided_by"] for s in gathers] == ["type"]
    restated = [f for f in facts if f["kind"] == "postcondition-in-scope"]
    assert [(f["owner"], f["decided_by"]) for f in restated] == [
        ("mass_matrices", "call")
    ]
    result, facts = _invoke("calls", "run")
    assert "integrate: takes the function f" in result.stdout
    owners = {f["owner"] for f in facts if f["kind"] == "agreement"}
    assert owners == {"dot", "matvec", "csr", "element_mass", "mass_matrices"}


# }}}


# {{{ assembly


def test_the_assembly_demo_names_the_node_two_cells_share() -> None:
    result, _ = _invoke("assembly", "python")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (
        "PyOP2's two triangles: the cells' matrices sum to expected_matrix: True"
    ) in result.stdout
    assert "and y is that matrix times u: True" in result.stdout
    assert "y is the closed form: True" in result.stdout
    assert "W3 and FE0 are the rule to 3.3e-16: True" in result.stdout
    assert (
        "mass_ffc's postcondition, its matrix |J| (1 + delta_jk) / 24 to the "
        "approx tolerance -> tested"
    ) in result.stdout
    scatter = where(_module("assembly").mass_action, "y[cell[c, a]] += reduce_sum(")
    assert (
        "IllegalCast: tag({mass_action.c.outer: 'g.0', mass_action.c.inner: "
        f"'l.0'}}) illegal: y[cell[c, a]] += reduce_sum(...) ({scatter}) at c=0, "
        "a=2 and at c=1, a=1 both "
        "update y[3] on example_inputs() (nc=2, nv=4), where cell[0, 2] = 3 and "
        "cell[1, 1] = 3"
    ) in result.stdout
    accepted = result.stdout.split("accepted: ")[1]
    assert "atomic updates of mass_action.y run at the same time after tag(" in (
        accepted
    )
    assert "atomic(mass_action.y) renames" not in accepted
    assert "-> tested" in result.stdout


def test_the_assembly_owes_its_sum_and_not_distinct_writes_of_y() -> None:
    _result, facts = _invoke("assembly", "check")
    disjoint = {
        (fact["owner"], fact["provenance"]["array"])
        for fact in facts
        if fact["kind"] == "disjoint-writes"
    }
    assert disjoint == {("mass_ffc", "A"), ("mass_action", "Ae")}
    (update,) = [
        fact
        for fact in facts
        # the kernel's own; the reassociation a schedule records has no op
        if fact["kind"] == "exactness"
        and fact["provenance"].get("op") == "update"
        and fact["owner"] == "mass_action"
        and "over c, a" in fact["statement"]
    ]
    assert update["statement"] == (
        "the accumulation into y[cell[c, a]] over c, a is approx"
    )
    assert (update["status"], update["decided_by"]) == ("decided", "type")


def test_the_element_mass_is_mass_ffcs_postcondition_by_element_mass() -> None:
    """``|J| (1 + delta_jk) / 24`` from FFC's 15-digit tables, by element_mass (#342).

    Tested on the runs at the approx tolerance; with Mathlib, proved over the
    reals by element_mass from what the kernel stores, where FE0 and W3 are
    the rule's tables, a condition tested at their digits.
    """
    _result, facts = _invoke("assembly", "check")
    owned = [fact for fact in facts if fact["owner"] == "mass_ffc"]
    (post,) = [fact for fact in owned if fact["kind"] == "postcondition"]
    assert post["statement"].startswith(
        "(A[0, 0] == abs((x[1, 0] - x[0, 0])*(x[2, 1] - x[0, 1]) - (x[2, 0] - "
        "x[0, 0])*(x[1, 1] - x[0, 1])) / 12 and "
    )
    assert post["statement"].endswith(") / 24), by element_mass")
    assert (post["status"], post["decided_by"]) in (
        ("tested", "native"),
        ("proved", "lean"),
    )
    (stored,) = [fact for fact in owned if fact["kind"] == "single-assignment"]
    (faithful,) = [fact for fact in owned if fact["kind"] == "trace-faithful"]
    (tabulated,) = [fact for fact in owned if fact["kind"] == "rewrite-condition"]
    assert tabulated["statement"].startswith("(FE0[0, 0] == 2/3 and FE0[0, 1] == 1/6")
    assert tabulated["statement"].endswith(
        "which element_mass needs, at the tables' digits"
    )
    assert tabulated["status"] == "tested", tabulated
    (theorem,) = [
        fact
        for fact in facts
        if fact["owner"] == "element_mass" and fact["kind"] == "claim"
    ]
    assert set(post["rests_on"]) >= {
        stored["id"],
        faithful["id"],
        tabulated["id"],
        theorem["id"],
    }
    # cited, so no row says element_mass gives mass_ffc nothing
    assert not [fact for fact in owned if "which mass_ffc cites" in fact["statement"]]


def test_the_assembly_calls_mass_ffc_per_cell_and_has_its_element_mass() -> None:
    """The D3 form: the element kernel inlined per cell, its postcondition carried."""
    _result, facts = _invoke("assembly", "check")
    owned = [fact for fact in facts if fact["owner"] == "mass_action"]
    (after,) = [
        fact for fact in owned if fact["statement"].startswith("after each call")
    ]
    assert "mass_ffc(coords[cell[c]], Ae[c])" in after["statement"]
    assert "Ae[c, 0, 0] == abs((coords[cell[c, 1], 0] - " in after["statement"]
    assert after["statement"].endswith(", to the approx tolerance")
    assert after["status"] == "decided"
    # every read of the corners through the cell map is decided, none assumed
    corners = [fact for fact in owned if fact["statement"].startswith("coords[")]
    assert len(corners) == 6
    assert {fact["status"] for fact in corners} == {"decided"}
    # nothing is assumed but the schedule's assumption, nc a multiple of four
    assumed = [fact for fact in facts if fact["status"] == "assumed"]
    assert [fact["kind"] for fact in assumed] in ([], ["assumption"])


def test_the_assembly_schedules_facts_are_at_the_lines_of_its_steps() -> None:
    """Each at the step that made it, and not in mass_ffc (#259).

    mass_action's first statement is the one of mass_ffc it calls, and the
    facts of a schedule of it were placed there, inside the element kernel.
    """
    _result, facts = _invoke("assembly", "check")
    lines = _path("assembly").read_text(encoding="utf-8").splitlines()

    def line_of(step: str) -> str:
        (found,) = [k for k, line in enumerate(lines, 1) if line.strip() == step]
        return f"assembly.py:{found}"

    placed = {
        fact["statement"]: fact["where"]
        for fact in facts
        if fact["owner"] == "mass_action"
        and fact["kind"] in ("assumption", "bijective")
    }
    assert placed == {
        "mass_action.nc % 4 == 0, which mass_action is scheduled assuming": (
            line_of(".assume(mass_action.nc % 4 == 0)")
        ),
        "split(mass_action.c, 4) renames the instances of mass_action one for "
        "one": line_of(".split(mass_action.c, 4)"),
        "tag(mass_action.c.inner, 'ilp') renames the instances of mass_action "
        "one for one": (line_of('.tag(mass_action.c.inner, "ilp")')),
    }


def test_the_assembly_theorems_are_in_its_ledger() -> None:
    """The rule, the element's mass and the scatter's total: proved with Mathlib."""
    _result, facts = _invoke("assembly", "check")
    claims = {
        fact["owner"]: fact["status"] for fact in facts if fact["kind"] == "claim"
    }
    assert set(claims) == {"exact_to_degree_two", "element_mass", "conservation"}
    assert set(claims.values()) <= {"tested", "decided", "proved"}


# }}}


# {{{ l2p


def test_the_l2p_demo_applies_its_theorem_to_what_reconstruct_stores() -> None:
    """The postcondition decided from the stores, and the theorem applied to it."""
    _result, facts = _invoke("l2p", "check")
    owned = {(fact["owner"], fact["kind"]): fact for fact in facts}
    post = owned[("reconstruct", "postcondition")]
    assert (post["status"], post["decided_by"]) == ("decided", "isl")
    applied = [fact for fact in facts if fact["kind"] == "by-theorem"]
    assert [(fact["owner"], fact["decided_by"]) for fact in applied] == [
        ("reconstruct", "claim")
    ]
    assert applied[0]["statement"].startswith(
        "by on_every_triangle, for every D with pde and stored: "
    )
    assert owned[("reconstruct", "single-assignment")]["status"] == "decided"
    # the table the theorem's hypothesis is about holds sumpy's coefficients
    # in sumpy's storage order, decided from what unpack stores
    stored = owned[("unpack", "postcondition")]
    assert (stored["status"], stored["decided_by"]) == ("decided", "isl")
    assert "C[i, a, b] == coeffs[i, 2*(a + b) - 1 + a]" in stored["statement"]
    # sumpy's storage index is one for one onto its 2P + 1 addresses
    layout = [fact for fact in facts if fact["owner"] == "storage_index"]
    assert len(layout) == 3
    assert {(fact["status"], fact["decided_by"]) for fact in layout} == {
        ("decided", "isl")
    }
    # what each call reads, the call before it stored
    defined = [
        fact["statement"]
        for fact in facts
        if fact["owner"] == "l2p" and fact["kind"] == "definedness"
    ]
    assert defined == [
        "every cell of C that reconstruct reads, unpack stored before it",
        "every cell of R that evaluate reads, reconstruct stored before it",
        # and that no read of the two arrays the program makes sees the zeros
        # it makes them with, which every schedule of it runs without, and
        # each window rests on (#290)
        "every cell of l2p.C that l2p reads, l2p.unpack has stored by the time "
        "it is read, so l2p runs without the zeros l2p.C is made with",
        "every cell of l2p.R that l2p reads, l2p.reconstruct has stored by the "
        "time it is read, so l2p runs without the zeros l2p.R is made with",
    ]


def test_the_l2p_demo_agrees_with_sumpys_own_kernel() -> None:
    """The row the recording of sumpy's E2PFromSingleBox gives, tested."""
    _result, facts = _invoke("l2p", "check")
    (row,) = [fact for fact in facts if fact["kind"] == "upstream"]
    assert (row["status"], row["decided_by"], row["owner"]) == (
        "tested",
        "upstream",
        "l2p",
    )
    # round-off, far inside the class's allowance: the row states its own (#278)
    assert row["statement"] == (
        "the native run of l2p agrees with sumpy_l2p in pot within 1e-14 of the "
        "largest value, on its example inputs"
    )
    assert row["provenance"]["uncompared"] == []
    assert row["provenance"]["inputs"] == "example_inputs() of l2p.py"
    detail = row["provenance"]["outputs"]["pot"]
    assert detail["agree"] and detail["exactness"] == "approx"
    assert detail["within"] == 1e-14
    assert detail["tolerance"] == 1e-14 * detail["largest"], detail
    assert detail["difference"] <= detail["tolerance"], detail


def test_the_l2p_demo_refuses_the_interchange_and_fuses_box_by_box() -> None:
    result, _ = _invoke("l2p", "python")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "largest error against the charges' potential: " in result.stdout
    refusal = result.stdout.split("refused: ")[1].splitlines()[0]
    # the copy and the recurrence, each by its text and line
    reconstruct = _module("l2p").reconstruct
    copy = where(reconstruct, "R[box, a, b] = C[box, a, b]")
    recurrence = where(reconstruct, "R[box, a, b] = -R[box, a - 2, b + 2]")
    assert refusal.startswith(
        "interchange(reconstruct.b, reconstruct.a) illegal: R[box, a, b] = "
        f"C[box, a, b] ({copy}) at box="
    )
    assert " writes R[" in refusal
    assert (
        f" read by R[box, a, b] = -R[box, a - 2, b + 2] ({recurrence}) at box="
    ) in refusal
    module = _module("l2p")
    steps = [fact.statement for fact in module.fused.facts()]
    fusion = "fuse(l2p.unpack.box, l2p.reconstruct.box, l2p.evaluate.box)"
    assert steps[2:] == [
        f"{fusion} renames the instances of l2p one for one",
        f"the order after {fusion} runs every dependence of l2p forward",
    ]
    # made without the zeros of C and R, which no read sees (#290)
    assert [fact.kind for fact in module.fused.facts()[:2]] == ["definedness"] * 2
    assert {fact.status.value for fact in module.fused.facts()} == {"decided"}
    assert "pot: difference 0 within" in result.stdout
    # sumpy's own GPU schedule, each box a work group, with the file's names:
    # the tag's two facts, the fusions' being fused's, above
    device = result.stdout.split("on a GPU, each box a work group, as sumpy's: ")[1]
    assert device.splitlines()[1:] == [
        "  decided  isl  on_groups(l2p.unpack.box) renames the instances of l2p "
        "one for one",
        "  decided  isl  the order after on_groups(l2p.unpack.box) runs every "
        "dependence of l2p forward, within one work item",
    ]


def test_the_l2p_demo_keeps_one_triangle_per_box_and_refuses_one_row() -> None:
    # One box's triangle of R, over a domain (#244), stored by a copy and by
    # the recurrence that reads it (#213): the window is found along the
    # fused order, and one row of it is refused with the read it would break.
    module = _module("l2p")
    windows = module.contracted.windows
    assert {name: repr(window.placement) for name, window in windows.items()} == {
        "R": "lambda box, a, b: (a, b)",
        "C": "lambda box, a, b: (a, b)",
    }
    assert windows["R"].extents == (11, 11) and windows["C"].extents == (2, 11)
    added = module.contracted.facts()[len(module.fused.facts()) :]
    assert [(fact.kind, fact.status.value) for fact in added] == [
        ("no-clobber", "decided"),
    ] * 2
    assert added[0].statement == (
        "no read of l2p.R sees its slot overwritten after contract(l2p.R, lambda "
        "box, a, b: (a, b)): l2p.R kept in 121 cells, R[box, a, b] in slot (a, b)"
    )
    # each window rests on the fact the schedule was made with: no read of
    # the array sees the zeros it is made with, which a window does not keep
    # (#290)
    made = {fact.provenance["array"]: fact for fact in module.fused.facts()[:2]}
    assert [fact.rests_on for fact in added] == [
        (made["R"].id,),
        (made["C"].id,),
    ]
    result, _ = _invoke("l2p", "python")
    assert result.returncode == 0, result.stdout + result.stderr
    recurrence = where(module.reconstruct, "R[box, a, b] = -R[box, a - 2, b + 2]")
    assert (
        "refused: contract(l2p.R, lambda box, a, b: b) illegal: R[box, a, b] = "
        f"-R[box, a - 2, b + 2] ({recurrence}) at box=0, a=9, b=0 reads "
        "R[0, 7, 2], which the same statement at box=0, a=7, b=2 stored in slot "
        "2, after the same statement at box=0, a=8, b=2 stored R[0, 8, 2] there "
        "(at nb=1, isl's choice); contract(l2p.R) finds the smallest window that "
        "keeps every read, lambda box, a, b: (a, b)\n"
    ) in result.stdout
    assert (
        "on a device, each box a work group keeping its windows: "
        "on_groups(l2p.unpack.box): 2 facts, all decided by isl\n"
    ) in result.stdout


# {{{ the QBX layer potential


def test_the_qbx_demo_states_the_fact_sumpy_silences_for_both_layers() -> None:
    # sumpy silences loopy's write_race(write_lpot*) on its LayerPotential;
    # the fact in its place is that each target's cell is written once.
    _result, facts = _invoke("layer_potential", "check")
    for owner in ("single_layer", "double_layer"):
        (writes,) = [
            fact
            for fact in facts
            if fact["owner"] == owner and fact["kind"] == "disjoint-writes"
        ]
        kernel = getattr(_module("layer_potential"), owner)
        summed = said(kernel, "out[t] = SCALE * reduce_sum(...)", "out[t] =")
        assert writes["statement"] == (
            f"distinct instances of {summed} write distinct cells of out"
        )
        assert writes["status"] in ("decided", "proved"), writes
        assert writes["decided_by"] in ("isl", "lean"), writes


def test_the_qbx_demo_agrees_with_what_sumpy_returned_at_the_pinned_commit() -> None:
    _result, facts = _invoke("layer_potential", "check")
    rows = {fact["owner"]: fact for fact in facts if fact["kind"] == "upstream"}
    assert set(rows) == {"single_layer", "double_layer"}
    for owner, row in rows.items():
        assert (row["status"], row["decided_by"]) == ("tested", "upstream"), row
        # round-off of two orders of summation and two arithmetics, real and
        # complex, far inside the class's allowance: the row states its own
        assert row["statement"] == (
            f"the native run of {owner} agrees with sumpy_{owner} in out within "
            "1e-12 of the largest value, on its example inputs"
        )
        assert row["provenance"]["uncompared"] == []
        detail = row["provenance"]["outputs"]["out"]
        assert detail["agree"] and detail["exactness"] == "approx", detail
        assert detail["within"] == 1e-12
        assert detail["tolerance"] == 1e-12 * detail["largest"], detail
        assert detail["difference"] <= detail["tolerance"], detail
    # the recording is of the sumpy the docstring cites, on loopy main
    module = _module("layer_potential")
    recorded = json.loads(module.RECORDED.read_text(encoding="utf-8"))
    assert recorded["sumpy"] == "13a48a0260eec8cf7ac67f1faca701205d9096ae"
    assert recorded["sumpy"] in module.__doc__
    assert recorded["versions"]["loopy"].startswith("24a2da6")
    size = module.example_inputs()["single_layer"]["z"].numpy().size
    assert len(recorded["single_layer"]) == len(recorded["double_layer"]) == size


def test_the_qbx_demo_measures_pytentials_identity_and_the_jumps() -> None:
    _result, facts = _invoke("layer_potential", "check")
    rows = {fact["owner"]: fact for fact in facts if fact["kind"] == "tested"}
    assert set(rows) == {"green_identity", "jump_S", "jump_D"}
    for fact in rows.values():
        assert (fact["status"], fact["decided_by"]) == ("tested", "run"), fact
        order = float(fact["provenance"]["measured"].rsplit("order ", 1)[1])
        # pytential's test asks for the QBX order less 1.6
        assert order > 5 - 1.6, fact


def test_the_line_taylor_theorem_is_in_the_qbx_ledger_and_not_refuted() -> None:
    _result, facts = _invoke("layer_potential", "check")
    statuses = {
        fact["status"] for fact in facts if fact["owner"] == "line_taylor"
    }
    assert statuses and "refuted" not in statuses
    # without Mathlib the tester draws no table over Nat, and says so
    assert statuses <= {"assumed", "tested", "proved"}


def test_the_qbx_ledger_says_single_layer_adds_line_taylors_terms() -> None:
    """The theorem and the kernel in one row: its terms are line_taylor's a(n) (#252).

    The kernel says the math as written, ``coefficient(-beta / alpha, k)``, so
    the theorem applies to it directly, with no identity between them.
    """
    _result, facts = _invoke("layer_potential", "check")
    (row,) = [
        fact
        for fact in facts
        if fact["kind"] == "by-theorem" and fact["owner"] == "single_layer"
    ]
    # line_taylor holds under away_from_zero, which the row names in place of
    # the condition's nonzero
    assert row["statement"] == (
        "single_layer adds line_taylor's a(n) for n in 1..5, under away_from_zero, "
        "for every a with first_term and ode, read over the complex numbers"
    )
    assert row["status"] in ("decided", "proved"), row
    assert row["decided_by"] in ("claim", "lean"), row
    provenance = row["provenance"]
    assert provenance["bindings"] == "alpha = c[t] - y[s], beta = z[t] - c[t]"
    assert provenance["orders"] == [1, 2, 3, 4, 5]
    assert provenance["identities"] == []
    module = _module("layer_potential")
    assert module.line_taylor.fact_id in row["rests_on"]
    # where the statement is that adds them
    line = int(row["where"].rsplit(":", 1)[1])
    source = _path("layer_potential").read_text(encoding="utf-8").splitlines()
    assert source[line - 1].strip() == "out[t] = SCALE * reduce_sum("
    assert "single(c[t] - y[s], z[t] - c[t])" in source[line]


def test_the_qbx_ledger_says_double_layer_adds_reciprocal_taylors_terms() -> None:
    """The double layer's series tied to a claim (#281): its terms are b(n), from 0.

    ``double`` adds ``(-beta / alpha) ** k`` for ``k`` from 0 to 5, the
    coefficients of ``alpha / (alpha + tau * beta)``, which
    ``reciprocal_taylor`` proves for every order by its written proof.
    """
    _result, facts = _invoke("layer_potential", "check")
    (row,) = [
        fact
        for fact in facts
        if fact["kind"] == "by-theorem" and fact["owner"] == "double_layer"
    ]
    # reciprocal_taylor holds under away_from_zero, which the row names in place
    # of the condition's nonzero
    assert row["statement"] == (
        "double_layer adds reciprocal_taylor's b(n) for n in 0..5, under "
        "away_from_zero, for every b with first_term and ode, read over the "
        "complex numbers"
    )
    assert row["status"] in ("decided", "proved"), row
    provenance = row["provenance"]
    assert provenance["bindings"] == "alpha = c[t] - y[s], beta = z[t] - c[t]"
    assert provenance["orders"] == [0, 1, 2, 3, 4, 5]
    module = _module("layer_potential")
    assert module.reciprocal_taylor.fact_id in row["rests_on"]
    (theorem,) = [
        fact
        for fact in facts
        if fact["owner"] == "reciprocal_taylor" and fact["kind"] == "claim"
    ]
    # the property tester draws no table over Nat, and Lean proves it with Mathlib
    assert theorem["status"] in ("assumed", "proved"), theorem


def test_the_qbx_ledger_has_sumpys_arithmetic_as_math_steps() -> None:
    """``as_sumpy_computes``: the conjugate form and the log of the modulus, each a row.

    Each step is exact over the complex numbers wherever ``c[t] - y[s] != 0``
    (proved by Lean with Mathlib, tested on drawn inputs without it), the
    condition is tested on the example inputs, the class is approx, and the
    compiled run agrees with the native one on the example inputs, with a
    note where the float range moved.
    """
    _result, facts = _invoke("layer_potential", "check")
    single = [fact for fact in facts if fact["owner"] == "single_layer"]
    steps = [fact for fact in single if fact["kind"] == "rewrite"]
    assert [fact["statement"] for fact in steps] == [
        "rewrite(out, by=conjugate_form): over the complex numbers, what out "
        "stores is unchanged wherever c[t] - y[s] != 0: -(z[t] - c[t]) / (c[t] - "
        "y[s]) becomes its conjugate form, in 5 places",
        "rewrite(out, by=log_of_the_modulus): over the complex numbers, what out "
        "stores is unchanged wherever c[t] - y[s] != 0: log(abs(c[t] - y[s])) "
        "becomes log(real((c[t] - y[s])*conj(c[t] - y[s]))) / 2, in 1 place",
    ]
    for fact in steps:
        assert fact["status"] in ("tested", "proved"), fact
    (condition,) = [fact for fact in single if fact["kind"] == "rewrite-condition"]
    assert condition["statement"] == (
        "c[t] - y[s] != 0 for every t and every s, which conjugate_form and "
        "log_of_the_modulus need, on the example inputs"
    )
    assert (condition["status"], condition["decided_by"]) == ("tested", "run")
    compared = [fact for fact in single if fact["kind"] == "rewrite-compared"]
    assert compared and all(fact["status"] == "tested" for fact in compared)
    assert compared[0]["statement"].startswith(
        "the compiled as_sumpy_computes agrees with the native single_layer in out "
        "at approx"
    )
    assert "note: with the inputs scaled by 1e-170" in compared[0]["statement"]


def test_the_kernels_series_is_the_theorems() -> None:
    # The kernels add coefficient(-beta / alpha, k), the theorem's own closed
    # form, and the series is log|alpha + beta| to the order's truncation.
    module = _module("layer_potential")
    rng = np.random.default_rng(5)
    for alpha, beta in zip(
        rng.normal(size=20) + 1j * rng.normal(size=20),
        0.3 * (rng.normal(size=20) + 1j * rng.normal(size=20)),
        strict=True,
    ):
        closed = sum(
            module.coefficient(-beta / alpha, k) for k in range(1, module.ORDER + 1)
        )
        series = module.single(alpha, beta)
        assert abs(series - (np.log(abs(alpha)) + closed.real)) <= 1e-14
        truncation = abs(beta / alpha) ** (module.ORDER + 1) / (1 - abs(beta / alpha))
        if abs(beta / alpha) < 0.5:
            assert abs(series - np.log(abs(alpha + beta))) <= truncation


def test_sumpys_tile_is_legal_and_c_cannot_build_its_axes() -> None:
    module = _module("layer_potential")
    tile = module.sumpy_tile("c")
    casts = [
        fact
        for fact in tile.facts()
        if fact.kind != "buildable" and not fact.id.startswith("math:")
    ]
    assert len(casts) == 8
    assert all(fact.status.value == "decided" for fact in casts)
    buildable, reason = tile.buildable
    assert not buildable
    assert reason.startswith(
        "the loops single_layer.t.outer on g.0 and single_layer.t.inner on l.0 are "
        "on hardware axes, and the C target has none"
    )


def test_the_qbx_demo_prints_the_tile_the_fact_and_the_rows() -> None:
    result, _ = _invoke("layer_potential", "python")
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout
    assert (
        "decided  isl  prioritize(single_layer.s.outer, single_layer.t.inner) "
        "renames the instances of single_layer one for one"
    ) in out
    summed = said(
        _module("layer_potential").single_layer,
        "out[t] = SCALE * reduce_sum(...)",
        "out[t] =",
    )
    assert (
        f"decided  isl  distinct instances of {summed} write distinct cells of out"
    ) in out
    # the tile is shown as sumpy writes it, without the target its casts were
    # decided on, which cannot build its hardware axes
    assert (
        "sumpy's tile, get_optimized_kernel(is_cpu=True): "
        "split(single_layer.t, 16).tag({single_layer.t.outer: 'g.0', "
        "single_layer.t.inner: 'l.0'}).split(single_layer.s, 256)"
        ".prioritize(single_layer.s.outer, single_layer.t.inner)"
    ) in out
    lines = [line for line in out.splitlines() if "sumpy's own kernel" in line]
    assert [line.split(":")[0].strip() for line in lines] == [
        "single_layer",
        "double_layer",
    ]
    for line in lines:
        assert line.endswith(", within 1e-12 of the largest value -> tested"), line
    assert (
        "  single_layer adds line_taylor's a(n) for n in 1..5, under away_from_zero, "
        "for every a with first_term and ode, read over the complex numbers -> decided"
    ) in out.splitlines()
    assert (
        "  double_layer adds reciprocal_taylor's b(n) for n in 0..5, under "
        "away_from_zero, for every b with first_term and ode, read over the complex "
        "numbers -> decided"
    ) in out.splitlines()
    assert (
        "as sumpy computes it: rewrite(single_layer.out, by=(conjugate_form, "
        "log_of_the_modulus))"
    ) in out.splitlines()
    for name in ("green_identity", "jump_S", "jump_D"):
        (line,) = [line for line in out.splitlines() if line.strip().startswith(name)]
        assert line.endswith("-> tested"), line


# }}}
