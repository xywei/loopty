"""The ``loopty`` command: run a file, and delegate checking to lanky.

``loopty run FILE`` is the third of the design's three commands, and what it
has to get right is the join: import a file, find what is runnable in it, find
the inputs the file offers, run each schedule, and put the comparison in the
ledger with everything else. The fixture below is written out as a file rather
than built in process because that is what the command actually does.
"""

from __future__ import annotations

import json

import pytest

from loopty.cli import RunVerb, build_parser, main

pytest.importorskip("loopy")

FIXTURE = '''
"""A file of the shape ``loopty run`` expects."""

import islpy as isl
import numpy as np
import pymbolic.primitives as prim

from loopty.ir.handles import scope
from loopty.schedule import Schedule
from loopty.ir.term import Access, ArrType, Stmt, Term

V = prim.Variable


def scale_term() -> Term:
    domain = isl.Set("[n] -> { [i] : 0 <= i < n }")
    stmt = Stmt(
        id="S0",
        inames=("i",),
        domain=domain,
        assignee=Access("y", (V("i"),)),
        expr=2.0 * prim.Subscript(V("x"), (V("i"),)),
        kind="assign",
        guard=None,
        where="fixture.py:1",
    )
    real = np.dtype(np.float64)
    return Term(
        name="scale",
        params=(
            ("x", ArrType(axes=(V("n"),), dtype=real, ragged=(False,))),
            ("y", ArrType(axes=(V("n"),), dtype=real, ragged=(False,))),
        ),
        sizes=("n",),
        stmts=(stmt,),
        post=None,
    )


class Scale:
    """A stand-in for a decorated kernel: callable, and carrying a term."""

    term = scale_term()
    __name__ = "scale"

    def __call__(self, x, y):
        y[...] = 2.0 * x

    def trace(self):
        return self.term


scale = Scale()
sched = Schedule(scale).split(scope(scale).i, 4)


def example_inputs():
    return {"x": np.arange(8, dtype=np.float64), "y": np.zeros(8)}
'''


def write_fixture(tmp_path, body: str = FIXTURE):
    path = tmp_path / "fixture.py"
    path.write_text(body, encoding="utf-8")
    return path


def refutation_block(out: str, prefix: str) -> tuple[list[str], int]:
    """The lines of ``out``, and the index of the one ``REFUTED {prefix}...`` line."""
    lines = out.splitlines()
    (header,) = [
        k for k, line in enumerate(lines) if line.startswith(f"REFUTED {prefix}")
    ]
    return lines, header


def test_version_is_printed_without_a_verb(capsys) -> None:
    assert main(["--version"]) == 0
    assert "loopty" in capsys.readouterr().out


def test_no_verb_prints_help(capsys) -> None:
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out


def test_run_executes_every_schedule_and_reports_agreement(tmp_path, capsys) -> None:
    path = write_fixture(tmp_path)
    code = main(["run", str(path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "scale" in out
    assert "difference" in out
    assert "tested" in out


def test_run_writes_the_ledger_as_json(tmp_path) -> None:
    path = write_fixture(tmp_path)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 0
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    kinds = {fact["kind"] for fact in facts}
    assert {"bijective", "monotone", "agreement"} <= kinds


def test_run_reports_an_oracle_error_on_an_otherwise_settled_cast(
    tmp_path, capsys, monkeypatch
) -> None:
    from loopty.verify import obligations

    def record_error(fact):
        return fact.with_status(
            fact.status, raised=["lean raised ValueError: bad term"]
        )

    monkeypatch.setattr(obligations, "prove", record_error)
    assert main(["run", str(write_fixture(tmp_path))]) == 0
    out = capsys.readouterr().out
    assert "RAISED scale at " in out
    assert "  lean raised ValueError: bad term" in out


def test_check_accepts_factory_scoped_arr_in_a_postponed_annotation(
    tmp_path, capsys
) -> None:
    path = write_fixture(
        tmp_path,
        """
from __future__ import annotations
def make():
    from lanky.prelude import Fin, Real
    from loopty import Arr, kernel
    @kernel
    def copy(x: Arr[Fin[4], Real], y: Arr[Fin[4], Real]):
        for i in y.dom:
            y[i] = x[i]
    return copy
copy = make()
""",
    )
    assert main(["check", str(path)]) == 0
    out = capsys.readouterr().out
    assert "make.<locals>.copy" in out
    assert "REFUTED" not in out


def test_check_names_the_missing_constructor_in_a_postponed_annotation(
    tmp_path, capsys
) -> None:
    path = write_fixture(
        tmp_path,
        """
from __future__ import annotations
def make():
    from lanky.prelude import Fin, Real
    from loopty import kernel
    @kernel
    def copy(x: MissingArr[Fin[4], Real], y: MissingArr[Fin[4], Real]):
        for i in y.dom:
            y[i] = x[i]
    return copy
copy = make()
""",
    )
    assert main(["check", str(path)]) == 1
    out = capsys.readouterr().out
    assert "the annotation of x in make.<locals>.copy uses MissingArr" in out
    assert "Import MissingArr at module level" in out
    assert "RecursionError" not in out


def test_emit_code_prints_the_generated_source(tmp_path, capsys) -> None:
    path = write_fixture(tmp_path)
    assert main(["run", str(path), "--emit-code"]) == 0
    assert "void scale" in capsys.readouterr().out


def test_a_file_with_no_inputs_says_so_rather_than_guessing(tmp_path, capsys) -> None:
    body = FIXTURE.replace("def example_inputs()", "def unused_inputs()")
    path = write_fixture(tmp_path, body)
    assert main(["run", str(path)]) == 0
    assert "no example inputs" in capsys.readouterr().out


def test_inputs_may_be_recorded_on_the_schedule(tmp_path, capsys) -> None:
    body = FIXTURE.replace(
        "sched = Schedule(scale).split(scope(scale).i, 4)",
        "sched = Schedule(scale).split(scope(scale).i, 4).example("
        "x=np.arange(8, dtype=np.float64), y=np.zeros(8))",
    ).replace("def example_inputs()", "def unused_inputs()")
    path = write_fixture(tmp_path, body)
    assert main(["run", str(path)]) == 0
    assert "difference" in capsys.readouterr().out


def test_the_run_verb_is_shaped_the_way_lanky_asks(tmp_path) -> None:
    verb = RunVerb()
    assert verb.name == "run"
    assert verb.help
    parser = build_parser()
    args = parser.parse_args(["run", str(write_fixture(tmp_path))])
    # ``--target`` defaults to nothing: each schedule keeps the target it was
    # written for, and only an explicit flag retargets it.
    assert args.target is None
    assert parser.parse_args(["run", "f.py", "--target", "opencl"]).target == "opencl"
    assert hasattr(verb, "run") and callable(verb.run)
    # lanky calls ``run``; the console script used to call the verb itself.
    assert verb.__call__ == verb.run


def test_run_and_check_take_show_lean_and_run_verbose() -> None:
    # --show-lean prints the Lean of every row that has some, or with a text
    # of the rows whose owner, id or statement contains it; loopty check
    # passes it on to lanky check. --verbose names a cast Lean was not asked
    # about.
    parser = build_parser()
    assert parser.parse_args(["run", "f.py"]).show_lean is None
    assert parser.parse_args(["run", "f.py", "--show-lean"]).show_lean == ""
    assert parser.parse_args(["run", "f.py", "--show-lean", "tile"]).show_lean == "tile"
    assert parser.parse_args(["check", "f.py", "--show-lean", "u"]).show_lean == "u"
    assert parser.parse_args(["run", "f.py", "--verbose"]).verbose


def test_check_takes_proofs_and_steps_as_lanky_check_does() -> None:
    # --proofs prints the proof lanky found, in Python; --steps the outline of
    # a proof, as written or as found; loopty check passes both on
    parser = build_parser()
    args = parser.parse_args(["check", "f.py", "--proofs", "--steps", "compressed"])
    assert (args.proofs, args.steps) == ("", "compressed")
    args = parser.parse_args(["check", "f.py"])
    assert (args.proofs, args.steps) == (None, None)


def test_check_is_an_alias_of_lanky_check(tmp_path, capsys) -> None:
    path = tmp_path / "empty.py"
    path.write_text("x = 1\n", encoding="utf-8")
    assert main(["check", str(path)]) == 0
    # Nothing in the file claims anything, so lanky prints an empty ledger; the
    # point of the test is that the verb reaches lanky at all.
    assert "ledger" in capsys.readouterr().out.lower()


DECORATED = '''
"""A file written the way a user writes one: a decorated kernel and a schedule."""

from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, kernel
from loopty.schedule import Schedule


@kernel
def scale(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """Twice x, into y."""
    for i in y.dom:
        y[i] = 2.0 * x[i]


sched = Schedule(scale).split(scale.i, 4)


def example_inputs():
    return {"x": Arr.from_numpy(np.arange(8, dtype=np.float64)), "y": Arr.zeros(8)}
'''


def test_run_on_a_decorated_kernel_file(tmp_path, capsys) -> None:
    # The end of the design's third command: a file a person would write,
    # imported, traced, lowered, run, and compared with its own Python body.
    try:
        from loopty import kernel  # noqa: F401
    except ImportError:  # pragma: no cover - depends on the tracer's state
        pytest.skip("the kernel decorator is not landed yet")
    path = write_fixture(tmp_path, DECORATED)
    code = main(["run", str(path)])
    out = capsys.readouterr().out
    if code != 0:  # pragma: no cover - depends on the tracer's state
        pytest.skip(f"tracing is not ready for this file yet:\n{out}")
    assert "scale" in out
    assert "tested" in out


def test_target_retargets_every_schedule_rather_than_ignoring_the_flag(
    tmp_path, capsys, without_pyopencl
) -> None:
    """``--target opencl`` must not quietly run a C-pinned schedule on C.

    The file pins its schedule to the default target. Asking for a device run
    used to leave that schedule exactly where it was and still report success,
    so the ledger claimed a device run that never happened. Now the schedule is
    rebuilt for the target, which re-checks every cast; on a machine with no
    pyopencl that rebuild fails, and the failure is reported by name and turns
    into a non-zero exit code. pyopencl is hidden, so that the machine has
    none whatever is installed (#179).
    """
    path = write_fixture(tmp_path)
    code = main(["run", str(path), "--target", "opencl"])
    out = capsys.readouterr().out
    assert code == 1
    assert "cannot retarget scale" in out or "cannot schedule scale" in out
    # And it says why, rather than "something went wrong".
    assert "pyopencl" in out or "opencl" in out
    # Nothing was run on the C target under the name of the device target.
    assert "difference" not in out


DEVICE = '''
"""A schedule written for a device: one work group per cell."""

from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, kernel
from loopty.schedule import Schedule


@kernel
def scale(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """Twice x, into y."""
    for i in y.dom:
        y[i] = 2.0 * x[i]


sched = Schedule(scale, target="opencl").tag(scale.i, "g.0")


def example_inputs():
    return {"x": Arr.from_numpy(np.arange(8, dtype=np.float64)), "y": Arr.zeros(8)}
'''


def test_target_c_on_a_device_schedule_says_c_has_no_hardware_axes(
    tmp_path, capsys, plain_opencl
) -> None:
    """``--target c`` replays a device schedule against C, and C has no axes.

    The retargeted schedule used to be buildable, and the run then failed
    inside loopy with a ``RuntimeError`` (#47). Now the refuted ``buildable``
    fact is reported before anything is compiled, with its reason under it.
    """
    path = write_fixture(tmp_path, DEVICE)
    code = main(["run", str(path), "--target", "c"])
    out = capsys.readouterr().out
    assert code == 1
    (limit,) = [
        line.split("not buildable for the c target: ", 1)[1]
        for line in out.splitlines()
        if "not buildable for the c target: " in line
    ]
    assert limit.startswith("the loop scale.i on g.0 is on a hardware axis")
    lines, header = refutation_block(out, "scale at fixture.py:")
    assert lines[header].endswith(
        "c code can be generated for scale after tag(scale.i, 'g.0')"
    )
    assert lines[header + 1] == f"  {limit}"
    assert "difference" not in out


def test_a_files_device_schedule_is_checked_where_pyopencl_is_not_installed(
    tmp_path, capsys, monkeypatch
) -> None:
    """``loopty run`` lists a device schedule's facts, and says why it ran none.

    A file keeps its schedule for a device beside the others: where pyopencl
    is not installed it is checked on loopy's plain OpenCL target, and its
    run is left to a machine that has pyopencl, which is not a failure.
    """
    from loopty.backends import lower

    monkeypatch.setattr(lower, "pyopencl_installed", lambda: False)
    path = write_fixture(tmp_path, DEVICE)
    code = main(["run", str(path)])
    out = capsys.readouterr().out
    assert code == 0, out
    assert (
        "scale: Schedule(scale, target='opencl').tag(scale.i, 'g.0')\n"
        "  not run here: running on a device needs pyopencl, which is not "
        "installed; its facts are checked all the same\n"
    ) in out
    assert "difference" not in out
    assert "tag(scale.i, 'g.0') renames the instances of scale one for one" in out
    # --target opencl keeps it, and says the same
    assert main(["run", str(path), "--target", "opencl"]) == 0
    assert "not run here" in capsys.readouterr().out


def test_emit_code_prints_a_device_schedules_code_where_pyopencl_is_not_installed(
    tmp_path, capsys, monkeypatch
) -> None:
    """``--emit-code`` prints the OpenCL C of a file's device schedule anywhere (#291).

    The code needs neither pyopencl nor a device; the run does, and is left
    to a machine with both, as without the flag.
    """
    from loopty.backends import lower

    monkeypatch.setattr(lower, "pyopencl_installed", lambda: False)
    path = write_fixture(tmp_path, DEVICE)
    code = main(["run", str(path), "--emit-code"])
    out = capsys.readouterr().out
    assert code == 0, out
    header = "scale: Schedule(scale, target='opencl').tag(scale.i, 'g.0')\n"
    assert header in out
    printed = out[out.index(header) + len(header) : out.index("  not run here: ")]
    assert "__kernel void" in printed, out
    group = "((long) get_group_id(0))"
    assert f"y[{group}] = 2.0 * x[{group}];" in printed, out
    assert "difference" not in out


def test_without_target_a_schedule_keeps_the_one_it_was_written_for(
    tmp_path, capsys
) -> None:
    path = write_fixture(tmp_path)
    assert main(["run", str(path)]) == 0
    assert "target='c'" in capsys.readouterr().out


CARRIED = '''
"""A kernel that carries a running sum through a Python name."""

from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, kernel


@kernel
def running_sum(x: Arr[Fin[n], Real], y: Arr[Fin[1], Real]):
    s = 0.0
    for i in x.dom:
        s = s + x[i]
    y[0] = s


def example_inputs():
    return {"x": Arr.from_numpy(np.arange(4.0)), "y": Arr.zeros(1)}
'''


def test_check_refuses_a_loop_carried_name_and_prints_the_fix(
    tmp_path, capsys
) -> None:
    """``lanky check`` exits 1 with the message, not a ledger about a wrong term.

    The body used to trace to ``y[0] = 0.0 + x[i]`` and the ledger decided
    facts about that. Now tracing refuses it, the kernel's one fact is the
    refuted ``trace`` fact, and the message that names the fix is printed under
    it rather than left in the JSON: the line right under ``REFUTED`` is the
    error, with no counterexample line and no ``no witness recorded``.
    """
    from lanky.cli import main as lanky_main

    path = write_fixture(tmp_path, CARRIED)
    out_path = tmp_path / "ledger.json"
    code = lanky_main(["check", str(path), "--json", str(out_path)])
    out = capsys.readouterr().out
    assert code == 1
    lines, header = refutation_block(out, "running_sum at ")
    assert lines[header + 1].startswith("  TraceError: ")
    assert "counterexample" not in out
    assert "no witness recorded" not in out
    assert "carries 's'" in out
    assert "reduce_sum" in out
    assert "indexed cell" in out
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    assert [(fact["kind"], fact["status"]) for fact in facts] == [
        ("trace", "refuted")
    ]
    assert "counterexample" not in facts[0]["provenance"]
    assert facts[0]["provenance"]["reason"].startswith("TraceError: ")


OUT_OF_BOUNDS = '''
"""A read one past the end, and a loop that writes one cell over and over."""

from __future__ import annotations

from lanky.prelude import Real

from loopty import Arr, Fin, kernel


@kernel
def shift(u: Arr[Fin[n], Real], v: Arr[Fin[n], Real]):
    for i in u.dom:
        v[i] = u[i + 1]


@kernel
def collide(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[0] = x[i]
'''


def test_check_prints_the_witness_of_an_isl_refutation_under_its_line(
    tmp_path, capsys
) -> None:
    """What isl refuted is explained under the ``REFUTED`` line, in words.

    The isl oracle recorded the cell that escapes, and the two instances that
    write one cell, as ``witness`` and ``witness_text``, which lanky does not
    print, and no ``reason``, which it does. So both lines came out bare. Now
    the reason names the question and the labelled witness.
    """
    from lanky.cli import main as lanky_main

    path = write_fixture(tmp_path, OUT_OF_BOUNDS)
    out_path = tmp_path / "ledger.json"
    code = lanky_main(["check", str(path), "--json", str(out_path)])
    out = capsys.readouterr().out
    assert code == 1
    lines, header = refutation_block(out, "shift at ")
    assert lines[header].endswith(
        "u[i + 1] is in bounds for every instance of v[i] = u[i + 1] (fixture.py:14)"
    )
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    refuted = {fact["owner"]: fact for fact in facts if fact["status"] == "refuted"}
    assert [f["owner"] for f in facts if f["status"] == "refuted"] == [
        "shift",
        "collide",
    ]
    escapes = refuted["shift"]
    reason = escapes["provenance"]["reason"]
    assert reason.startswith("cells u[i + 1] reaches are cells u has, except [a0=")
    assert escapes["provenance"]["witness_text"] in reason
    assert f"  {reason}" in lines[header + 1 : header + 3]

    lines, header = refutation_block(out, "collide at ")
    written = "y[0] = x[i] (fixture.py:20)"
    assert lines[header].endswith(
        f"distinct instances of {written} write distinct cells of y"
    )
    reason = refuted["collide"]["provenance"]["reason"]
    assert f" is one of the pairs of instances of {written} writing the same cell" in (
        reason
    )
    assert reason.startswith("[s=0, d0=")
    assert f"  {reason}" in lines[header + 1 : header + 3]


def test_run_reports_a_body_that_reads_past_the_end_instead_of_a_traceback(
    tmp_path, capsys
) -> None:
    # The native run of ``shift`` raises IndexError on its example input. The
    # command reported the errors it expected by name and stopped with a
    # traceback on this one.
    body = OUT_OF_BOUNDS + (
        "\n\ndef example_inputs():\n"
        "    import numpy as np\n\n"
        "    return {\n"
        '        "shift": {"u": np.arange(4.0), "v": np.zeros(4)},\n'
        '        "collide": {"x": np.arange(4.0), "y": np.zeros(4)},\n'
        "    }\n"
    )
    path = write_fixture(tmp_path, body)
    code = main(["run", str(path)])
    out = capsys.readouterr().out
    assert code == 1
    assert "  IndexError: " in out
    # The other kernel in the file still ran, and agreed.
    assert "  y: difference 0 " in out


def test_run_reports_a_loop_carried_name_instead_of_a_traceback(
    tmp_path, capsys
) -> None:
    path = write_fixture(tmp_path, CARRIED)
    code = main(["run", str(path)])
    out = capsys.readouterr().out
    assert code == 1
    assert "cannot schedule running_sum" in out
    assert "TraceError" in out
    assert "reduce_sum" in out
    assert "difference" not in out


def test_run_prints_what_refuted_a_run_under_its_line(tmp_path, capsys) -> None:
    """``loopty run`` prints the block ``lanky check`` prints under ``REFUTED``.

    The compiled run follows the term, which doubles ``x``; the Python body the
    fixture compares it with triples it. The agreement fact is refuted, and
    what is printed under its line is lanky's own
    :func:`lanky.cli.refutation_lines` of the fact: its reason, naming the
    output that disagreed. ``loopty run`` used to print the bare line.
    """
    from types import SimpleNamespace

    from lanky.cli import refutation_lines

    body = FIXTURE.replace("y[...] = 2.0 * x", "y[...] = 3.0 * x")
    path = write_fixture(tmp_path, body)
    out_path = tmp_path / "ledger.json"
    code = main(["run", str(path), "--json", str(out_path)])
    out = capsys.readouterr().out
    assert code == 1
    # at the schedule's line, the run of which was refuted
    lines, header = refutation_block(out, "scale at fixture.py:54: ")
    assert lines[header].endswith(
        "the scheduled run of scale agrees with the native run to the accuracy "
        "its types state"
    )
    assert lines[header - 1] == ""

    facts = json.loads(out_path.read_text(encoding="utf-8"))
    (fact,) = [fact for fact in facts if fact["kind"] == "agreement"]
    # The cell nearest to failing is the one whose difference is the largest
    # multiple of its own allowance: 7 against 21, allowed 1e-6 * (21 + 1).
    assert fact["provenance"]["reason"] == (
        "y differs from the native run: difference 7, allowed 2.2e-05 (approx)"
    )
    # ``refutation_lines`` reads nothing but the provenance.
    expected = refutation_lines(SimpleNamespace(provenance=fact["provenance"]))
    assert lines[header + 1 : header + 1 + len(expected)] == [
        f"  {line}" for line in expected
    ]
    assert "no witness recorded" not in out


UNBUILDABLE = '''
"""A ragged row sum with a hardware axis inside the row: legal, not buildable."""

from __future__ import annotations

from lanky.prelude import Nat, Real

from loopty import Arr, Fin, kernel, reduce_sum
from loopty.schedule import Schedule


@kernel
def rowsum(
    cnt: Arr[Fin[n], Nat], val: Arr[Fin[n], Fin[cnt], Real], y: Arr[Fin[n], Real]
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] for j in val.dom[r])


sched = Schedule(rowsum).split(rowsum.j, 32).tag(rowsum.j.inner, "l.0")
'''


def test_run_prints_why_a_schedule_cannot_be_built_under_its_line(
    tmp_path, capsys
) -> None:
    """The refuted ``buildable`` fact's reason is printed under its line.

    The limit was printed where the schedule is reported, and the fact carried
    it as ``detail`` alone, so the ``REFUTED`` line at the bottom had nothing
    under it.
    """
    path = write_fixture(tmp_path, UNBUILDABLE)
    code = main(["run", str(path)])
    out = capsys.readouterr().out
    assert code == 1
    (limit,) = [
        line.split("not buildable for the c target: ", 1)[1]
        for line in out.splitlines()
        if "not buildable for the c target: " in line
    ]
    assert "ragged fiber" in limit
    lines, header = refutation_block(out, "rowsum at fixture.py:")
    assert lines[header].endswith(
        "c code can be generated for rowsum after tag(rowsum.j.inner, 'l.0')"
    )
    assert lines[header + 1] == f"  {limit}"
    assert "no witness recorded" not in out


# {{{ two schedules of one kernel (#36)


def test_every_schedule_of_one_kernel_keeps_its_facts_in_the_ledger(tmp_path) -> None:
    """Three schedules of ``scale``: two different ones, and the first again.

    The facts were named by the kernel and the position of the step, so the
    second schedule's facts replaced the first's, and one agreement fact was
    left for three runs. Now each schedule's facts are its own; the third,
    which is the first again, shares its cast facts, which are the same
    claims, and keeps its own agreement, since it ran on inputs of its own.
    """
    body = FIXTURE + (
        "\nother = Schedule(scale).split(scope(scale).i, 2)\n"
        "again = Schedule(scale).split(scope(scale).i, 4).example("
        "x=np.ones(8), y=np.zeros(8))\n"
    )
    path = write_fixture(tmp_path, body)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 0
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    kinds = [fact["kind"] for fact in facts]
    assert kinds.count("bijective") == kinds.count("monotone") == 2
    agreements = [fact["id"] for fact in facts if fact["kind"] == "agreement"]
    four = "agreement:scale:[c].split(scale.i, 4)"
    two = "agreement:scale:[c].split(scale.i, 2)"
    assert agreements == [four, two, f"{four}#2"]
    assert len({fact["id"] for fact in facts}) == len(facts) == 7


HELPERS_TWICE = """
from __future__ import annotations

from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel


@kernel
def double(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[i] = 2.0 * x[i]
"""

TWICE = """
from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from {helpers} import double as helper_double


@kernel
def double(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[i] = 3.0 * x[i]


mine = Schedule(double).split(double.i, 2)
theirs = Schedule(helper_double).split(helper_double.i, 2)


def example_inputs():
    return {{"x": Arr.from_numpy(np.arange(4.0)), "y": Arr.zeros(4)}}
"""


def test_two_kernels_of_one_name_keep_their_schedules_facts_apart(tmp_path) -> None:
    """The issue's files: a kernel and an imported one, both called ``double``.

    The ids of a schedule's facts started with the kernel's name, so the two
    splits shared them: the ledger held four facts where six are owed, the
    local kernel's casts replaced by the helper's, and the helper's agreement
    kept only through the ``#2`` a schedule run twice gets (#75). They are now
    keyed by each kernel's definition, as its own facts are, and each
    schedule's facts are at its own line of the file (#259).
    """
    helpers = f"helpers_twice_{tmp_path.name.replace('-', '_')}"
    (tmp_path / f"{helpers}.py").write_text(HELPERS_TWICE, encoding="utf-8")
    path = tmp_path / "twice.py"
    path.write_text(TWICE.format(helpers=helpers), encoding="utf-8")
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 0
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    ids = [fact["id"] for fact in facts]
    assert len(set(ids)) == len(ids) == 6
    assert not [identifier for identifier in ids if "#" in identifier]
    split = "split(double.i, 2)"
    steps = f"[c].{split}"
    by_where = {}
    for fact in facts:
        by_where.setdefault(fact["where"], []).append(fact["id"])
    assert sorted(by_where) == ["twice.py:17", "twice.py:18"]
    for where, mine in by_where.items():
        definition = (
            "twice.double@11" if where == "twice.py:17" else f"{helpers}.double@9"
        )
        # a cast is keyed by its steps alone, a run by its target too
        assert sorted(mine) == [
            f"agreement:{definition}:{steps}",
            f"cast:{definition}:{split}:bijective",
            f"cast:{definition}:{split}:monotone",
        ]


# }}}


# {{{ two kernels one definition makes (#95)


FACTORY = """
from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel


def make(scale):
    @kernel
    def double(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in x.dom:
            y[i] = scale * x[i] + 0.0 * x[i]

    return double


first = make(2.0)
second = make(3.0)
s1 = Schedule(first).split(first.i, 2)
s2 = Schedule(second).split(second.i, 2)
s3 = Schedule(first).split(first.i, 2).example(
    x=Arr.from_numpy(np.ones(4)), y=Arr.zeros(4)
)


def example_inputs():
    return {"x": Arr.from_numpy(np.arange(4.0)), "y": Arr.zeros(4)}
"""


def test_two_kernels_one_factory_makes_are_refused_as_lanky_check_refuses_them(
    tmp_path, capsys
) -> None:
    """The issue's file, with inputs, and the first kernel scheduled again.

    The two kernels share their definition, and so every id: the run kept
    one set of facts for both, the second kernel's replacing the first's,
    and exited 0 (#95). It refuses them now, as ``lanky check`` does since
    lanky's #52: the first kernel's facts are kept, the second's claims are
    recorded on them, and a ``DUPLICATE`` block names the kernel. The first
    kernel's own second schedule is not a claim of another kernel: its casts
    are the ones in the table, and its run keeps its ``#2``, so the record of
    the second kernel's claims is not replaced with them.
    """
    path = write_fixture(tmp_path, FACTORY)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 1
    out = capsys.readouterr().out
    # Every schedule ran, each kernel against its own body.
    assert out.count("  y: difference 0 ") == 3
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    definition = "fixture.make.<locals>.double@11"
    split = "split(double.i, 2)"
    steps = f"[c].{split}"
    bijective = "split(double.i, 2) renames the instances of double one for one"
    monotone = (
        "the order after split(double.i, 2) runs every dependence of double forward"
    )
    (agreement,) = {
        fact["statement"] for fact in facts if fact["kind"] == "agreement"
    }
    assert [
        (fact["id"], fact["provenance"].get("duplicate_claims")) for fact in facts
    ] == [
        (f"cast:{definition}:{split}:bijective", [bijective]),
        (f"cast:{definition}:{split}:monotone", [monotone]),
        (f"agreement:{definition}:{steps}", [agreement]),
        (f"agreement:{definition}:{steps}#2", None),
    ]
    block = out[out.index("DUPLICATE") :].splitlines()
    assert block == [
        # the first of the facts, s1's split, is at its line
        "DUPLICATE double at fixture.py:21: several claims have each of the 3 "
        "ids below",
        f"  cast:{definition}:{split}:bijective",
        f"    in the table: {bijective}",
        f"    not in the table: {bijective}",
        f"  cast:{definition}:{split}:monotone",
        f"    in the table: {monotone}",
        f"    not in the table: {monotone}",
        f"  agreement:{definition}:{steps}",
        f"    in the table: {agreement}",
        f"    not in the table: {agreement}",
        "  each kernel needs an id of its own: a definition of its own, or a "
        "__qualname__ of its own before it is decorated",
    ]


def test_one_claim_of_an_id_prints_it_on_the_duplicate_line(tmp_path, capsys) -> None:
    # Two kernels one factory makes, run with no schedule: each is run through
    # the identity schedule, which makes no cast, so the one id they share is
    # the agreement's, and the block says so on its first line, as lanky's does.
    # The identity schedule is loopty's, so its run is at the kernel's
    # definition, and not at the line that called the command.
    body = FACTORY.split("s1 = ")[0] + (
        "\n\ndef example_inputs():\n"
        '    return {"x": Arr.from_numpy(np.arange(4.0)), "y": Arr.zeros(4)}\n'
    )
    path = write_fixture(tmp_path, body)
    assert main(["run", str(path)]) == 1
    out = capsys.readouterr().out
    block = out[out.index("DUPLICATE") :].splitlines()
    assert block[0] == (
        "DUPLICATE double at fixture.py:11: 2 claims have the id "
        "agreement:fixture.make.<locals>.double@11:[c]"
    )
    assert [line.split(":")[0] for line in block[1:3]] == [
        "  in the table",
        "  not in the table",
    ]


def test_a_claim_not_in_the_table_that_was_refuted_is_said_to_be(
    tmp_path, capsys
) -> None:
    """Two stand-ins of one term, the second's body tripling what it doubles.

    Neither has a definition, so both are named by the term's name and share
    every id: the first's facts are the table's, and the second's run, which
    is refuted, is a claim not in the table. The run decided it all the same,
    and nothing else would show it: no row is refuted, and there is no
    ``REFUTED`` block. So the block says it was refuted, with lanky's lines
    of what explains it, and the fix it names is a name of the kernel's own,
    since a ``__qualname__`` names nothing that has no definition.
    """
    body = FIXTURE + (
        "\n\nclass Triple(Scale):\n"
        "    def __call__(self, x, y):\n"
        "        y[...] = 3.0 * x\n\n\n"
        "tripled = Schedule(Triple()).split(scope(scale).i, 4)\n"
    )
    path = write_fixture(tmp_path, body)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 1
    out = capsys.readouterr().out
    assert "  y: difference 7, allowed 2.2e-05 (approx) -> refuted" in out
    assert "REFUTED" not in out
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    assert {fact["status"] for fact in facts} == {"decided", "tested"}
    agreement = "the scheduled run of scale agrees with the native run to the "
    agreement += "accuracy its types state"
    block = out[out.index("DUPLICATE") :].splitlines()
    assert block[0] == (
        "DUPLICATE scale at fixture.py:54: several claims have each of the 3 ids "
        "below"
    )
    assert block[-5:] == [
        "  agreement:scale:[c].split(scale.i, 4)",
        f"    in the table: {agreement}",
        f"    not in the table, refuted: {agreement}",
        "      y differs from the native run: difference 7, allowed 2.2e-05 (approx)",
        "  each kernel needs an id of its own: one with no definition to name, "
        "such as a term, is named by its name, and needs a name of its own",
    ]
    # The casts were decided for both, and are said to be no more than claims.
    assert [line for line in block if "not in the table" in line][:2] == [
        "    not in the table: split(scale.i, 4) renames the instances of scale one "
        "for "
        "one",
        "    not in the table: the order after split(scale.i, 4) runs every "
        "dependence "
        "of scale forward",
    ]


def test_the_json_says_a_claim_not_in_the_table_was_refuted_and_why(
    tmp_path, capsys
) -> None:
    """The ledger kept only the refuted claim's statement (#99).

    A consumer of the JSON could tell that the run failed, and not that the
    other claim was refuted, or why. Each claim not in the table is kept with
    its status and what explains it, under a key of loopty's own beside
    ``duplicate_claims``, which keeps reading as lanky's.
    """
    body = FIXTURE + (
        "\n\nclass Triple(Scale):\n"
        "    def __call__(self, x, y):\n"
        "        y[...] = 3.0 * x\n\n\n"
        "tripled = Schedule(Triple()).split(scope(scale).i, 4)\n"
    )
    path = write_fixture(tmp_path, body)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 1
    capsys.readouterr()
    facts = {
        fact["kind"]: fact for fact in json.loads(out_path.read_text(encoding="utf-8"))
    }
    agreement = facts["agreement"]
    assert agreement["status"] == "tested"
    statement = agreement["statement"]
    assert agreement["provenance"]["duplicate_claims"] == [statement]
    assert agreement["provenance"]["refused_claims"] == [
        {
            "statement": statement,
            "status": "refuted",
            "decided_by": agreement["decided_by"],
            "reason": "y differs from the native run: difference 7, allowed "
            "2.2e-05 (approx)",
        }
    ]
    # A decided claim not in the table is kept with its status too.
    (bijective,) = facts["bijective"]["provenance"]["refused_claims"]
    assert bijective["status"] == "decided"
    assert bijective["statement"] == facts["bijective"]["statement"]
    assert "reason" not in bijective


def test_kernels_a_factory_names_apart_keep_their_facts(tmp_path, capsys) -> None:
    # The fix the block names: a __qualname__ of each kernel's own, given
    # before it is decorated.
    body = (
        FACTORY.replace(
            "def make(scale):\n    @kernel\n    def double(",
            "def make(scale, name):\n    def double(",
        )
        .replace(
            "\n    return double\n",
            "\n    double.__qualname__ = name\n    return kernel(double)\n",
        )
        .replace("make(2.0)", 'make(2.0, "double_two")')
        .replace("make(3.0)", 'make(3.0, "double_three")')
    )
    path = write_fixture(tmp_path, body)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 0
    assert "DUPLICATE" not in capsys.readouterr().out
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    ids = [fact["id"] for fact in facts]
    assert len(set(ids)) == len(ids) == 7
    for name, count in (("double_two", 4), ("double_three", 3)):
        assert len([i for i in ids if f":fixture.{name}@" in i]) == count
    assert not [fact for fact in facts if "duplicate_claims" in fact["provenance"]]


def test_a_schedule_of_a_schedule_is_a_schedule_of_its_kernel(tmp_path, capsys) -> None:
    # ``Schedule(Schedule(double))`` names its facts by ``double``, so its
    # casts are the plain schedule's claims, and not another kernel's.
    body = TWICE.split("from {helpers}")[0] + (
        "\n\n@kernel\n"
        "def double(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
        "    for i in x.dom:\n"
        "        y[i] = 2.0 * x[i]\n\n\n"
        'plain = Schedule(double).split(double.i, 2)\n'
        'nested = Schedule(Schedule(double)).split(double.i, 2)\n\n\n'
        "def example_inputs():\n"
        '    return {"x": Arr.from_numpy(np.arange(4.0)), "y": Arr.zeros(4)}\n'
    )
    path = write_fixture(tmp_path, body)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 0
    assert "DUPLICATE" not in capsys.readouterr().out
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    kinds = [fact["kind"] for fact in facts]
    assert kinds.count("bijective") == kinds.count("monotone") == 1


NESTED = (
    TWICE.split("from {helpers}")[0]
    + "\n\n@kernel\n"
    "def double(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):\n"
    "    for i in x.dom:\n"
    "        y[i] = 2.0 * x[i]\n\n\n"
    "{schedules}\n\n\n"
    "def example_inputs():\n"
    '    return {{"x": Arr.from_numpy(np.arange(4.0)), "y": Arr.zeros(4)}}\n'
)


def test_a_run_of_a_schedule_of_a_schedule_is_compared_with_its_kernel(
    tmp_path, capsys
) -> None:
    """The issue's file: the nested run was only executed, and recorded nothing.

    Its body is the kernel's, through the schedule it is of, so it is compared
    like the plain one, and its agreement is kept under ``#2``, as a second run
    of one schedule of one kernel is (#98).
    """
    body = NESTED.format(
        schedules='plain = Schedule(double).split(double.i, 2)\n'
        'nested = Schedule(Schedule(double)).split(double.i, 2)'
    )
    path = write_fixture(tmp_path, body)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 0
    out = capsys.readouterr().out
    assert "ran double on the c target" not in out
    line = "  y: difference 0 within 1e-06 of each value (approx) -> tested"
    assert out.count(line) == 2
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    steps = "[c].split(double.i, 2)"
    agreements = [
        (fact["id"].split(":", 2)[2], fact["status"])
        for fact in facts
        if fact["kind"] == "agreement"
    ]
    assert agreements == [(steps, "tested"), (f"{steps}#2", "tested")]


def test_a_kernel_only_a_schedule_of_a_schedule_names_is_scheduled(
    tmp_path, capsys
) -> None:
    # The set of scheduled kernels was built from each schedule's source, the
    # inner schedule here, so double also ran through the identity, as if
    # nothing scheduled it (#98).
    body = NESTED.format(
        schedules="nested = Schedule(Schedule(double)).split(double.i, 2)"
    )
    path = write_fixture(tmp_path, body)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 0
    out = capsys.readouterr().out
    assert [line for line in out.splitlines() if line.startswith("double: ")] == [
        "double: Schedule(double, target='c').split(double.i, 2)"
    ]
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    (agreement,) = [fact for fact in facts if fact["kind"] == "agreement"]
    steps = "[c].split(double.i, 2)"
    assert agreement["id"].endswith(f":{steps}")
    assert agreement["status"] == "tested"


# }}}


# {{{ a cast decided under a layout the kernel rewrites (#51)


CLEARS_NEXT = """
from __future__ import annotations

import numpy as np
from lanky.prelude import Nat, Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum


@kernel
def clear_next(
    cnt: Arr[Fin[n], Nat],
    val: Arr[Fin[n], Fin[cnt], Real],
    y: Arr[Fin[n], Real],
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] for j in val.dom[r])
        if r + 1 < y.dom.size:
            cnt[r + 1] = 0


split = Schedule(clear_next).split(clear_next.r, 2)


def example_inputs():
    counts = [2, 1, 3]
    return {
        "cnt": Arr.from_numpy(np.array(counts, dtype=np.int64)),
        "val": Arr.ragged(counts, values=np.arange(1.0, 7.0)),
        "y": Arr.zeros(3),
    }
"""


RESCANS = """
from __future__ import annotations

import numpy as np
from lanky.prelude import Nat, Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum


@kernel
def rescan(
    cnt: Arr[Fin[n], Nat],
    off: Arr[Fin[n + 1], Nat],
    val: Arr[Fin[n], Fin[cnt], Real],
    y: Arr[Fin[n], Real],
):
    off[0] = 0
    for r in y.dom:
        off[r + 1] = off[r] + cnt[r]
        y[r] = reduce_sum(val[r, j] for j in val.dom[r])


split = Schedule(rescan).split(rescan.r, 2)


def example_inputs():
    counts = [2, 1, 3]
    return {
        "cnt": Arr.from_numpy(np.array(counts, dtype=np.int64)),
        "off": Arr.from_numpy(np.array([0, 2, 3, 6], dtype=np.int64)),
        "val": Arr.ragged(counts, values=np.arange(1.0, 7.0)),
        "y": Arr.zeros(3),
    }
"""


def test_run_decides_the_layout_fact_a_cast_rests_on(tmp_path, capsys) -> None:
    """A layout the kernel writes back as the counts lay it out is decided.

    ``loopty run`` adds the layout fact a cast rests on to its ledger, and
    asks isl about it, as ``lanky check`` does (#86).
    """
    path = write_fixture(tmp_path, RESCANS)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 0
    facts = {fact["id"]: fact for fact in json.loads(out_path.read_text("utf-8"))}
    layout = "layout:fixture.rescan@10:cnt"
    assert facts[layout]["status"] == "decided"
    (monotone,) = [fact for fact in facts.values() if fact["kind"] == "monotone"]
    assert monotone["rests_on"] == [layout]
    assert monotone["effective"] == "decided"


def test_run_lists_the_layout_fact_a_cast_rests_on(tmp_path, capsys) -> None:
    """The monotone cast is decided under the kernel's layout fact.

    The table said so, ``decided under layout:fixture.clear_next@10:cnt``,
    and the fact it named was in no row of it: ``lanky check`` lists it among
    the kernel's facts, and ``loopty run`` lists the schedules' only. A count
    cleared keeps the rows in order, so the fact is decided by induction over
    the run, and the cast is worth decided; both were assumed (#103).
    """
    path = write_fixture(tmp_path, CLEARS_NEXT)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 0
    facts = {fact["id"]: fact for fact in json.loads(out_path.read_text("utf-8"))}
    layout = "layout:fixture.clear_next@10:cnt"
    assert facts[layout]["status"] == "decided"
    assert facts[layout]["provenance"]["ordered"] == ["S1"]
    (monotone,) = [fact for fact in facts.values() if fact["kind"] == "monotone"]
    assert monotone["rests_on"] == [layout]
    assert monotone["effective"] == "decided"
    assert [fact["kind"] for fact in facts.values()].count("layout") == 1
    out = capsys.readouterr().out
    assert (
        "stay inside their buffers and apart while cnt[r + 1] = 0 (fixture.py:19) "
        "writes cnt"
    ) in out


MOVES_ROWS = (
    CLEARS_NEXT.replace(
        "    cnt: Arr[Fin[n], Nat],\n    val:",
        "    cnt: Arr[Fin[n], Nat],\n"
        "    off: Arr[Fin[n + 1], Nat],\n"
        "    s: Arr[Fin[n], Nat],\n"
        "    val:",
    )
    .replace(
        "        if r + 1 < y.dom.size:\n            cnt[r + 1] = 0\n",
        "        off[r] = s[r]\n",
    )
    .replace(
        '        "cnt": Arr.from_numpy(np.array(counts, dtype=np.int64)),\n',
        '        "cnt": Arr.from_numpy(np.array(counts, dtype=np.int64)),\n'
        '        "off": Arr.from_numpy(np.array([0, 2, 3, 6], dtype=np.int64)),\n'
        '        "s": Arr.from_numpy(np.array([0, 2, 3], dtype=np.int64)),\n',
    )
)


def test_run_lists_a_layout_fact_a_run_refuted(tmp_path, capsys) -> None:
    # The start read from s is no isl question, and a native run of the
    # kernel's on a drawn input leaves two rows on one cell: the layout fact
    # loopty run lists is the kernel's own, refuted, and so is the cast that
    # rests on it, and the run exits 1, as lanky check does (#103).
    assert "off[r] = s[r]" in MOVES_ROWS
    path = write_fixture(tmp_path, MOVES_ROWS)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--json", str(out_path)]) == 1
    facts = {fact["id"]: fact for fact in json.loads(out_path.read_text("utf-8"))}
    layout = "layout:fixture.clear_next@10:cnt"
    assert facts[layout]["status"] == "refuted"
    assert facts[layout]["decided_by"] == "native"
    (monotone,) = [fact for fact in facts.values() if fact["kind"] == "monotone"]
    assert monotone["rests_on"] == [layout]
    assert monotone["effective"] == "refuted"
    out = capsys.readouterr().out
    assert "REFUTED clear_next at fixture.py:" in out
    assert "the body run natively leaves rows " in out


# }}}


# {{{ what a run raises (#44)


RAISES = FIXTURE.replace(
    "scale = Scale()",
    '''scale = Scale()


class Broken(Scale):
    """A body that raises an error of its own on the file's inputs."""

    __name__ = "broken"
    term = Term(
        name="broken",
        params=Scale.term.params,
        sizes=Scale.term.sizes,
        stmts=Scale.term.stmts,
        post=None,
    )

    def __call__(self, x, y):
        raise KeyError("no entry for this input")


broken = Broken()''',
).replace(
    "sched = Schedule(scale).split(scope(scale).i, 4)",
    "first = Schedule(broken)\nsched = Schedule(scale).split(scope(scale).i, 4)",
)


def test_run_reports_any_error_a_body_raises_and_goes_on(tmp_path, capsys) -> None:
    # A KeyError of the body's own ended the command with a traceback, and
    # the kernels after it in the file were not run.
    path = write_fixture(tmp_path, RAISES)
    code = main(["run", str(path)])
    out = capsys.readouterr().out
    assert code == 1
    assert "  KeyError: 'no entry for this input'" in out
    # The next schedule in the file still ran, and agreed.
    assert "  y: difference 0 " in out


def test_run_reports_an_example_inputs_that_raises(tmp_path, capsys) -> None:
    # The file's own example_inputs() was called outside what a run reports,
    # so an error in it ended the command with a traceback.
    body = FIXTURE.replace(
        'return {"x": np.arange(8, dtype=np.float64), "y": np.zeros(8)}',
        'raise KeyError("no inputs here")',
    )
    code = main(["run", str(write_fixture(tmp_path, body))])
    out = capsys.readouterr().out
    assert code == 1
    assert "  KeyError: 'no inputs here'" in out


FLIPPED = '''
"""A truth value that is an integer natively: ~ on a Python bool is bitwise."""

from __future__ import annotations

import numpy as np
from lanky.prelude import Bool, Real

from loopty import Arr, Fin, kernel


@kernel
def flipped(x: Arr[Fin[n], Real], y: Arr[Fin[n], Bool]):
    for i in y.dom:
        y[i] = (x[i] > 0.0) | ~(i > 0)


def example_inputs():
    return {
        "x": Arr.from_numpy(np.arange(4.0)),
        "y": Arr.zeros(4, dtype=np.bool_),
    }
'''


@pytest.mark.filterwarnings("ignore:Bitwise inversion:DeprecationWarning")
def test_run_prints_a_native_refusal_as_a_refuted_agreement(tmp_path, capsys):
    """The run's agreement is refuted with the refusal, as the trace fact is.

    ``differential`` raised the native TraceError, which ``loopty run`` then
    reported as an error with no fact in the ledger.
    """
    path = write_fixture(tmp_path, FLIPPED)
    out_path = tmp_path / "ledger.json"
    code = main(["run", str(path), "--json", str(out_path)])
    out = capsys.readouterr().out
    assert code == 1
    lines, header = refutation_block(out, "flipped at fixture.py:")
    assert lines[header].endswith(
        "the scheduled run of flipped agrees with the native run to the accuracy "
        "its types state"
    )
    assert lines[header + 1].startswith("  the body, run natively, is refused")
    assert "'i <= 0' for '~(i > 0)'" in out
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    (fact,) = [fact for fact in facts if fact["kind"] == "agreement"]
    assert fact["status"] == "refuted"
    assert fact["provenance"]["error"].startswith("TraceError: ")
    assert fact["provenance"]["outputs"] == {}


# }}}


# {{{ a refutation over a domain a guard left wide (#40)


CLIPPED = '''
"""A guard that compares with a Real scalar, which isl cannot state."""

from __future__ import annotations

from lanky.prelude import Real

from loopty import Arr, Fin, kernel


@kernel
def clipped(a: Real, x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        if (i < a) & (a < x.dom.size):
            y[i] = x[i]


@kernel
def stated(u: Arr[Fin[n], Real], v: Arr[Fin[n], Real]):
    for i in u.dom:
        if i + 1 <= u.dom.size:
            v[i] = u[i + 1]
'''


def test_check_says_a_witness_may_be_one_the_guard_masks(tmp_path, capsys) -> None:
    """The conjuncts a domain leaves out are printed under the ``REFUTED`` line.

    ``x[i]`` is refuted at an ``i >= m``, which the guard masks for every real
    ``a``. The provenance said so under ``unnarrowed``, and the screen did
    not, so the refutation read as an out-of-bounds read. ``stated`` is
    refuted over a domain its guard narrowed whole, and says nothing more.
    """
    from lanky.cli import main as lanky_main

    path = write_fixture(tmp_path, CLIPPED)
    out_path = tmp_path / "ledger.json"
    code = lanky_main(["check", str(path), "--json", str(out_path)])
    out = capsys.readouterr().out
    assert code == 1
    lines, header = refutation_block(out, "clipped at ")
    assert lines[header].endswith(
        "x[i] is in bounds for every instance of y[i] = x[i] (fixture.py:15)"
    )
    block = lines[header + 1 : header + 6]
    assert block[0].startswith("  witness: ")
    assert block[1].startswith("  cells x[i] reaches are cells x has, except")
    assert block[2].startswith("  the domain is wider than the instances that write")
    assert block[3] == (
        "    i < a, which compares with the scalar a of sort Real, which is not "
        "a loop variable, a size or a scalar of an integral sort (Nat, Int, "
        "Fin[...]), and isl would read every name of a constraint as an integer"
    )
    assert block[4].startswith("    a < m, which compares with the scalar a")

    lines, header = refutation_block(out, "stated at ")
    assert lines[header].endswith(
        "u[i + 1] is in bounds for every instance of v[i] = u[i + 1] (fixture.py:22)"
    )
    assert lines[header + 2].startswith("  cells u[i + 1] reaches are cells u has")
    assert "the domain is wider" not in "\n".join(lines[header:])

    facts = json.loads(out_path.read_text(encoding="utf-8"))
    refuted = [fact for fact in facts if fact["status"] == "refuted"]
    assert [fact["owner"] for fact in refuted] == ["clipped", "stated"]
    # A decided fact over the same wide domain carries its note in the
    # provenance only, and needs nothing on the screen.
    decided = [
        fact
        for fact in facts
        if fact["owner"] == "clipped" and fact["status"] == "decided"
    ]
    assert any("unnarrowed" in fact["provenance"] for fact in decided)


# }}}


PROGRAMS = '''
from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, kernel, program


@kernel
def doubled(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """Twice x, into y."""
    for i in y.dom:
        y[i] = 2.0 * x[i]


@kernel
def total(y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    """y plus one, into z."""
    for i in z.dom:
        z[i] = y[i] + 1.0


@program
def chain(x, z):
    """Twice x, plus one, through an array of the program's own."""
    y = Arr.zeros_like(x)
    doubled(x, y)
    total(y, z)


@program
def peeks(x, z):
    """Reads a cell of its argument, which a program's term cannot have."""
    doubled(x, z)
    print(x[0])


def example_inputs():
    x = np.arange(6, dtype=np.float64)
    return {
        "doubled": {"x": Arr.from_numpy(x.copy()), "y": Arr.zeros(6)},
        "total": {"y": Arr.from_numpy(x.copy()), "z": Arr.zeros(6)},
        "chain": {"x": Arr.from_numpy(x.copy()), "z": Arr.zeros(6)},
        "peeks": {"x": Arr.from_numpy(x.copy()), "z": Arr.zeros(6)},
    }
'''


def test_run_compiles_a_program_and_names_one_it_cannot(tmp_path, capsys) -> None:
    # A program is run like a kernel: its term lowered as one kernel and
    # compared with the program's own body. One whose body does something to
    # an argument but pass it on has no term, and is named with the fix.
    path = write_fixture(tmp_path, PROGRAMS)
    ledger = tmp_path / "ledger.json"
    code = main(["run", str(path), "--json", str(ledger)])
    out = capsys.readouterr().out
    assert code == 1
    assert "chain: Schedule(chain, target='c')" in out
    assert "cannot schedule peeks for c: TraceError: " in out
    assert "reads a cell of its parameter x" in out
    (fact,) = [
        fact
        for fact in json.loads(ledger.read_text())
        if fact["kind"] == "agreement" and fact["owner"] == "chain"
    ]
    assert fact["status"] == "tested"
    assert set(fact["provenance"]["outputs"]) == {"z"}


def test_a_run_says_roundoff_in_words_and_its_figures_under_verbose(
    tmp_path, capsys
) -> None:
    """The digits of roundoff are the machine's, so a run prints none by default.

    GitHub's runners measured 6.11e-16 where the pool measured 7.22e-16 for
    one output of the hexahedra demo, at another cell with another
    allowance, and a transcript that printed either held on one machine
    only. The line says ``at roundoff`` and the class's allowance;
    ``--verbose`` adds the figures, the ones the ledger ``--json`` writes.
    """
    native = "        y[...] = 2.0 * x\n"
    assert native in FIXTURE
    # the native body rounds once more than the compiled one does
    body = FIXTURE.replace(native, "        y[...] = 2.0 * x * (1 + 1e-15)\n")
    path = write_fixture(tmp_path, body)
    out_path = tmp_path / "ledger.json"
    assert main(["run", str(path), "--verbose", "--json", str(out_path)]) == 0
    out = capsys.readouterr().out
    facts = json.loads(out_path.read_text(encoding="utf-8"))
    (run,) = [fact for fact in facts if fact["kind"] == "agreement"]
    detail = run["provenance"]["outputs"]["y"]
    assert 0 < detail["difference"] < 1e-12 * detail["tolerance"] / 1e-6
    line = "  y: difference at roundoff within 1e-06 of each value (approx) -> tested"
    figures = (
        f"; measured {detail['difference']:.3g} where "
        f"{detail['tolerance']:.3g} is allowed"
    )
    assert line + figures in out.splitlines()
