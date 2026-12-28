"""Which loopy loopty runs on, and the pair of loopy and islpy it refuses.

One release of loopty runs on loopy 2025.2, whose domains are islpy sets, and
on loopy's main branch, whose domains are namedisl sets (loopy #1023).
:mod:`loopty.verify.named` decides which one this is once, and is the identity on
loopy 2025.2. These tests pin that decision, the identity, and the refusal of
loopy 2025.2 beside an islpy that removed a method it calls. The tests of the
namedisl side are in ``tests/test_loopy_main.py``.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from importlib import metadata
from pathlib import Path

import islpy as isl
import pymbolic.primitives as prim
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, kernel
from loopty.backends.lower import lower
from loopty.cli import version_line
from loopty.verify import named

#: A Python prelude that makes the installed loopy and islpy read as the
#: given versions, as importlib.metadata reports them.
_PRETEND = """
import importlib.metadata as metadata

_real = metadata.version
_pretend = {pretend!r}


def _version(name):
    return _pretend.get(name) or _real(name)


metadata.version = _version
"""


def _run(code: str, pretend: dict[str, str]) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter whose loopy and islpy read as ``pretend``."""
    prelude = _PRETEND.format(pretend=pretend)
    return subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


@kernel
def copy(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """A copy over a size that is free."""
    for i in y.dom:
        y[i] = x[i]


# {{{ the pair


def test_loopy_2025_2_beside_islpy_2026_2_is_refused_with_the_fix() -> None:
    said = named.pair_problem("2025.2", "2026.2.2")
    assert said == (
        "loopy 2025.2 needs islpy below 2026.2, which removed a method it calls; "
        "this environment has islpy 2026.2.2. Install islpy<2026.2 "
        "(pip install 'islpy<2026.2'), or loopy from its main branch."
    )


@pytest.mark.parametrize(
    ("loopy", "islpy"),
    [
        ("2025.2", "2025.2.5"),
        ("2025.2", "2026.1"),
        ("2026.1", "2026.1"),
        ("2026.1", "2026.2.2"),
        ("2026.1.dev0", "2026.2.2"),
        (None, "2026.2.2"),
        ("2025.2", None),
    ],
)
def test_a_pair_loopty_runs_on_or_cannot_judge_is_not_refused(loopy, islpy) -> None:
    assert named.pair_problem(loopy, islpy) is None


def test_importing_loopty_on_the_refused_pair_says_so_and_not_from_inside_loopy():
    # As a user meets it: the first name that needs loopy refuses, in words,
    # and every frame of the traceback is loopty's or Python's import
    # machinery, none loopy's.
    result = _run(
        """
        from loopty.backends import lower
        """,
        {"loopy": "2025.2", "islpy": "2026.2.2"},
    )
    assert result.returncode != 0, result.stdout
    last = result.stderr.strip().splitlines()[-1]
    assert last == (
        "loopty.verify.named.UnsupportedPair: "
        + named.pair_problem("2025.2", "2026.2.2")
    ), result.stderr
    assert f"{os.sep}loopy{os.sep}" not in result.stderr, result.stderr


def test_version_names_the_refused_pair_instead_of_failing() -> None:
    result = _run(
        """
        from loopty.cli import main

        raise SystemExit(main(["--version"]))
        """,
        {"loopy": "2025.2", "islpy": "2026.2.2"},
    )
    assert result.returncode == 0, result.stderr
    first, second = result.stdout.strip().splitlines()
    assert first.startswith("loopty ")
    assert second == named.pair_problem("2025.2", "2026.2.2")


# }}}


# {{{ the two places where a raw isl object has slipped through


def test_isl_objects_cross_to_loopy_and_back_through_the_helpers() -> None:
    # On loopy 2025.2 the helpers change nothing, so a forgotten one shows only on
    # loopy main. This reads the source, and finds it on every loopy.
    root = Path(named.__file__).parents[1]
    slipped = []
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        if "_bound_pw_aff" not in text and ".assume(" not in text:
            continue
        tree = ast.parse(text)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        given = {id(each) for call in calls for each in call.args}
        slipped += [
            f"{path.relative_to(root)}:{node.lineno}: pass {node.attr} to as_isl"
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr in ("lower_bound_pw_aff", "upper_bound_pw_aff")
            and id(node) not in given
        ]
        slipped += [
            f"{path.relative_to(root)}:{call.lineno}: give lp.assume a to_named_set"
            for call in calls
            if ast.unparse(call.func) in ("lp.assume", "loopy.assume")
            and "to_named_set(" not in ast.unparse(call.args[1])
        ]
    assert not slipped, "\n".join(slipped)


# }}}


# {{{ which loopy this is


def test_namedisl_is_what_a_kernel_loopy_makes_keeps() -> None:
    # The decision, from loopy's version and whether namedisl imports, agrees
    # with the type of a domain loopy makes.
    assert named.NAMEDISL is named.probe()
    release = named._release(metadata.version("loopy"))
    assert named.NAMEDISL is (release >= named.FIRST_NAMED_LOOPY)
    (domain,) = lower(copy.trace()).default_entrypoint.domains
    assert named.is_named(domain) is named.NAMEDISL


def test_version_says_which_loopy_loopty_runs_on() -> None:
    kind = "namedisl" if named.NAMEDISL else "islpy"
    assert version_line() == (
        f"loopty {metadata.version('loopty')} on loopy "
        f"{metadata.version('loopy')} ({kind} domains)"
    )


def test_namedisl_is_imported_only_where_loopy_keeps_namedisl_sets() -> None:
    result = _run(
        """
        import sys

        import loopty.verify.named
        from loopty import Schedule

        print(loopty.verify.named.NAMEDISL, "namedisl" in sys.modules)
        """,
        {},
    )
    assert result.returncode == 0, result.stderr
    decided, imported = result.stdout.split()
    assert decided == str(named.NAMEDISL)
    if not named.NAMEDISL:
        assert imported == "False"


# }}}


# {{{ the identities on loopy 2025.2

on_2025_2 = pytest.mark.skipif(
    named.NAMEDISL, reason="loopy main converts (tests/test_loopy_main.py)"
)


@on_2025_2
def test_an_isl_object_crosses_as_itself() -> None:
    for obj in (
        isl.Set("[n] -> { [i] : 0 <= i < n }"),
        isl.BasicSet("[n] -> { [i] : 0 <= i < n }"),
        isl.Map("[n] -> { [i] -> [i + 1] : 0 <= i < n }"),
        isl.PwAff("[n] -> { [(n)] }"),
        5,
    ):
        assert named.to_named(obj) is obj
        assert named.to_named_set(obj) is obj
        assert named.as_isl(obj) is obj
        assert not named.is_named(obj)
    basic = isl.BasicSet("[n] -> { : n >= 0 }")
    assert isinstance(named.as_isl_set(basic), isl.Set)
    assert named.as_isl_set(basic).is_equal(basic.to_set())


@on_2025_2
def test_a_kernels_domains_are_read_and_written_as_they_are() -> None:
    entry = lower(copy.trace()).default_entrypoint
    assert all(
        mine is theirs
        for mine, theirs in zip(named.domains_of(entry), entry.domains, strict=True)
    )
    again = named.with_domains(entry, named.domains_of(entry))
    pairs = zip(again.domains, entry.domains, strict=True)
    assert all(mine is theirs for mine, theirs in pairs)
    (insn,) = entry.instructions
    expected = (
        entry.get_inames_domain(insn.within_inames)
        .to_set()
        .intersect_params(entry.assumptions.to_set())
    )
    guarded = named.guarded_domain(entry, insn.within_inames, insn.predicates)
    assert guarded.is_equal(expected)


@on_2025_2
def test_loopys_reader_and_slab_are_loopy_2025_2s_own() -> None:
    from loopy.isl_helpers import make_slab
    from loopy.symbolic import aff_from_expr

    space = isl.Set("[n] -> { [a, b] }").get_space()
    assert named.reads_over(space) is space
    a, b, n = (prim.Variable(name) for name in "abn")
    assert named.aff_from_expr(space, 2 * b - a + n).is_equal(
        aff_from_expr(space, 2 * b - a + n)
    )
    cells = isl.Set("[n] -> { [c] }").get_space()
    assert named.slab(cells, 0, n + 1).is_equal(
        make_slab(cells, (isl.dim_type.in_, 0), 0, n + 1)
    )


# }}}

# vim: foldmethod=marker
