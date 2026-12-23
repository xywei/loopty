"""Tests for Loopty's Lanky ``TacticStrategy`` plugins (radix & identity-sums)."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
import types

from loopty.verify.tactic_strategies import (
    IdentitySumStrategy,
    RadixTacticStrategy,
    bounds_proof,
    bounds_term,
    decoded,
    packed,
    power_base,
)


def test_tactic_strategies_zero_heavy_top_level_imports() -> None:
    """Importing ``loopty.verify.tactic_strategies`` must not load heavy dependencies.
    """
    probe = (
        "import sys; import loopty.verify.tactic_strategies; "
        "heavy = {'numpy', 'islpy', 'loopy', 'pyopencl', 'pymbolic', 'lanky'}; "
        "loaded = sorted(heavy & set(sys.modules)); "
        "assert not loaded, f'heavy imports loaded: {loaded}'"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_entry_points_registered_and_satisfy_lanky_protocol() -> None:
    """Both plugins are registered under ``lanky.tactic_strategies``."""
    from lanky.plugins import TacticStrategy

    eps = {
        ep.name: ep
        for ep in importlib.metadata.entry_points(group="lanky.tactic_strategies")
    }
    assert "radix" in eps
    assert "identity-sums" in eps

    radix_cls = eps["radix"].load()
    id_cls = eps["identity-sums"].load()
    assert radix_cls is RadixTacticStrategy
    assert id_cls is IdentitySumStrategy

    radix = radix_cls()
    ident = id_cls()
    assert isinstance(radix, TacticStrategy)
    assert isinstance(ident, TacticStrategy)
    assert radix.name == "radix"
    assert ident.name == "identity-sums"


def test_radix_helpers_and_domain_checking() -> None:
    """power_base, packed, decoded, bounds_term, bounds_proof, and check_domain."""
    from lanky.prelude import Fin
    from lanky.terms import Var, structurally_equal

    n, a, b, c, i = (Var(ch) for ch in "nabci")
    assert structurally_equal(power_base(n**3, 3), n)
    assert power_base(n**2, 3) is None

    # Packed cubic expression in canonical and permuted order
    flat = a + n * b + n**2 * c
    assert structurally_equal(packed(flat, n), (a, b, c))
    assert structurally_equal(packed(c * n**2 + b * n + a, n), (a, b, c))
    assert packed(a + n * b, n) is None

    # Decoded coordinates for all three axes
    assert structurally_equal(decoded(i % n), (i, n, 0))
    assert structurally_equal(decoded(i // n % n), (i, n, 1))
    assert structurally_equal(decoded(i // n**2), (i, n, 2))

    # Bounds certificates & side-condition proofs
    t_pack = bounds_term("packed")
    t_unp = bounds_term("unpacked")
    assert len(t_pack.binders) == 4
    assert len(t_unp.binders) == 2

    strat = RadixTacticStrategy()
    assert "digits" in (strat.side_condition_proof("foo_index_bounds_packed") or "")
    assert "Int.fdiv_eq_ediv" in (
        strat.side_condition_proof("foo_index_bounds_unpacked") or ""
    )
    assert bounds_proof("unrelated") is None

    # check_domain for packed & unpacked coordinate arguments
    class _Scope:
        def declared_fin(self, var, bound):
            return any(
                structurally_equal(var, v) and structurally_equal(bound, bd)
                for v, bd in ((a, n), (b, n), (c, n), (i, n**3))
            )

        def nonnegative(self, var):
            return structurally_equal(var, n)

    res_pack = strat.check_domain(flat, Fin[n**3], _Scope())
    assert res_pack is not None and res_pack[0] == "index_bounds_packed"

    res_unp = strat.check_domain(i % n, Fin[n], _Scope())
    assert res_unp is not None and res_unp[0] == "index_bounds_unpacked"

    res_direct = strat.check_domain(i, Fin[n**3], _Scope())
    assert res_direct == ("", None)


def test_radix_tactic_strategy_scripts() -> None:
    """RadixTacticStrategy emits Lean scripts for digit recovery & cubic reindexing."""
    from lanky.lean import LeanStatement
    from lanky.prelude import Fin, Nat
    from lanky.terms import Comparison, Sum, Var

    n, a, b, c, i = (Var(ch) for ch in "nabci")
    flat = a + n * b + n**2 * c
    stmt_digits = LeanStatement(
        name="digit_recover",
        binders=(),
        hypotheses=(),
        goal="",
        goal_term=Comparison(flat % n, "==", a),
        hypothesis_terms=(),
        types={"n": Nat, "a": Fin[n], "b": Fin[n], "c": Fin[n]},
        mathlib=True,
        shadowed=frozenset(),
    )
    strat = RadixTacticStrategy()
    assert strat.scripts(stmt_digits, refuting=True) == []
    assert strat.scripts(types.SimpleNamespace(mathlib=False)) == []

    scripts = strat.scripts(stmt_digits)
    assert len(scripts) == 1
    assert "radixDigits" in str(scripts[0])

    # Cubic flat-sum to nested 3D sum reindexing
    f_arr = Var("f")
    lhs = Sum(((i, Fin[n**3]),), f_arr[i % n, i // n % n, i // n**2])
    rhs = Sum(
        ((a, Fin[n]),),
        Sum(((b, Fin[n]),), Sum(((c, Fin[n]),), f_arr[a, b, c])),
    )
    stmt_cube = LeanStatement(
        name="cube_reindex",
        binders=(),
        hypotheses=(),
        goal="",
        goal_term=Comparison(lhs, "==", rhs),
        hypothesis_terms=(),
        types={"n": Nat},
        mathlib=True,
        shadowed=frozenset(),
    )
    cube_scripts = strat.scripts(stmt_cube)
    assert len(cube_scripts) == 1
    text = str(cube_scripts[0])
    assert "cubeSum" in text and "Finset.sum_nbij'" in text


def test_identity_sum_strategy_scripts() -> None:
    """IdentitySumStrategy contracts identity matrix rows in finite sums."""
    from lanky.lean import LeanStatement
    from lanky.prelude import Fin, Nat
    from lanky.terms import Comparison, Forall, Sum, Var

    n, i, j, k = (Var(ch) for ch in "nijk")
    m_arr, x_arr = Var("M"), Var("x")
    fin_n = Fin[n]

    h_diag = Forall(((i, fin_n),), Comparison(m_arr[i, i], "==", 1))
    h_off = Forall(
        ((i, fin_n), (j, fin_n)),
        Comparison(m_arr[i, j], "==", 0),
        guard=Comparison(i, "!=", j),
    )
    # sum_{k < n} M[i, k] * x[k] == x[i]
    lhs = Sum(((k, fin_n),), m_arr[i, k] * x_arr[k])
    stmt = LeanStatement(
        name="id_contract",
        binders=(),
        hypotheses=(("h_diag", ""), ("h_off", "")),
        goal="",
        goal_term=Comparison(lhs, "==", x_arr[i]),
        hypothesis_terms=(h_diag, h_off),
        types={"n": Nat, "i": fin_n},
        mathlib=True,
        shadowed=frozenset(),
    )
    strat = IdentitySumStrategy()
    assert strat.scripts(stmt, refuting=True) == []
    assert strat.scripts(types.SimpleNamespace(mathlib=False)) == []

    scripts = strat.scripts(stmt)
    assert len(scripts) >= 1
    text = str(scripts[0])
    assert "Finset.sum_eq_single" in text
    assert "h_diag" in text and "h_off" in text


def test_compose_theorem_standing_uses_fact_is_cited() -> None:
    """compose._theorem_standing detects cited claims via Fact.is_cited."""
    from lanky.ledger import Fact, Status

    from loopty.ir.compose import _theorem_standing

    cited_fact = Fact(
        id="cited-demo",
        kind="cited",
        statement="demo cited claim",
        status=Status.ASSUMED,
        provenance={"cite": "demo-paper"},
    )
    assert cited_fact.is_cited is True

    class _CitedTheorem:
        __name__ = "demo_cited"

        def fact(self):
            return cited_fact

    why = _theorem_standing(_CitedTheorem())
    assert why == "the cited claim demo_cited is assumed on its source"
