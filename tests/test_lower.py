"""Lowering a term to loopy, and running what comes out.

The terms are built by hand (see ``hand_terms``) so that this half of the
compiler can be tested without the tracer. Two questions are asked of each one:
does loopy generate code for it, and does that code compute what numpy computes.
The second question is the only one that catches a lowering that is plausible and
wrong, which is why every shape here is run and not merely generated.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import pytest
from lanky.prelude import Int, Nat, Real
from lanky.terms import max_ as maximum
from lanky.terms import min_ as minimum

import hand_terms as ht
from loopty import Arr, Fin, kernel
from loopty.backends.lower import (
    InKernelOpenCLTarget,
    InProcessCTarget,
    LoweringError,
    count_param_names,
    lower,
    lower_generic,
    numpy_dtype,
    pyopencl_installed,
    target_for,
)
from loopty.verify.isl_reading import declining
from loopty.verify.named import NAMEDISL

lp = pytest.importorskip("loopy")

#: How loopy's bounds check words an access outside a shape that is piecewise
#: affine: loopty's own check on loopy 2025.2, which reads the shape piece by
#: piece ("reaches ... outside ..."), and loopy main's, which does it itself.
OUT_OF_BOUNDS = "out-of-bounds" if NAMEDISL else "outside"


def code_for(term) -> str:
    """The C loopy generates for a term, with loopty's readings."""
    with declining():
        return lp.generate_code_v2(lower(term)).device_code()


def run(term, **arguments):
    """Run a term on the C target, or skip if the toolchain is unusable."""
    from loopty.backends.executor import LoopyExecutor

    try:
        return LoopyExecutor().run(term, **arguments)
    except Exception as exc:  # pragma: no cover - depends on the local toolchain
        if "compil" in str(exc).lower() or isinstance(exc, OSError):
            pytest.skip(f"the C toolchain path is unusable here: {exc}")
        raise


def test_every_hand_built_term_generates_code() -> None:
    for term in (
        ht.axpy_term(),
        ht.transpose_term(),
        ht.jacobi_term(),
        ht.spmv_term(),
        ht.spmv_accumulate_term(),
    ):
        code = code_for(term)
        assert term.name in code


@kernel
def clipped_extent(
    x: Arr[Fin[max(n, m)], Real],  # noqa: F821
    y: Arr[Fin[min(n, m)], Real],  # noqa: F821
    n: Nat,
    m: Nat,
):
    for i in y.dom:
        y[i] = x[i]


def test_the_c_signature_keeps_unused_scalars_in_their_abi_positions() -> None:
    from loopty.backends.executor import LoopyExecutor, emit_code

    @kernel
    def copy_with_metadata(
        revision: Nat, x: Arr[Fin[n], Real], tag: Int, y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = x[i] + 1

    code = emit_code(copy_with_metadata)
    signature = next(
        line for line in code.splitlines() if "void copy_with_metadata(" in line
    )
    assert signature.index("revision") < signature.index("*") < signature.index("tag")
    assert signature.index("tag") < signature.rindex("*")
    result = LoopyExecutor().run(
        copy_with_metadata, revision=3, x=np.array([1.0, 2.0]), tag=-4, y=np.zeros(2)
    )
    np.testing.assert_array_equal(result["y"], [2, 3])


def test_symbolic_min_and_max_size_the_loops_and_storage() -> None:
    from lanky.ledger import Status

    from loopty.verify.oracle import IslOracle

    for fact in clipped_extent.facts():
        if fact.kind == "in-bounds":
            assert IslOracle().establish(fact).status is Status.DECIDED
    for n, m in ((4, 2), (1, 3), (0, 2)):
        x = np.arange(max(n, m), dtype=np.float64) + 10
        got = run(clipped_extent.term, x=x, y=np.zeros(min(n, m)), n=n, m=m)
        np.testing.assert_array_equal(got["y"], x[: min(n, m)])


@kernel
def too_many_clipped_cells(
    x: Arr[Fin[min(n, m)], Real], y: Arr[Fin[n], Real],  # noqa: F821
    n: Nat, m: Nat,
):
    for i in y.dom:
        y[i] = x[i]


def test_the_piecewise_shape_check_rejects_an_actual_out_of_bounds_read() -> None:
    from loopy.diagnostic import LoopyIndexError

    with pytest.raises(LoopyIndexError, match=OUT_OF_BOUNDS):
        code_for(too_many_clipped_cells.term)


def test_an_affine_expression_of_a_clipped_extent_remains_a_checked_shape():
    from loopy.diagnostic import LoopyIndexError

    @kernel
    def scaled(
        x: Arr[Fin[1 + 2 * min(n, m)], Real],  # noqa: F821
        y: Arr[Fin[1 + 2 * n], Real], n: Nat, m: Nat,  # noqa: F821
    ):
        for i in y.dom:
            y[i] = x[i]

    entry = lower(scaled.term).default_entrypoint
    assert entry.arg_dict["x"].shape is not None
    with pytest.raises(LoopyIndexError, match=OUT_OF_BOUNDS):
        code_for(scaled.term)


@kernel
def cell_extrema(
    a: Arr[Fin[n], Real], b: Arr[Fin[n], Real], c: Arr[Fin[n], Real],  # noqa: F821
    lo: Arr[Fin[n], Real], hi: Arr[Fin[n], Real],  # noqa: F821
):
    for i in lo.dom:
        lo[i] = minimum(a[i], b[i], c[i])
        hi[i] = maximum(a[i], b[i], c[i])


def test_extrema_keep_pythons_nan_and_signed_zero_order() -> None:
    from loopty.ir.interpret import interpret

    a = np.array([np.nan, 3, -0.0, +0.0, 1])
    b = np.array([2, np.nan, +0.0, -0.0, 3])
    c = np.array([1, 1, +0.0, -0.0, 2])
    args = dict(a=a, b=b, c=c)
    for execute in (
        lambda: interpret(cell_extrema.term, args),
        lambda: run(cell_extrema.term, **args),
    ):
        args.update(lo=np.zeros_like(a), hi=np.zeros_like(a))
        outcome = execute()
        for name, choose in (("lo", min), ("hi", max)):
            values = zip(a, b, c, strict=True)
            expected = np.array([choose(row) for row in values])
            np.testing.assert_equal(outcome[name], expected)
            zeros = expected == 0
            np.testing.assert_equal(
                np.signbit(outcome[name][zeros]), np.signbit(expected[zeros])
            )


@kernel
def clipped_integers(x: Arr[Fin[n], Nat], y: Arr[Fin[n], Nat]):  # noqa: F821
    for i in y.dom:
        y[i] = minimum(x[i], maximum(i, 2))


def test_a_nested_integral_extremum_runs_on_the_c_target() -> None:
    x = np.array([3, 1, 1, 4, 8], dtype=np.int64)
    result = run(clipped_integers.term, x=x, y=np.zeros_like(x))
    np.testing.assert_array_equal(result["y"], [2, 1, 1, 3, 4])


def test_axpy_runs_and_matches_numpy() -> None:
    x = np.arange(8, dtype=np.float64)
    y = np.ones(8)
    z = np.zeros(8)
    out = run(ht.axpy_term(), a=2.0, x=x, y=y, z=z)
    assert np.allclose(out["z"], 2.0 * x + y)
    # Outputs are parameters: the array that was passed in is the one written.
    assert np.allclose(z, 2.0 * x + y)


def test_transpose_runs_and_matches_numpy() -> None:
    a = np.arange(6, dtype=np.float64).reshape(2, 3)
    b = np.zeros((3, 2))
    out = run(ht.transpose_term(), a=a, b=b)
    assert np.array_equal(out["b"], a.T)


def test_the_stencil_runs_in_the_order_the_term_was_written() -> None:
    # loopy is free to choose a nest, and for this term its choice reverses a
    # dependence; lowering pins the nest to the traced order instead.
    u = np.zeros((6, 6))
    u[0] = np.arange(6.0)
    out = run(ht.jacobi_term(), u=u.copy())
    assert np.allclose(out["u"], ht.jacobi_reference(u))


def test_statements_that_feed_each_other_across_the_loop_are_not_a_cycle() -> None:
    # S0 reads what S1 wrote one iteration earlier. That order is the loop's;
    # loopy's single-writer heuristic used to state it as an instruction
    # dependence of S0 on S1, against S1's own on S0, and refused the cycle.
    term = ht.coupled_pair_term()
    insns = {insn.id: insn for insn in lower(term).default_entrypoint.instructions}
    assert insns["S0"].depends_on == frozenset()
    assert insns["S1"].depends_on == frozenset({"S0"})

    x = np.zeros(8)
    x[0] = 1.0
    v = np.zeros(8)
    out = run(term, x=x.copy(), v=v.copy())
    want_x, want_v = ht.coupled_pair_reference(x, v)
    assert np.allclose(out["x"], want_x)
    assert np.allclose(out["v"], want_v)


def test_a_ragged_reduction_becomes_a_csr_loop() -> None:
    code = code_for(ht.spmv_term())
    assert "off[r] + j" in code.replace("  ", " ")
    assert "cnt_r" in code

    arrays = ht.csr_example()
    out = run(ht.spmv_term(), **arrays)
    want = ht.csr_reference(
        arrays["off"], arrays["col"], arrays["val"], arrays["x"]
    )
    assert np.allclose(out["y"], want)


@pytest.mark.parametrize("order", ["ps", "sp"])
def test_a_ragged_bound_is_ordered_against_the_offsets_it_reads(order: str) -> None:
    # The row length cnt_r is computed from off, which the other statement
    # rewrites. Its instruction used to be left to loopy's single-writer
    # heuristic, which made it wait for the shift wherever the shift was. With
    # the product first, the shift waits for the product, which reads through
    # off, the product waits for cnt_r, and cnt_r waited for the shift: a cycle.
    shift_first = order == "sp"
    term = ht.spmv_and_shift_term(order)
    insns = {insn.id: insn for insn in lower(term).default_entrypoint.instructions}
    shift, product = ("S0", "S1") if shift_first else ("S1", "S0")
    before = {shift} if shift_first else set()
    assert insns["cnt_r_init"].depends_on == frozenset(before)
    assert "cnt_r_init" in insns[product].depends_on

    # Row 0 starts at 1; the entry at 0 is read only through shifted offsets.
    off = np.array([1, 3, 3, 6], dtype=np.int32)
    col = np.array([0, 0, 1, 0, 2, 3], dtype=np.int32)
    val = np.array([7.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    x = np.array([1.0, 10.0, 100.0, 1000.0])
    out = run(term, off=off.copy(), col=col, val=val, x=x, y=np.zeros(3))
    seen = off - 1 if shift_first else off
    assert np.allclose(out["y"], ht.csr_reference(seen, col, val, x))
    assert np.array_equal(out["off"], off - 1)


@pytest.mark.parametrize("order", ["psp", "prq"])
def test_a_ragged_bound_is_not_reused_after_its_offsets_are_rewritten(
    order: str,
) -> None:
    # cnt_r is computed once, where the first product needs it. The second
    # product would read through the shifted offsets with the old row lengths.
    # With the shift in a loop of its own, loopy could not schedule the two
    # products around it. With the shift inside the row loop and the second
    # product over an inner loop of its own, the kernel ran and misread rows.
    with pytest.raises(LoweringError, match=r"S2 is bounded by the row length cnt_r"):
        lower(ht.spmv_and_shift_term(order))


def test_an_accumulation_runs_over_the_ragged_nest() -> None:
    arrays = ht.csr_example()
    out = run(ht.spmv_accumulate_term(), **arrays)
    want = ht.csr_reference(
        arrays["off"], arrays["col"], arrays["val"], arrays["x"]
    )
    assert np.allclose(out["y"], want)


def test_an_accumulation_whose_expression_is_complete_is_not_doubled() -> None:
    # A traced accumulation records the whole right-hand side, ``y[i] + ...``,
    # and a hand-written one records only the increment. Both must lower to one
    # addition, not two.
    import islpy as isl
    import pymbolic.primitives as prim

    from loopty.ir.term import Access, Stmt, Term

    domain = isl.Set("[n] -> { [i] : 0 <= i < n }")
    written = Stmt(
        id="S0",
        inames=("i",),
        domain=domain,
        assignee=Access("y", (prim.Variable("i"),)),
        expr=ht.S("y", prim.Variable("i")) + ht.S("x", prim.Variable("i")),
        kind="accumulate",
        guard=None,
        where="test:1",
    )
    term = Term(
        name="acc_written_out",
        params=(
            ("x", ht.dense(prim.Variable("n"))),
            ("y", ht.dense(prim.Variable("n"))),
        ),
        sizes=("n",),
        stmts=(written,),
        post=None,
    )
    x = np.ones(4)
    y = np.zeros(4)
    out = run(term, x=x, y=y)
    assert np.allclose(out["y"], 1.0)


def test_two_statements_over_one_iname_keep_their_own_domains() -> None:
    # loopy gives an iname one domain, so the two statements share the union of
    # theirs. Sharing it silently ran the narrower statement over the wider
    # domain: every cell was scaled, including the one the term leaves alone.
    term = ht.narrowed_second_statement_term()
    code = code_for(term)
    assert "if (" in code
    a = np.arange(1.0, 9.0)
    out = run(term, a=a, b=np.zeros(8))
    assert np.array_equal(out["b"], ht.narrowed_reference(a))


def test_a_statement_that_was_not_widened_gets_no_predicate() -> None:
    # The predicate is the gist of the statement's own domain against the
    # merged one, so an unwidened statement is generated exactly as before.
    assert "if (" not in code_for(ht.axpy_term())


def test_a_statement_with_an_empty_domain_never_runs() -> None:
    # A domain that is affinely contradictory has no instances at all. The
    # instruction still exists, because loopy builds the loop from the merged
    # domain, so it gets a condition nothing satisfies.
    import dataclasses

    import islpy as isl

    term = ht.narrowed_second_statement_term()
    nowhere = dataclasses.replace(
        term.stmts[1], domain=isl.Set("[n] -> { [i] : 0 <= i < n and i < 0 }")
    )
    term = dataclasses.replace(term, stmts=(term.stmts[0], nowhere))
    a = np.arange(1.0, 5.0)
    out = run(term, a=a, b=np.zeros(4))
    assert np.array_equal(out["b"], a)


def test_lower_generic_records_the_statement_to_instruction_map() -> None:
    lowering = lower_generic(ht.spmv_term())
    assert lowering.insn_ids == {"S0": "S0"}
    assert lowering.outputs == ("y",)
    # Ragged arrays are flat, and the offsets argument is the one the term has.
    assert lowering.ragged == {"col": "off", "val": "off"}


def test_the_offsets_argument_is_invented_when_the_term_has_none() -> None:
    term = ht.spmv_term()
    without = type(term)(
        name="spmv_no_offsets",
        params=tuple(p for p in term.params if p[0] != "off"),
        sizes=term.sizes,
        stmts=term.stmts,
        post=None,
    )
    lowering = lower_generic(without)
    assert lowering.ragged == {"col": "off_cnt", "val": "off_cnt"}
    names = [arg.name for arg in lowering.kernel.default_entrypoint.args]
    assert "off_cnt" in names
    assert isinstance(
        lowering.kernel.default_entrypoint.arg_dict["off_cnt"], lp.ArrayArg
    )


def test_count_parameters_are_recognized_in_both_spellings() -> None:
    assert count_param_names("cnt", "r") == ("cnt_r", "nl_cnt_r")


def test_dtypes_come_from_the_sorts() -> None:
    from lanky.prelude import Fin, Int, Nat, Real

    assert numpy_dtype(Real) == np.dtype(np.float64)
    # Nat and Int are 64 bits wide, as numpy computes integers (#101); an
    # index type stays 32 bits wide, which its bound holds.
    assert numpy_dtype(Nat) == np.dtype(np.int64)
    assert numpy_dtype(Int) == np.dtype(np.int64)
    assert numpy_dtype(int) == np.dtype(np.int64)
    assert numpy_dtype(Fin[8]) == np.dtype(np.int32)
    with pytest.raises(LoweringError):
        numpy_dtype(object())


def test_the_opencl_target_is_named_but_not_imported() -> None:
    import sys

    assert isinstance(target_for("c"), lp.ExecutableCTarget)
    with pytest.raises(LoweringError):
        target_for("metal")
    # Neither target's host code holds a condition, which loopy would hoist
    # a guard naming no loop variable into (#90). The OpenCL target imports
    # pyopencl when it is built, so its host code builder is asked of the
    # class.
    assert not InProcessCTarget().get_host_ast_builder().can_implement_conditionals
    opencl_host = InKernelOpenCLTarget.get_host_ast_builder(None)
    assert not opencl_host.can_implement_conditionals
    # Importing loopty, lowering, and running must never pull in pyopencl.
    # Where pyopencl is installed, ``import loopy`` imports it (#179).
    if not pyopencl_installed():
        assert "pyopencl" not in sys.modules


# {{{ the loops outside an inner loop


def test_the_outer_part_of_a_domain_keeps_nothing_of_the_inner_loop() -> None:
    # Projected, ``0 <= j < m`` would leave ``m >= 1`` on the loop over ``r``,
    # and two inner loops side by side over ``m`` and ``p`` would give it a
    # union that is not convex (see the traced test of two inner loops).
    import islpy as isl

    from loopty.backends.lower import _outer_part

    dense = isl.Set("[n, m] -> { [r, j] : m >= 0 and 0 <= r < n and 0 <= j < m }")
    rows = isl.Set("[n, m] -> { [r] : 0 <= r < n }")
    assert _outer_part(dense, 1).is_equal(rows)
    assert not dense.project_out(isl.dim_type.set, 1, 1).is_equal(rows)
    # Nothing to drop when every loop is kept.
    assert _outer_part(dense, 2) is dense


def test_a_loop_bounded_only_through_an_inner_one_keeps_its_projection() -> None:
    # Dropping ``r <= j < n`` would leave ``r`` unbounded, which no loop is.
    import islpy as isl

    from loopty.backends.lower import _outer_part

    through = isl.Set("[n] -> { [r, j] : 0 <= r <= j < n }")
    assert _outer_part(through, 1).is_equal(isl.Set("[n] -> { [r] : 0 <= r < n }"))


# }}}


# {{{ temporaries, and offsets a term states


def _through_temporary(temporaries, params=None):
    """``t[i] = x[i]`` and then, in a loop of its own, ``y[j] = t[j]``."""
    import islpy as isl
    import pymbolic.primitives as prim

    from loopty.ir.term import Access, ArrType, Stmt, Term

    V = prim.Variable
    vector = ArrType(axes=(V("n"),), dtype=np.dtype(np.float64), ragged=(False,))
    stmts = tuple(
        Stmt(
            id=f"S{k}",
            inames=(iname,),
            domain=isl.Set(f"[n] -> {{ [{iname}] : 0 <= {iname} < n }}"),
            assignee=Access(target, (V(iname),)),
            expr=prim.Subscript(V(source), (V(iname),)),
            kind="assign",
            guard=None,
            where=f"hand.py:{k + 1}",
            order=(k, 0),
        )
        for k, (source, target, iname) in enumerate(
            (("x", "t", "i"), ("t", "y", "j"))
        )
    )
    return Term(
        name="through",
        params=params or (("x", vector), ("y", vector)),
        sizes=("n",),
        stmts=stmts,
        post=None,
        temporaries=temporaries,
    )


def _vector(size="n"):
    import pymbolic.primitives as prim

    from loopty.ir.term import ArrType

    return ArrType(
        axes=(prim.Variable(size),), dtype=np.dtype(np.float64), ragged=(False,)
    )


def test_a_temporary_is_declared_in_the_kernel_and_passed_by_nobody() -> None:
    term = _through_temporary((("t", _vector()),))
    lowering = lower_generic(term)
    entry = lowering.kernel.default_entrypoint
    assert lowering.temporaries == ("t",)
    assert lowering.array_args == ("x", "y")
    assert lowering.outputs == ("y",)
    assert "t" not in {arg.name for arg in entry.args}
    assert entry.temporary_variables["t"].address_space == lp.AddressSpace.PRIVATE
    # A Real temporary counts in the contraction pin as a Real argument does.
    assert lowering.contraction
    x = np.arange(5.0)
    y = np.zeros(5)
    run(term, x=x, y=y)
    assert list(y) == list(x)


def test_a_temporary_lives_in_global_memory_on_opencl() -> None:
    # Built without lowering for the device, which would import pyopencl: the
    # C target's host code never allocates a global temporary, and the
    # PyOpenCL host code does (docs/loopy-notes.md, note 16).
    from loopty.backends.lower import _temporary

    term = _through_temporary((("t", _vector()),))
    temporary = _temporary(term, "t", _vector(), "opencl", {"n"})
    assert temporary.address_space == lp.AddressSpace.GLOBAL
    assert _temporary(term, "t", _vector(), "c", {"n"}).address_space == (
        lp.AddressSpace.PRIVATE
    )


def test_a_ragged_temporary_is_refused() -> None:
    import pymbolic.primitives as prim

    from loopty.backends.lower import _temporary
    from loopty.ir.term import ArrType

    ragged = ArrType(
        axes=(prim.Variable("n"), prim.Variable("x")),
        dtype=np.dtype(np.float64),
        ragged=(False, True),
    )
    term = _through_temporary(())
    with pytest.raises(LoweringError, match="no offsets"):
        _temporary(term, "t", ragged, "c", {"n", "x"})


def test_a_programs_array_is_an_argument_the_executor_allocates_on_c() -> None:
    # On C a temporary was a variable-length array on the stack of the call,
    # so the stack bounded how large a program's intermediate could be (#62).
    # The executor takes it off the stack: an argument it allocates zeroed,
    # after the program's own, where it has a cell at the call's sizes.
    from loopty.backends.executor import emit_code
    from loopty.backends.lower import heap_temporaries

    term = _through_temporary((("t", _vector()),))
    kernel = lower_generic(term).kernel
    moved, allocations = heap_temporaries(kernel, term, {"n": 5})
    entry = moved.default_entrypoint
    assert [arg.name for arg in entry.args][-1] == "t"
    assert "t" not in entry.temporary_variables
    assert allocations == {"t": ((5,), np.dtype(np.float64))}
    # An empty temporary needs no heap allocation.
    unmoved, none = heap_temporaries(kernel, term, {"n": 0})
    assert unmoved is kernel and none == {}
    code = emit_code(term)
    assert "double *__restrict__ t)" in code
    assert "double t[" not in code
    x = np.arange(5.0)
    y = np.zeros(5)
    run(term, x=x, y=y)
    assert list(y) == list(x)


def test_a_program_whose_intermediate_is_larger_than_the_stack_runs(tmp_path):
    # An intermediate of eight megabytes, run on a thread with four: the
    # variable-length array overflowed the stack and the process died with
    # no diagnostic (#62). Run in a process of its own for that reason.
    script = tmp_path / "large_intermediate.py"
    script.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations

            import threading

            import numpy as np
            from lanky.prelude import Real

            from loopty import Arr, Fin, kernel, program
            from loopty.backends.executor import LoopyExecutor

            @kernel
            def flux(u: Arr[Fin[n], Real], f: Arr[Fin[n], Real]):
                for j in u.dom:
                    f[j] = 0.5 * u[j] * u[j]

            @kernel
            def divergence(f: Arr[Fin[n], Real], rhs: Arr[Fin[n], Real]):
                for i in rhs.dom:
                    if (i > 0) & (i + 1 < rhs.dom.size):
                        rhs[i] = -(f[i + 1] - f[i - 1]) / 2

            @program
            def burgers_rhs(u, rhs):
                f = Arr.zeros_like(u)
                flux(u, f)
                divergence(f, rhs)

            # Not called n: the annotations would read the module's n.
            cells = 2**20
            u = np.sin(np.linspace(0.0, 6.0, cells))
            # Compiled on this thread, run on the small one.
            LoopyExecutor().run(burgers_rhs, u=u[:8].copy(), rhs=np.zeros(8))
            rhs = np.zeros(cells)
            threading.stack_size(4 * 2**20)
            run = threading.Thread(
                target=lambda: LoopyExecutor().run(burgers_rhs, u=u, rhs=rhs)
            )
            run.start()
            run.join()
            f = 0.5 * u * u
            want = np.zeros(cells)
            want[1:-1] = -(f[2:] - f[:-2]) / 2
            assert np.array_equal(rhs, want)
            print("ran")
            """
        )
    )
    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, (result.returncode, result.stderr)
    assert result.stdout.strip() == "ran"


def test_a_temporary_sized_by_nothing_else_is_refused() -> None:
    term = _through_temporary((("t", _vector("p")),))
    with pytest.raises(LoweringError, match="sized by p"):
        lower_generic(term)


def test_an_exact_temporary_pins_contraction_off() -> None:
    from lanky.prelude import Real

    from loopty.ir.term import ArrType
    from loopty.verify.tolerance import output_class

    exact = ArrType(axes=_vector().axes, dtype=Real.exact, ragged=(False,))
    term = _through_temporary((("t", exact),))
    assert output_class(term, "t") == "exact"
    assert not lower_generic(term).contraction


def test_offsets_stated_as_none_are_an_argument_of_a_fresh_name() -> None:
    import islpy as isl
    import pymbolic.primitives as prim

    from loopty.ir.term import Access, ArrType, Stmt, Term

    V = prim.Variable
    real = np.dtype(np.float64)
    counts = ArrType(axes=(V("n"),), dtype=np.dtype(np.int64), ragged=(False,))
    ragged = ArrType(axes=(V("n"), V("cnt")), dtype=real, ragged=(False, True))
    term = Term(
        name="rowsum",
        params=(("cnt", counts), ("val", ragged), ("off_cnt", _vector())),
        sizes=("n",),
        stmts=(
            Stmt(
                id="S0",
                inames=("r",),
                domain=isl.Set("[n] -> { [r] : 0 <= r < n }"),
                assignee=Access("off_cnt", (V("r"),)),
                expr=prim.Subscript(V("val"), (V("r"), 0))
                + prim.Subscript(V("cnt"), (V("r"),)),
                kind="assign",
                guard=None,
                where="hand.py:1",
            ),
        ),
        post=None,
        offsets=(("cnt", None),),
    )
    # Left to the names, ``off_cnt`` would be the offsets; stated as None, it
    # is an ordinary array, and the added offsets argument avoids its name.
    assert term.offsets_of("cnt") is None
    assert lower_generic(term).ragged == {"val": "off_cnt_"}


def test_a_kernels_term_still_finds_its_offsets_by_name() -> None:
    from loopty.ir.term import Term

    counts = _vector()
    term = Term(
        name="k",
        params=(("cnt", counts), ("cnt_off", counts)),
        sizes=("n",),
        stmts=(),
        post=None,
    )
    assert term.offsets_of("cnt") == "cnt_off"
    assert term.offsets_of("other") is None
    stated = Term(
        name="k",
        params=term.params,
        sizes=term.sizes,
        stmts=(),
        post=None,
        offsets=(("cnt", "elsewhere"),),
    )
    assert stated.offsets_of("cnt") == "elsewhere"


# }}}


# {{{ two statements spelling one instruction id (#88)


def test_two_statements_spelling_one_instruction_id_are_refused_by_name() -> None:
    # loopy refused the kernel from inside lp.make_kernel, "duplicate
    # instruction id: 'a_S0'", naming neither statement.
    import dataclasses

    from loopty.schedule import Schedule

    @kernel
    def twice(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in x.dom:
            x[i] = 2.0 * x[i]
        for i in y.dom:
            y[i] = 2.0 * y[i]

    first, second = twice.term.stmts

    def renamed(*ids):
        return dataclasses.replace(
            twice.term,
            stmts=tuple(
                dataclasses.replace(stmt, id=new)
                for stmt, new in zip((first, second), ids, strict=True)
            ),
        )

    with pytest.raises(LoweringError) as caught:
        Schedule(renamed("a.S0", "a@S0"))
    message = str(caught.value)
    assert "statements 'a.S0' and 'a@S0' both spell the instruction id 'a_S0'" in (
        message
    )
    assert "give the statements ids that stay apart" in message
    with pytest.raises(LoweringError, match="two statements have the id 'S0'"):
        lower_generic(renamed("S0", "S0"))
    # Ids that stay apart once spelled lower as before.
    out = run(renamed("a.S0", "a.S1"), x=np.ones(2), y=np.ones(2))
    assert list(out["x"]) == [2.0, 2.0]
    assert list(out["y"]) == [2.0, 2.0]


def test_a_statement_spelling_a_row_length_instruction_id_is_refused() -> None:
    import dataclasses

    @kernel
    def rows(
        cnt: Arr[Fin[n], Nat],  # noqa: F821
        val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for r in y.dom:
            for j in val.dom[r]:
                y[r] = y[r] + val[r, j]

    (stmt,) = rows.term.stmts
    insns = {insn.id for insn in lower(rows.term).default_entrypoint.instructions}
    (count_id,) = insns - {"S0"}
    term = dataclasses.replace(
        rows.term, stmts=(dataclasses.replace(stmt, id=count_id),)
    )
    with pytest.raises(LoweringError, match=f"lowered as the instruction '{count_id}'"):
        lower_generic(term)


@kernel
def corners(
    cell: Arr[Fin[nc], Fin[3], Fin[nv]],  # noqa: F821
    coords: Arr[Fin[nv], Fin[2], Real],  # noqa: F821
    J: Arr[Fin[nc], Real],  # noqa: F821
):
    """Each cell's Jacobian determinant, read through the cell map only."""
    for c in J.dom:
        J[c] = (coords[cell[c, 1], 0] - coords[cell[c, 0], 0]) * (
            coords[cell[c, 2], 1] - coords[cell[c, 0], 1]
        ) - (coords[cell[c, 2], 0] - coords[cell[c, 0], 0]) * (
            coords[cell[c, 1], 1] - coords[cell[c, 0], 1]
        )


def test_an_array_read_only_through_an_index_array_keeps_its_rows() -> None:
    # nv is in no loop bound and no expression, so coords is declared without
    # a shape (_used_names); its strides need only the 2 after the first axis,
    # and without them loopy indexes it in one dimension and refuses the read.
    code = code_for(corners.term)
    assert "coords[2 * (int64_t) (cell[1 + 3 * c]) + 1]" in code
    coords = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, 1.0], [0.0, 1.5]])
    cell = np.array([[0, 1, 3], [2, 3, 1]], dtype=np.int64)
    out = run(corners.term, cell=cell, coords=coords, J=np.zeros(2))
    x = coords[cell]
    want = (x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1]) - (
        x[:, 2, 0] - x[:, 0, 0]
    ) * (x[:, 1, 1] - x[:, 0, 1])
    assert np.allclose(out["J"], want)


def test_merge_domains_sliding_window_cluster_stays_fast() -> None:
    """_merge_domains avoids convex_hull blowup on sliding-window unions (#805)."""
    import time

    import islpy as isl

    from loopty.backends.lower import _merge_domains, _single_basic_set_hull

    cluster = [
        isl.Set(
            "[d, n, nb, nkv, w] -> { [b, h, i, e] : d >= 0 and n >= 0 and nb >= 0 "
            "and nkv >= 0 and w >= 0 and 0 <= b < nb and 0 <= h < 2*nkv "
            "and 0 <= i < n and 0 <= e < d }"
        ),
        isl.Set(
            "[d, n, nb, nkv, w] -> { [b, h, i, e] : d >= 0 and n >= 0 and nb >= 0 "
            "and nkv >= 0 and w >= 0 and 0 <= b < nb and 0 <= h < 2*nkv "
            "and 0 <= i < n and 0 <= e < d and i - w <= 0 }"
        ),
        isl.Set(
            "[d, n, nb, nkv, w] -> { [b, h, i, e] : d >= 0 and n >= 0 and nb >= 0 "
            "and nkv >= 0 and w >= 0 and 0 <= b < nb and 0 <= h < 2*nkv "
            "and 0 <= i < n and 0 <= e < d and i - w >= 1 }"
        ),
        isl.Set(
            "[d, n, nb, nkv, w] -> { [b, h, i, e] : d >= 0 and n >= 0 and nb >= 0 "
            "and nkv >= 0 and w >= 0 and 0 <= b < nb and 0 <= h < 2*nkv "
            "and 0 <= i < n and 0 <= e < d and i + w < n }"
        ),
        isl.Set(
            "[d, n, nb, nkv, w] -> { [b, h, i, e] : d >= 0 and n >= 0 and nb >= 0 "
            "and nkv >= 0 and w >= 0 and 0 <= b < nb and 0 <= h < 2*nkv "
            "and 0 <= i < n and 0 <= e < d and i + w >= n }"
        ),
        isl.Set(
            "[d, n, nb, nkv, w] -> { [b, h, i, e] : d >= 0 and n >= 0 and nb >= 0 "
            "and nkv >= 0 and w >= 0 and 0 <= b < nb and 0 <= h < 2*nkv "
            "and 0 <= i < n and 0 <= e < d and 0 <= i - w and i + w < n }"
        ),
        isl.Set(
            "[d, n, nb, nkv, w] -> { [b, h, i, e] : d >= 0 and n >= 0 and nb >= 0 "
            "and nkv >= 0 and w >= 0 and 0 <= b < nb and 0 <= h < 2*nkv "
            "and 0 <= i < n and 0 <= e < d and i <= 2*w and n >= 1 }"
        ),
    ]
    t0 = time.monotonic()
    merged = _merge_domains(cluster)
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0
    assert len(merged) == 1
    assert merged[0].n_basic_set() == 1
    assert merged[0].is_bounded()
    for dom in cluster:
        assert dom.is_subset(merged[0])

    # Bounded union whose simple_hull stays bounded and covers every piece.
    disjoint = isl.Set(
        "[n] -> { [i] : 0 <= i < n and i <= 3 } union "
        "[n] -> { [i] : 0 <= i < n and i >= n - 4 }"
    )
    hull = _single_basic_set_hull(disjoint)
    assert hull.n_basic_set() == 1
    assert hull.is_bounded()
    assert disjoint.is_subset(hull)


# }}}
