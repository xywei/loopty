"""Hand-built terms, the fixtures the lowering and schedule tests run on.

The tracer builds terms from Python bodies; these are the same terms written out
by hand. Writing them by hand is deliberate. It pins the Term IR down as a
contract rather than as whatever the tracer happens to emit, it lets lowering and
scheduling be tested without the tracer, and it keeps the four shapes that matter
in one readable place: a dense elementwise kernel, a two-dimensional permutation,
a stencil with a loop-carried dependence in time, and a ragged reduction.

Sizes are symbolic pymbolic variables, as they are in a real trace; the test
supplies concrete values only when it runs the compiled code.

Each fixture is made once per set of arguments and kept: a schedule names a
loop by a handle from what it schedules (:mod:`loopty.ir.handles`), and
``scope(jacobi_term()).t`` names the loop of the same term as
``Schedule(jacobi_term())`` schedules. A term is a value, so sharing one is
safe.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect

import islpy as isl
import numpy as np
import pymbolic.primitives as prim

from loopty.ir.term import Access, ArrType, Reduction, Stmt, Term

V = prim.Variable


def _kept(fixture):
    """``fixture``, made once for each set of arguments, defaults filled in."""
    signature = inspect.signature(fixture)
    made: dict = {}

    @functools.wraps(fixture)
    def kept(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        key = tuple(sorted(bound.arguments.items()))
        if key not in made:
            made[key] = fixture(*args, **kwargs)
        return made[key]

    return kept


def S(name: str, *indices: object) -> prim.Subscript:
    """``name[indices]``: an array reference inside a statement's expression.

    :class:`~loopty.ir.term.Access` is the dataclass a statement's *assignee* is,
    and a pymbolic ``Subscript`` is what the same reference looks like inside an
    expression tree, where it has to take part in arithmetic. Lowering accepts
    either.
    """
    return prim.Subscript(prim.Variable(name), tuple(indices))

# The fiber image has two disjoint intervals. The source visits fibers in
# order, but loopy cannot represent their image as one basic domain.
RAGGED_FIBER_WITH_GAP = (
    "{ [r, j] -> [q, k] : q = r + 3 and "
    "((j < 2 and k = j + r) or (j >= 2 and k = j + r + 8)) }"
)

REAL = np.dtype(np.float64)
INT = np.dtype(np.int32)


def dense(*axes: object, dtype: object = REAL) -> ArrType:
    """A dense array type with the given axis sizes."""
    return ArrType(axes=tuple(axes), dtype=dtype, ragged=(False,) * len(axes))


@_kept
def axpy_term() -> Term:
    """``z[i] = a * x[i] + y[i]`` over ``Fin[n]``, with a scalar parameter."""
    domain = isl.Set("[n] -> { [i] : 0 <= i < n }")
    stmt = Stmt(
        id="S0",
        inames=("i",),
        domain=domain,
        assignee=Access("z", (V("i"),)),
        expr=V("a") * S("x", V("i")) + S("y", V("i")),
        kind="assign",
        guard=None,
        where="hand_terms.py:axpy",
    )
    return Term(
        name="axpy",
        params=(
            ("a", np.dtype(np.float64)),
            ("x", dense(V("n"))),
            ("y", dense(V("n"))),
            ("z", dense(V("n"))),
        ),
        sizes=("n",),
        stmts=(stmt,),
        post=None,
    )


@_kept
def transpose_term() -> Term:
    """``b[j, i] = a[i, j]``: a two-dimensional permutation of index space."""
    domain = isl.Set("[n, m] -> { [i, j] : 0 <= i < n and 0 <= j < m }")
    stmt = Stmt(
        id="S0",
        inames=("i", "j"),
        domain=domain,
        assignee=Access("b", (V("j"), V("i"))),
        expr=S("a", V("i"), V("j")),
        kind="assign",
        guard=None,
        where="hand_terms.py:transpose",
    )
    return Term(
        name="transpose",
        params=(("a", dense(V("n"), V("m"))), ("b", dense(V("m"), V("n")))),
        sizes=("n", "m"),
        stmts=(stmt,),
        post=None,
    )


@_kept
def jacobi_term() -> Term:
    """1D Jacobi in time: ``u[t+1, i] = (u[t, i-1] + u[t, i+1]) / 2``.

    The dependence ``(t, i) -> (t+1, i-1)`` is what makes a rectangular tiling of
    ``(t, i)`` illegal and a skew by ``t`` the fix, which is the whole point of
    the stencil demo.
    """
    domain = isl.Set("[nt, nx] -> { [t, i] : 0 <= t < nt - 1 and 1 <= i < nx - 1 }")
    stmt = Stmt(
        id="S0",
        inames=("t", "i"),
        domain=domain,
        assignee=Access("u", (V("t") + 1, V("i"))),
        expr=(S("u", V("t"), V("i") - 1) + S("u", V("t"), V("i") + 1)) / 2,
        kind="assign",
        guard=None,
        where="hand_terms.py:jacobi",
    )
    return Term(
        name="jacobi",
        params=(("u", dense(V("nt"), V("nx"))),),
        sizes=("nt", "nx"),
        stmts=(stmt,),
        post=None,
    )


@_kept
def coupled_pair_term() -> Term:
    """Two statements that feed each other, one of them across the time loop.

    ``v[t+1] = v[t] - x[t] / 4`` and then ``x[t+1] = x[t] + v[t+1] / 4``, a
    symplectic Euler step. The second statement reads what the first wrote in
    the same iteration, and the first reads what the second wrote in the
    iteration before. Only the first of those is an order between the two
    instructions; the second is carried by the loop, and stating it as a
    dependence of the first statement on the second makes a cycle.
    """
    domain = isl.Set("[n] -> { [t] : 0 <= t < n - 1 }")
    kick = Stmt(
        id="S0",
        inames=("t",),
        domain=domain,
        assignee=Access("v", (V("t") + 1,)),
        expr=S("v", V("t")) - S("x", V("t")) / 4,
        kind="assign",
        guard=None,
        where="hand_terms.py:coupled_pair",
    )
    drift = Stmt(
        id="S1",
        inames=("t",),
        domain=domain,
        assignee=Access("x", (V("t") + 1,)),
        expr=S("x", V("t")) + S("v", V("t") + 1) / 4,
        kind="assign",
        guard=None,
        where="hand_terms.py:coupled_pair",
        order=(0, 1),
    )
    return Term(
        name="coupled_pair",
        params=(("x", dense(V("n"))), ("v", dense(V("n")))),
        sizes=("n",),
        stmts=(kick, drift),
        post=None,
    )


@_kept
def spmv_term(exactness: str = "reassoc") -> Term:
    """Ragged CSR product, the reduction form.

    ``val`` and ``col`` are ragged in their second axis, whose bound at row ``r``
    is ``cnt[r]``; storage is flat and indexed through ``off``. The reduction's
    domain has the row as a leading dimension, so the bound can depend on it, and
    lowering turns that dimension into the parameter ``cnt_r``.

    ``exactness`` is the accumulation's floating-point contract, the tracer's
    choice for a ``Real`` reduction being ``reassoc``. Pass ``"exact"`` to see a
    reduction tree refused.
    """
    row_domain = isl.Set("[n] -> { [r] : 0 <= r < n }")
    reduction_domain = isl.Set(
        "[n, cnt_r] -> { [r, j] : 0 <= r < n and 0 <= j < cnt_r }"
    )
    body = S("val", V("r"), V("j")) * S("x", S("col", V("r"), V("j")))
    reduction = Reduction(
        op="sum",
        inames=("j",),
        domain=reduction_domain,
        body=body,
        exactness=exactness,
    )
    stmt = Stmt(
        id="S0",
        inames=("r",),
        domain=row_domain,
        assignee=Access("y", (V("r"),)),
        expr=reduction,
        kind="assign",
        guard=None,
        where="hand_terms.py:spmv",
    )
    ragged_real = ArrType(axes=(V("n"), V("cnt")), dtype=REAL, ragged=(False, True))
    ragged_index = ArrType(axes=(V("n"), V("cnt")), dtype=INT, ragged=(False, True))
    return Term(
        name="spmv",
        params=(
            ("off", dense(V("n") + 1, dtype=INT)),
            ("col", ragged_index),
            ("val", ragged_real),
            ("x", dense(V("m"))),
            ("y", dense(V("n"))),
        ),
        sizes=("n", "m"),
        stmts=(stmt,),
        post=None,
    )


@_kept
def spmv_accumulate_term() -> Term:
    """The same product written as an accumulation over a two-deep loop nest.

    ``y[r] = y[r] + val[r, j] * x[col[r, j]]`` with ``j`` an ordinary iname
    rather than a reduction iname. This is the shape a schedule reassociates:
    splitting ``j`` and running the pieces in parallel is only legal once the
    accumulation is marked ``reassoc``.

    ``expr`` is the whole right-hand side, ``y[r] + ...``, which is what
    ``kind="accumulate"`` means in :class:`~loopty.ir.term.Stmt`; lowering refuses
    a term that records the increment alone.
    """
    domain = isl.Set("[n, cnt_r] -> { [r, j] : 0 <= r < n and 0 <= j < cnt_r }")
    stmt = Stmt(
        id="S0",
        inames=("r", "j"),
        domain=domain,
        assignee=Access("y", (V("r"),)),
        expr=S("y", V("r"))
        + S("val", V("r"), V("j")) * S("x", S("col", V("r"), V("j"))),
        kind="accumulate",
        guard=None,
        where="hand_terms.py:spmv_accumulate",
    )
    ragged_real = ArrType(axes=(V("n"), V("cnt")), dtype=REAL, ragged=(False, True))
    ragged_index = ArrType(axes=(V("n"), V("cnt")), dtype=INT, ragged=(False, True))
    return Term(
        name="spmv_acc",
        params=(
            ("off", dense(V("n") + 1, dtype=INT)),
            ("col", ragged_index),
            ("val", ragged_real),
            ("x", dense(V("m"))),
            ("y", dense(V("n"))),
        ),
        sizes=("n", "m"),
        stmts=(stmt,),
        post=None,
    )


@_kept
def spmv_and_shift_term(order: str = "ps") -> Term:
    """:func:`spmv_accumulate_term` and a shift of ``off`` by one, in any order.

    ``order`` spells the body, one letter per statement:

    * ``p``, the product over ``(r, j)``, and ``q``, the same over ``(r, k)``;
    * ``s``, ``off[s] = off[s] - 1`` in a loop of its own, and ``r``,
      ``off[r + 1] = off[r + 1] - 1`` inside the row loop.

    So ``"sp"`` shifts first, and ``"psp"`` runs the product on both sides of
    the shift. The counts family ``cnt`` is not a parameter, so the row length
    ``cnt_r`` is computed from ``off``, which the shift rewrites. Which offsets
    the product reads through, and which ones bound its rows, is decided by the
    order of the statements.
    """
    product = spmv_accumulate_term().stmts[0]
    k = V("k")
    other_product = dataclasses.replace(
        product,
        inames=("r", "k"),
        domain=isl.Set("[n, cnt_r] -> { [r, k] : 0 <= r < n and 0 <= k < cnt_r }"),
        expr=S("y", V("r")) + S("val", V("r"), k) * S("x", S("col", V("r"), k)),
    )
    shift = Stmt(
        id="S0",
        inames=("s",),
        domain=isl.Set("[n] -> { [s] : 0 <= s < n + 1 }"),
        assignee=Access("off", (V("s"),)),
        expr=S("off", V("s")) - 1,
        kind="assign",
        guard=None,
        where="hand_terms.py:spmv_and_shift",
    )
    row_shift = dataclasses.replace(
        shift,
        inames=("r",),
        domain=isl.Set("[n] -> { [r] : 0 <= r < n }"),
        assignee=Access("off", (V("r") + 1,)),
        expr=S("off", V("r") + 1) - 1,
    )
    pieces = {"p": product, "q": other_product, "s": shift, "r": row_shift}
    stmts = tuple(
        dataclasses.replace(
            pieces[letter],
            id=f"S{position}",
            order=(position, *(0,) * len(pieces[letter].inames)),
        )
        for position, letter in enumerate(order)
    )
    return dataclasses.replace(
        spmv_accumulate_term(), name="spmv_and_shift", stmts=stmts
    )


@_kept
def two_output_term() -> Term:
    """``y[i] = 2 * x[i]`` and ``z[i] = x[i] + 1``: two statements, two outputs.

    The shape a differential test needs when it is handed an explicit
    ``reference``: covering one output and leaving the other unchecked has to be
    an error rather than a ``TESTED`` fact about half a kernel.
    """
    domain = isl.Set("[n] -> { [i] : 0 <= i < n }")
    first = Stmt(
        id="S0",
        inames=("i",),
        domain=domain,
        assignee=Access("y", (V("i"),)),
        expr=2 * S("x", V("i")),
        kind="assign",
        guard=None,
        where="hand_terms.py:two_output",
    )
    second = Stmt(
        id="S1",
        inames=("i",),
        domain=domain,
        assignee=Access("z", (V("i"),)),
        expr=S("x", V("i")) + 1,
        kind="assign",
        guard=None,
        where="hand_terms.py:two_output",
        order=(0, 1),
    )
    return Term(
        name="two_outputs",
        params=(("x", dense(V("n"))), ("y", dense(V("n"))), ("z", dense(V("n")))),
        sizes=("n",),
        stmts=(first, second),
        post=None,
    )


@_kept
def narrowed_second_statement_term() -> Term:
    """Two statements over one iname with different, unguarded bounds.

    ``b[i] = a[i]`` over ``0 <= i < n`` and then ``b[i] = 10 * b[i]`` over
    ``0 <= i < n - 1``. loopy gives an iname a single domain, so lowering has to
    run the shared loop over the union and cut the narrower statement back to its
    own domain; running the second statement over all ``n`` points scales the
    last cell that the term says it leaves alone. Every index stays in bounds, so
    nothing but the numbers gives the widening away.
    """
    wide = isl.Set("[n] -> { [i] : 0 <= i < n }")
    narrow = isl.Set("[n] -> { [i] : 0 <= i < n - 1 }")
    copy = Stmt(
        id="S0",
        inames=("i",),
        domain=wide,
        assignee=Access("b", (V("i"),)),
        expr=S("a", V("i")),
        kind="assign",
        guard=None,
        where="hand_terms.py:narrowed",
    )
    scale = Stmt(
        id="S1",
        inames=("i",),
        domain=narrow,
        assignee=Access("b", (V("i"),)),
        expr=S("b", V("i")) * 10,
        kind="accumulate",
        guard=None,
        where="hand_terms.py:narrowed",
        order=(0, 1),
    )
    return Term(
        name="narrowed",
        params=(("a", dense(V("n"))), ("b", dense(V("n")))),
        sizes=("n",),
        stmts=(copy, scale),
        post=None,
    )


def narrowed_reference(a: np.ndarray) -> np.ndarray:
    """The numpy reference for :func:`narrowed_second_statement_term`."""
    out = a.copy()
    out[:-1] *= 10
    return out


@_kept
def two_reductions_term() -> Term:
    """Two reductions into one array, with different exactness classes.

    ``y[r] = sum_j c[r, j]`` requests ``exact`` for its floating-point sum and
    ``y[r] += sum_k v[r, k]`` is ``approx``. Asking "what is the exactness of the
    accumulation into ``y``" has two answers here, and a transformation of one
    reduction has to be judged by *its* answer rather than by whichever one comes
    first.
    """
    rows = isl.Set("[n] -> { [r] : 0 <= r < n }")
    exact_domain = isl.Set("[n, m] -> { [r, j] : 0 <= r < n and 0 <= j < m }")
    approx_domain = isl.Set("[n, p] -> { [r, k] : 0 <= r < n and 0 <= k < p }")
    exact = Stmt(
        id="S0",
        inames=("r",),
        domain=rows,
        assignee=Access("y", (V("r"),)),
        expr=Reduction(
            op="sum",
            inames=("j",),
            domain=exact_domain,
            body=S("c", V("r"), V("j")),
            exactness="exact",
        ),
        kind="assign",
        guard=None,
        where="hand_terms.py:two_reductions",
    )
    approx = Stmt(
        id="S1",
        inames=("r",),
        domain=rows,
        assignee=Access("y", (V("r"),)),
        expr=prim.Sum(
            (
                S("y", V("r")),
                Reduction(
                    op="sum",
                    inames=("k",),
                    domain=approx_domain,
                    body=S("v", V("r"), V("k")),
                    exactness="approx",
                ),
            )
        ),
        kind="accumulate",
        guard=None,
        where="hand_terms.py:two_reductions",
        order=(0, 1),
    )
    return Term(
        name="two_reductions",
        params=(
            ("c", dense(V("n"), V("m"))),
            ("v", dense(V("n"), V("p"))),
            ("y", dense(V("n"))),
        ),
        sizes=("n", "m", "p"),
        stmts=(exact, approx),
        post=None,
    )


def csr_example() -> dict:
    """A tiny CSR matrix and a vector, as numpy arrays keyed by parameter name.

    Three rows with two, zero and three stored entries, which exercises the empty
    fiber that a ragged type has to allow.
    """
    off = np.array([0, 2, 2, 5], dtype=np.int32)
    col = np.array([0, 1, 0, 2, 3], dtype=np.int32)
    val = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    x = np.array([1.0, 10.0, 100.0, 1000.0])
    y = np.zeros(3)
    return {"off": off, "col": col, "val": val, "x": x, "y": y}


def csr_reference(off: np.ndarray, col: np.ndarray, val: np.ndarray, x: np.ndarray):
    """The numpy reference for :func:`csr_example`."""
    out = np.zeros(len(off) - 1)
    for r in range(len(off) - 1):
        for a in range(off[r], off[r + 1]):
            out[r] += val[a] * x[col[a]]
    return out


def coupled_pair_reference(
    x: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The numpy reference for :func:`coupled_pair_term`, run on copies."""
    x, v = x.copy(), v.copy()
    for t in range(len(x) - 1):
        v[t + 1] = v[t] - x[t] / 4
        x[t + 1] = x[t] + v[t + 1] / 4
    return x, v


def jacobi_reference(u: np.ndarray) -> np.ndarray:
    """The numpy reference for :func:`jacobi_term`, run in place on a copy."""
    out = u.copy()
    nt, nx = out.shape
    for t in range(nt - 1):
        for i in range(1, nx - 1):
            out[t + 1, i] = (out[t, i - 1] + out[t, i + 1]) / 2
    return out
