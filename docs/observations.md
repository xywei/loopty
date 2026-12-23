# What agrees, and under which assumptions?

Two schedules can run statements in the same order while using different
memory slots. Two expressions can agree in exact arithmetic while returning
different floating-point values. Choose the observations that matter to
your application and inspect each answer separately.

## Compare two storage choices

In the [flux example](../examples/fusion.py) a loop writes an intermediate
array `f`. The next loop reads nearby entries. After fusion we can keep
the live entries in three slots or four. Compare both recipes from one
source schedule in a development checkout.

```python
from functools import partial
from examples.fusion import burgers_rhs as p
from loopty import Schedule
from loopty.schedule.order import compare_order
from loopty.schedule.slots import compare_slots
from loopty.stdlib.observations import compare

def fuse(s):
    return s.fuse(p.flux.j, p.divergence.i, shift=1)

def windows(s):
    return compare(
        s.contract(p.f, lambda j: j % 3),
        s.contract(p.f, lambda j: j % 4),
        order=compare_order,
        slots=partial(compare_slots, array=p.f),
    )

base = Schedule(p)
report = windows(fuse(base))
assert report.results["order"].equal
assert not report.results["slots"].equal
print(report.results["slots"].witness)
```

For example, logical index 3 maps to slot 0 in one recipe and slot 3
in the other. The checker can return any differing access. The order
comparison covers strict precedence between statement instances. The
slot comparison covers logical coordinates at active accesses. Neither
checks physical allocation size or runtime.

`compare` applies every named check and retains its result, including
any witness. `report.equal` requires every result's `.equal` to be true.
An unsupported comparison raises its original exception. You can pass
`partial(compare, order=compare_order, slots=...)` with a bound slot
comparator to a [recipe law](laws.md).

## Trace a conditional result

For `n <= 3` the two placements agree on all accessed cells. The schedule
now has a caller requirement. Inspect one decision made after adding it.

```python
from loopty.stdlib.observations import dependencies

small = fuse(base.assume(p.n <= 3))
assert windows(small).equal
facts = small.facts()
decision = next(f for f in facts if f.kind == "monotone")
trace = dependencies(facts, decision.id)
print(trace.fact.statement, trace.fact.status.value, trace.support.text)
for premise in trace.support.under:
    print(trace.path_to(premise))
```

The selected fact describes the order check for fusion. Its own status
is `decided`. Its support includes the size assumption. The two comparison
results above are separate observations on this restricted domain.

[`dependencies`](../src/loopty/stdlib/observations.py) uses Lanky's
`Ledger.support` for effective status, including conditional proofs,
runtime check scope and circular dependencies. It follows the recorded
`rests_on` edges from one fact. `reached` includes the target and the
available prerequisite facts. `missing` lists cited IDs absent from the
supplied ledger. `path_to(id)` gives one shortest path to a reachable ID,
including missing IDs. Unrelated IDs raise `KeyError`.

Inspect the full ledger for the claim of interest. A missing prerequisite
can mean that a supporting claim lives in another file. Repeated IDs follow
Lanky's replacement semantics. A passing result applies only with its
premises. This inspection does not add new proofs or discharge assumptions.

## Compare exact arithmetic and a numerical run

A reassociated sum can lose a unit in FP64. Here both implementations run
on one explicit input triple, once with rational arithmetic and once with
binary floating point.

```python
import numpy as np
from loopty.stdlib.observations import compare, compare_outputs, compare_rational

def left(x, y, z):
    return (x + y) + z

def right(x, y, z):
    return x + (y + z)

point = (10**16, -(10**16), 1)

def fp64(f):
    return np.array([f(*map(float, point))], dtype=np.float64)

report = compare(
    left, right,
    rational=lambda a, b: compare_rational(a, b, points=[point]),
    binary64=lambda a, b: compare_outputs(fp64(a), fp64(b), exactness="exact"),
)
assert report.results["rational"].equal
failure = report.results["binary64"].witness
assert (failure.left, failure.right) == (1.0, 0.0)
```

| Check | Scope |
| --- | --- |
| `compare_rational` | Evaluates exact scalar functions at a **finite, nonempty** collection of supplied points. Each argument is passed as a `Fraction`. Inputs and outputs must be Python integers or `Fraction` values. Authors must keep intermediate operations exact. An internal conversion to float and back cannot be detected. |
| `compare_outputs` | Compares actual arrays with the same shape and dtype. A difference identifies the first disagreeing cell or a shape or dtype mismatch. The second argument is the reference for tolerances. |

The [numerical policy](../src/loopty/verify/tolerance.py) compares floating-point
bits for `exact`, distinguishing signed zeros and accepting matching NaNs.
`reassoc` and `approx` use the reference magnitude plus one, scaled by
`1e-12` or `1e-6` respectively, for finite floating-point values. Tolerance
agreement can be directional and is generally nontransitive.

Agreement on a finite rational sample leaves all other inputs open.
For symbolic reasoning see [Lean checks](lean-checks.md). For comparing
two orders of execution plan edits see [transform contracts](contracts.md).
