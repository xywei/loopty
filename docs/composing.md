# Compose checked transformations

A recipe is an ordinary function from a schedule to a schedule for the
same source. Two higher-order functions in
[`loopty.stdlib.transforms`](../src/loopty/stdlib/transforms.py) let you
combine recipes and try them independently. Run the examples below from
a Loopty checkout.

## Build one recipe out of two

`compose(f, g)(s)` calls `g(f(s))`. Steps run in the order you write them.
Here a single recipe factory works for both a [transpose](../examples/reshape_layouts.py)
and a [matrix product](../examples/typed_gemm.py).

```python
from examples.reshape_layouts import transpose
from examples.typed_gemm import matmul
from loopty import Schedule
from loopty.stdlib.transforms import compose, variants

def block(i, j, rows, cols):
    return compose(
        lambda s: s.tile(i, j, rows, cols),
        lambda s: s.tag({i.inner: "ilp", j.inner: "ilp"}),
    )

for kernel in (transpose, matmul):
    recipe = block(kernel.i, kernel.j, 2, 4)
    plan = recipe(Schedule(kernel))
    print(plan.history)
```

The same handles name loops across the two steps. The tile creates
the inner loops, so reversing the order fails. Grouping steps is free.
For ordinary pure transforms, `compose(compose(f, g), h)` and
`compose(f, compose(g, h))` perform the same three calls.
`compose()` is the identity and returns its argument unchanged.

## Lift application over a family

`variants(base, recipes)` takes a mapping or stream of named recipes.
It yields each name with the result of applying its recipe to the
original base. This is useful when the next step depends on a parameter.

```python
base = Schedule(matmul)
options = {
    "plain": compose(),
    "short": block(matmul.i, matmul.j, 2, 4),
    "square": block(matmul.i, matmul.j, 4, 4),
}
for name, plan in variants(base, options):
    print(name, plan.history, [fact.status for fact in plan.facts()])
assert base.history == ()
```

The iterator evaluates one recipe per request, in input order. A stream
of pairs preserves even repeated names. Labels live outside the schedule,
so they do not affect its key or add evidence. The caller chooses which
results to compile, compare or benchmark.

## Keep a refusal and its witness

A [Jacobi step](../examples/stencil_skew.py) depends on the preceding time
step. Here the checker rejects tiling before skewing. Reversing the two
steps gives a legal schedule.

```python
from examples.stencil_skew import jacobi
from loopty import IllegalCast

stencil = Schedule(jacobi, sizes={"nt": 16, "nx": 16})

def tile(s):
    return s.tile(jacobi.t, jacobi.i, 8, 8)

def skew(s):
    return s.skew(jacobi.i, by=jacobi.t)

try:
    next(variants(stencil, {"direct": tile}))
except IllegalCast as error:
    print(error, error.witness)

legal = compose(skew, tile)(stencil)
assert len(legal.history) == 2
```

An exception ends iteration. The original exception carries a note naming
the variant, and a rejected cast retains its fact and witness. To keep
going after a specific refusal, iterate over `options.items()` and handle
that exception around each `recipe(base)` call.

A recipe must return a schedule for the same source. Use the incoming
schedule's checked methods so earlier steps and their evidence survive.
These helpers neither establish equivalence of arbitrary Python functions
nor upgrade tested claims to proofs.

## Compute an intermediate at its reads

The dispatch example multiplies item counts by pick times and then sums
each row. Name the row loop in each call and the array that carries the
products between them.

```python
from examples.steps.step_50 import load
from loopty.stdlib.transforms import fuse_producer

combined = fuse_producer(
    Schedule(load), load.multiply.i, load.row_sum.r, inline=load.weighted,
)
assert combined.substituted == ("weighted",)
```

The recipe first calls `fuse` to check whether bringing the two visits
to each row together respects dependencies. Then `substitute` checks
that a pointwise definition covers every read and its inputs still
have the same values when read. Inspect `combined.facts()` to see the
separate obligations. A repeated read may now repeat computation.
