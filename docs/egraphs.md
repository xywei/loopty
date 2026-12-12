# Searching for rewrites with equality saturation

Factoring `a[i] * x[j] + b[i] * x[j]` into `(a[i] + b[i]) * x[j]` saves a
multiplication. It also exposes a sum that Loopty can compute once per
`i` and reuse across all `j`. The experimental Python search can now compare
the original, the factored expression and its storage variants in one run.

## Try it

Use a development checkout with a sibling `../lanky` containing
[`lanky.derivation` from Lanky PR #242](https://github.com/xywei/lanky/pull/242).
Run these commands from the Loopty root with a C compiler available.
Egglog is optional. The regular compiler and search work without it.

```sh
uv sync --group dev --python 3.13
uv pip install egglog==14.0.0
uv run --no-sync python scripts/egraph_probe.py
uv run --no-sync python -m pytest -q tests/test_egraphs.py
```

In the same environment, run this example from the repository root.
The [benchmark](../benchmarks/egraph_search.py) defines the kernel
`outer`, the Lanky claim `collect` and the inputs.

```python
from benchmarks.egraph_search import collect, fixture, outer
from loopty.egraphs import RewriteSearch
from loopty.search import search

frontier = search(
    outer,
    inputs=fixture(outer, 1024),
    accuracy_inputs=fixture(outer, 8),
    rewrite=RewriteSearch(outer.y, using=(collect,)),
    minimum_rewrite="tested",
    within=1e-12,
    budget=8,
)
print(frontier.table())
for drop in frontier.dropped:
    print(drop.gate, drop.reason)
```

See the [benchmark guide](../benchmarks/README.md) for comparisons against
existing search. A cheaper expression can still lose on a particular machine.

## How a proposal reaches the compiler

1. [Loopty](../src/loopty/egraphs.py) builds a fresh graph for one
   unguarded assignment. It accepts binary sums and products of read-only
   `Real` array elements indexed directly by loop variables. Each distinct
   array and index tuple has its own leaf. Rules are unconditional Lanky
   equalities over `Real` using the same two operations. Reductions, calls,
   conversions and conditional identities are outside this subset.
2. Egglog runs up to `rounds=4` rounds and extracts one expression by tree
   cost. Check the 10,000-row limit between rounds. A single round may
   temporarily exceed it, in which case the proposal is discarded.
   Lanky searches breadth first for a sequence of directed
   [`Schedule.rewrite` steps](../src/loopty/rewriting.py) that produces that
   exact syntax. The defaults allow `depth=3` steps per path and
   `attempts=64` rule applications across paths, including refusals.
   A schedule step can rewrite several occurrences while the graph changes
   just one. If replay fails, the original search remains available.
3. [Search](../src/loopty/search.py) enumerates storage choices again on
   the replayed term, then applies any supplied loop schedules. A platform
   can rank the resulting candidates before the measurement budget cuts
   the list. The original kernel keeps its baseline slot.
4. `minimum_rewrite` accepts `tested`, `decided`, `proved` or `certified`.
   A rewrite request defaults to `tested`. The threshold applies to the
   effective evidence for rewrite rows, including their prerequisites.
   Exact storage steps still require at least `decided`. Artifact checks
   and the [numerical comparison](precompute-search.md#the-search) remain
   separate. Only the accuracy fixture is sampled.

## What a proof hint establishes

The [probe](../scripts/egraph_probe.py) requires two named claims.

| Step | Value stored in y[i] |
| --- | --- |
| Source | a[i] × x[i] + b[i] × x[i] |
| `swap` | x[i] × a[i] + x[i] × b[i] |
| `factor` | x[i] × (a[i] + b[i]) |

For each step the probe checks that the [Lean obligation](lean-checks.md)
cites the corresponding claim ID and prints a hypothesis rewrite hint.
The development run produced **tested** rows. Generating a goal and hint
does not prove the claim.

On C with binary64 the 16 seeded cells gave a maximum relative error of
about 1.27e-16 against the high-precision source. At x = 0.25 and
a = b = 1e308 the original had zero measured error and the candidate
overflowed in a + b. Even a proof over the reals would leave this numerical
question open. Include adverse inputs in validation.

## Engine choices and scaling

- [Python egglog extraction](https://egglog-python.readthedocs.io/latest/reference/python-integration.html)
  offers a convenient optional Python experiment with tree and greedy DAG
  costs. Use it first. Its extractor can choose a form whose proof is
  expensive to reconstruct. Bound rounds, graph size, elapsed time and
  replay depth separately in a production provider.
- [Rust egg explanations](https://docs.rs/egg/latest/egg/struct.EGraph.html#method.explain_equivalence)
  are attractive once replay search dominates. Enable explanations before
  adding terms and translate each edge into a checked claim application.
  Forbid opaque trusted unions. A backend binding is worthwhile only if
  the saved search justifies its packaging and translation costs.
- [Lean egg](https://goens.org/publications/rossel-popl-26/lean-egg.pdf)
  explores equality saturation with proof reconstruction inside Lean.
  Evaluate it for a stuck mathematical subgoal, keeping Loopty in charge of
  stating that goal and tracking side conditions.
- [Guided equality saturation](https://arxiv.org/abs/2111.13040) motivates
  staged searches. First expose a repeated factor, then look for a legal
  table or loop placement. Avoid saturating algebra, layout, loop order
  and storage choices together.

## Next experiments

For guarded reads at f(i) and g(i), ask isl whether any active instance
has f(i) ≠ g(i). Require the same reaching write and keep the guard with
the equality. A fact valid inside a tile may fail on the tail. A data
premise such as x ≠ 0 needs separate evidence.

Before extending the search to `gaussian_pairs`, preserve reduction binder
scope and exactness and check any change in accumulation order. Compare
against hand precomputation and existing search at equal budgets. Track
proof failures, planning time, compile time, error and warm execution time
separately. [Loopty #509](https://github.com/xywei/loopty/issues/509) tracks
the work.
