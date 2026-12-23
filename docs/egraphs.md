# Searching for rewrites with equality saturation

Factoring `a[i] * x[j] + b[i] * x[j]` into `(a[i] + b[i]) * x[j]` saves a
multiplication. It also exposes a sum that Loopty can compute once per
`i` and reuse across all `j`. The experimental Python search can now compare
the original, the factored expression and its storage variants in one run.

An [e-graph](glossary.md#rewriting) keeps both forms of the expression.
A search can try more rules on either form, then propose one version to
compile. The identity above holds over real numbers. Rounding can change
the computed answer, so the example also checks numerical accuracy.

## Try it

Use a development checkout with a sibling `../lanky` containing
[`lanky.derivation` from Lanky PR #242](https://github.com/xywei/lanky/pull/242).
Run these commands from the Loopty root with a C compiler available.
Egglog is optional. The regular compiler and search work without it.

```sh
uv sync --group dev --python 3.13
uv pip install egglog==14.0.0
uv run --no-sync python -m scripts.egraph_probe
uv run --no-sync python -m pytest -q tests/test_egraphs.py
```

In the same environment, run this example from the repository root.
The [benchmark](../benchmarks/egraph_search.py) defines the kernel
`outer`, the Lanky claim `collect` and the inputs.

```python
from benchmarks.egraph_search import collect, fixture, outer
from benchmarks.experiments.egraphs import RewriteSearch
from benchmarks.experiments.search import search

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

1. [The proposal driver](../benchmarks/experiments/egraphs.py) builds a fresh graph for one
   assignment or one summand. It accepts binary sums and products of read-only
   `Real` array elements. An index can be a loop variable or one lookup
   through an immutable dense `Fin` array. For a lookup, search checks the
   table access domain and requires the declared bound to match the dense
   destination axis. Callers must supply valid `Fin` values.
   A unary `exp`, `sin` or `cos` of a supported arithmetic expression is
   one opaque leaf. Two such leaves share a value only if the whole call
   matches, including grouping and indices. No rule rewrites inside a call.
   Rules are unconditional Lanky equalities over `Real` using addition and
   multiplication. Nested reductions, conversions and conditional identities
   are outside this subset.
2. Egglog runs up to `rounds=4` rounds and extracts one expression by tree
   cost by default. Set `extractor="greedy-dag"` on `RewriteSearch` to
   count shared subexpressions. A larger tree may have fewer distinct
   operations, as in [this example](../tests/test_shared_extraction.py).
   Storage and loop costs enter after replay. Check the 10,000-row limit between rounds. A single round may
   temporarily exceed it, in which case the proposal is discarded.
   Lanky searches breadth first for a sequence of directed
   [`Schedule.rewrite` steps](../src/loopty/verify/rewriting.py) that produces that
   exact syntax. The defaults allow `depth=3` steps per path and
   `attempts=64` rule applications across paths, including refusals.
   A schedule step can rewrite several occurrences while the graph changes
   just one. If replay fails, the original search remains available.
3. [Search](../benchmarks/experiments/search.py) enumerates storage choices again on
   the replayed term, then applies any supplied loop schedules. A platform
   can rank the resulting candidates before the measurement budget cuts
   the list. The first two slots go to the original and the plain rewrite.
   Further slots take one representative per family in model order before
   repeats. For example, two split sizes of a precomputed table compete for
   the same slot, while a fused table gets a separate opportunity. Without
   a replay the existing ranking is unchanged.
4. `minimum_rewrite` accepts `tested`, `decided`, `proved` or `certified`.
   A rewrite request defaults to `tested`. The threshold applies to the
   effective evidence for rewrite rows, including their prerequisites.
   Exact storage steps still require at least `decided`. Artifact checks
   and the [numerical comparison](precompute-search.md#the-search) remain
   separate. Only the accuracy fixture is sampled.

## Scope of an equality

In the [diagonal example](../tests/test_scoped_replay.py), the statement
stores `a[i] * x[i] + b[j] * x[j]` only when `i == j`. Both reads of x
reach the same cell on every active instance. A proposal can therefore
factor x out. Its recipe records the permission explicitly.

```python
Schedule(diagonal).rewrite(diagonal.y, by=collect, equal_reads=True)
```

[The read checker](../src/loopty/verify/read_equivalence.py) requires a dense
input with no writer. It checks access bounds and subtracts the two access
maps on the active domain. If the guard changes to `i <= j`, the difference
contains off-diagonal instances and the checker can return a witness.
Replay checks the indices again, records their equality as an isl condition
and makes the rewrite depend on that condition. The permission never applies
inside a reduction. When the checked condition equates two variables,
the Lean script simplifies with that equality and the cited identity together.
This proves the step conditional on those premises. The read check and
the cited theorem retain their own evidence. Guards that depend on array values are outside search.

For a single top-level `approx` sum, search can instead factor inside its
body. For example, the [weighted rows benchmark](../benchmarks/egraph_search.py)
sums `a[j] * x[i,j] + b[j] * x[i,j]` over j. The factored sum exposes a
table of `a[j] + b[j]` shared across rows. The sum stays outside the graph.
Replay must preserve its binders, domain, original loop domain and
exactness. A triangular bound on j is allowed. The statement containing
the sum must itself be unguarded. Search skips exact sums, runtime masks,
and nested reductions. It never reorders the summation.

## Discover a two-pass contraction

The [contraction provider](../benchmarks/experiments/contractions.py) handles a separate
class of bounded sums. For an unguarded rectangular matrix output it matches
the roles of the two output indices and two reduction indices. It extracts
an alternative for A U Bᵀ and asks the ordinary rewrite machinery to replay
`lanky.known.two_passes` and keep U Bᵀ in a fresh temporary. It compares
the replayed nested sum to the graph before accepting the proposal. Exact
reductions, transposed reads and runtime masks are outside this rule.

```python
from benchmarks.sum_factorization import dense, fixture
from benchmarks.experiments.egraphs import ContractionSearch
from benchmarks.experiments.search import search

frontier = search(
    dense, inputs=fixture(32, 32), accuracy_inputs=fixture(),
    rewrite=ContractionSearch(dense.Y), budget=2, precompute=False,
)
```

To try blocked reductions too, pass
`rewrite=ContractionSearch(dense.Y, blocks=(8, 16, 32))` and use a budget
of at least five with precomputation disabled. The retained proposal
comes first. Each distinct positive width adds an ordinary schedule
that splits both reduction loops. The loops may have different extents
and partial final blocks. The e-graph still proposes only the algebraic
identity. Loopty constructs the splits after replay and checks them
through its usual schedule machinery. Call `proposals` to enumerate them
directly. The singular `propose` returns only the first alternative.

These schedule splits preserve loop order. The separate Lanky
[`blocked_sum` theorem](https://github.com/xywei/lanky/pull/245)
covers regrouping terms over the reals. It does not certify floating-point
partial sums or any particular generated binary.

Use the development version of Lanky with
[`two_passes` and `collect`](https://github.com/xywei/lanky/pull/244).
Import the former from `lanky.known` to replay the printed recipe.
Lean can prove both the library identity and the generated rewrite. A
tested reading of a Python annotation still limits the effective evidence
to `tested`. A stricter threshold reports the limiting prerequisite.

## Compare placements across expressions

Set `variants=2` on `RewriteSearch` to request up to two different
rewritten expressions. The preferred extraction is tried first. The graph
can return fewer alternatives, and a variant that cannot be replayed is
discarded. All targets share one rule-application budget. The default
`variants=1` preserves the original behavior.

Each replayed expression exposes its own precomputation and loop choices.
Search ranks the combined list under one timing budget. The original and
a plain rewrite keep their reserved slots. With a platform file the
measured cost model takes precedence. Without one, `rank_by_work=True`
uses the default relative arithmetic costs and charges one addition's
worth of work for each distinct load and store. This counts filling a
table as well as consuming it. It omits cache effects and loop scheduling.
Unknown sizes and ambiguous reduction multiplicities have no score.
This is only a ranking heuristic, so `predicted_ns` stays empty.
Without either option, search retains enumeration order within families.

## Repeated searches

Pass the same process-local `cache={}` dictionary to repeated calls of
`search`. Scalar proposals reuse rule indices for the same abstract expression,
rules, limits and extraction mode. Each hit checks the scope and replays
the named rules against the current schedule. C timing reuses executors for
matching translation units, sizes, target and platform identity. Each search
binds fresh buffers and recomputes accuracy and evidence. Clear the dictionary
when finished to release the entries.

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

The [Gaussian benchmark](../benchmarks/egraph_search.py) deliberately
repeats a factor across two products. The existing `gaussian_pairs`
kernels lack that opportunity with `collect`. Compare
against hand precomputation and existing search at equal budgets. Track
proof failures, planning time, compile time, error and warm execution time
separately. [Loopty #509](https://github.com/xywei/loopty/issues/509) tracks
the work.
