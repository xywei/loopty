# Precompute, recompute, tabulate, and which pays on a machine

A numerical kernel often computes the same expensive value many times: a
Gaussian of the distance between two quadrature nodes, a Bessel function of a
pair's separation, a basis function at a node. Whether that value is better
computed where it is used, stored once in a table and read, or read from a
polynomial approximation, depends on the machine: on how much a special
function costs there against how fast memory delivers a table. The answer
changes between machines, and between problem sizes on one machine.

loopty treats each of these as a **schedule step**. The kernel's body stays the
math, written once; a schedule says where each part of it is computed:

| Step | What it does | Exact? |
| --- | --- | --- |
| `precompute(where, over=..., name=...)` | stores a part of a statement's value in a table over the axes it depends on, filled once, and reads it | yes: what the statement stores is unchanged |
| `substitute(table)` | the converse: computes a stored part where it is read again | yes |
| `tabulate(where, function, domain=..., ...)` | reads a special function from a piecewise polynomial inside a domain, calls it outside | no: approximate, with a sampled error bound |

Every step is checked when it is taken and states facts in the ledger, so a
fast schedule is never a guess about correctness. Which steps pay is then
**measured**, not guessed: a platform file records what operations and memory
cost on one machine, and a search times the candidates and returns the trade-off
between accuracy and wall time.

This page is the account of all of it: what each step does, when it pays, what
is proved about it and what is only measured.

## A first look

`examples/gaussian_pairs.py` has the kernel this page uses. Every element `e`
interacts with its neighbours `nbr[e, k]`, and at each of its nodes `q` and for
each right-hand side `m` it adds a Gaussian of the distance between two nodes
times a weight and the neighbour's value:

```python
@kernel
def pairs(u, nbr, cls, off, R, W, t, y):
    for e in y.dom:
        for q in y.dom[e]:
            for m in y.dom[e, q]:
                y[e, q, m] = reduce_sum(
                    gaussian(off[cls[e, k]] + R[q] - R[s], t)
                    * W[s]
                    * u[nbr[e, k], s, m]
                    for k in nbr.dom[e]
                    for s in W.dom
                )
```

The offset of a pair depends only on its class, `cls[e, k]`, one of a few. So
the factor `gaussian(...) * W[s]` depends on `(cls[e, k], q, s)` alone, and one
table holds it for every pair:

```python
fast = Schedule(pairs).precompute(pairs.y, over=(pairs.cls, pairs.q, pairs.s), name="G")
```

reads "precompute, for `y`, the part that depends only on `cls`, `q` and `s`,
as `G`". The schedule now runs a statement `G[c, q, s] = gaussian(off[c] + R[q]
- R[s], t) * W[s]` over the box of classes and node pairs, before everything
else, and `y` reads `G[cls[e, k], q, s]` where it computed the factor. The
`exp` calls drop from `ne * nk * nq * nq * nm` to `nc * nq * nq`.

```python
slow = fast.substitute(fast.G)        # the converse: the kernel as written again
```

## precompute

### Which part is stored

`over=` names the table's axes. Each is one of:

- a loop of the statement (`pairs.q`);
- the binder of a sum in it (`pairs.s`);
- an array of `Fin[m]` elements that nothing writes (`pairs.cls`): an axis of
  `m` cells, read where the part reads the array. This is how a table per
  element-pair class, per material, or per cell type is reached.

The statement's value is walked through the operations that are always
evaluated where they stand: a sum's body, sums, products, quotients, powers and
a call's arguments. It is never walked into a conditional, `and`, `or` or a
subscript. A subterm is a **part** when it

1. computes something (not a bare load or a constant) in a floating or complex
   type;
2. reads at least one axis;
3. reads no loop outside `over=` except inside an axis's own subscript
   (`cls[e, k]` reads `e` and `k` only to find the class);
4. holds no sum, and reads only arrays nothing writes, constant tables, scalar
   parameters and sizes.

The step stores the **largest** parts. A part is either a whole subterm or the
leading operands of a real sum or product: C computes `a * b * c` as `(a * b) *
c`, so `exp(x) * W[s] * u[...]` offers `exp(x) * W[s]` and the product is not
regrouped. `u[...] * exp(x) * W[s]` offers `exp(x)` alone. Identical parts at
the same subscripts share one table; several distinct parts need one name each,
`name=("G", "H")`, in the order the statement reads them.

### When it is refused

Before anything is rewritten, and with the reason in the user's terms:

- a precompute after any cast or storage step ("put precompute(...) before
  split(...)"); term steps come first, as `rewrite` does;
- no part reads only the axes: the message lists the largest subterms and the
  loops each reads besides, which is what `over=` would need;
- a part reads two different cells of one index array (`cls[e]` and
  `cls[nb[e]]`), since a table has one axis for it;
- an axis's extent names a loop (a sum over `j < i`): a triangle's table is
  not supported yet;
- an axis the part does not read: the table would repeat the part along it;
- a name the kernel already has.

### When it pays

A table pays when its cells are far fewer than the part's evaluations and
reading it is cheaper than computing the part. The platform measures the
cost of a special function, the cost of streaming through contiguous arrays
and the cost of gathering cells through an index array. A small table scanned
in order can beat repeated calls to `exp` or `erf`. A large table read at
random may cost more than recomputing its entries.

Between the two lies the middle: a table per outer iteration (per element),
filled and reused across the inner loops, then dropped. That is `precompute`
followed by the existing `fuse` of the table's fill into the statement's outer
loop and `contract` of the table to a window, which the search offers when the
table's first axis is the statement's outermost loop.

### What is proved

Each precompute adds rows to the ledger, made when the ledger is first asked
for (never on import):

| Row | Statement | Status |
| --- | --- | --- |
| `rewrite` | "precompute(...): G[c, q, s] holds ... and y reads G[cls[e, k], q, s] where it computed that: what y stores is unchanged, over the reals" | `decided` by a structural check; `proved` by Lean where Mathlib is installed |
| `single-assignment`, `definedness`, `monotone` of the table | the fill stores each cell once, every cell before any read, and nothing writes what it reads in between | `decided` |
| `in-bounds` of the fill's reads and of the table's reads | each read is a cell the array has | `decided` by type and isl |
| `precompute-bits` | the compiled `y` computes what it computed before | see below |

**The structural check** replaces every read of the table by what the fill
stores there, at the read's indices, and requires the result to be the
statement as written, node for node. Syntactic identity after that one
substitution is complete for the claim, given the table's own facts, which is
why the row is a decision and not a test. The converse step has the same row in
the other direction.

**The bits.** A table holds its part in the type the part is computed in where
it stands, and a leading operand is what C computes first, so an output
compared bit for bit (`Real.exact`), whose kernel is compiled without
multiply-add contraction, reads the same bits it computed before. That row is
`decided` and rests on the compiled-artifact fact (below), which checks that
the build really fused nothing. What it is worth is what that fact is worth:
`schedule.artifact_facts()` makes the artifact fact on request, and a ledger
that does not hold it counts the row as resting on a missing fact, so the row
reads `assumed` there until the artifact fact is added. Where an output allows
contraction (`Real`), a multiply-add the compiler fuses across the table's edge
may round once instead of twice. The row then says what is checked: on the
example inputs the two compiled runs differ at every cell by at most the
`reassoc` class's room, `1e-12 * (|value| + 1)`, the room another rounding of
the same arithmetic needs. It is `tested` by compiling both schedules, and its
provenance records the largest difference in units in the last place.

## The converse: substitute

`schedule.substitute(schedule.G)` computes a precomputed table where it is read
again: each read replaced by the fill at its indices, the fill and the table
taken out. It is a term step too, with a `rewrite` row decided by the same
check, resting on the table's facts. `Schedule(k).precompute(...).substitute(G)`
is the kernel as written again, statement for statement, and compiles to the
same bits.

## The storage-plan form

A part is a value that lives nowhere until a stage gives it a residence:

```python
schedule = Schedule(pairs)
part = schedule.part(pairs.y, over=(pairs.cls, pairs.q, pairs.s))
plan = schedule.storage(part)
plan.stage(name="G")                 # a table over the part's axes, global memory
fast = schedule.materialize(plan)    # the same as precompute(..., name="G")
```

Only one stage of global memory is lowered for a part in this pass; a local or
private table, a fill context or routed consumers are refused as unsupported,
as storage plans refuse what they cannot lower.

## tabulate

```python
quick = Schedule(pairs).tabulate(pairs.y, exp, domain=(-30.0, 0.0), degree=10, panels=64)
```

reads "tabulate `exp` in `y` over `[-30, 0]`, degree 10 on 64 panels". Each
call `exp(x)` in the statement becomes

    (P(x) if -30.0 <= x <= 0.0 else exp(x))

`P` picks the panel `x` falls in by a balanced tree of comparisons with the
panels' ends, and evaluates that panel's polynomial in `u = (x - center) *
scale` by Horner's rule. The coefficients are literals written with every
digit. The comparisons are false for a NaN, so a NaN and the infinities take the
call itself, bit for bit. Nothing new is lowered: a conditional value, a
comparison, sums and products are nodes the term already has, and C's `?:`
evaluates one branch.

**How the coefficients are made.** On each panel, the function is interpolated
at the Chebyshev points of the first kind in mpmath at 113 bits, the
interpolant written in the monomial basis of `u` (`u` in `[-1, 1]`), and each
coefficient rounded to binary64. The same arguments give the same bits.
`within=` instead of `panels=` takes the fewest power-of-two panels whose
sampled bound meets it.

**When it pays.** When the function is expensive on the machine (an `erf`
costs tens of multiply-adds on many machines), the argument stays in a domain
you can justify, and the output tolerates an absolute error near the bound. A
cheap function (`exp` with a vectorized libm) rarely loses to a comparison tree
and a polynomial; the search measures it.

**What is claimed.** `tabulate` is an approximate step: it never claims an
equality, and the output's class becomes `approx`. An output compared exact is
refused.

| Row | Statement | Status |
| --- | --- | --- |
| `tabulation-bound` | "exp(x) is read from a degree-10 table on 64 panels of [-30, 0] within 3.1e-16, absolute, at every x in [-30, 0], and computed directly elsewhere" | `tested`, with `goal_reached`: the points it evaluated |
| `tabulation-table` | the term holds the binary64 roundings of the coefficients computed at 113 bits | `decided`, by computing them again and comparing every bit |
| `exactness` | the output is compared at `approx` | `decided` by type |

The bound is sampled: the binary64 evaluation exactly as compiled (the same
comparisons, the same operations in the same order) against mpmath at 113 bits,
at each panel's Chebyshev extrema, its ends and their neighbouring binary64
numbers, and 64 drawn points. The claimed bound is twice the largest error found,
plus the rounding of one multiply-add per degree where the kernel may contract.
It is never `decided` or `proved`: sampling is evidence, not proof. A validated
enclosure of each panel's remainder would make it a decision (a follow-up).

## The platform file

The calibration tools and schedule search live in
[`benchmarks/experiments`](../benchmarks/experiments). Run the commands below
from the root of a source checkout with Loopty installed. The installed
`loopty` CLI handles checking and execution.

```console
$ python -m benchmarks.experiments platform measure --out this-machine.json
$ python -m benchmarks.experiments platform show this-machine.json
```

`python -m benchmarks.experiments platform measure` times kernels loopy compiles on the machine itself,
with the same toolchain, flags and contraction policy as user kernels, and
writes one JSON file (schema `loopty-platform/1`), to keep outside the
repository:

- **operators**: each tied to the real operation it implements and to what the
  build calls (`exp.f64`: `libm exp`), with the range its argument was drawn
  in, the nanoseconds per evaluation, and the same in multiply-adds (the cost
  over `fma.f64`'s);
- **memory**: the cache sizes, the stream rate `y[i] = a[i] + s * b[i]` at
  footprints from 4 KiB to 256 MiB, and the gather rate `y[i] = t[idx[i]]`
  from tables of 4 KiB to 64 MiB, which is what reading a precomputed table
  through an index array costs. A call of the compiled code through loopy's
  executor costs tens of microseconds in Python, which at a few kilobytes is
  all a call would measure: the smallest stream's call is timed as that
  overhead and taken off every rate, and a footprint whose call takes less
  than twice the overhead has no rate, only a note. So the rates of the
  smallest footprints, inside the first caches, are not resolved, and the
  model reads the smallest resolved rate there;
- **identity**: what the costs are costs of. The hardware's ISA, and the ISA
  the build actually uses, read off the compiler's macros under the exact
  flags: Python's default flags often build for the baseline ISA, so a machine
  with AVX-512 may run code without a multiply-add. The compiler, its flags,
  the C library and the versions of loopty and what it builds on.

The file's `key` hashes the identity alone. Measuring the same machine again
keeps the key and replaces the numbers; a different compiler, flag, C library,
ISA or version changes it. Times from two keys are never compared in one table.

The protocol: each kernel's first call (its build, unless loopy's caches held
it, and one run) kept apart, three untimed calls, three rounds of fifteen timed calls with the kernels shuffled
each round, the median of the rounds' medians and the interquartile range, and
`noisy` where calls vary by more than 5 %. Run it single-threaded on a quiet
machine (pin the process and set `OMP_NUM_THREADS=1`); the affinity and the
load average before and after are recorded. `--quick` measures fewer sizes, for
tests.

A platform file names a processor's ISA and caches: it is its user's file, kept
outside a repository. loopty's tests use a synthetic one.

## The search

```python
from loopty.math import exp
from benchmarks.experiments.search import search

frontier = search(
    pairs,
    inputs=make_inputs(ne=4096, nm=8),        # production sizes: the wall
    accuracy_inputs=make_inputs(),            # small: the error
    platform="this-machine.json",
    within=1e-12,                             # the relative error the application needs
    tabulate={exp: (-30.0, 0.0)},             # functions a table may stand for
    budget=32,                                # the most candidates timed
)
print(frontier.table())
print(frontier.best().recipe)
```

or from the shell:

```console
$ python -m benchmarks.experiments search examples/gaussian_pairs.py --kernel pairs --platform P.json \
      --within 1e-12 --sizes ne=4096,nm=8 --tabulate exp=-30:0 --json out.json
```

**The space.** The kernel as written, always. Every precompute of each floating
statement over one to four of its loops, its sums' binders and its index
arrays, whose parts exist and whose tables have fewer cells than the parts have
evaluations at the production sizes; the same parts over the same domain are
one candidate. The middle variant of a precompute whose first axis is the
statement's outermost loop. Each tabulation at degrees 6, 8, 10, 12 and 16, each
with the fewest power-of-two panels meeting `within` times the function's scale,
and the cheapest tabulation after each precompute. Each recipe of
`schedules={"name": lambda s: s.split(...)}`, applied after the term steps.

**The gates**, cheapest first:

1. *Construction.* A refused step drops its candidate, with the refusal.
2. *Proof.* The candidate's facts are put in a ledger and read through
   `Ledger.support`, never by their bare status. A refuted fact drops the
   candidate; so does an exact step's equality worth less than `decided`, a
   tabulation bound below `tested` or with no point reached, and an `assumed`
   fact the kernel as written does not have.
3. *The compiled artifact.* `refuted` drops the candidate; `assumed` (the check
   declined) passes, marked in the table.
4. *Accuracy.* Against the high-precision reference on the accuracy inputs; a
   largest relative error above `within` drops the candidate, with its error.
5. *The wall.*

**Accuracy** is measured against the math as written, evaluated by the term
interpreter in mpmath: inputs converted exactly, every operation and function in
high precision, each output cell evaluated at 128 and 256 bits and accepted
where the two agree to `2**-100`, else at 512 and 1024 bits; a cell that never
settles is excluded and counted. The error of a cell is `|got - ref| /
max(|ref|, 1e-3 * scale)`, `scale` the largest `|ref|` of the output, so a cell
near zero is measured against the output's scale. The table reports the
largest, the 99th percentile, and the mean bits of error, `log2(1 + ulps)`.

**The wall** is measured on the production inputs: each candidate's first call
through the executor reported apart ("first call"), three untimed calls, then
three rounds of seven timed calls with the candidates shuffled each round by a
fixed seed, so a drift of the machine spreads over all of them. The first call
is not a compile time: the accuracy and artifact gates have usually built the
same kernel already, and loopy keeps generated code and builds in caches on
disk, so it is the executor's checks and one run, plus a build only where no
cache held one. The wall excludes compilation. It includes the executor's
Python call, which the platform measures (`call_overhead_ns`, tens of
microseconds or less) and the table states; at small sizes that is most of the
wall. Two candidates are ordered only when their interquartile ranges are
disjoint and their medians differ by more than 3 % (`benchmarks.experiments.search.MARGIN`);
otherwise they tie, and a tie goes to the fewer steps. Within one process the
ranges of a few calls are tight enough to part at one or two percent, which
another run of the same build does not reproduce. Where the kernel as written
varies by more than 10 %, the run is marked noisy.

**The model** helps choose which candidates to measure when there are more
than `budget`. It predicts the larger of operation time (counts times the
platform's nanoseconds) and memory time (bytes read divided by the measured
rate). A rewrite search reserves slots for the source and plain rewrite,
then tries one representative per family before additional variants.
Predictions appear next to measured times and for each recipe left out.
Search reports the rank correlation and selects winners by measurement.

Ordinary reads use the stream rate at the full kernel footprint. Temporary
tables use the gather rate at the table footprint when available. One
exception on the C target is a small precomputed table scanned repeatedly in
order. For example, the [weighted row sum](../benchmarks/egraph_search.py)
can read `T[j] = a[j] + b[j]` from start to finish for each row `i`. With
`n` rows and `m` columns, the model charges the first `8*m` bytes at the
full-footprint stream rate and the remaining `8*m*(n-1)` bytes at the stream
rate for an `8*m`-byte footprint. This counts every read. For footprints
below the smallest resolved measurement, it uses that measurement.

This estimate requires all precomputed tables together to fit in half
the reported L1 data or unified cache, leaving room for other streams.
All must store `Real` values with known positive sizes. The table axes must
be the innermost source loops in order, with at least one outer loop
repeating the scan. A single unguarded reduction can supply inner loops.
Indirect reads such as `T[cls[i]]`, broadcasts such as `T[i]` across
`j`, guarded loops, one-pass reads and unknown cache sizes keep the
usual gather estimate. Actual cache residency and the loop order after
scheduling can differ from this source-level prediction.

**The result** is a `Frontier`: every measured point, the Pareto set (a point is
dominated when another is no worse in error, no slower under the tie rule, and
better in one), what was dropped at which gate and why, `best(within)` (the
fastest point within the target; a tie goes to the fewer steps, the kernel as
written first), `table()` in Markdown and `to_json()`. Each point carries the
Python that rebuilds its schedule:

```python
Schedule(pairs).precompute(pairs.y, over=(pairs.cls, pairs.q, pairs.s))
```

Paste the best recipe into the kernel's file as that platform's schedule, a
dictionary keyed by the platform's label for example, and keep the kernel as
written as the fallback. `lanky check` checks the pasted schedule like any
other. `python -m benchmarks.experiments search --compare A.json B.json` prints each platform's best
recipe, one platform at a time.

## The compiled-artifact check

```python
facts = schedule.artifact_facts()          # on the schedule's example inputs
```

A fact about a term can be broken by the compiler: a sum the term keeps in
source order reassociated by a vectorizer, a multiply and an add fused into one
multiply-add, a library function replaced by a vector or a finite-only variant.
Systems that verify down to machine code have found exactly this, a property
proved of the source and broken by the compiler, caught only by reading the
intermediate code and the machine code. `artifact_facts` reads them, for the C
build, with GCC or clang:

1. The schedule is compiled on its example inputs as the executor compiles it,
   and the loaded library, its source and its kernel symbol are found.
2. The same source is built again with the identical command plus a dump option
   (GCC's `-fdump-tree-optimized`), and the rebuilt symbol's machine code is
   compared with the loaded one's, so the dump is bound to the build that runs;
   where they differ, the check declines. With clang the library is rebuilt
   with the identical command and its machine code compared the same way, but
   the LLVM IR comes from a separate `-S -emit-llvm` compile of that command:
   the machine code read is bound to the build that runs, and the IR only by
   being the same command on the same source.
3. In the kernel's function only: floating reductions that reassociate
   (`.REDUC_PLUS`, an LLVM `fadd reassoc`; `.FOLD_LEFT_PLUS` keeps order and is
   allowed), fused multiply-adds (`.FMA`, `llvm.fmuladd`, and `vfmadd*` or
   `fmadd` in the machine code), the effective flags (`-fassociative-math`,
   `-ffinite-math-only`, `-ffp-contract=fast` where the kernel pins contraction
   off) and the imports (`*_finite`, vector `_ZGV*` variants). The flag is read
   on its own: GCC keeps the kernel's `#pragma GCC optimize ("fp-contract=off")`
   against a command-line `-ffp-contract=fast`, so such a build fuses nothing in
   the kernel and is refuted on the flag anyway, which errs toward refuting.

It states one `compiled-artifact` fact, for example "the C build of pairs (gcc
14.2.1, -O3 -fwrapv -fno-math-errno -ffp-contract=off ...) keeps every exact
accumulation in source order, fuses no multiply-add, enables no unsafe
floating-point optimization, and calls exp from the C library in scalar IEEE
form". It names as called only the functions the build imports; one the build
computes itself, as `sqrt` is the processor's instruction where a call sets no
`errno`, is named apart: "computes sqrt in its own code, with no library
call". It is
`decided` at the trust class of a decision procedure for what it reads, and
rests on one `assumed` fact: GCC reassociates only under
`-fassociative-math`, LLVM only where an instruction carries `reassoc`, and
neither fuses where its intermediate code shows no fused operation. It is
`refuted` with the offending line as the witness, and `assumed` where it
declines: an OpenCL build (the device compiler is not read in this pass), a
build loopy does not expose, a dump not bound to the build, or a reassociating
construct in a kernel that also has an accumulation free to reassociate, which
the check cannot attribute.

## What is proved and what is only measured

| Claim | Evidence |
| --- | --- |
| a precompute or its converse leaves what the statement stores unchanged, over the reals | decided by the structural check; proved by Lean with Mathlib |
| a table is filled once, in bounds, before it is read | decided |
| the compiled code computes the same bits after a precompute (exact output) | decided, resting on the compiled-artifact fact; worth `assumed` in a ledger that does not hold that fact |
| the same within roundoff, where contraction is allowed | tested on the example inputs, the largest difference in units in the last place recorded |
| a tabulation's error is within its bound | tested by sampling, with the points counted |
| a tabulation's coefficients are the ones computed | decided |
| the compiled build keeps order, fuses nothing, calls IEEE functions | decided by reading the build, resting on the compilers' documented semantics (assumed) |
| a candidate's error against the reference | measured on the accuracy inputs |
| a candidate's wall time, a platform's costs | measured; never facts |

Never describe a tabulated result as exact, and quote bit-for-bit agreement only
where the compiled-artifact fact is `decided`.

## Limits of this pass

- Tables over non-box domains (a triangle, ragged rows), and local or private
  tables.
- Reordering reductions. Optional rewrite search supports factoring within
  one approximate sum while preserving its iteration order.
- Tables in a narrower type (float32) as an approximate step.
- Inferring a tabulation's argument range; it is given.
- Searching loop schedules: casts come from the recipes given.
- Two precomputes of one statement combined in one candidate.
- Multithreaded C and device timing; reading a device compiler's code.
- A fill runs over the table's whole box, including cells no read uses (a
  class no pair has, the diagonal of a sum over `s != q`). A part with a
  partial function, `1 / (R[q] - R[s])`, `log`, `sqrt`, is then evaluated
  where the kernel as written never evaluated it. The compiled IEEE result
  there is never read; an interpreter run of the scheduled term in high
  precision, or a definedness check of the fill, can still object to it.
  Guarding the fill with the reader's domain, where that is not a box, is
  not done.
- A tabulation's bound is absolute. Where the function is small on part of
  its domain (`exp` near -30), an absolute bound sized from the largest value
  is a large relative error there, and only accuracy inputs that reach that
  part of the domain show it; the range of arguments they reached is not
  reported.
- Operator costs at `2**14` elements: the cheapest operators (add, multiply)
  net about the call's overhead there, and two measurements of one machine
  moved by about 20 %. Such entries are marked not resolved; measure again
  before reading a small difference.

## Optional rewrite search

In Python, `rewrite=RewriteSearch(outer.y, using=(collect,))` asks egglog
for a cheaper expression and Lanky for a sequence of named claims that
Loopty can replay. Factoring `a[i] * x[j] + b[i] * x[j]` exposes the sum
`a[i] + b[i]` for precomputation over `i`. Search tries storage choices on
the rewritten term as well as the original. The Gaussian reduction above
is outside the current subset.

The `minimum_rewrite` threshold defaults to `tested` for these requests.
It measures the effective evidence for rewrite rows. The numerical
`within` test still applies. See [e-graph proposals and proof hints](egraphs.md)
for installation, a runnable example and the overflow counterexample.

## Related work

- **Herbie and its 2.x platforms (Chassis).** Real-semantics rewriting, a
  platform as a table of target operators tied to the real operators they
  implement with costs, ground truth from interval arithmetic on sampled
  inputs, and a Pareto set of accuracy against cost. Here the platform's costs
  are measured, memory and loops are first class, and the candidates are
  compiled and timed.
- **Proof-gated agent landing (Selune).** Evidence levels kept apart, proof
  credit only after a kernel audit, and IR and disassembly gates that caught a
  compiler breaking a property proved of the source. lanky's statuses, trust
  classes and axiom audit already keep the levels apart; the compiled-artifact
  check is the IR and disassembly gate.
- **Exo, Halide, TVM and Ansor.** Schedules apart from algorithms, hardware as
  libraries, and autoscheduling by measured search.
- **Tensat, Isaria, Diospyros.** E-graphs for tensor graphs and vector code.
- **Icing.** Optimizations that change floating results, licensed and tracked
  explicitly, which is the spirit of an approximate step carrying its bound.
