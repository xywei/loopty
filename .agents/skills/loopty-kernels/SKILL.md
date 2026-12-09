---
name: loopty-kernels
description: Write, check, tune and port numerical kernels with loopty. Use when writing a loopty kernel, deciding whether to precompute a table or recompute a value, tabulating a special function, or tuning a kernel for a machine with `loopty platform measure` and `loopty search`.
---

# Writing and tuning kernels with loopty

## When to use

Writing, tuning or porting a numerical kernel with loopty: a sum over pairs,
quadrature nodes, neighbours or modes, where some factor is expensive (a special
function, a power, a division) and the question is where it is computed.

## 1. Write the math, not the optimization

The kernel body is the formula as an engineer would write it: one statement per
quantity, `reduce_sum` for sums, `loopty.math` for functions, helpers for
repeated subexpressions. Do not build tables by hand, hoist by hand, reorder a
sum for speed or replace a function by an approximation in the body. Those are
schedule steps, and the body stays the reference every step is checked against.

Pick each output's class honestly: `Real.exact` where the bits must match the
native run (no reassociation, no contraction), `Real` where a few ulps are fine.
An approximate step (`tabulate`, `rewrite`) is refused on an exact output.

## 2. Check it

```console
$ lanky check FILE
$ loopty run FILE
```

Nothing may be refuted. Read every `assumed` row and its reason: an assumption
you did not mean to make is a bug in the kernel or its types.

## 3. Measure the machine once per class

```console
$ loopty platform measure --out this-machine.json
```

On the machine the kernel will run on, single thread, pinned, nothing else
heavy running. Keep platform files outside the repository: they name the
processor. Measure again after changing the compiler, its flags or the C
library; the file's key changes with them, and times from two keys are never
compared in one table.

## 4. Search, do not guess

```console
$ loopty search FILE --kernel NAME --platform this-machine.json --within TOL \
      --sizes ne=4096,nm=8 --tabulate exp=-30:0
```

or `loopty.search.search(...)` from Python. Set `TOL` by what the application
needs, not the tightest possible. Give `--tabulate` (or `tabulate=`) only with an
argument range you can justify from the math; outside it the function itself is
called, so a wrong range costs time, not correctness. The file defines
`make_inputs(**sizes)` for the production sizes and `example_inputs()` for the
small ones the error is measured on.

## 5. Read the frontier

`frontier.table()` lists every measured point, the Pareto set of error against
wall, and what each gate dropped and why. Take the fastest point within the
target (`frontier.best()`), paste its recipe into the kernel file as that
platform's schedule (a dictionary keyed by the platform's label is fine), and
keep the kernel as written as the fallback. `lanky check` checks the pasted
schedule like any other.

## 6. Evidence rules

- An exact step (`precompute`, its converse `substitute`) must reach `decided`
  or `proved` in the ledger, read through `Ledger.support`, not its bare status.
- An approximate step (`tabulate`) carries a `tested` bound with the points it
  reached, and its output is `approx`. Never describe a tabulated result as
  exact.
- Quote bit-for-bit agreement only with a `decided` `compiled-artifact` fact
  (`schedule.artifact_facts()`): the compiler can break what the term promises.

## 7. Report timings honestly

With the platform's label and key, cold (first call) and warm apart, median and
interquartile range, and the noisy mark where the search set it. Never put
seconds from two platform keys in one table.

## 8. Refusals are information

A refused step says why and usually what to change ("put precompute(...)
before split(...)", "over= would need e too", "a triangle's table is not
supported yet"). Change the kernel or the recipe. Do not route around a check.

## 9. Recipes worth knowing

- **A table per class**: `precompute(k.y, over=(k.cls, k.q, k.s))`, where `cls`
  is an index array of `Fin[m]` elements and the factor depends on the class
  and two nodes only.
- **The middle**: a table per outer iteration, filled and reused across the
  inner loops: `precompute` over axes beginning with the outermost loop, then
  `fuse` of the table's fill into that loop and `contract` of the table.
- **Tabulating an expensive function**: `tabulate(k.y, erf, domain=(lo, hi),
  within=1e-13)` where `erf` costs tens of multiply-adds on the machine.
- **Recomputing a stored intermediate**: `substitute(fast.G)`, the converse of a
  precompute, when memory is the bottleneck.

The account of every step, its facts and the search is
`docs/precompute-search.md`; `examples/gaussian_pairs.py` has each recipe.
