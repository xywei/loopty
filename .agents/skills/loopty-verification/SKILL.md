---
name: loopty-verification
description: Check Loopty kernel correctness, audit Lanky ledgers and explain schedule refusals. Use for proofs, claims, accuracy bounds, exactness, arithmetic contraction, compiler artifact checks and validating optimized code against a reference.
---

# Check each layer of evidence

Run the checks from the checkout with a small input fixture. Replace the
example path with the module containing your kernel and schedules.

```sh
lanky check examples/spmv.py
loopty run examples/spmv.py
```

1. Check the original domain, bounded indirections, disjoint writes and
   dependence order. Resolve refutations before comparing timings.
   Compare the traced body with the interpreter and compiled results with
   native execution. Record which inputs exercised each path.
2. Check every recipe. For a table, inspect equality over the reals,
   a unique fill, in-bounds use and ordering before reads. For a
   tabulation record the error bound and sample coverage. A sampled
   bound remains `tested`.
3. Read `ledger.support(fact).effective` to include the weakest dependency.
   List remaining assumptions. Add a Lanky `@claim` for a missing identity
   or postcondition and use `rewrite(where, by=claim)` to apply it.
   Follow [Lean setup](../../../docs/lean-checks.md) for proof attempts.
   Preserve the hypotheses, exactness class and original ledger.
4. For bitwise claims require a `decided` compiled-artifact fact alongside
   the semantic evidence. Inspect `schedule.artifact_facts()` for the actual
   build. Check GCC GIMPLE or LLVM IR for unexpected reassociation,
   contraction or substituted calls. Report a refuted line or an assumed
   check explicitly. OpenCL builds lack this artifact check.
5. Keep compiler version, ISA, flags and contraction permissions. Exact
   outputs use `-ffp-contract=off` and matching pragmas. Approximate outputs
   may permit fused operations. Avoid fast-math flags when order matters.
   Recheck after changing any build choice.

For numerical error use the unscheduled body with `loopty.verify.reference`
from the precision extra at increasing mpmath precision until results settle.
Exercise endpoints, tails and cancellation. Report maximum scaled relative
error, p99, mean bits of error and unsettled cell count. Validate specialized
paths separately with their actual input rounding and accumulation rules.
See [the ledger walkthrough](../../../docs/quickstart.md).
