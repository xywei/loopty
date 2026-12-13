---
name: loopty-kernels
description: Write, check, tune, time and port numerical kernels with loopty and lanky. Use when writing a loopty kernel; deciding whether to precompute a table, recompute a value or tabulate a special function; measuring a machine with `loopty platform measure` or searching schedules with `loopty search`; reporting a kernel's accuracy or wall time; or running a kernel on an OpenCL device.
---

# Writing and tuning kernels with loopty

The long accounts are in the docs; this page says what to do and in which
order. Read [docs/precompute-search.md](../../../docs/precompute-search.md)
before tuning, [docs/quickstart.md](../../../docs/quickstart.md) for reading a
ledger, [docs/storage-plans.md](../../../docs/storage-plans.md) for where
values live, [docs/lean-checks.md](../../../docs/lean-checks.md) for what Lean
checks, and [docs/device-runs.md](../../../docs/device-runs.md) before a device
run.

Numbers credited to "the pilot" come from searches of
`examples/gaussian_pairs.py` on two x86-64 server classes, an older AVX one
without FMA and a recent AVX-512 one, both built for baseline x86-64. They
show what changes between machines, not what yours will do.

## 1. Start from the real-semantics program

- Write the body as the math: one statement per quantity, `reduce_sum` for
  sums, `loopty.math` for functions, helpers for repeated subexpressions. The
  body is the reference every schedule step is checked against.
- Do not build tables, hoist, reorder a sum or approximate a function in the
  body. Those are schedule steps.
- Put an invariant factor first in a product. `precompute` stores whole
  subterms or leading operands and never regroups: `G(d) * W[s] * u[...]`
  offers `G(d) * W[s]`, while `u[...] * G(d) * W[s]` offers only `G(d)`.
- Give each output its honest class. `Real.exact` means bit for bit: no
  reassociation, no contraction, no approximate step. A sum whose body calls a
  function or divides is `approx` whatever its arrays are typed.
- Give the file `example_inputs()` (small) and `make_inputs(**sizes)`
  (production sizes). Make sure the inputs reach the expensive path: arguments
  that underflow `exp` to zero time no `exp` at all.
- Take term steps (`precompute`, `substitute`, `tabulate`, `rewrite`) before
  any cast (`split`, `tile`, ...). A term step after a cast is refused.

## 2. Keep the proofs

```console
$ lanky check FILE        # the ledger; nothing may be refuted
$ loopty run FILE         # compiled against native, at each output's class
```

- **Checked for you.** In-bounds reads, disjoint writes and dependence order
  (isl); indirections and exactness classes (type); the trace against the body
  (interpreter, `tested`); each cast as it is taken; each precompute's or
  substitute's equality over the reals (`decided` by a structural check,
  `proved` where `lanky[lean]` and Mathlib are installed); a table's facts
  (stored once, in bounds, before every read); a tabulation's bound (`tested`,
  with the points it reached).
- **Add a statement** (`@claim` from `lanky`) when a row comes back `assumed`
  and you know why it holds, when a math step needs an identity
  (`rewrite(where, by=claim)`), or when a caller relies on a postcondition.
  Then install `lanky[lean]` and try to prove it.
- **Read what a fact is worth** through `Ledger.support(fact).effective`, the
  weakest status over everything it rests on, never the bare status.
- **Never upgrade a status by relabelling.** `tested` is not `proved`; a
  sampled bound is not a proof; moving a conclusion into a hypothesis proves
  nothing; retyping an output to dodge a refusal changes the claim, not the
  evidence. Never edit a ledger.
- **A refusal is information.** It names the reason and usually the fix ("put
  precompute(...) before split(...)", "over= would need e too"). Change the
  kernel or the recipe; never route around a check.

## 3. Precompute or recompute: one storage question

| Step | Exact? | Use when |
| --- | --- | --- |
| `precompute(where, over=..., name=...)` | yes | a part is read far more often than it has distinct values, and a read is cheaper than computing it |
| `substitute(table)` | yes | the converse: the table is large, read at random far from its fill, and the part is cheap |
| `part(...)`, `storage(part).stage(...)`, `materialize(plan)` | yes | the same as `precompute`, as a storage plan (one global stage only, for now) |
| precompute, then `fuse` the fill and `contract` the table | yes | a table per outer iteration fits in cache where the full table does not |
| `tabulate(where, f, domain=..., within=...)` | no, `approx` with a bound | `f` is expensive on this machine and its argument range is justified |

Estimate before you search, then let the search decide:

- **Reuse:** evaluations of the part over cells of the table. A table per
  class of `nc` cells serving `ne * nk * nm` evaluations per node pair pays
  almost anywhere; a table per pair reused only across `nm` right-hand sides
  pays only if a read is much cheaper than the part.
- **Special-function cost against read cost**, both from the platform file.
  In the pilot, `exp` cost 2.6 ns on a recent AVX-512 server and 8.5 to 10.3 ns
  on an older AVX server; a random read from a 4 KiB table cost 0.3 to 0.6 ns,
  from a 64 MiB table 2.6 and 8.3 ns. A random read far out of cache costs
  about one `exp`; a read in order or from cache costs a small fraction of it.
- **Bytes per flop:** the more you precompute, the more bytes and the fewer
  operations. If the kernel already moves more bytes per flop than the machine
  balance (stream rate over multiply-add rate), a table read adds to the
  bottleneck; recompute instead.
- **Reuse distance and cache fit:** the bytes touched between a cell's fill
  and its reads decide which level serves the read. A table filled over the
  whole domain and read later comes from memory once it outgrows the last
  cache.
- **Measure anyway.** In the pilot a 268 MB per-pair table, read from memory,
  still beat recomputing `exp` (about 10 ms of traffic against about 260 ms of
  `exp`), and the per-element middle variant, with the shorter reuse
  distance, never won: the fused loop vectorized worse.

## 4. Compare schedules per platform

The human or agent chooses the optimization strategy. Use Loopty to
build, check, run and measure the proposals. Keep the search policy, trial
history and learned preferences in the experiment or an external driver.
The CLI below is one option. A small hand-written comparison is fine too.

### Running an agent-led experiment

1. Fix the workload, numerical permissions, reference, execution mode,
   budget and target metric before looking at timings. Keep a control.
2. State a hypothesis and propose schedules in the experiment script.
   For [extension GEMMs](../../../docs/loopy-extensions.md), inspect
   `problem.explore(proposals)` for refusals. Use `problem.build(s)`,
   `kernel.explain()` and `kernel.prepare(...)` to inspect and run a choice.
   To measure your own list, pass it directly to `problem.tune` with
   explicit reference, tolerances and a budget covering the list.
3. Compare equivalent end-to-end work, including postprocessing, using
   the same buffers, timing mode and synchronization. Validate each output.
   Distinguish structural checks, proof results and numerical tests.
4. Decide what to try next outside Loopty. For example, compare an unroll
   factor of one with the pipeline stage count while holding tile, layout
   and arithmetic fixed. Inspect compiler resources and counters when
   useful. A human, a script or an agent can choose the next batch.
5. Freeze the leading schedule and repeat against competitive baselines
   on fresh inputs. Report losses and variability alongside gains. Save
   recipes, seeds, versions, evidence and raw samples with the experiment.
   Stop when the agreed budget is exhausted or the question is answered.

### Using the platform search CLI

```console
$ loopty platform measure --out ~/platforms/LABEL.json --label LABEL
$ loopty search FILE --kernel NAME --platform ~/platforms/LABEL.json \
      --within TOL --sizes ne=...,nm=... --tabulate exp=-30:0 --json out.json
```

- Measure each machine class you will run on, with the toolchain and flags the
  kernels build with, under the wall protocol's conditions (section 6). Keep
  platform files outside the repository: they name the processor.
- Set `--within` from what the application needs, not the tightest number.
- Give `--tabulate` only with an argument range you can justify from the math.
  Outside it the function itself is called, so a wrong range costs time, not
  correctness.
- Read `frontier.table()`: every measured point, the Pareto set (marked),
  what each gate dropped and why, and the `Not measured` list. If candidates
  went unmeasured, raise `--budget` or narrow the space: under the budget the
  model decides which candidates are measured, and it can be biased (its rank
  correlation with the walls was 0.59 to 0.81 in the pilot). It never ranks a
  measured candidate.
- `frontier.best()` is the fastest point within the target; points within 3 %
  of each other tie, and a tie goes to fewer steps. When it picks an
  approximate point over an exact one by a few percent more than that, still
  take the exact one: see the wall protocol.
- Compare platforms with `loopty search --compare A.json B.json`, one platform
  at a time.

## 5. Accuracy protocol

- **Reference:** the kernel as written, evaluated in mpmath by
  `loopty.reference` (the `search` extra, `loopty[search]`), precision raised
  until two evaluations agree. Not a float64 run, not a schedule.
- **Samples:** small accuracy inputs (the reference interprets every
  operation) that still cover the argument ranges the production inputs reach,
  including a tabulation domain's ends. Fixed seed, recorded.
- **Report** the largest relative error (scaled by the output's scale), the
  99th percentile, the mean bits of error, and how many cells never settled.
  Never the mean alone. For a tabulation, also its bound and the number of
  points it was sampled at.
- In the pilot the exact candidates matched the kernel as written (4.9e-15
  relative); tabulated `exp` gave 1.4e-14 to 1.7e-13.

## 6. Wall protocol

- Time at production sizes, on the machine the platform file describes, one
  pinned thread (`taskset -c N`, `OMP_NUM_THREADS=1`), nothing else heavy on
  the socket, load average checked before and after (the search records both).
- The search reports each candidate's first call apart (the executor's checks
  and one run; not a compile time, since the gates before it usually built the
  kernel and loopy caches builds on disk), makes three untimed calls, then
  three rounds of seven calls shuffled each round; it reports median and
  interquartile range, orders two points only when their ranges are disjoint
  and their medians differ by more than 3 % (`MARGIN`), and marks the run
  noisy when the kernel as written varies by more than 10 %.
- A call through the executor costs tens of microseconds. Size problems so a
  call takes milliseconds; a stream rate at a footprint inside that overhead is
  reported as not resolved.
- Within one process the ranges are very tight (0.1 % in the pilot), so a 1 to
  2 % gap is code placement, not a win. The search ties gaps under 3 % and
  gives a tie to the shorter recipe; across builds, treat a few percent more
  as a tie too and prefer the exact recipe.
- Operator costs moved about 20 % between two measurements of one machine.
  Measure again before reading a difference that small.
- Report the platform label and key, the sizes, the first call and the warm
  calls apart, median and range, and the noisy mark. Never put times from two platform keys in one
  table.

## 7. The compiled artifact and contraction

- A property of the term can be broken by the compiler: a reduction
  reassociated by the vectorizer, a multiply and an add fused, a library call
  swapped for a finite-only or vector variant. Run
  `schedule.artifact_facts()`: it reads GCC GIMPLE or LLVM IR of the build that
  actually ran and is `decided`, `refuted` with the offending line, or
  `assumed` where it declines (an OpenCL build, a dump it cannot bind to the
  loaded library).
- Quote bit-for-bit agreement only with a `decided` `compiled-artifact` fact.
- Exact outputs build with `-ffp-contract=off` and the matching pragmas;
  `approx` outputs take the compiler's default, so a multiply-add may fuse.
  Never add `-ffast-math` or `-fassociative-math` to a kernel whose statement
  depends on order.
- Check the platform file's `build_isa`. Default flags often build for
  baseline x86-64: in the pilot the AVX-512 server's FMA and wide vectors went
  unused. Building for the host ISA changes the platform key, the contraction
  behaviour and the trade-offs: measure again, search again, check the
  artifact again.
- Keep the compiler, its version, the flags and the contraction policy in
  every report.

## 8. Device runs

- Pick the device explicitly (`PYOPENCL_CTX=<platform>:<device>`) and record
  vendor, model and driver. A run on an unnamed device is not evidence.
- `loopty run FILE --target opencl` retargets every schedule, re-checks its
  casts, and names the ones it could not retarget.
- The artifact check declines on OpenCL, so a device run gives no bit-for-bit
  claim through it. OpenCL may contract by default; loopty adds `#pragma
  OPENCL FP_CONTRACT OFF` for exact outputs.
- The search times single-threaded C only. A CPU frontier is not a device
  schedule; time a device by hand with the wall protocol.
- Before timing on a GPU, check that no other process is using it. If one is,
  wait or run on the CPU.

## 9. Never

- Time on a busy device or a loaded machine.
- Claim a speedup from one host class. The pilot's per-class table was 8.6x on
  one class and 4.3x on another at the same size, and tabulating `exp` was a
  tie on one and up to 2.3x slower on the other.
- Tabulate without an error bound: only through `tabulate`, never a
  hand-written polynomial or lookup in the body, and never call its output
  exact.
- Upgrade a status by relabelling, or report a measured wall as a fact.
- Trust the cost model or a single run as the result.
- Report only the mean error.
- Commit a platform file, or mix platform keys in one table.

## 10. Worked example: Gaussian pair sums

`examples/gaussian_pairs.py`: each element `e` sums over its neighbours
`nbr[e, k]` and their nodes `s` a Gaussian of a node distance, times a weight,
times the neighbour's value, for `nm` right-hand sides:

```python
y[e, q, m] = reduce_sum(
    gaussian(off[cls[e, k]] + R[q] - R[s], t) * W[s] * u[nbr[e, k], s, m]
    for k in nbr.dom[e]
    for s in W.dom
)
```

1. **Read the math.** The offset depends only on the pair's class
   `cls[e, k]`, so `gaussian(...) * W[s]`, written first, depends on
   `(cls, q, s)` alone.
2. **Check.** `lanky check examples/gaussian_pairs.py`: each precompute's
   equality `decided`, the table facts `decided`, the tabulation bound
   `tested`.
3. **Measure each class** with `loopty platform measure`.
4. **Search each class**, in cache and out of it:

   ```console
   $ loopty search examples/gaussian_pairs.py --kernel pairs \
         --platform ~/platforms/LABEL.json --within 1e-12 \
         --sizes ne=524288,nk=4,nq=4,nc=4,nm=4 --tabulate exp=-30:0
   $ loopty search examples/gaussian_pairs.py --kernel pairs_irregular \
         --inputs irregular_inputs --platform ~/platforms/LABEL.json \
         --within 1e-12 --sizes ne=524288,nk=4,nq=4,nm=4 --tabulate exp=-30:0
   ```

5. **Read the frontiers.** Speed-up over the kernel as written, at
   `ne = 16384` (in cache) and `ne = 524288` (out of cache):

   | candidate | older AVX server, no FMA | recent AVX-512 server |
   | --- | --- | --- |
   | `pairs`: table per class | 11x, 8.6x | 7.3x, 4.3x |
   | `pairs`: `exp` tabulated instead | a tie at best | 1.55x to 2.3x slower |
   | `pairs_irregular`: table per pair, reused over `nm` | 3.1x, 2.9x | 2.8x, 2.2x |
   | `pairs_irregular`: per element, fused and contracted | never faster than per pair | never faster than per pair |

   The same step wins on both classes; how much it wins does not transfer.
   On the AVX-512 server the per-class table with `exp` tabulated in its
   64-cell fill was faster by 0.5 to 1.8 %; that is a tie, and with the 3 %
   margin `best()` keeps the exact per-class table. No tabulation of `exp` clearly beat the library `exp`.

6. **Paste the winner** as a module-level schedule, so `lanky check` checks
   it, and keep the kernel as written as the fallback:

   ```python
   per_class = (
       Schedule(pairs, target="c")
       .precompute(pairs.y, over=(pairs.cls, pairs.q, pairs.s), name="G")
       .example(**make_inputs())
   )
   SCHEDULES = {"LABEL": per_class}   # one entry per measured platform label
   ```

7. **Close the evidence.** `lanky check` again; `per_class.artifact_facts()`
   before quoting bits; report accuracy and walls per the protocols above,
   with the platform label and key.
