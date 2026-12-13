# Gaussian pair sums

These pilot results used baseline x86-64 builds on both hosts. Measure again
for your own ISA and compiler. Random reads from 4 KiB cost 0.3–0.6 ns.
At 64 MiB they cost 2.6 ns on the newer server and 8.3 ns on the older
one, close to the 2.6 ns and 8.5–10.3 ns costs of `exp`. Sequential access
changed the outcome. Even a 268 MB table could pay for itself with about
10 ms of traffic replacing about 260 ms of `exp` evaluations. Fusing the fill
shortened reuse distance but hurt vectorization.

In [gaussian_pairs.py](../../../../examples/gaussian_pairs.py), each element `e` sums over its neighbours
`nbr[e, k]` and their nodes `s` a Gaussian of a node distance, times a weight,
times the neighbour's value, for `nm` right-hand sides.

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
2. **Check.** `lanky check examples/gaussian_pairs.py` should show each precompute's
   equality `decided`, the table facts `decided`, the tabulation bound
   `tested`.
3. **Measure each class** with `python -m benchmarks.experiments platform measure`.
4. **Search each class**, in cache and out of it:

   ```console
   $ python -m benchmarks.experiments search examples/gaussian_pairs.py --kernel pairs \
         --platform ~/platforms/LABEL.json --within 1e-12 \
         --sizes ne=524288,nk=4,nq=4,nc=4,nm=4 --tabulate exp=-30:0
   $ python -m benchmarks.experiments search examples/gaussian_pairs.py --kernel pairs_irregular \
         --inputs irregular_inputs --platform ~/platforms/LABEL.json \
         --within 1e-12 --sizes ne=524288,nk=4,nq=4,nm=4 --tabulate exp=-30:0
   ```

5. **Read the frontiers.** Speed-up over the kernel as written, at
   `ne = 16384` (in cache) and `ne = 524288` (out of cache) follows.

   | candidate | older AVX server, no FMA | recent AVX-512 server |
   | --- | --- | --- |
   | `pairs`: table per class | 11x, 8.6x | 7.3x, 4.3x |
   | `pairs`: `exp` tabulated instead | a tie at best | 1.55x to 2.3x slower |
   | `pairs_irregular`: table per pair, reused over `nm` | 3.1x, 2.9x | 2.8x, 2.2x |
   | `pairs_irregular`: per element, fused and contracted | never faster than per pair | never faster than per pair |

   Both classes favor the same step by different amounts.
   On the AVX-512 server the per-class table with `exp` tabulated in its
   64-cell fill was faster by 0.5 to 1.8 %. That is a tie, and with the 3 %
   margin `best()` keeps the exact per-class table. No tabulation of `exp` clearly beat the library `exp`.

6. **Paste the winner** as a module-level schedule, so `lanky check` checks
   it, and keep the kernel as written as the fallback.

   ```python
   per_class = (
       Schedule(pairs, target="c")
       .precompute(pairs.y, over=(pairs.cls, pairs.q, pairs.s), name="G")
       .example(**make_inputs())
   )
   SCHEDULES = {"LABEL": per_class}   # one entry per measured platform label
   ```

7. **Close the evidence.** `lanky check` again. Run `per_class.artifact_facts()`
   before quoting bits. Report accuracy and walls per the [benchmarking protocol](../../loopty-benchmarking/SKILL.md),
   with the platform label and key.
