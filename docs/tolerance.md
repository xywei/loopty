# Say how close is close enough

A kernel is written in real numbers and runs in rounded ones. Two questions follow. How
far may a result be from the real value? And which answer is right when two numbers are
so close that rounding can swap them? Say both once, on the kernel. Every later step has
to keep to it.

## The claim

Each point `x[i]` goes to the nearest of `k` centres:

```python
import numpy as np
from loopty import Arr, Fin, Real, Schedule, argmin, dims, kernel
from loopty import reduce_min, reduce_sum, require

n, k = dims("n k")


@kernel(
    within=1e-5,
    tie_margin=1e-5,
    bounds={"x": (-1, 1), "c": (-1, 1)},
)
def nearest(
    x: Arr[Fin[n], Fin[3], Real],
    c: Arr[Fin[k], Fin[3], Real],
    best: Arr[Fin[n], Fin[k]],
    dist: Arr[Fin[n], Real],
):
    require(k >= 1)
    for i in best.dom:
        best[i] = argmin(
            reduce_sum((x[i, d] - c[j, d]) ** 2 for d in Fin[3]) for j in Fin[k]
        )
        dist[i] = reduce_min(
            reduce_sum((x[i, d] - c[j, d]) ** 2 for d in Fin[3]) for j in Fin[k]
        )
```

| Clause | What it says |
| --- | --- |
| `within=1e-5` | Each real number the kernel writes is at most this far from its value in exact arithmetic. Here that is `dist`. |
| `tie_margin=1e-5` | Two numbers at most this far apart are a tie. Either answer of a comparison, an `argmin` or an `argmax` between them is right. Further apart, only one is. |
| `bounds={...}` | The range of each input, for which the other two are claimed. It is written as for `precision(bounds=...)`. |

The distances are absolute. At a tie, `within` is measured from the value that either
answer leads to.

## The steps keep to it

```python
single = Schedule(nearest).precision("fp32")
print(single.tolerance_report())
```

```text
nearest (tolerance.py:8)
                                                 allowed  as written         now
dist: distance to the real value                   1e-05     6.3e-15     4.8e-06
the argmin over j in best: can turn within         1e-05     1.3e-14     9.6e-06
```

`now` is a bound, not a measurement. It covers every input in the ranges, any order of a
sum, and products fused into sums. In `float32` it includes the rounding of `x` and `c`
themselves.

Half precision does not fit, and the refusal names the step:

```python
try:
    Schedule(nearest).precision("fp16")
except ValueError as refused:
    print(refused)
```

```text
precision('fp16') spends more than nearest allows (tolerance.py:8): dist may be 2.0e-02
from its real value, and the claim is within=1e-05. Before this step it was at most
6.3e-15. Keep more digits, or claim a larger within=.
```

| Step | What it does with the claim |
| --- | --- |
| `precision(...)` | Refused where the new types do not keep it. `precision("auto")` takes the narrowest type that does. |
| `precision(..., tol=...)` | Works as before, and is refused where `tol` allows more than `within`. |
| `quantize_storage(...)` | Refused where the stored numbers do not keep it. |
| `rewrite(...)`, `parallel_reduce(...)` and other steps that regroup a sum | Refused where the new expression or sum does not keep it. |
| `quantize(...)` | Always refused: nothing bounds what it computes. |
| A build | Refused where a step before it is not followed, or has no bound. |
| `fast_math=True` | Refused. |

To build a kernel whose claim is not shown, accept it by name, with a reason:
`with waive("within:nearest", reason="..."):`.

## Check an answer

`judge_answer` runs the kernel on fractions, where nothing rounds. At a tie it follows
both answers.

```python
from loopty.verify.allowed_answers import judge_answer

x = np.array([[0.0, 0, 0], [0.5, 0, 0]])
c = np.array([[0.25, 0, 0], [-0.25, 0, 0], [1.0, 0, 0]])
given = {"x": x, "c": c, "best": np.zeros(2, int), "dist": np.zeros(2)}

for best in ([0, 0], [1, 0], [2, 0]):
    print(best, judge_answer(nearest, given, {"best": np.array(best)}))
```

```text
[0, 0] all 2 cells are answers that nearest allows. 1 of them had more than one
[1, 0] all 2 cells are answers that nearest allows. 1 of them had more than one
[2, 0] best[0] is 2, and the right answer is 0 or 1. 1 of 2 cells are wrong
```

The first point is as far from centre 0 as from centre 1, so both pass. Centre 2 is
further away by more than the margin, and is wrong. Each cell is judged on its own: two
cells that answer one tie in different ways both pass. Compiled results are judged the
same way:

```python
best, dist = np.zeros(2, np.int32), np.zeros(2, np.float32)
single.compiled()(x.astype(np.float32), c.astype(np.float32), best, dist)
print(judge_answer(nearest, given, {"best": best, "dist": dist}))
```

```text
all 4 cells are answers that nearest allows. 1 of them had more than one
```

## Who settled what

`single.facts()` has one row for each clause, `within` and `tie-margin`.

| Statement | Settled by | Strength |
| --- | --- | --- |
| Rounding moves `dist` by at most the bound | interval arithmetic on fractions (`rounding-intervals`) | decided by a program that Lean does not check |
| Rounding turns no `argmin` whose sides are further apart than the bound | the same | the same |
| A step that overspends is refused | the same bounds, before the step returns | the same |
| This run returned an allowed answer | `judge_answer`, on fractions | a test of one run |
| The inputs are finite and in their ranges | nobody | assumed: a call does not check it, and `assumptions_of(kernel).check(...)` does |
| Each operation rounds to nearest; `sqrt` and `/` are as the C, CUDA or OpenCL standard says | nobody | assumed of the compiler and the machine |
| One condition has one answer within one iteration | nobody | assumed of the compiler |

## What is outside

These have no bound, and the message says so: `exp` and other library functions, a value
computed from its own earlier values, complex numbers, a sum without a largest length
(state one with `require(n <= 1000)`), and a divisor that may be 0.

A few more things to know:

- **`max(d, 0.0)` is a choice**, and asks for a `tie_margin`. `fmax(d, 0.0)` is not, since
  both answers are the same at a tie. Write `sqrt(fmax(d, 0.0))`.
- **Whole numbers wrap round** where their type is too small: `q[i] * q[i]` in `int8`
  stops at 127. A kernel that may compute such a number is refused. Write
  `1.0 * q[i] * q[i]`.
- **A call in plain Python** computes in the types of the arrays you pass. The bound is for
  the compiled kernel, in the types its schedule has.
- **A kernel made from this one**, as `batch` makes it, does not inherit the claim. Its
  build is refused.
- **A program or a pipeline that calls the kernel** is not checked as a whole. Nobody asks
  whether what it passes on is inside `bounds`.
- **The bound is a worst case.** Errors on real data are often much smaller. `within` is
  the place to say what you need, not what you measured.

See [The right value](right-values.md) for exact results on given inputs, and [Soundness,
precision & numerics](verification-and-numerics.md) for budgets across stages.
