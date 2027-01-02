# The right value, proved

A compiled kernel returns a number. Is it the right one? Comparing it with another
backend helps, but two backends can be wrong together. For a small case Lean can prove
what the right number is.

```python
right = sched.prove_value(x=x, w=w)
print(right)
print(right.judge({"y": y}, by="clang 21.1.8 at -O3 -ffast-math"))
```

```text
Proved: dot(x, w) = 272, exactly, in any order of the sum.
  Checked by Lean 4.29.1 in 1.4 s, 32 operations.
  Assumed: a number that float32 holds is not changed by rounding, and the compiler
  regroups sums and products, fuses them, folds constants and moves signs, and does
  nothing else.
  Trusted: Lean's kernel with the axioms Classical.choice, Quot.sound, propext, the
  definitions in Program.lean, Value.lean, Rounding.lean, the export of the kernel,
  and the bits of inputs and results.
clang 21.1.8 at -O3 -ffast-math returned 326. That is wrong: it has to be 272.
```

This is a real fault: clang 21 makes `acc * x + w` of `acc + x * w` in relaxed
WebAssembly. A wrong result can also come from the generated C or from the call, so the
message says that the number is wrong, not whose fault it is.

You need Lean on the path for this. Without it, the same numbers are computed in Python
with fractions, and the first word is *Computed, not proved*.

## Two statements

**The value.** Lean runs the kernel on fractions. A floating-point input is a whole
number times a power of two, so nothing is lost on the way in, and no step rounds. This
is `Gives` in [`Value.lean`](../verified/Value.lean).

**In any order.** Rounding depends on the order of a sum, and a compiler may change that
order. For some inputs it makes no difference. Take these sixteen products:

```text
1*2 + 2*2 + 3*2 + ... + 16*2 = 272
```

Every product is a whole number, and so is every part of the sum. No part is larger
than 272, and `float32` holds every whole number below 2^24. So no step rounds, in
whatever order the products are added. In Lean:

```lean
theorem sum_in_any_order {F : Format} {g : Int} {ts : List Calc} {c : Calc} {r : Rat}
    (grid : ∀ t ∈ ts, g ≤ t.grid)
    (size : (ts.map (·.size)).sum < 2 ^ (F.digits : Int) * 2 ^ g)
    (low : F.low ≤ g ∧ F.low ≤ 0 ∧ ∀ t ∈ ts, F.low ≤ t.low)
    (high : g ≤ F.high ∧ 0 ≤ F.high ∧ ∀ t ∈ ts, t.high ≤ F.high)
    (hc : Sums g ts c) (hr : Returns F.Keeps c r) : r = (ts.map (·.value)).sum
```

In words. The terms `ts` are whole multiples of one step `2^g`. Their sizes, without
signs, add up to less than `2^digits` steps. The format has room for the step and for
the products of the factors. Then every way `c` to add the terms, and every result `r`
that rounding may give it, is the exact sum.

- `Sums g ts c` says that `c` adds each term once, in some order and grouping. Parts of
  the sum, such as the lanes of a vector, may start from zero.
- `Returns F.Keeps c r` says that a run of `c` may return `r`. Each product is rounded,
  or fused into the sum that follows. Rounding may go in any direction. It only has to
  leave a number alone that the format holds. So a wider format is allowed, and so is a
  machine that turns subnormal numbers to zero.

A fast-math compiler does more than reorder: it takes out common factors, writes `x + x`
for `x * 2`, or drops `x - x`. `Regroups` in [`Rounding.lean`](../verified/Rounding.lean)
lists these steps, `exact_in_any_order` proves the same for all of them, and
`Sums.regroups` proves that they reach every order of a sum. This is what
`prove_value` uses.

The size counts, not the value: `16777216 + 1 - 16777216` is 1, but in `float32` the
first sum rounds back to 16777216, and the result is 0. The size is 2^25 + 1 there, and
the condition refuses it.

## Where steps may round

```text
Proved: mean(x) = 7/3 in exact arithmetic, and between 2.3333333333333325 and 2.3333333333333342 however it rounds, in any order of the sum.
  Assumed: each step returns the float64 number nearest to its exact result, nothing overflows or gets smaller than the normal numbers, and the compiler changes the order of sums and products, fuses them and moves signs, and does nothing else.
```

A result outside of the interval is wrong. One inside is possible, which does not make it
right:

```text
gcc at -O3 returned 2.3333333333333335. That is possible: rounding explains it.
gcc at -O3 returned 2.3333333333333344. That is wrong: rounding allows only what is between 2.3333333333333325 and 2.3333333333333342.
clang at -O3 -ffast-math returned 2.3333333333333335. No verdict: -ffast-math allows more than the interval covers.
```

The interval covers `+`, `-`, `*`, `/` and `sqrt` of `float32` alone or `float64` alone.
Its model is [`Standard.lean`](../verified/Standard.lean): each step returns a number of
the format, at most the part `u` away from the exact result of that step, and leaves a
number of the format unchanged. Here `u` is 2^-24 for `float32` and 2^-53 for `float64`.
For a dot product Lean proves the usual bound, for every tree of additions, with each
product rounded or fused:

```lean
theorem dot_within {p : Nat} (hp : 0 < p) {xs : List ((Int × Int) × (Int × Int))} {c : Work}
    {r : Rat} (digits : ∀ x ∈ xs, x.1.1.natAbs < 2 ^ p ∧ x.2.1.natAbs < 2 ^ p)
    (hc : Adds (xs.map fun x => .mul (.number x.1.1 x.1.2) (.number x.2.1 x.2.2)) c)
    (hr : Runs p c r) :
    (r - (xs.map fun x => scaled x.1.1 x.1.2 * scaled x.2.1 x.2.2).sum).abs ≤
      ((1 + unit p) ^ xs.length - 1) *
        (xs.map fun x => (scaled x.1.1 x.1.2 * scaled x.2.1 x.2.2).abs).sum
```

In words: a sum of `n` products is off by at most `((1 + u)^n - 1)` times the sum of the
sizes of the products. For the interval of a whole kernel, `enclosed` in
[`Within.lean`](../verified/Within.lean) goes through the calculation step by step.

`-ffast-math`, `-fassociative-math`, `-freciprocal-math` and their relatives allow
more: common factors, `x * (1 / y)` for `x / y`, approximate functions. `judge` looks for
these flags in `by` and `flags`, and then gives no verdict. An *exact* value holds for
them too.

## Choosing inputs for a test

```python
from loopty.verify.right_value import must_be_exact, right_value

must_be_exact(kernel, {"x": x, "w": w})     # true, or false with a .reason; no Lean
right_value(kernel, {"x": x, "w": w})       # what prove_value calls
```

Small whole numbers do it for `+`, `-` and `*`. Arrays that the kernel only writes can be
left out. `right_value` raises `NoRightValue` with the reason where it has no answer.

## Several runs at once

```python
from loopty.verify.right_value import judge_runs

print(judge_runs(kernel, inputs, {"gcc 16.2 at -O3": first, "clang 21.1.8 at -O3": second}))
```

```text
Proved: dot(x, w) = 272, exactly, in any order of the sum.
  gcc 16.2 at -O3 returned 272. That is right.
  clang 21.1.8 at -O3 returned 326. That is wrong: it has to be 272.
```

`first` and `second` are the arrays that each run left, by name. Lean is asked only before
a run is called wrong, so agreement costs no time. `.wrong` has the names of the wrong
runs. Where the kernel has no right value, every verdict is `"unknown"` and the first line
says why.

To run and compare every compiler and device on your machine without choosing inputs, use
[`sched.cross_check()`](compiler-faults.md#check-your-own-kernel). It judges by the
same rules.

A kernel that compares rounded numbers, or that may be a little off, can say how much:
[Say how close is close enough](tolerance.md).

## What is outside

- **Large cases.** Lean gets at most 2000 arithmetic operations. More are computed.
- **Infinities, NaN and overflow.** Such inputs are refused. A result that must be exact
  cannot overflow.
- **`exp` and other functions**, integer `//` and `%` of values, and complex numbers. The
  value is refused, by name. A square root has an interval, but no exact value.
- **Subscripts, bounds and conditions of loops that read data**, as for [the Lean
  checker](lean-meaning.md).
- **Powers, minimum and maximum, and `a if c else b`** have an exact value, but no
  statement about other orders.
- **Steps that are not rounded to the nearest number.** OpenCL allows that for `/` and
  `sqrt` in `float32`. Mixed types and half precision have no interval either.
- **Results smaller than the normal numbers.** Python refuses an interval where it sees a
  product or quotient that small, or a step that may overflow. That it sees all of them
  is not proved, so the report names it as assumed.

Time in Lean, on a processor of 2013:

| Operations | Sum of products | Matrix times vector | Stencil in time | Memory |
| --- | --- | --- | --- | --- |
| 200 to 350 | 2.8 s | 3.2 s | 3.3 s | 1.7 GB |
| 1000 to 2000 | 10 s | 9 s | 13 s | 2.7 GB |
| 2000 to 4100 | 20 s | 18 s | 27 s | 4.0 GB |

With an interval it takes about twice as long: 5.6 s for 200 operations and 24 s for 1000.

The first use also compiles the theorems, once for each version of Lean, in about 30 s.

## What stays trusted

The report names it each time:

- Lean's kernel, with its three standard axioms;
- the definitions in `Program.lean` and `Value.lean`, and then `Rounding.lean` or
  `Standard.lean`;
- the export of the kernel to Lean, which is tested and not proved;
- the reading of the bits of inputs, literals and results;
- for the statements about compiled runs, that machine and compiler do only what
  `Returns` and `Regroups` allow, or `Runs` and `Reorders` for the interval.
