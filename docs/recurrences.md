# Carry a value from one step to the next

A *recurrence* uses the previous answer as input to the next step. Imagine calculating square roots on paper, with a separate column of guesses for each number. You can work on several columns at once. Within one column you need the previous guess before you can write the next one.

| Step | Input 1 | Input 2 | Input 4 |
| --- | ---: | ---: | ---: |
| Start | 1 | 1 | 1 |
| First guess | 1 | 1.5 | 2.5 |
| Second guess | 1 | 1.41667 | 2.05 |
| Sixth guess | 1 | 1.41421 | 2 |

## Newton's method with six updates

Use the output cell `y[i]` to hold the current guess. `Fin.loop(6)` keeps the six updates as one loop in the generated code. Run the example in a [development checkout](setup.md).

```python
from __future__ import annotations
import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.executor import emit_code

@kernel
def root(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = 1.0
        for step in Fin.loop(6):
            y[i] = 0.5 * (y[i] + x[i] / y[i])

x = np.array([1., 2., 4.])
y = np.empty_like(x)
plan = Schedule(root).simd(root.i)
print(emit_code(plan))
plan.compiled()(x=x, y=y)
np.testing.assert_allclose(y, np.sqrt(x), rtol=1e-14)
```

Each step averages the guess and the input divided by the guess. Six updates work well for these inputs. The accuracy depends on the starting guess and input range.

`simd(root.i)` asks the compiler to process independent columns together. Try `Schedule(root).simd(root.step)` instead. Loopty raises `IllegalCast` and shows two steps writing the same cell. The write from an earlier step has to reach the next read.

## Horner's method with a variable number of steps

Start with zero. Read the coefficients from highest degree to lowest. At each step multiply the current value by `x` and add the next coefficient. With `[2, -3, 1]` the successive values are `2`, `2*x - 3` and `(2*x - 3)*x + 1`.

```python
from __future__ import annotations
import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel

@kernel
def horner(
    x: Arr[Fin[n], Real],
    a: Arr[Fin[m], Real],
    y: Arr[Fin[n], Real],
):
    for i in y.dom:
        y[i] = 0.0
        for k in a.dom:
            y[i] = y[i] * x[i] + a[k]

x = np.array([-2., 0., 0.5, 3.])
a = np.array([2., -3., 1.])
y = np.empty_like(x)
Schedule(horner).compiled()(x=x, a=a, y=y)
np.testing.assert_array_equal(y, np.polyval(a, x))
```

The length of `a` is symbolic here, so `a.dom` already gives a loop. You can also write `Fin.loop(a.dom.size)`.

### When you know the degree

The compiler can unroll a loop whose count it does not know only in part, and it does not vectorize across the points `i` around it, so it computes them one at a time. If every call has the same degree, say so with `assume`:

```python
plan = Schedule(horner).assume(horner.m == 3)
```

The bound of the loop over `k` is then the number `2` in the generated code, and the compiler may unroll it completely and compute several points together. The generated code is still correct only for `m == 3`, so every call checks the sizes it is given, and a call with four coefficients is refused with a `ValueError` that names the assumption and the size it was given. On a complex Horner step of degree 26 over 4,096 points, the loop with a symbolic degree took 112 ns per point and the same loop with `assume` 57 ns, as fast as C written with the degree as a constant; with `with_host_isa(contract=False)` it took 32 ns. A Newton iteration of 40 steps on a degree-6 polynomial went from 1,200 to 600 ns per root (370 ns with the host's instruction set). The values did not change. The gain depends on the kernel: a Clenshaw recurrence of degree 12 that keeps its two previous values in kernel arrays went only from 24 to 20 ns per point.

## Keep only the last few values

A step of a three-term recurrence reads the two values before it. Write it as a book does, over an array that keeps all of them. Then let the schedule keep only the newest ones. This is Clenshaw's sum of a Chebyshev series. It runs from the last coefficient to the first, at eight points side by side:

```python
from __future__ import annotations
import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel

@kernel
def clenshaw(
    c: Arr[Fin[p], Real],
    x: Arr[Fin[n], Fin[8], Real],
    y: Arr[Fin[n], Fin[8], Real],
):
    p = c.dom.size
    b: Arr[Fin[n], Fin[p + 2], Fin[8], Real]
    for i in y.dom:
        for v in Fin.loop(8):
            b[i, p, v] = 0.0
            b[i, p + 1, v] = 0.0
        for k in reversed(c.dom):
            for v in Fin.loop(8):
                b[i, k, v] = c[k] + 2.0 * x[i, v] * b[i, k + 1, v] - b[i, k + 2, v]
        for v in Fin.loop(8):
            y[i, v] = b[i, 0, v] - x[i, v] * b[i, 1, v]

fast = Schedule(clenshaw, target="c").ring_buffer(clenshaw.b, clenshaw.k)

c = np.array([1.0, -2.0, 0.5, 3.0])
x = np.linspace(-1.0, 1.0, 16).reshape(2, 8)
y = np.empty_like(x)
fast.compiled()(c=c, x=x, y=y)
np.testing.assert_allclose(y, np.polynomial.chebyshev.chebval(x, c), atol=1e-14)
```

`reversed(c.dom)` and `reversed(Fin.loop(n))` run a loop from the last index to the first. In the generated code the loop counts its steps up from 0, and so does the `k` of a refusal.

`ring_buffer(b, k)` replaces `b` by three small arrays of eight numbers, which move on by one place in every step. isl finds the window from the reads. You can give it yourself, and one that is too short is refused with the read that breaks it:

```text
ring_buffer('b', 'k', window=2): 'b[i, k, v] = ...' reads b[i, p - 1 - k + 2, v_0]
(k counts the steps from 0), which was stored 2 steps back, and a window of 2 keeps
the 2 newest ones, 0 to 1 steps back. The smallest window is 3
```

- **Start values** go in front of the loop. An `if` on the step inside the loop also works, but the branch may stay in the machine code.
- **An array of the caller's**, such as an output `g`, can have a window too. Every value is still stored in `g`, and the loop reads the window. isl must show that the kernel itself stored each value the loop reads, so start values that the caller put into `g` are refused.
- **A window of more than 4, or a step that stores more than 16 numbers**, needs `mode="modulo"`, one array with a place for each value of the window. `unroll(k, window)` after it leaves no modulo in the loop.

`ring_buffer` comes before the steps on loops. If the inner loop does more than the recurrence, put `.simd` on every loop over the lanes:

```python
fast = Schedule(k, target="c").ring_buffer(k.A, k.n).simd(k.v[0]).simd(k.v[1])   # and so on
```

Look at the generated machine code before you keep such a schedule: whether the compiler holds the window in vector registers depends on it. We timed the scaled solid harmonics, `A[m, n] = a*z*A[m, n - 1] - b*r2*A[m, n - 2]` with a weighted sum in the same loop, to order 32 for 512 points in 64 groups of 8 (GCC 16, AVX-512, one thread, the shortest of many runs, equal results):

| Schedule | Time |
| --- | ---: |
| The whole array | 247 µs |
| One array of `n` for each group (`contract`), with `.simd` | 127 µs |
| `ring_buffer`, without `.simd` | 464 µs |
| `ring_buffer`, with `.simd` on every loop over the lanes | 79 µs |

In the third row the compiler took the lanes one at a time, which is slower than no window at all. For the Clenshaw kernel above it is the other way round: the inner loop has no access to the stack without `.simd`, and two with it on every lane loop.

A window changes where values are kept, and no value. It says nothing about rounding: whether a recurrence is stable in its direction, and at which index a downward one has to start, is for you to know.

## Choose how to represent a step

| What should happen? | What to write |
| --- | --- |
| Reuse a number in one formula | Bind a Python name such as `v = x[i] + 1.0` and write `y[i] = v * v`. |
| Build a short formula while tracing | Use `range(3)` or `Fin[3]`. Python visits all three iterations and writes the body out three times. |
| Keep a loop in the schedule | Use `Fin.loop(3)` or a symbolic domain. Carry the value in an output cell or a [kernel-local array](locals.md). |

`for s in Fin[4]` with a long body makes four copies of every statement, and checking time grows faster than the number of statements. When the copies add 24 statements or more, Loopty names the loop in a `PerformanceWarning`:

```text
faces.py:12: PerformanceWarning: potentials: unrolled `for s in Fin[4]` (faces.py:12) 4 times. The kernel now has 88 statements to check, and every copy adds to the checking time. Write Fin.loop(4) to keep one loop, or Fin.unrolled(4) if you want the copies (for example, when the body uses the loop variable as a Python integer)
```

`Fin.loop(4)` keeps one loop. `Fin.unrolled(4)` keeps the copies without the message. The numbers computed are the same. Set `LOOPTY_NO_PERF_WARNINGS=1` to turn all performance warnings off.

Loopty traces a scheduled loop by visiting one representative step. Reassigning a Python variable created outside that loop to carry state raises a tracing error. Indexing the state lets Loopty check which steps can run together.

When lowering a single unconditional formula over read-only double-precision inputs, Loopty can store repeated additions, subtractions, products and divisions in private scalar temporaries. A value used twice becomes one calculation with two consumers. The resulting dependency diagram is a directed acyclic graph (DAG). Each arrow points from a calculation to a later use.

```text
x[i] + 1.0  →  v  ─┬→  first factor   ─┐
                   └→  second factor  ─┴→  v * v
```

This sharing applies to generated code. A complex Horner step of degree 12, unrolled in Python names, is 5 KB of C with it and 330 KB without. Building long expressions in Python still costs time during tracing and checking, which doubles with each step of such a chain (about 80 seconds at degree 12). Use a scheduled loop for many repeated steps; if every call has the same count, `Schedule.assume` can make it a number in the code.
