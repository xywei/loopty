# Complex kernels in real arithmetic

Write the kernel over `Complex`. `split_complex()` turns each complex array into two
real ones and each complex operation into real ones:

```python
import numpy as np

from loopty import Arr, Complex, Fin, Ragged, Real, Rows, Schedule, dims, kernel
from loopty import reduce_sum
from loopty.backends.executor import emit_code
from loopty.math import conj

(n,) = dims("n")


@kernel
def near_field(
    w: Arr[Fin[n], Ragged("near"), Complex],
    v: Arr[Fin[n], Ragged("near"), Complex],
    d: Arr[Fin[n], Real],
    out: Arr[Fin[n], Complex],
):
    for t in out.dom:
        out[t] = reduce_sum(d[t] * conj(w[t, j]) * v[t, j] for j in w.dom[t])


split = Schedule(near_field, target="c").split_complex()
run = split.compiled()
```

The compiled kernel takes the arrays of the kernel you wrote:

```python
offsets = np.array([0, 2, 2, 5], np.int32)
w, v = np.arange(5) * (1 - 1j), np.arange(5) * (2 + 1j)
d, out = np.ones(3), np.zeros(3, np.complex128)

run(w=Rows(w, offsets=offsets), v=Rows(v, offsets=offsets), d=d, out=out)
assert np.array_equal(out, [1 + 3j, 0, 29 + 87j])
```

This call copies: the parts of `w`, `v` and `out` into new real arrays, and after the
run the new parts of `out` back into it. If you keep the parts yourself, pass both,
and nothing is copied:

```python
def rows(a):
    return Rows(a.copy(), offsets=offsets)


out_re, out_im = np.zeros(3), np.zeros(3)
run(w=(rows(w.real), rows(w.imag)), v=(rows(v.real), rows(v.imag)),
    d=d, out=(out_re, out_im))
assert np.array_equal(out_re + 1j * out_im, out)
```

`w_re=..., w_im=...` says the same. A part that the kernel never reads is not a
parameter, and is not copied. `compile_c()` takes both forms too. `bind`,
`prepare` and `launch` keep the arrays they are given, and take only the two parts.

## What it computes

A part that is zero by its type is left out. `d[t] * z` with a real `d` is two products,
and `1j * z` none. `z * w` is the textbook formula with four. `conj`, `.real`,
`.imag`, `abs`, `exp`, `where`, `==`, quotients and whole-number powers have a formula, also
in conditions. Another function, `sqrt(z)` for example, is refused, and the message
names it.

isl checks that every part is stored and read where the complex number was. That the
formulas are right is not proved: `split_complex()` compares both kernels' expressions
at random numbers and refuses a difference, and the tests compare runs with Python.

## One loop or two

The parts of a sum are two sums, each in a loop of its own, and `simd(near_field.j)`
vectorizes both. To add them up in one loop, write the sum out first:

```python
one_loop = Schedule(near_field, target="c").expand_reduction(near_field.out)
code = emit_code(one_loop.split_complex())
assert code.count("for (") == 2  # over t and over j
```

Measure both. Where a compiler does not vectorize a sum, two loops take longer than one.

## Infinities, nan and rounding

- Two complex factors give what numpy gives, also for infinities and nan. C's own
  complex product turns some nan results into infinities; this one does not.
- A real factor multiplies each part alone, as in C: `2.0 * complex(1, inf)` is
  `complex(2, inf)`. numpy makes the factor complex first, and its real part is nan.
- Quotients scale the divisor as numpy does, so `(3e200 + 4e200j) / (1e200 + 2e200j)`
  does not overflow, and a division by zero gives numpy's infinities. `abs` is `hypot`.
- The sign of a zero can differ, and the last bits of a quotient, a power and `exp`.
  `exp` of a number with an infinite or a very large real part can also give nan where
  numpy gives an infinity or a zero.
