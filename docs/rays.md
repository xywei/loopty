# Batch a quadrature rule

Imagine taking 16 samples along each of eight rays. Every ray uses the same sample positions. Only its sideways offset changes. Compute the positions and weights once, then apply them to a row of rays at a time.

Run [the example](../examples/applications/rays.py) from a [development checkout](setup.md) with a supported host compiler.

```bash
python -m examples.applications.rays
```

The example approximates the integral of `1 / sqrt(1 + (x - offset)²)` between `sinh(-1)` and `sinh(1)`. It changes coordinates to `x = sinh(t)`. The weight `cosh(t)` accounts for the stretching of each equal step in `t`.

| Loop | Data | Work |
| --- | --- | --- |
| `k` | 16 positions | Store `sinh` and `cosh` in two [local arrays](locals.md) |
| `i, j` | 16 rows × 8 rays | Compute one weighted sample per cell |
| NumPy sum | One result per ray | Add down each column and multiply by the step size |

At offset zero the numerator and denominator cancel. Look for a central value of 2 in the seven-ray run. For other offsets the comparison checks the same discrete rule against NumPy. Refining the rule to reduce integration error is a separate question.

## Which loop got faster instructions?

```python
from examples.applications.rays import samples
from loopty import Schedule

base = Schedule(samples)
full = base.assume(samples.r % 4 == 0).split(samples.j, 4)
lanes = full.tag(samples.j.inner, "omp_simd").with_host_isa(contract=False)
```

A group of four adjacent rays occupies 32 bytes in double precision. The eight-ray case has two full groups. In one GCC build the [compiler report](host.md) said `loop vectorized using 32 byte vectors` on the sample expression, while declining to vectorize the position loop. Look up the reported source line on your own build. A directive alone cannot promise a particular instruction or a speedup.

Seven rays violate the assumption. The example uses `base.simd(samples.j)` for that case and leaves the tail to the compiler. Both branches check all samples against NumPy with a relative tolerance of `1e-14`. Neither needs to assume the math library provides vector versions of `sinh` and `cosh`.
