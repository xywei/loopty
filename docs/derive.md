# Mathematical Derivations (`loopty.derive`)

A better formula can save more time than a better loop order. `loopty.derive` is a
library of such methods. You write the kernel as in the textbook, a method rewrites it,
and you schedule and compile the result as usual.

This sum takes a sine and a cosine for every term. Clenshaw's recurrence needs one of
each per point:

```python
import numpy as np
from loopty import Arr, Real, derive, dims, kernel, reduce_sum
from loopty.derive import FourierCosSin
from loopty.math import cos, sin

n, terms = dims("n terms")

@kernel
def series(a: Arr[terms, Real], b: Arr[terms, Real], phi: Arr[n, Real], out: Arr[n, Real]):
    for i in out.dom:
        out[i] = reduce_sum(
            a[m] * cos(m * phi[i]) + b[m] * sin(m * phi[i]) for m in a.dom
        )

d = derive(series).clenshaw("out", "m", family=FourierCosSin)
fast = d.schedule(target="c").compile_c()

a, b, phi = np.random.rand(8), np.random.rand(8), np.linspace(0, 6, 50)
expected, out = np.zeros(50), np.zeros(50)
series(a, b, phi, expected)          # the textbook kernel is the reference
fast(a, b, phi, out)
assert np.allclose(out, expected)
```

Ask what was checked at any time:

```python
print(d.explain())            # table: step | tier | evidence | error bound | notes
report = d.audit()            # refuses a refuted fact or a missing error bound
print(report.all_proved)      # False: this step is tested, not proved
```

`audit()` passes a step that is only tested or assumed. `all_proved` is true only if every
step, and all that it rests on, is decided or proved. One weaker step makes it false.

The formulas are facts, and new ones go to [Lanky](https://github.com/xywei/lanky). The
steps that use them are methods, and they are here. [Where a change belongs](layers.md)
says more.

---

## Three kinds of rewrite

A `SoundnessTier` says what kind of rewrite a step is. It does not say that the step is right. What is known of that is the `evidence` of the step, below.

| Tier | Meaning | What Loopty checks |
| --- | --- | --- |
| **`EXACT`** | Algebraically identical over exact reals ($\mathbb{R}$ / $\mathbb{C}$), e.g., Clenshaw, Horner, symmetric butterfly, complex split, Clifford blade pruning. | isl decides where the kernel reads and stores. SymPy simplifies the built-in recurrences, or the numbers are compared on drawn inputs. |
| **`ACCURACY_RESCUE`** | Same mathematical value over $\mathbb{R}$, strictly smaller floating-point forward/cancellation error (e.g., EFT `two_sum`/`two_prod`, Kahan/Neumaier/Klein `compensated_sum`, `Dot2`, Kahan FMA `ab - cd`, Shewchuk exact predicates, Miller backward recurrence). | isl decides where the kernel reads and stores, and the numbers are compared on drawn inputs. The error bounds are from the literature and are assumed. |
| **`BOUNDED_APPROX`** | An approximation within a user-specified tolerance `tol` on an explicit domain $[a, b]$ (e.g., minimax Remez/Chebyshev, Padé, Newton/Halley, Levin/Wynn series acceleration, quadrature). | For minimax, Padé and Newton, interval arithmetic encloses the error of a built-in function. For a function of your own the error is estimated from samples. If it comes with an `interval_func`, the bound is assumed, because nothing checks that enclosure. Other bounds are assumed too. |

### What a step says it knows

The evidence of a step is that of its weakest fact about the numbers. The words are
those of [the glossary](glossary.md):

| Evidence | What was checked |
| --- | --- |
| `proved` | A proof checker accepted a proof of the claim. No step of `loopty.derive` has this today: `verify="lean"` finds an induction certificate, and Lean does not run on it. |
| `decided` | A procedure settled the claim, such as interval arithmetic for an error bound, or a comparison of all entries of a table. |
| `decided (heuristic)` | SymPy simplified the difference to zero, for the degrees that the fact names. |
| `tested` | Two kernels gave the same numbers on a few drawn inputs, or an error was estimated from samples. An estimate is printed as `max_abs~1.2e-07 (estimated)`, and it is no bound. |
| `assumed` | Nothing checked it here. The formula or the bound is from the literature, from your own `RecurrenceFamily` or `interval_func`, or written down by Loopty. A changed copy of a built-in family counts as your own. |

isl decides where a derived kernel reads and stores. That is a fact of its own
(`derive-cells`), and it says nothing of the identity behind the step.

Some steps check a side quantity and never run the kernel. `golub_welsch` compares the
sum of the weights, `christoffel_darboux` the recurrence coefficients, `olver` its
truncation error, and `equilibrate(matrix=...)` and `sparse_matvec` the entries of the
matrix. That check is a fact of its own. The step is assumed.

The algebra of a transform such as `gauss_3m`, `kahan_heron` or `symmetric` is an identity
that Loopty writes down. Loopty runs both kernels on a few drawn inputs, and the step is
tested if they agree. It is assumed if they do not, or if there is nothing to compare with.
`karatsuba`, `butterfly`, `morton_encode`, `morton_decode` and `decasteljau` put their
algorithm in the place of the body without reading it. If the numbers differ, the step is
refused, and the message gives the formula that the body has to compute.

A rounding bound is a fact of its own (`rounding-bound`), and it is assumed for the steps
below. It names its source and what it asks: how many terms the sum has, that nothing over-
or underflows, and that the compiler keeps each operation as written.

A step that corrects how operations round, such as `compensated_sum`, is undone by fast math:
the compiler treats the sums as exact and cancels the correction. So Loopty builds such a
kernel without it. `compile_wasm` uses fast math for other `Real` outputs. For this kernel it
turns it off, and `fast_math_note` of the module and `inspect(module)` say why. `compile_c`
and `compile_wasm` refuse `fast_math=True` for it, and name the step.

| Step | What `max_error_bound` says | Source |
| --- | --- | --- |
| `compensated_sum`, `neumaier` | $u + g^2$, relative to $\sum \lvert x \rvert$, with $g = (n-1)u / (1 - (n-1)u)$ | Ogita, Rump and Oishi (2005), proposition 4.5 |
| `compensated_sum`, `klein` | about $2u + g^3$, relative to $\sum \lvert x \rvert$ | worked out by hand |
| `compensated_sum`, `kahan` | None: the source says $2u + O(n u^2)$ without the constant | Higham (1993), (3.11) |
| `compensated_dot` | $u + (nu / (1 - nu))^2$, relative to $\sum \lvert x y \rvert$ | Ogita, Rump and Oishi (2005), proposition 5.5 |
| `kahan_diff_of_products` | $2u$, relative to each $ab - cd$ | Jeannerod, Louvet and Muller (2013) |
| `ozaki_slice` | see the example below | worked out by hand |
| `cody_waite`, `double_double`, `welford_variance`, `erfcx_tail_safe` | None | the published bounds do not fit these kernels, or depend on the data |

`proof_gate` refuses a kernel with an assumed rounding bound until you accept the bound,
as it does for every assumed fact: `proof_gate(schedule, derivation.facts)`.

`proof_gate(schedule, [], minimum="decided")` of `loopty.verify.proof_gate` holds for
these steps too. Ask for `minimum="tested"` if a comparison is enough for you. The gate
refuses an assumed step with or without a minimum. Compare its kernel with one that you
trust, and then say that you accept it: `proof_gate(schedule, derivation.facts)`.

---

### `verified`

The functions in the modules of `loopty.derive`, such as `predicates.shewchuk_predicate`,
return a result whose evidence has a field `verified`. It is read off the facts of the
result, and it is true only if

- a check ran on what the kernel computes and passed, so that the weakest fact about the
  numbers is `tested` or more,
- a bounded approximation also has a fact for its error bound, and
- no check failed.

An assumed step gives `False`. So does a step that failed a check. `refuted_count` tells
them apart: it is 0 for the assumed one. `derive(...)` refuses a step that failed a check,
and goes on with an assumed one.

`verified` is no proof, because a comparison on a few drawn inputs is enough for it. It
says nothing of the rounding error that a step of tier `EXACT` or `ACCURACY_RESCUE` states
from the literature, and nothing of the indexing.

```python
from loopty import Fin
from loopty.derive import accuracy, predicates

@kernel
def total(x: Arr[n, Real], out: Arr[Fin[1], Real]):
    out[0] = reduce_sum(x[i] for i in x.dom)

_, compared = accuracy.compensated_sum(total)
assert compared.verified                                    # two kernels were compared
sign = predicates.shewchuk_predicate("orient2d").evidence
assert not sign.verified and sign.refuted_count == 0        # from the literature
```

---

## The verbs

The methods are grouped under a few verbs. `.horner()`, `.clenshaw()` and `.to_recurrence()` are shortcuts:

| # | Verb | Key `method` / `rule` / `structure` choices | Typical use |
| --- | --- | --- | --- |
| 1 | **`.evaluate(target, ..., method=...)`** | `horner`, `estrin`, `paterson_stockmeyer`, `horner_derivs`, `clenshaw`, `lentz`, `barycentric`, `decasteljau` | Polynomials, orthogonal series, continued fractions, splines |
| 2 | **`.recurrence(target, axis, family=..., solver=...)`** | `auto`, `up`, `miller`, `olver`; `PDEOperator` multi-index Taylor recurrences | Bessel, Legendre, Chebyshev, Fourier, PDE multipole expansions |
| 3 | **`.stabilize(target=None, method=...)`** | `auto`, `two_sum`, `two_prod`, `compensated_sum`, `dot2`, `kahan_fma`, `cancellation`, `cody_waite`, `double_double`, `shewchuk`, `log_semiring`, `qr_least_squares`, `welford`, `online_softmax`, `erfcx`, `equilibrate` | Catastrophic cancellation, exact geometric predicates, ill-conditioned sums, tables scaled by powers of two |
| 4 | **`.approximate(target, tol=..., method=...)`** | `auto`, `call`, `minimax`, `economize`, `pade`, `newton`, `halley`, `stitch_regimes`, `base_change`, `strength_reduce`, `sparsify` | Fast transcendentals with an error bound, inverse roots, regime-stitched specials, sparse-operator compression |
| 5 | **`.factor(target, method=...)`** | `symmetric`, `complex_split`, `gauss_3m`, `winograd`, `karatsuba`, `butterfly`, `real_fft`, `two_real_fft`, `dct_via_fft`, `bluestein`, `wavelet_lifting`, `christoffel_darboux`, `addition_theorem`, `ozaki`, `regge_racah` | $2^d\times$ symmetry folding, SoA complex SIMD, INT8-to-FP64 Ozaki DGEMM |
| 6 | **`.accelerate(target, method=...)`** | `euler`, `aitken`, `wynn`, `levin_u`, `richardson`, `euler_maclaurin`, `poisson_ewald` | Slowly convergent series, lattice sums, extrapolation |
| 7 | **`.reduce_domain(target, rule=...)`** | `kummer`, `pfaff`, `euler_2f1`, `reflection`, `duplication`, `agm`, `carlson`, `exp_scale` | Hypergeometric/elliptic/special-function argument reduction |
| 8 | **`.solve_structured(target, structure=...)`** | `low_rank` (SMW, cyclic Thomas, Broyden, L-BFGS), `toeplitz` (Levinson–Durbin), `vandermonde` (Björck–Pereyra), `cyclic_reduction`, `householder`, `iterative_refine` | $O(N)$ / $O(N^2)$ structured linear solvers without dense LU |
| 9 | **`.integrate(target, method=...)` & `.parallelize_math(target, method=...)`** | `tanh_sinh`, `golub_welsch`, `filon`, `levin_osc`, `singularity_sub`, `verlet`, `strang`, `yoshida`, `adi`, `phase_amplitude`; `counter_rng`, `sobol_gray`, `sorting_network`, `branchless_bsearch`, `morton`, `montgomery`, `bit_reversal` | High-order quadrature, symplectic integrators, branchless & parallel math |

---

## Chain several steps

Each step gives a new kernel for the next one. A step that finds nothing to rewrite in it raises an error. Every verb is also a rule in `loopty.derive.rules`, and rules join with `|`:

```python
from loopty.derive import rules
from loopty.math import exp

@kernel
def growth(x: Arr[n, terms, Real], out: Arr[n, Real]):
    for i in out.dom:
        out[i] = reduce_sum(exp(x[i, j]) - 1.0 for j in x.dom[i])

# as calls: exp(x) - 1 becomes expm1(x), and the sum carries its rounding error along
d2 = derive(growth).stabilize().compensated_sum("out")

# as a recipe that you can use for many kernels
careful = rules.stabilize() | rules.compensated_sum("out")
d2 = derive(growth) | careful
print(d2.explain())
```

---

## Longer examples

### 1. Clenshaw without its history

The recurrence above stores all its values in two arrays, `u` and `v`, though each needs
only the two before it. `ring_buffer` keeps the last few values in scalars instead. isl
checks that no value is overwritten before it is read:

```python
sched = (
    d.schedule(target="c")
    .ring_buffer("u", "t", mode="registers")
    .ring_buffer("v", "t", mode="registers")
)
fn = sched.compile_c()
```

### 2. Shewchuk's geometric predicates (`ACCURACY_RESCUE`)

On which side of a line is a point? A quick test answers most cases. The others are computed
again with exact sums:

```python
from loopty.derive import predicates

orient = predicates.shewchuk_predicate("orient2d")
point = [np.array([v]) for v in (0.1, 0.1, 0.2, 0.2, 0.3, 0.3)]   # ax, ay, bx, by, cx, cy
side = np.zeros(1)
orient(*point, side)
assert side[0] == 0                                    # the three points are on one line
```

### 3. Ozaki INT8 slices for an FP64 product (`BOUNDED_APPROX`)

`derive(dot_kernel).factor("out", method="ozaki", slices=8)` splits the FP64 operands into slices of small integers, whose products are summed exactly.

Use it for a product whose entries are of similar size in each row of `A` and each column of `B`, on hardware that is fast with small integers, or with 10 slices where large terms cancel. Entries much smaller than the largest of their row or column are cut off: 8 slices keep 56 bits below the largest one.

The error is at most `max_error_bound * K * max|A[i, :]| * max|B[:, j]|` for a sum of `K` terms, where nothing over- or underflows. It is not relative to the result: `[1, 1e-20] @ [1e-20, 1]` gives 0. The matrix product that `compile_c()` calls refuses a NaN or an infinity. The code of the derived kernel gives a result that is not finite.

### 4. `exp`, `cos` and `sin` without a library call

A near-field kernel calls `exp(-kappa * r)` for every pair. This step replaces the call by a
polynomial, inside the formula where it stands:

```python
from loopty import let
from loopty.math import exp, sqrt

@kernel
def yukawa(
    x: Arr[Fin[nt], Fin[3], Real], y: Arr[Fin[ns], Fin[3], Real], w: Arr[Fin[ns], Real],
    kappa: Real, pot: Arr[Fin[nt], Real],
):
    for t in pot.dom:
        pot[t] = 0.0
        for s in w.dom:
            r = let(sqrt(
                (x[t, 0] - y[s, 0]) ** 2 + (x[t, 1] - y[s, 1]) ** 2 + (x[t, 2] - y[s, 2]) ** 2
            ))
            pot[t] += exp(-kappa * r) / r * w[s]

fast = derive(yukawa).approximate("exp", 1e-12, domain=(-8.0, 0.0))
for fact in fast.facts[:2]:
    print(fact.status, fact.statement)
```

`domain` is the interval of the argument, here of `-kappa * r`. The C code is products and
`fma`, with no library call and no table. Write `let` for a value the call uses, such as `r`,
so that C computes it once. The same step takes `"cos"` and `"sin"`:
`derive(k).approximate("cos", 1e-12, domain=(0.0, 50.0)).approximate("sin", 1e-12, domain=(0.0, 50.0))`.
Both then share the reduction of the angle.

**How far off it is** has two parts, and each is a fact with its own label:

- *approximation*, in exact arithmetic: here `5.53e-13`. A Lanky newer than 0.11 decides it
  for the whole interval, with the error of the reduction inside. An older one cannot, and
  the fact says `tested`, estimated from samples, which is no bound.
- *rounding*: here `9.27e-15`, for IEEE numbers and the operations as written or fused.
  Fast math would void it, and the NaN below, so Loopty builds such a kernel without it.
  The rounding of the argument, `-kappa * r`, is not in it, nor is that of the rest of the
  kernel.

Together they stay below the tolerance, or the step refuses. Both are absolute, for the
function alone.

**Outside the interval** the result is NaN. With `outside="call"` the kernel calls the library
there instead, which keeps a compiler from using vector instructions for the loop.

Compile for the machine that runs it, with `.with_host_isa()` or `compile_c(native=True)`.
Without the `fma` instruction each `fma` is a slow library call, with the same result.

### 5. Sparse and scaled tables

A threshold such as `|A| > 1e-14` for a whole matrix zeroes its small columns. A Taylor table has columns as small as `1/24!`, near `1e-24`, and each belongs to a high-degree mode. Two steps rewrite the table of a kernel without that loss, and the rest of the kernel stays:

```python
import math

import numpy as np

from loopty import Arr, Fin, Real, derive, kernel, reduce_sum, table

n = 25
A = np.triu([[(1.0 + r) / math.factorial(c) for c in range(n)] for r in range(n)])
W = table(A)

@kernel
def f(x: Arr[Fin[25], Real], y: Arr[Fin[25], Real]) -> None:
    for i in Fin.loop(n):
        y[i] = 5 + 2 * reduce_sum(W[i, j] * x[j] for j in Fin.loop(n))

sparse = derive(f).approximate("W", 1e-14, method="sparsify")
scaled = derive(f).stabilize("W", method="equilibrate")
print([name for name, _ in sparse.term.tables])   # ['W_val', 'W_col', 'W_nnz']
print([name for name, _ in scaled.term.tables])   # ['W_eq', 'W_col_scale']

sparse.audit()
report = scaled.audit(check_conditioning=True).conditioning
print(report.per_table["W_eq"].dynamic_range < 2)  # True
```

- **`method="sparsify"`** sums over the entries that are kept. With `tol`, each column of the table is within `tol` of what it was, in the 2-norm. This says nothing about a result whose terms cancel. `mode="structural"` leaves out only entries that are 0. The step rewrites `reduce_sum(W[i, j] * ... for j in Fin[n])` over all columns, and refuses a kernel that reads `W` in another way. An infinite `x[j]` beside an entry that is left out no longer gives a NaN.
- **`method="equilibrate"`** scales each column (or row, or both, with `axis`) by a power of two, and multiplies the scale back in the kernel. The scales times the scaled table give the old table bit for bit. A column whose entries are too far apart is scaled only as far as that holds. The step adds no digits: in double precision the kernel gives the bits it gave before, unless a scale times an entry of `x` leaves the range. Scale a table before you apply one threshold to it, or store it in a narrower type. `radix2=False` gives norms of 1, and rounds each entry: this is a bounded approximation, and the bound is a relative one for each entry of the table.

The functions behind them take matrices. `pack_sparse_verified(A, tol=1e-14)` gives the packed arrays, `equilibrate_operator(A)` and `equilibrate_operator_pair(B, A)` the scaled ones, and `sparse_matvec(matrix=A)` a kernel for the product alone.

`check_conditioning` reports the range of the norms, zero columns and rows, and entries that the type of the table does not hold. Only the last make `ok` false. A wide range is a warning, unless you set a limit with `dynamic_range_fail=1e12`; for zero columns ask with `check_dead_columns=True`. `check_sparse_pack` compares a packed table that you made yourself with the dense one:

```python
from loopty.verify import check_sparse_pack

val, col = A[:, :1], np.zeros((n, 1), dtype=np.int32)
print(check_sparse_pack(A, val, col).errors[0])
# sparse_operator: sparse pack silently dropped 24 nonzero column(s): [col 1 ...
```

---

## One kernel for 1D, 2D and 3D

`loopty.ir.dim_generic` and `loopty.derive.clifford` let you write an algorithm once for every dimension:

- **`Axes[dim]` & `nd_domain(dim, extents)`**: Parameterize hypercube loop nests by compile-time `dim` (`1, 2, 3`).
- **`tensor_apply(x, factors)`**: Separable Kronecker contraction $(F_1 \otimes \dots \otimes F_d)\,x$ lowered into $d$ staged contractions.
- **`hypercube_butterfly(dim)`**: General $B_d$ ($2^d$-orthant) Walsh–Hadamard parity butterfly (`2` in 1D, `4` in 2D, `8` in 3D).
- **`MultiIndex(dim, p)` & `PDEOperator(dim, ...)`**: Dimension-generic Taylor basis, PDE compression, and $2d$-cone directional dispersion.
- **`CliffordAlgebra(p, q, r)` (`loopty.derive.clifford`)**: Dimension-independent geometric algebra (`wedge`, geometric product, reflections, rotors), for rotations and reflections in any dimension. Products known to be zero are left out of the generated kernel.

```python
from loopty.derive.clifford import CliffordAlgebra, derive_clifford_kernel, rotate

cl3 = CliffordAlgebra(3, 0, 0)      # Cl(3, 0, 0): scalars, vectors, bivectors, rotors
turn = derive_clifford_kernel(
    cl3,
    inputs={"v": "vector", "R": "rotor"},
    expr_fn=lambda v, R: rotate(v, R),
    name="turn",
    uniform_inputs=("R",),            # one rotor for all vectors
)
```

---

## From a derivation to a schedule

`d.schedule(target=...)` gives an ordinary `Schedule` that keeps the facts of the derivation. Go on with `.ring_buffer(...)`, `.tile(...)`, `.vectorize(...)`, `.precision(...)` or `.compile_c()`, for C, OpenCL, CUDA or WebAssembly. isl checks each of these steps as for any other kernel.
