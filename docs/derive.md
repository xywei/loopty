# Mathematical Derivations (`loopty.derive`)

Loopty separates **what** you compute from **which mathematical reformulation** you use and **how** you execute it on hardware:

```text
Textbook @kernel  ──▶  loopty.derive (math + evidence)  ──▶  Schedule / Pipeline (hardware + ISL)  ──▶  Compiled
```

Write a short, textbook `@kernel` that runs directly on NumPy as your reference oracle. Derive faster or numerically safer algorithms through immutable, checked `Derivation` steps — carrying soundness tiers, error bounds, and Lanky/ISL facts that say what was checked straight into `Schedule` and native C / OpenCL / CUDA / WebAssembly compilation.

---

## Three Soundness Tiers

A `SoundnessTier` says what kind of rewrite a step is. It does not say that the step is right. What is known of that is the `evidence` of the step, below.

| Tier | Meaning | What Loopty checks |
| --- | --- | --- |
| **`EXACT`** | Algebraically identical over exact reals ($\mathbb{R}$ / $\mathbb{C}$), e.g., Clenshaw, Horner, symmetric butterfly, complex split, Clifford blade pruning. | isl decides where the kernel reads and stores. SymPy simplifies the built-in recurrences, or the numbers are compared on drawn inputs. |
| **`ACCURACY_RESCUE`** | Same mathematical value over $\mathbb{R}$, strictly smaller floating-point forward/cancellation error (e.g., EFT `two_sum`/`two_prod`, Kahan/Neumaier/Klein `compensated_sum`, `Dot2`, Kahan FMA `ab - cd`, Shewchuk exact predicates, Miller backward recurrence). | isl decides where the kernel reads and stores, and the numbers are compared on drawn inputs. The error bounds are from the literature (Higham) and are not checked. |
| **`BOUNDED_APPROX`** | An approximation within a user-specified tolerance `tol` on an explicit domain $[a, b]$ (e.g., minimax Remez/Chebyshev, Padé, Newton/Halley, Levin/Wynn series acceleration, quadrature). | For minimax, Padé and Newton, interval arithmetic encloses the error of a built-in function. For a function of your own the error is estimated from samples. If it comes with an `interval_func`, the bound is assumed, because nothing checks that enclosure. Other bounds are assumed too. |

Inspect any derivation at any time:

```python
print(d.explain())            # table: step | tier | evidence | error bound | notes
report = d.audit()            # refuses a refuted fact or a missing error bound
print(report.all_proved)      # whether every step is decided or proved
```

`audit()` passes a step that is only tested or assumed. `all_proved` is true only if every
step, and all that it rests on, is decided or proved. One weaker step makes it false.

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
algorithm in the place of the body without reading it, so look at the fact: it says when
your body computes something else.

`proof_gate(schedule, [], minimum="decided")` of `loopty.verify.proof_gate` holds for
these steps too. Ask for `minimum="tested"` if a comparison is enough for you. The gate
refuses an assumed step with or without a minimum. Compare its kernel with one that you
trust, and then say that you accept it: `proof_gate(schedule, derivation.facts)`.

---

## The 9 Orthogonal Verbs

Rather than exposing dozens of flat methods, `Derivation` organizes every mathematical transform under **9 intuitive verbs** (plus direct shortcuts `.horner()`, `.clenshaw()`, `.to_recurrence()`):

| # | Verb | Key `method` / `rule` / `structure` choices | Typical use |
| --- | --- | --- | --- |
| 1 | **`.evaluate(target, ..., method=...)`** | `horner`, `estrin`, `paterson_stockmeyer`, `horner_derivs`, `clenshaw`, `lentz`, `barycentric`, `decasteljau` | Polynomials, orthogonal series, continued fractions, splines |
| 2 | **`.recurrence(target, axis, family=..., solver=...)`** | `auto`, `up`, `miller`, `olver`; `PDEOperator` multi-index Taylor recurrences | Bessel, Legendre, Chebyshev, Fourier, PDE multipole expansions |
| 3 | **`.stabilize(target=None, method=...)`** | `auto`, `two_sum`, `two_prod`, `compensated_sum`, `dot2`, `kahan_fma`, `cancellation`, `cody_waite`, `double_double`, `shewchuk`, `log_semiring`, `qr_least_squares`, `welford`, `online_softmax`, `erfcx`, `equilibrate` | Catastrophic cancellation, exact geometric predicates, ill-conditioned sums, tables scaled by powers of two |
| 4 | **`.approximate(target, tol=..., method=...)`** | `auto`, `minimax`, `economize`, `pade`, `newton`, `halley`, `stitch_regimes`, `base_change`, `strength_reduce`, `sparsify` | Fast transcendentals with an error bound, inverse roots, regime-stitched specials, sparse-operator compression |
| 5 | **`.factor(target, method=...)`** | `symmetric`, `complex_split`, `gauss_3m`, `winograd`, `karatsuba`, `butterfly`, `real_fft`, `two_real_fft`, `dct_via_fft`, `bluestein`, `wavelet_lifting`, `christoffel_darboux`, `addition_theorem`, `ozaki`, `regge_racah` | $2^d\times$ symmetry folding, SoA complex SIMD, INT8-to-FP64 Ozaki DGEMM |
| 6 | **`.accelerate(target, method=...)`** | `euler`, `aitken`, `wynn`, `levin_u`, `richardson`, `euler_maclaurin`, `poisson_ewald` | Slowly convergent series, lattice sums, extrapolation |
| 7 | **`.reduce_domain(target, rule=...)`** | `kummer`, `pfaff`, `euler_2f1`, `reflection`, `duplication`, `agm`, `carlson`, `exp_scale` | Hypergeometric/elliptic/special-function argument reduction |
| 8 | **`.solve_structured(target, structure=...)`** | `low_rank` (SMW, cyclic Thomas, Broyden, L-BFGS), `toeplitz` (Levinson–Durbin), `vandermonde` (Björck–Pereyra), `cyclic_reduction`, `householder`, `iterative_refine` | $O(N)$ / $O(N^2)$ structured linear solvers without dense LU |
| 9 | **`.integrate(target, method=...)` & `.parallelize_math(target, method=...)`** | `tanh_sinh`, `golub_welsch`, `filon`, `levin_osc`, `singularity_sub`, `verlet`, `strang`, `yoshida`, `adi`, `phase_amplitude`; `counter_rng`, `sobol_gray`, `sorting_network`, `branchless_bsearch`, `morton`, `montgomery`, `bit_reversal` | High-order quadrature, symplectic integrators, branchless & parallel math |

---

## Fluent Chaining & Pipeable `rules`

Every verb is also a first-class composable `Rule` in `loopty.derive.rules` that composes with `|`:

```python
from loopty import derive
from loopty.derive import FourierCosSin, rules

# Style 1: Fluent verbs
d = (
    derive(azimuthal_t2e)
    .evaluate("out", axis="m", method="clenshaw", family=FourierCosSin)
    .stabilize("out", method="compensated_sum")
)

# Style 2: Reusable pipeable rule recipes
fmm_recipe = (
    rules.clenshaw("out", axis="m", family=FourierCosSin)
    | rules.compensated_sum("out")
)
d = derive(azimuthal_t2e) | fmm_recipe
d.audit()
```

---

## End-to-End Walkthroughs

### 1. Goertzel–Clenshaw + Shift-Register `ring_buffer` + `compile_c`

Eliminating `cos(m * phi)` / `sin(m * phi)` inside an azimuthal expansion via Clenshaw recurrence and compacting the recurrence history into two scalar shift registers (`Schedule.ring_buffer`) leaves **0 `REFUTED`** ISL obligations:

```python
from loopty import derive
from loopty.derive import FourierCosSin

sched = (
    derive(azimuthal_t2e)
    .clenshaw("out", "m", family=FourierCosSin)
    .schedule(target="c")
    .ring_buffer("u", "t", mode="registers")
    .ring_buffer("v", "t", mode="registers")
)
fn = sched.compile_c()   # zero-copy native C shared library with -O3
```

### 2. Shewchuk Exact Geometric Predicates (`ACCURACY_RESCUE`)

```python
from loopty.derive import predicates

orient = predicates.derive_orient2d()   # adaptive Stage-1 fast filter -> exact expansion
assert orient.evidence.verified and orient.evidence.refuted_count == 0
```

### 3. Ozaki INT8 slices for an FP64 product (`BOUNDED_APPROX`)

`derive(dot_kernel).factor("out", method="ozaki", slices=8)` splits the FP64 operands into slices of small integers, whose products are summed exactly.

Use it for a product whose entries are of similar size in each row of `A` and each column of `B`, on hardware that is fast with small integers, or with 10 slices where large terms cancel. Entries much smaller than the largest of their row or column are cut off: 8 slices keep 56 bits below the largest one.

The error is at most `max_error_bound * K * max|A[i, :]| * max|B[:, j]|` for a sum of `K` terms, where nothing over- or underflows. It is not relative to the result: `[1, 1e-20] @ [1e-20, 1]` gives 0. The matrix product that `compile_c()` calls refuses a NaN or an infinity. The code of the derived kernel gives a result that is not finite.

### 4. Sparse and scaled tables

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

## Dimension-Generic Primitives & Clifford Algebra

Write algorithms **once** for 1D, 2D, and 3D using `loopty.ir.dim_generic` and `loopty.derive.clifford` — zero 3D-only hacks or duplicated 2D/3D engines:

- **`Axes[dim]` & `nd_domain(dim, extents)`**: Parameterize hypercube loop nests by compile-time `dim` (`1, 2, 3`).
- **`tensor_apply(x, factors)`**: Separable Kronecker contraction $(F_1 \otimes \dots \otimes F_d)\,x$ lowered into $d$ staged contractions.
- **`hypercube_butterfly(dim)`**: General $B_d$ ($2^d$-orthant) Walsh–Hadamard parity butterfly (`2` in 1D, `4` in 2D, `8` in 3D).
- **`MultiIndex(dim, p)` & `PDEOperator(dim, ...)`**: Dimension-generic Taylor basis, PDE compression, and $2d$-cone directional dispersion.
- **`CliffordAlgebra(p, q, r)` (`loopty.derive.clifford`)**: Dimension-independent geometric algebra (`wedge`, geometric product, reflections, rotors) that prunes structurally zero blades at compile time into pure scalar FMAs — unifying 2D complex rotations, 3D quaternions, and $d$D Givens/Householder reflections.

```python
from loopty.derive.clifford import CliffordAlgebra, derive_clifford_kernel
from loopty.ir.dim_generic import MultiIndex, hypercube_butterfly, nd_domain, tensor_apply

cl3 = CliffordAlgebra(3, 0, 0)      # Cl(3, 0, 0): unifies scalars, vectors, bivectors, rotors
rotor_knl = derive_clifford_kernel(cl3, op="sandwich")
```

---

## Handoff to `Schedule` & `trace_precision`

Calling `d.schedule(target=...)` attaches all derivation facts to the resulting `Schedule`, preserves `0 REFUTED` under `IslOracle`, and composes directly with `.ring_buffer(...)`, `.tile(...)`, `.vectorize(...)`, `.precision(...)`, `.compile_c()`, CUDA, OpenCL, and WebAssembly targets.
