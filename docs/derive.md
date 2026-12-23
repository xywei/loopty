# Mathematical Derivations (`loopty.derive`)

Loopty separates **what** you compute from **which mathematical reformulation** you use and **how** you execute it on hardware:

```text
Textbook @kernel  ──▶  loopty.derive (math + proofs)  ──▶  Schedule / Pipeline (hardware + ISL)  ──▶  Compiled
```

Write a short, textbook `@kernel` that runs directly on NumPy as your reference oracle. Derive faster or numerically safer algorithms through immutable, checked `Derivation` steps — carrying explicit soundness tiers, error bounds, and Lanky/ISL facts (`0 REFUTED`) straight into `Schedule` and native C / OpenCL / CUDA / WebAssembly compilation.

---

## Three Soundness Tiers

Every derivation step records its mathematical guarantee in a `SoundnessTier` ledger:

| Tier | Meaning | Verification |
| --- | --- | --- |
| **`EXACT`** | Algebraically identical over exact reals ($\mathbb{R}$ / $\mathbb{C}$), e.g., Clenshaw, Horner, symmetric butterfly, complex split, Clifford blade pruning. | CAS / `lanky.induction` + ISL `0 REFUTED`. |
| **`ACCURACY_RESCUE`** | Same mathematical value over $\mathbb{R}$, strictly smaller floating-point forward/cancellation error (e.g., EFT `two_sum`/`two_prod`, Kahan/Neumaier/Klein `compensated_sum`, `Dot2`, Kahan FMA `ab - cd`, Shewchuk exact predicates, Miller backward recurrence). | Higham forward-error / ULP bound + ISL `0 REFUTED`. |
| **`BOUNDED_APPROX`** | Certified approximation within a user-specified tolerance `tol` on an explicit domain $[a, b]$ (e.g., interval-certified minimax Remez/Chebyshev, Padé, Newton/Halley, Levin/Wynn series acceleration, quadrature). | Certified `max_error_bound <= tol` + domain guard + ISL `0 REFUTED`. |

Inspect any derivation or assert full soundness at any time:

```python
print(d.explain())   # table: step | tier | proof | error_bound | notes
d.audit()            # asserts 0 REFUTED and every BOUNDED_APPROX certified <= tol
```

---

## The 9 Orthogonal Verbs

Rather than exposing dozens of flat methods, `Derivation` organizes every mathematical transform under **9 intuitive verbs** (plus direct shortcuts `.horner()`, `.clenshaw()`, `.to_recurrence()`):

| # | Verb | Key `method` / `rule` / `structure` choices | Typical use |
| --- | --- | --- | --- |
| 1 | **`.evaluate(target, ..., method=...)`** | `horner`, `estrin`, `paterson_stockmeyer`, `horner_derivs`, `clenshaw`, `lentz`, `barycentric`, `decasteljau` | Polynomials, orthogonal series, continued fractions, splines |
| 2 | **`.recurrence(target, axis, family=..., solver=...)`** | `auto`, `up`, `miller`, `olver`; `PDEOperator` multi-index Taylor recurrences | Bessel, Legendre, Chebyshev, Fourier, PDE multipole expansions |
| 3 | **`.stabilize(target=None, method=...)`** | `auto`, `two_sum`, `two_prod`, `compensated_sum`, `dot2`, `kahan_fma`, `cancellation`, `cody_waite`, `double_double`, `shewchuk`, `log_semiring`, `qr_least_squares`, `welford`, `online_softmax`, `erfcx` | Catastrophic cancellation, exact geometric predicates, ill-conditioned sums |
| 4 | **`.approximate(target, tol=..., method=...)`** | `auto`, `minimax`, `economize`, `pade`, `newton`, `halley`, `stitch_regimes`, `base_change`, `strength_reduce` | Certified fast transcendentals, inverse roots, regime-stitched specials |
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

Eliminating `cos(m * phi)` / `sin(m * phi)` inside an azimuthal expansion via Clenshaw recurrence and compacting the recurrence history into two scalar shift registers (`Schedule.ring_buffer`) delivers a **4.47× speedup** in native C with **0 `REFUTED`** ISL obligations:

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
