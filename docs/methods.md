# Verified Numerical Methods Catalogue (`loopty.methods`)

`loopty.methods` is Loopty's discoverable catalogue of practical, schedulable
numerical methods, paired directly with mathematical specifications in
`lanky`.

## The `lanky` ↔ `loopty.methods` Contract

The ecosystem separates mathematical truth from machine realization across two
complementary layers:

| Layer | Responsibility |
| --- | --- |
| **`lanky`** (`lanky.known`, `lanky.hpc`, `lanky.algebra`) | Owns the mathematical specification: definitions, algebraic identities, preconditions, stability and rounding bounds, and constructive proofs designed to compose with other mathematics. |
| **`loopty.methods`** | Owns the practical, executable realization: symbolic ISL-verified `@kernel` / `@program` specs (`0 REFUTED`), memory layouts, checked `Schedule` presets, compiled C/device execution, and NumPy differential parity checkers. |

Every entry in `loopty.methods` is a frozen `Method` descriptor carrying a
`MethodSpec` that explicitly cross-links its `lanky` specification via
`spec.lanky_ref` (or a direct `spec.lanky_object`), along with its
preconditions and invariants.

## Zero-Cost Lazy Discovery

Importing `loopty.methods` loads neither `loopy` nor `islpy`. You can browse,
filter, and search the entire catalogue before touching any compiler backend:

```python
import loopty.methods as lm

# Browse all registered methods or filter by domain
all_methods = lm.list_methods()
krylov_methods = lm.list_methods(domain="krylov")

# Search across names, domains, summaries, preconditions, and lanky refs
scan_hits = lm.search_methods("scan")
horner = lm.get_method("horner")

# Resolve the live linked lanky claim
claim_obj = horner.resolve_lanky_spec()
```

## Available Domains

| Domain | Module | Methods | Linked `lanky` / Spec |
| --- | --- | --- | --- |
| **Krylov** | `loopty.methods.krylov` | `cg`, `pcg`, `bicgstab`, `gmres`, `minres`, `lanczos` (+ building-block `@kernel`s `axpy`, `dot`, `matvec`, `arnoldi_mgs_step`, `givens_update`) | `lanky.known.distribute`, `lanky.known.sum_of_sums`, `lanky.known.orthogonal_preserves_norm` |
| **Linear Algebra** | `loopty.methods.linalg` | `gemv`, `gemm`, `trsv_lower`, `cholesky`, `qr_mgs` | `lanky.known.distribute`, `lanky.known.sum_exchange`, `lanky.known.lower_triangle_covered_once`, `lanky.known.orthogonal_preserves_norm` |
| **Discrete Transforms** | `loopty.methods.fft` | `walsh_hadamard`, `fft_1d`, `dft_1d`, `dct_ii_1d` (+ butterfly `@kernel`s `fwht_stage`, `radix2_fft_stage`) | `lanky.algebra.walsh_hadamard`, `lanky.known.sum_exchange` |
| **ODE & Time Stepping** | `loopty.methods.ode` | `rk4_step` (+ `rk4_integrate`), `velocity_verlet_step` (+ `velocity_verlet_integrate`), `gauss_legendre_quad` (+ `integrate_gauss_legendre`) | `lanky.known.sum_of_sums`, `lanky.known.distribute` |
| **Singular Quadrature** | `loopty.methods.quadrature` | `singular_quadrature` ($x^\alpha$, $\log x$, $x^\alpha \log x$ via backward-stable Legendre moments), `weighted_quadrature` | `lanky.known.sum_exchange`, `lanky.known.distribute` |
| **Sparse** | `loopty.methods.sparse` | `spmv_csr` (dependent ragged `Arr` fibers) | `lanky.hpc.csr_range_in_bounds` |
| **Special & Polynomials** | `loopty.methods.special` | `horner`, `estrin`, `exp1`, `ein`, `owens_t` | `lanky.known.horner_rounding_bound`, `lanky.known.estrin_rounding_bound`, `lanky.known.rest_of_a_series` |
| **Parallel Prefix** | `loopty.methods.parallel` | `exclusive_scan`, `inclusive_scan` (wrapping `loopty.stdlib.scan`) | `lanky.hpc.exclusive_scan_monotone`, `lanky.hpc.inclusive_scan_monotone` |
| **Stencils** | `loopty.methods.stencil` | `stencil_1d`, `jacobi_2d` (checked tiled C presets) | `lanky.hpc.tiled_remainder_coverage` |
| **ML & Attention** | `loopty.methods.ml` | `flash_attention`, `relu` (wrapping `loopty.stdlib.attention` & `loopty.stdlib.activations`) | `loopty.stdlib.attention.online_softmax`, `lanky.known.abs_of_positive` |

## Scheduling, Compilation, and Differential Parity

Every `Method` exposes four uniform operations:

- `method.resolve_kernel()` — returns the declarative Loopty `@kernel` (or kernel map for multi-kernel solvers).
- `method.schedule(target="c", **opts)` — builds the method's checked `Schedule` preset for `target`.
- `method.compile(target="c", **opts)` — compiles the checked schedule to an executable callable.
- `method.check_parity(*args, rtol=1e-6, atol=1e-8, target="c", **kwargs)` — executes the compiled method on `target`, checks numerical agreement with the NumPy reference, and returns the computed result.

### Example: Compiled Krylov Solvers

```python
import numpy as np
from loopty.methods import get_method, krylov

# Build a symmetric positive definite test system
rng = np.random.default_rng(0)
B = rng.normal(size=(16, 16))
A = B @ B.T + 16.0 * np.eye(16)
b = rng.normal(size=16)

# Solve using compiled Loopty C kernels (axpy, dot, matvec)
res = krylov.cg(A, b, tol=1e-12, target="c")
assert res.converged and res.residual_norm < 1e-11

# Or run the built-in differential parity check via the catalogue descriptor
get_method("cg").check_parity(A, b, rtol=1e-10, atol=1e-10)
```

### Example: Checked Tiled Stencil & Dense Linear Algebra

```python
import numpy as np
from loopty.methods import get_method

# Checked 2D tiled Jacobi stencil compiled to C
jacobi = get_method("jacobi_2d")
sched = jacobi.schedule(target="c", tile_i=8, tile_j=8)
grid = np.random.default_rng(1).normal(size=(24, 24))
out = jacobi.check_parity(grid, rtol=1e-12, atol=1e-12)

# Cholesky LL^T factorization compiled to C
chol = get_method("cholesky")
L = chol.check_parity(A, rtol=1e-11, atol=1e-11)
```

### Registering Custom Methods

Downstream projects can register domain-specific verified methods in their own
`MethodRegistry` or in the process-wide default registry via `register_method`:

```python
from loopty.methods import Method, MethodRegistry, MethodSpec

registry = MethodRegistry()
registry.register_method(
    Method(
        name="custom_dot",
        domain="linalg",
        summary="Weighted inner product.",
        kernel=my_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.distribute",
            preconditions=("x, y, w share length n",),
            invariants=("out[0] == sum_i w[i] * x[i] * y[i]",),
        ),
        reference=lambda x, y, w: (w * x * y).sum(),
    )
)
```
