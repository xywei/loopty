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
| **`loopty.methods`** | Owns the practical, executable realization: symbolic ISL-verified `@kernel` specs (`0 REFUTED`), memory layouts, checked `Schedule` presets, compiled C/device execution, and NumPy differential parity checkers. |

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

## Verified LLM Inference Primitives (`loopty.stdlib.llm`)

`loopty.stdlib.llm` provides textbook, shape- and dtype-polymorphic LLM
inference kernels (`T = DType("T", default=Real, kind="floating")`) with
symbolic `Dim` axes, body-local `Arr[...]` temporaries only, `0 REFUTED`
obligations under `IslOracle()`, `0` `lint_numerics` cancellation findings,
and lazy `@lru_cache` construction (zero heavy top-level imports).

| Kernel | Signature / Semantics | Checked Schedule Factory |
| --- | --- | --- |
| `rms_norm` | `(x[nt, d], weight[d], eps, out[nt, d])` — row-wise `x * weight / sqrt(mean(x^2) + eps)` | `schedule_rms_norm` |
| `fused_residual_rms_norm` | `(x, residual, weight, eps, h_out, out)` — fused residual add + RMSNorm emitting both `h_out` and `out` | `schedule_rms_norm` |
| `rope_apply` | `(x[nt, nh, 2*hd_half], cos_cache, sin_cache, pos_ids, out)` — interleaved rotary embedding indexed by `pos_ids[t]` | `schedule_rope_apply` |
| `swiglu` | `(gate[nt, d], up[nt, d], out[nt, d])` — fused gated MLP `(gate / (1 + exp(-gate))) * up` | `schedule_swiglu` |
| `paged_gqa_decode` | `(q[bs, n_kv, g, hd], k_cache, v_cache, block_tables, seq_lens, inv_sqrt_d, out)` — single-token GQA decode over paged KV cache (2-pass max-subtracted softmax, exact masking past `seq_lens`) | `schedule_paged_gqa_decode` |
| `moe_grouped_gemm` | `(x[nt, k], w[n_exp, m, k], expert_ids[nt], out[nt, m])` — routed MoE projection indexed by `expert_ids[t]` | `schedule_moe_grouped_gemm` |
| `splitk_gemv` | `(x[bs, k], w[m, k], out[bs, m])` — decode batched GEMV with optional `tile_k` splitting | `schedule_splitk_gemv` |

Every schedule factory supports `target="c"`, `"wasm"`, `"opencl"`, `"cuda"`,
`"cuda:sm_*"` (e.g. `"cuda:sm_80"`, `"cuda:sm_90a"`, `"cuda:sm_100a"`), or a
`CudaTarget` instance:

```python
import numpy as np
from loopty.stdlib.llm import (
    fused_residual_rms_norm,
    rms_norm,
    schedule_rms_norm,
    schedule_swiglu,
    swiglu,
)

rng = np.random.default_rng(0)
x = rng.normal(size=(8, 32)).astype(np.float64)
w = rng.normal(size=(32,)).astype(np.float64)
out = np.zeros_like(x)

# 1. Compile and verify RMSNorm on C
fn_rms = schedule_rms_norm(rms_norm, target="c").compile_c()
fn_rms(x, w, 1e-6, out)
ref = x * w / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-12)

# 2. Fused residual + RMSNorm reuses schedule_rms_norm
res = rng.normal(size=(8, 32)).astype(np.float64)
h_out, norm_out = np.zeros_like(x), np.zeros_like(x)
schedule_rms_norm(fused_residual_rms_norm, target="c").compile_c()(
    x, res, w, 1e-6, h_out, norm_out
)
np.testing.assert_allclose(h_out, x + res, rtol=1e-12, atol=1e-12)

# 3. SwiGLU gated MLP
gate, up, mlp_out = rng.normal(size=(8, 32)), rng.normal(size=(8, 32)), np.zeros((8, 32))
schedule_swiglu(swiglu, target="c").compile_c()(gate, up, mlp_out)
np.testing.assert_allclose(mlp_out, (gate / (1.0 + np.exp(-gate))) * up, rtol=1e-12)
```

## Verified batched linear algebra (`loopty.stdlib.linalg`) and sort / CSR (`loopty.stdlib.sort_csr`)

Two additional lazy stdlib submodules provide ISL-verified (`0 REFUTED`, `0`
`lint_numerics` cancellation findings) kernels, CPU/GPU/Wasm schedule factories,
and single-`.so` `StageBundle` builders:

| Module | Primitives & Entry Points | Notes |
| --- | --- | --- |
| `loopty.stdlib.linalg` | `batched_gemm`, `batched_matvec`, `batched_cholesky`, `batched_trsm_lower`, `batched_trsm_upper`, `batched_cholesky_solve`, `batched_lu_nopivot`, `batched_lu_solve`, `batched_qr_mgs`, `batched_qr_solve`, `batched_linalg_bundle` | Dtype-polymorphic (`float32`/`float64`), `schedule_batched_*` for CPU (`c`/`wasm`) and GPU (`opencl`/`cuda`/`CudaTarget`) |
| `loopty.stdlib.sort_csr` | `compact_indices`, `compact`, `csr_bin`, `radix_sort_pairs`, `partition_by_cost`, `run_cost_balanced`, `compact_bundle`, `csr_bin_bundle`, `radix_sort_bundle` | Stable parallel 8-bit radix sort (`uint32`/`uint64`/`int32`/`int64` keys), stream compaction, CSR binning, and compiled cost-balanced chunk partitioning |

```python
import numpy as np
from loopty.stdlib.linalg import batched_cholesky_solve, schedule_batched_cholesky_solve
from loopty.stdlib.sort_csr import compact, csr_bin, radix_sort_pairs

# 1. Batched SPD Cholesky solve (B, N, N) x (B, N, NRHS)
A = np.broadcast_to(np.diag([4.0, 9.0, 16.0]), (4, 3, 3)).copy()
B = np.ones((4, 3, 2), dtype=np.float64)
X = np.zeros_like(B)
schedule_batched_cholesky_solve(batched_cholesky_solve, target="c").compile_c()(A, B, X)
np.testing.assert_allclose(X, np.linalg.solve(A, B), rtol=1e-12)

# 2. Stream compaction, CSR binning, and stable radix key-value sort
vals = np.array([10, 20, 30, 40], dtype=np.int32)
mask = np.array([1, 0, 1, 1], dtype=np.int32)
assert np.array_equal(compact(vals, mask), np.array([10, 30, 40], dtype=np.int32))
row_ptr, col_idx = csr_bin(np.array([2, 0, 2, 1], dtype=np.int32), n_bins=3)
assert row_ptr.tolist() == [0, 1, 2, 4]
keys_out, vals_out = radix_sort_pairs(
    np.array([5, 1, 3, 1], dtype=np.uint32),
    np.array([0, 1, 2, 3], dtype=np.int32),
)
assert keys_out.tolist() == [1, 1, 3, 5] and vals_out.tolist() == [1, 3, 2, 0]
```
