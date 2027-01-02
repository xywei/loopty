# Local arrays and static type checking

Loopty kernels are ordinary Python functions. Use `local(...)` for kernel-local
arrays and `typing.Annotated[Arr, ...]` for parameter annotations so that
`ruff`, `basedpyright`/`pyright`, and `mypy` check your kernel files with zero
exclusions and zero `# noqa: F821` directives—while still catching real mistakes
inside the kernel body.

## One rule for local arrays

Every local-array spelling (`local(...)`, `Arr.zeros(...)`, `scratch(...)`, and
body-level `name: Arr[...]`) follows the same affine dimension rule: each extent
may be a non-negative integer constant or a loop-invariant quasi-affine integer
expression over parameter extents, integer parameters, and `dims(...)` size
symbols—such as `Fin[n + 1]`, `Fin[n + D + 2]`, `Fin[2 * m + 1]`, or
`(n + 15) // 16`.

| Spelling | Where to use it | Lifetime & placement |
| --- | --- | --- |
| `work = local(Fin[m], Fin[n + D + 2], Real)` | **Recommended default** at kernel top-level or inside a loop | Top-level: kernel-scoped, heap-backed on C targets. Inside a loop: loop-scoped, auto-promoted to heap when over `LOOPTY_MAX_STACK_BYTES`. |
| `work = Arr.zeros((Fin[n + 1],), Real)` | Top-level zero-initialized dense temporary | Kernel-scoped, heap-backed on C targets. |
| `buf = scratch((Fin[n + 1],), Real, memory="auto")` | Loop-scoped temporary with explicit GPU memory-space hints (`"private"` / `"local"`) | Loop-scoped; stays on C stack while small, auto-promoted to heap when over `LOOPTY_MAX_STACK_BYTES` (or emits `StackLimitWarning` if inside an OpenMP-parallel loop). |
| `work: Arr[Fin[n], Real]` | Polyhedral `Where[...]`, ragged `Fin[cnt]`, or custom `Layout` locals | Kernel-scoped, heap-backed on C targets (requires `# noqa: F821` / type-checker ignore on the bare annotation). |

### Local-only size symbols in native Python

When a size symbol such as `D = Dim("D")` (via `dims(...)`) appears only in a
local array extent (for example `local(Fin[n + D + 2], Real)`), pass it by name
when calling the kernel natively in Python, just as you do in compiled or
interpreted runs:

```python
from __future__ import annotations

from typing import Annotated

import numpy as np
from loopty import Arr, Fin, Real, dims, kernel, local

n, m, D = dims("n m D")


@kernel
def padded_work(
    x: Annotated[Arr, Fin[m], Fin[n], Real],
    y: Annotated[Arr, Fin[m], Fin[n], Real],
) -> None:
    work = local(Fin[m], Fin[n + D + 2], Real)
    for i, j in x.dom:
        work[i, j + 1] = x[i, j] + 1.0
    for i, j in y.dom:
        y[i, j] = work[i, j] + work[i, j + 1] + work[i, j + 2]


x = np.ones((4, 8))
y = np.zeros_like(x)
padded_work(x, y, D=4)  # native Python accepts D=4
```

### Protecting against C stack overflow (`LOOPTY_MAX_STACK_BYTES`)

On CPU/C targets, Loopty tracks the static and runtime byte sizes of
stack-allocated local arrays against `LOOPTY_MAX_STACK_BYTES` (default
`262144` bytes = 256 KiB):

- Top-level `local(...)`, `Arr.zeros(...)`, and body-level `name: Arr[...]`
  arrays are always backed by heap/scratch-pool pointers in generated C.
- Loop-scoped `local(...)` and `scratch(...)` arrays that exceed
  `LOOPTY_MAX_STACK_BYTES`—either individually or cumulatively across multiple
  arrays in the same kernel—are automatically promoted off the C stack into
  heap-backed scratch pointers whenever their enclosing loops are sequential.
- If a stack-resident local array is private to an OpenMP-parallel loop
  (`.parallel(...)`) and cannot be safely shared as a single heap buffer,
  Loopty keeps it thread-private and emits `StackLimitWarning` (a `UserWarning`
  subclass) naming the offending arrays, total bytes, and remediation steps.

## Clean `ruff`, `basedpyright`, and `mypy` setup

Standard Python type checkers treat `x: Arr[Fin[n], Fin[2], Real]` as a PEP 484
type expression, where runtime variables (`n`) and integer literals (`2`) are
invalid type forms. Using PEP 593 `typing.Annotated[Arr, ...]` puts `Arr` in
type position and `Fin[n]`, `Fin[2]`, `Fin[n + D + 2]`, `Real`, `Ragged`,
`Distinct[Fin[m]]`, and `Where[...]` in standard value-expression position:

```python
from __future__ import annotations

from typing import Annotated

from loopty import Arr, Distinct, Fin, Nat, Real, dims, kernel, local

n, m, D = dims("n m D")


@kernel
def typed_kernel(
    k: Nat,
    idx: Annotated[Arr, Fin[n], Distinct[Fin[m]]],
    x: Annotated[Arr, Fin[n], Fin[2], Real],
    y: Annotated[Arr, Fin[m], Real],
) -> None:
    work = local(Fin[m], Fin[n + D + 2], Real)
    for i in x.dom:
        work[idx[i], i + D] = x[i, 0] + x[i, 1] + k
    for j in y.dom:
        y[j] = work[j, D]
```

With this spelling:

- **`ruff check`**: passes with zero `# noqa: F821` ignores.
- **`basedpyright` / `pyright`** (including strict mode): passes with zero
  errors and zero per-file exclusions; parameter `x` has type `Arr`, so typos
  such as `x.typo()` are reported immediately.
- **`mypy`**: passes with zero errors and no plugins required.
- **`typing.get_type_hints(..., include_extras=True)`**: resolves cleanly at
  runtime.

### Sizes fixed at compile time

Name the size with `dims`, like any other, and give its value where it is a
parameter:

```python
from __future__ import annotations

from typing import Annotated

from loopty import Arr, Const, Fin, Real, dims, kernel, reduce_sum

n, tile_b = dims("n tile_b")


@kernel
def tiled_kernel(
    x: Annotated[Arr, Fin[n], Fin[tile_b], Real],
    y: Annotated[Arr, Fin[n], Real],
    *,
    tile_b: Const[int] = 8,
) -> None:
    for i in y.dom:
        y[i] = reduce_sum(x[i, b] for b in range(tile_b))


wide_kernel = tiled_kernel.specialize(tile_b=16)
```

The default is written once, at the parameter. In the annotations `tile_b` is the
name of the size, and in the body it is the number. An array of another size is
refused:

```text
ValueError: shape mismatch: x has extent 16 on its axis 1, and its type states 8 (with tile_b=8)
```

A kernel that is already compiled has one value, and refuses a call that gives
another. For a variable with another name than the parameter, write
`_tile_b = Dim("tile_b")`.

If you prefer the shorter `x: Arr[Fin[n], Fin[2], Real]` parameter syntax
alongside `work = local(...)`, `ruff check` still passes with zero `# noqa`
when dimensions are bound via `dims(...)`, and you can limit pyright
suppression to `# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false`
rather than excluding the entire file.

## Nullable array parameters (`Optional[Arr[...]]` and `Arr[...] | None`)

Optional weights, masks, or bias buffers can be expressed directly on one
`@kernel` using any standard Python optional spelling:

- `w: Optional[Arr[Fin[n], T]] = None`
- `w: Arr[Fin[n], T] | None = None` (or `None | Arr[Fin[n], T] = None`)
- `w: Optional[Annotated[Arr, Fin[n], T]] = None` (zero-`noqa` for `ruff`, `basedpyright`, and `mypy`)

```python
from __future__ import annotations

from typing import Annotated, Optional

import numpy as np
from loopty import Arr, DType, Fin, Real, Schedule, dims, kernel

(n,) = dims("n")
T = DType("T", default=Real, kind="floating")


@kernel
def affine_scale(
    x: Annotated[Arr, Fin[n], T],
    y: Annotated[Arr, Fin[n], T],
    w: Optional[Annotated[Arr, Fin[n], T]] = None,
) -> None:
    for i in y.dom:
        if w is not None:
            y[i] = x[i] * w[i]
        else:
            y[i] = x[i] * 2.0


# Compile-time dead-branch elimination:
k_absent = affine_scale.specialize(T=np.float64, w=None)   # same cache slot as w=False
k_present = affine_scale.specialize(T=np.float64, w=True)

fn_absent = Schedule(k_absent, target="c").compile("c", verify_readback="strict")
fn_present = Schedule(k_present, target="c").compile("c", verify_readback="strict")
```

How Loopty lowers and checks nullable arrays (in both polyhedral `@kernel` and
`@kernel(non_polyhedral=True)` LIR, as well as nested sub-`@kernel` calls):

- **Zero unused pointers or sizes when absent:** `.specialize(w=None)` (or
  `.specialize(w=False)`) prunes the `w is not None` branch at trace/lowering
  time and drops `w`—and any size symbol used only by `w`—from the compiled
  signature (`"w" not in k_absent.term.param_names`), with `0 REFUTED` ISL
  facts and `verify_readback="strict"`.
- **Fail-closed at trace time and call time:** An unguarded `w[i]` under
  `w=None` raises `TraceError` (or a lowering error in LIR) immediately. Calling
  a `w=None`-compiled function with a real array raises `TypeError`; calling a
  `w=True`-compiled function with `None` or omitting `w` likewise fails closed.
  An `Optional[Arr[...]]` parameter without `= None` requires explicit
  `.specialize(w=...)` before scheduling.
- **Automatic dispatch:** `Schedule(affine_scale, target="c").compiled()`
  (`PolymorphicCompiled`) and `StageBundle.for_params(T=np.float64, w=None)`
  dispatch lazily across `(dtype, presence)` combinations with zero user-array
  retention.

### Dead-in-`Const`-branch array parameters (`Term.set_aside`)

When an ordinary (non-optional) `Arr` parameter becomes unreachable solely
because a `Const[bool | int | str]` specialization pruned the only branch that
touched it, Loopty records the parameter in `term.set_aside` and compiles
cleanly across `compile`, `compile_c`, `compiled`, and `StageBundle`:

```python
from loopty import Arr, Const, Fin, Real, Schedule, dims, kernel

n, m = dims("n m")

@kernel
def weighted_scale(
    x: Arr[Fin[n], Real],
    w: Arr[Fin[m], Real],
    y: Arr[Fin[n], Real],
    use_weights: Const[int] = 1,
):
    for i in y.dom:
        if use_weights == 1:
            y[i] = x[i] * w[0]
        else:
            y[i] = x[i] * 2.0

s0 = Schedule(weighted_scale, target="c").specialize(use_weights=0)
assert s0.term.set_aside == ("w",)
fn0 = s0.compile("c", verify_readback="strict")
```

Genuinely forgotten array parameters (never referenced on *any* branch of the
unspecialized kernel) still fail loudly with `LoweringError`. Constant boolean
expressions such as `(flag == 0) | (i + 1 < y.dom.size)` (and `or` in LIR)
fold before ISL narrowing so dead disjuncts never pollute bounds proofs.
