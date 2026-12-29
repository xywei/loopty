# Loopty Contributor Checklists & Templates

Companion reference for [`SKILL.md`](./SKILL.md). Keep all issues, PRs, and reproducers strictly free of downstream project names, private repo references, hostnames, and local filesystem paths.

---

## 1. Kernel-Boundary Splintering Symptom Checklist (Triage Gate)

If Loopty forces you to check **any** box below in a downstream codebase, **do not normalize the clutter** — treat it as a Loopty DevEx defect, extract a `< 40`-line minimal reproducer, and file or contribute the upstream primitive:

- [ ] **Micro-kernel splintering**: splitting 1 natural mathematical operator into tiny `<= 20 LOC` `zero` / `copy` / `pack` / `unpack` / `scale` splinter kernels driven by Python loops.
- [ ] **Target/variant cloning**: duplicating a `@kernel` for `_cpu`, `_gpu`, `_tiled`, `_tail`, `_batch`, `_even`, `_odd`, `_fp16`, or `_box_scale` instead of expressing one math spec + `Schedule`.
- [ ] **Raw FFI / thread-pool glue**: dropping to `ctypes.CDLL` or `ThreadPoolExecutor` where typed `@loopty.foreign` (`LIRForeignCall`) + `LIRSchedule` should handle the call, contiguity/aliasing checks, and OpenMP parallelism.
- [ ] **Premature C bailout**: falling back to `AOTExternalCModule` for a domain-agnostic compiler pattern (`Const[...]` specialization, automatic `tile(tail=...)`, `batch`/`vmap`, epilogue/view fusion, `local_scratch`, short-circuit `if`, or `Real|Complex` LIR).

---

## 2. Pre-PR Verification Checklist

Run every item in your isolated worktree before pushing:

- [ ] **Clean isolation**: branched from `origin/main` in a dedicated `git worktree`; diff touches only the intended layer.
- [ ] **Root cause, not band-aid**: zero swallowed `IllegalCast` / `UndecidedFact`, zero disabled `verify_readback`, zero unverified C-string glue.
- [ ] **Minimal regression test**: `< 40`-line reproducer captured under `tests/` with edge cases (`size == 0`, odd tails, `NaN`-filled outputs, aliasing where relevant).
- [ ] **Parity & readback**: compiled output matches native NumPy (`check_against_native`) and passes `verify_readback="strict"`.
- [ ] **Obligations**: `facts_for(knl.term, IslOracle())` reports **`0 refuted`** (and `verify_template_domain_contract` passes if adding a backend template).
- [ ] **Architecture & modularity gates** (`0` monoliths >= `1,500 LOC`):
  ```sh
  uv run pytest <targeted_tests> \
    tests/test_import_layering.py \
    tests/test_package_boundary.py \
    tests/test_monolith_ratchet.py \
    tests/test_docs_imports.py
  ```
- [ ] **Lint & spelling**: `uv run ruff check` and `typos` pass with zero issues.
- [ ] **Honest evidence labels**: PR summary uses exact labels (*Lean-proved*, *ISL-decided*, *structural-checked*, *Lanky-contract*, *readback-checked*, *numerically tested*, *external-ffi-unverified*, `0 refuted`) — never blanket "verified".
- [ ] **Privacy scrub**: zero local paths, hostnames, or downstream project identifiers in diff, tests, or PR body.

---

## 3. High-Signal PR Template

```markdown
## Problem & Minimal Reproducer
<!-- Concise statement of the bug, refusal, perf cliff, or missing primitive. -->

```python
# < 40-line self-contained loopty + numpy reproducer
```

- **Expected:** ...
- **Observed (before):** ...

## Root Cause & Fix
- **Layer touched:** `ir` / `verify` / `schedule` / `derive` / `backends` / `pipeline` / `perf` / `aot`
- **Root cause:** ...
- **Fix:** ...

## Evidence & Verification
- **Evidence labels:** <!-- e.g. ISL-decided, structural-checked, readback-checked, numerically tested (max_abs_err < 1e-13), 0 refuted -->
- **Before / After:** <!-- timings, call overhead, or obligation verdicts -->
- **Checks run:**
  - `uv run pytest <targeted_tests> tests/test_import_layering.py tests/test_package_boundary.py tests/test_monolith_ratchet.py`
  - `uv run ruff check` / `typos`
```

---

## 4. Fast "File a Crisp Issue Instead" (`gh issue create`)

Use one title prefix: `[bug]`, `[soundness]`, `[perf]`, `[primitive]`, or `[devex]`.

```sh
gh issue create --repo xywei/loopty \
  --title "[bug] <short, concrete summary>" \
  --body "$(cat <<'EOF'
## Summary
<!-- 1-3 sentences: what failed, which transform/backend/preset was used, and why it matters. -->

## Environment
- `loopty.__version__`: `<version>`
- Target / preset: `c` / `opencl` / `cuda` / `wasm` / `aot` (`preset=...`)

## Minimal Reproducer (< 40 lines, loopty + numpy only)
```python
import numpy as np
from loopty import Arr, Fin, IslOracle, Schedule, dims, facts_for, kernel

# paste runnable reproducer here
```

## Expected vs. Observed
- **Expected:** ...
- **Observed:** <!-- exact traceback, counterexample/witness, obligation verdict, or timing -->

## Triage Notes
- **Category:** kernel-boundary splintering | soundness/codegen bug | missing general primitive | performance cliff
- **Checked workarounds:** <!-- e.g. tried .bind(), Schedule preset, LIRSchedule region pass, @loopty.foreign -->
EOF
)"
```
