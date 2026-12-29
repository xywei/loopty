# Loopty Contributor Checklists & Templates

Companion reference for [`SKILL.md`](./SKILL.md). Keep all issues, PRs, and reproducers strictly free of downstream project names, private repo references, hostnames, and local filesystem paths.

---

## 1. Pre-PR Verification Checklist

Run every item in your isolated worktree before pushing:

- [ ] **Clean isolation**: branched from `origin/main` in a dedicated `git worktree`; diff touches only the intended layer.
- [ ] **Root cause, not band-aid**: zero swallowed `IllegalCast` / `UndecidedFact`, zero disabled `verify_readback`, zero unverified C-string glue.
- [ ] **Minimal regression test**: `< 40`-line reproducer captured under `tests/` with edge cases (`size == 0`, odd tails, `NaN`-filled outputs, aliasing where relevant).
- [ ] **Parity & readback**: compiled output matches native NumPy (`check_against_native`) and passes `verify_readback="strict"`.
- [ ] **Obligations**: `facts_for(knl.term, IslOracle())` reports **`0 refuted`** (and `verify_template_domain_contract` passes if adding a backend template).
- [ ] **Architecture & modularity gates**:
  ```sh
  uv run pytest <targeted_tests> \
    tests/test_import_layering.py \
    tests/test_package_boundary.py \
    tests/test_monolith_ratchet.py \
    tests/test_docs_imports.py
  ```
- [ ] **Lint & spelling**: `uv run ruff check` and `typos` pass with zero issues.
- [ ] **Honest evidence labels**: PR summary uses exact labels (*Lean-proved*, *ISL-decided*, *structural-checked*, *Lanky-contract*, *readback-checked*, *numerically tested*, `0 refuted`) — never blanket "verified".
- [ ] **Privacy scrub**: zero local paths, hostnames, or downstream project identifiers in diff, tests, or PR body.

---

## 2. High-Signal PR Template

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

## 3. Fast "File a Crisp Issue Instead" (`gh issue create`)

Use one title prefix: `[bug]`, `[soundness]`, `[perf]`, or `[primitive]`.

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
- **Category:** soundness/codegen bug | missing general primitive | performance cliff
- **Checked workarounds:** <!-- e.g. tried .bind(), Schedule preset, LIRSchedule region pass -->
EOF
)"
```
