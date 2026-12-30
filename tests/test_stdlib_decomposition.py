"""Tests for Phase 2 of RFC #976: decomposition of ``loopty.stdlib``.

Verifies that:
- ``loopty.schedule.recipes`` exposes all 12 combinator modules cleanly.
- ``loopty.runtime`` exposes all 17 orchestration/runtime modules cleanly.
- Every legacy ``loopty.stdlib.<mod>`` shim re-exports the exact same objects
  (``is`` identity), including ``__all__`` and private helpers used by tests.
- Importing ``loopty.runtime`` or ``loopty.schedule.recipes`` does not eagerly
  import ``loopy``.
"""

from __future__ import annotations

import importlib
import subprocess
import sys

import pytest

RECIPE_MODULES: tuple[str, ...] = (
    "collectives",
    "distributed",
    "fragments",
    "host_vectors",
    "opencl_staging",
    "partitions",
    "staging",
    "symbolic_groups",
    "symmetry",
    "tiles",
    "transforms",
    "warp",
)

RUNTIME_MODULES: tuple[str, ...] = (
    "batches",
    "billing",
    "calibration",
    "checkpoints",
    "contracts",
    "coordinates",
    "devices",
    "execution",
    "observations",
    "physical",
    "placement",
    "progress",
    "resources",
    "synchronization",
    "timing",
    "topology",
    "workers",
)

RUNTIME_EXTRA_EXPORTS: tuple[str, ...] = (
    "threads",
    "NumThreadsGuard",
    "OpenMPRuntimeInfo",
    "get_num_threads",
    "num_threads",
    "openmp_runtime_info",
    "set_num_threads",
    "dispatch_bundle",
    "DispatchBundle",
    "BoundDispatchCall",
)


def test_recipes_package_surface() -> None:
    import loopty.schedule
    import loopty.schedule.recipes as recipes

    assert loopty.schedule.recipes is recipes
    assert set(recipes.__all__) == set(RECIPE_MODULES)
    assert set(RECIPE_MODULES).issubset(set(dir(recipes)))
    with pytest.raises(AttributeError):
        _ = recipes.nonexistent_recipe_module


def test_runtime_package_surface() -> None:
    import loopty.runtime as runtime

    expected = {*RUNTIME_MODULES, *RUNTIME_EXTRA_EXPORTS}
    assert set(runtime.__all__) == expected
    assert expected.issubset(set(dir(runtime)))
    with pytest.raises(AttributeError):
        _ = runtime.nonexistent_runtime_module


@pytest.mark.parametrize("name", RECIPE_MODULES)
def test_stdlib_recipe_shim_identity(name: str) -> None:
    import loopty.schedule.recipes as recipes

    canonical = getattr(recipes, name)
    legacy = importlib.import_module(f"loopty.stdlib.{name}")

    assert legacy is canonical
    public_names = getattr(
        canonical,
        "__all__",
        [k for k in vars(canonical) if not k.startswith("_")],
    )
    assert public_names, f"expected public symbols in loopty.schedule.recipes.{name}"
    for attr in public_names:
        assert getattr(legacy, attr) is getattr(canonical, attr)


@pytest.mark.parametrize("name", RUNTIME_MODULES)
def test_stdlib_runtime_shim_identity(name: str) -> None:
    import loopty.runtime as runtime

    canonical = getattr(runtime, name)
    legacy = importlib.import_module(f"loopty.stdlib.{name}")

    assert legacy is canonical
    public_names = getattr(
        canonical,
        "__all__",
        [k for k in vars(canonical) if not k.startswith("_")],
    )
    assert public_names, f"expected public symbols in loopty.runtime.{name}"
    for attr in public_names:
        assert getattr(legacy, attr) is getattr(canonical, attr)


def test_stdlib_shims_preserve_private_helpers_and_reexports() -> None:
    from loopty.runtime import workers as runtime_workers
    from loopty.schedule.recipes import opencl_staging, staging
    from loopty.stdlib import staging as legacy_staging
    from loopty.stdlib import workers as legacy_workers

    assert legacy_staging.Pipeline is staging.Pipeline is opencl_staging.Pipeline
    for helper in ("_array", "_descriptor", "_layouts", "_read", "_receive", "_unpack"):
        assert getattr(legacy_workers, helper) is getattr(runtime_workers, helper)


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import loopty.runtime",
        "import loopty.schedule.recipes",
        "import loopty.schedule; _ = loopty.schedule.recipes",
    ],
)
def test_zero_eager_loopy_import(import_stmt: str) -> None:
    probe = (
        "import sys\n"
        f"{import_stmt}\n"
        "assert 'loopy' not in sys.modules, 'loopy was eagerly imported!'\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
