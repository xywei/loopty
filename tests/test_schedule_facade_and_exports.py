"""Structural, startup-hygiene, and export-surface invariants (#962, #964, #965).

Verifies:
1. ``src/loopty/schedule/schedule/`` is a decomposed fluent facade (< 1,500 LOC
   per module) backed by bounded composable pass modules (< 1,500 LOC each) with
   zero eager ``loopy`` / ``islpy`` / ``loopty.backends.lower`` imports.
2. Fluent ``Schedule`` API parity and ``from loopty import Schedule`` lazy
   startup hygiene are preserved.
3. ``src/loopty/__init__.py`` cleanly reconciles ``__all__`` and ``_EXPORTS``
   across ``_CORE_EXPORTS``, ``_COMPAT_EXPORTS``, and ``_DEPRECATED_EXPORTS``,
   emitting ``0.18.0`` ``DeprecationWarning``s on deprecated/removed shims
   while keeping bare ``import loopty`` fast and lightweight.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import loopty

SRC_ROOT = Path(loopty.__file__).parent
SCHEDULE_DIR = SRC_ROOT / "schedule"

PASS_MODULES: tuple[str, ...] = (
    "_loop_passes.py",
    "_parallel_passes.py",
    "_compile_passes.py",
    "_commit_passes.py",
    "_witness_passes.py",
    "_region_passes.py",
    "_multistage_passes.py",
)

MAX_FACADE_LOC = 1500
MAX_PASS_MODULE_LOC = 1500


def _eager_imports(path: Path) -> set[str]:
    """Return top-level module names eagerly imported at module scope."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()

    def visit(stmts: list[ast.stmt]) -> None:
        for node in stmts:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.add(alias.name.split(".")[0])
                    found.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    found.add(node.module.split(".")[0])
                    found.add(node.module)
            elif isinstance(node, ast.If):
                is_tc = (
                    isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
                )
                if not is_tc:
                    visit(node.body)
                    visit(node.orelse)

    visit(tree.body)
    return found


def test_schedule_facade_and_pass_modules_are_bounded() -> None:
    """Every ``schedule/schedule/*.py`` and pass module stays < 1,500 LOC."""
    facade_dir = SCHEDULE_DIR / "schedule"
    assert (facade_dir / "__init__.py").is_file(), (
        f"missing decomposed schedule subpackage at {facade_dir}"
    )
    facade_files = sorted(facade_dir.rglob("*.py"))
    assert len(facade_files) >= 2
    for facade_path in facade_files:
        facade_loc = len(facade_path.read_text(encoding="utf-8").splitlines())
        assert facade_loc < MAX_FACADE_LOC, (
            f"{facade_path.relative_to(SCHEDULE_DIR)} has {facade_loc} LOC "
            f"(>= {MAX_FACADE_LOC})"
        )

    for filename in PASS_MODULES:
        mod_path = SCHEDULE_DIR / filename
        assert mod_path.is_file(), f"missing extracted pass module {mod_path}"
        loc = len(mod_path.read_text(encoding="utf-8").splitlines())
        assert loc < MAX_PASS_MODULE_LOC, (
            f"{filename} has {loc} LOC (>= {MAX_PASS_MODULE_LOC})"
        )


def test_schedule_pass_modules_have_no_eager_heavy_imports() -> None:
    """Neither ``schedule/`` submodules nor pass modules eagerly import heavy deps."""
    forbidden = {"loopy", "islpy", "loopty.backends.lower", "pyopencl"}
    facade_paths = sorted((SCHEDULE_DIR / "schedule").rglob("*.py"))
    pass_paths = [SCHEDULE_DIR / filename for filename in PASS_MODULES]
    for mod_path in (*facade_paths, *pass_paths):
        eager = _eager_imports(mod_path)
        leaked = forbidden & eager
        assert not leaked, (
            f"{mod_path.relative_to(SCHEDULE_DIR)} eagerly imports {sorted(leaked)}"
        )


def test_pass_modules_and_schedule_import_cleanly_without_heavy_modules() -> None:
    """Importing Schedule or any pass module standalone keeps loopy/islpy unloaded."""
    mod_names = [
        f"loopty.schedule.{Path(filename).stem}" for filename in PASS_MODULES
    ]
    probe = f"""import importlib, sys
for mod_name in {mod_names!r}:
    importlib.import_module(mod_name)
from loopty import Schedule
forbidden = ("loopy", "islpy", "loopty.backends.lower", "pyopencl")
heavy = [m for m in forbidden if m in sys.modules]
assert not heavy, f"heavy modules eagerly loaded: {{heavy}}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_schedule_fluent_api_parity_and_end_to_end_execution() -> None:
    """Fluent ``Schedule`` exposes all pass families and executes end-to-end."""
    from loopty import Arr, Fin, Nat, Real, Schedule, kernel

    expected_methods = {
        # Loop passes
        "split",
        "tile",
        "tile_image",
        "tile_sums",
        "interchange",
        "reorder",
        "prioritize",
        "unroll",
        "skew",
        "affine",
        # Parallel & hardware passes
        "parallel",
        "simd",
        "vectorize",
        "tag",
        "on_groups",
        "on_items",
        "parallel_for",
        "parallel_reduce",
        "mma_tile",
        "use_tensor_core",
        "swizzle_local",
        "warp_specialize",
        "with_host_isa",
        "distribute_mpi",
        # Compile, inspect, certify, lowering passes
        "compile",
        "compiled",
        "compile_c",
        "launch",
        "specialize",
        "retarget",
        "require_buildable",
        "certify",
        "prove_value",
        "cross_check",
        "precision",
        "precision_report",
        "quantize",
        "quantize_storage",
        "store",
        "tile_waterfall",
        "specialize_when",
        "fast_path",
        "minimal_order",
        "rename",
        "roofline",
        "suggest_optimizations",
        "check_contracts",
        "enforce_contracts",
        "profile",
        "pack",
        "auto_tile",
        "batch",
        "split_complex",
        "fold_symmetric",
        "ring_buffer",
        # Storage & term mixins + core facade
        "fuse",
        "fuse_stages",
        "contract",
        "substitute",
        "precompute",
        "rewrite",
        "tabulate",
        "assume",
        "set_memory",
        "realize",
        "atomic",
        "facts",
        # Unified multi-stage, region & AOT passes
        "regions",
        "region",
        "show_regions",
        "region_lineage",
        "arena_plan",
        "build_aot",
        "prune_dead_slices",
        "fit_budget",
        "compile_wasm",
        "compile_opencl",
        "emit_cuda_driver",
        "compile_cuda",
        "overlap_mpi_halo",
        "audit_conditioning",
        "equilibrate_edges",
        "conditioning_report",
        "propagate_layouts",
    }
    missing = {
        name for name in expected_methods if not callable(getattr(Schedule, name, None))
    }
    assert not missing, f"missing Schedule methods: {sorted(missing)}"

    @kernel
    def saxpy(
        n: Nat,
        a: Real,
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ) -> None:
        for i in Fin[n]:
            out[i] = a * x[i] + y[i]

    sched = (
        Schedule(saxpy)
        .split(saxpy.i, 4)
        .parallel(saxpy.i.outer)
        .simd(saxpy.i.inner)
    )
    assert sched.facts()
    fn = sched.compile()
    x = np.linspace(0.0, 7.0, 16, dtype=np.float64)
    y = np.linspace(1.0, 2.0, 16, dtype=np.float64)
    out = np.zeros_like(x)
    fn(16, 2.5, x, y, out)
    np.testing.assert_allclose(out, 2.5 * x + y)


def test_top_level_exports_partition_invariants() -> None:
    """``_CORE_EXPORTS`` and ``_COMPAT_EXPORTS`` partition ``_EXPORTS`` cleanly."""
    core = set(loopty._CORE_EXPORTS)
    compat = set(loopty._COMPAT_EXPORTS)
    all_set = set(loopty.__all__)
    exports = set(loopty._EXPORTS)

    assert not (core & compat), f"core/compat overlap: {sorted(core & compat)}"

    # __all__ is derived strictly from _CORE_EXPORTS + __version__, bounded at <= 100.
    assert all_set == core | {"__version__"}
    assert len(loopty.__all__) <= 100

    # Zero undocumented hidden exports and zero 0.18.0 legacy shims remaining.
    assert exports == core | compat
    assert not hasattr(loopty, "_DEPRECATED_EXPORTS")
    assert not hasattr(loopty, "_MOVED")
    assert not hasattr(loopty, "_MOVED_UNTIL")
    assert not hasattr(loopty, "_MovedModules")
    assert not any(
        getattr(finder, "__name__", "") == "_MovedModules" for finder in sys.meta_path
    )


@pytest.mark.parametrize(
    "symbol",
    [
        "Scratch",
        "when",
        "program",
        "Program",
        "Pipeline",
        "Stage",
        "LoopStage",
        "pipeline_from_program",
        "compile_pipeline",
        "emit_pipeline_c",
    ],
)
def test_retired_exports_and_0_18_shims_are_gone(symbol: str) -> None:
    """Retired @program, Pipeline, and 0.18.0 shims are cleanly removed."""
    assert symbol not in loopty.__all__
    assert not hasattr(loopty, symbol)
    with pytest.raises(AttributeError):
        getattr(loopty, symbol)


@pytest.mark.parametrize(
    "old_module",
    ["loopty.tools", "loopty.executor", "loopty.roofline", "loopty.out_of_core"],
)
def test_retired_0_15_moved_module_paths_are_gone(old_module: str) -> None:
    """Retired 0.15.0 top-level module shims raise ModuleNotFoundError."""
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(old_module)


def test_bare_import_loopty_is_fast_and_lazy() -> None:
    """Bare ``import loopty`` loads zero heavy compiler modules and stays fast."""
    probe = """import sys, time
t0 = time.perf_counter()
import loopty
elapsed_ms = (time.perf_counter() - t0) * 1000.0
forbidden = ("loopy", "islpy", "pyopencl", "numpy", "lanky")
heavy = [m for m in forbidden if m in sys.modules]
assert not heavy, f"bare import loopty loaded heavy modules: {heavy}"
# Generous upper bound for loaded CI runners while catching eager regressions.
assert elapsed_ms < 250.0, f"bare import loopty took {elapsed_ms:.1f} ms"
print(f"{elapsed_ms:.2f}")
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    elapsed_ms = float(proc.stdout.strip())
    assert elapsed_ms < 250.0
