"""AST-based subpackage import-layering ratchet test (RFC #971).

Enforces the target strict downward DAG across Loopty subpackages:

    ir (L0) <- verify (L1) <- schedule / derive (L2) <- backends (L3)
        <- pipeline / perf / migrate / stdlib / cli (L4)

Existing legacy upward edges (both eager and lazy function-local imports) are
snapshotted per ``(source_pkg, target_pkg)`` pair in :data:`LEGACY_UPWARD_EDGES`
so that **zero new upward cycles or edges** can ever be introduced. As legacy
edges are removed, entries may be pruned from the allowlist to tighten the
ratchet further.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import loopty

#: Target strict architectural layering DAG (RFC #971):
#: higher layers may import lower layers; lower layers must never gain new
#: upward imports of higher layers.
TARGET_LAYERS: dict[str, int] = {
    "ir": 0,
    "verify": 1,
    "schedule": 2,
    "derive": 2,
    "backends": 3,
    "pipeline": 4,
    "perf": 4,
    "migrate": 4,
    "runtime": 4,
    "stdlib": 4,
    "methods": 4,
    "cli": 4,
}

#: Snapshot of legacy upward runtime imports (eager + function-local) per
#: ``(src_pkg, tgt_pkg)`` pair. Do NOT add new entries here — refactor instead.
LEGACY_UPWARD_EDGES: dict[tuple[str, str], frozenset[str]] = {
    ("backends", "perf"): frozenset(
        {"backends/compiled/core.py", "backends/protocol.py"}
    ),
    ("backends", "pipeline"): frozenset({"backends/compiled/core.py"}),
    ("derive", "backends"): frozenset(
        {
            "derive/egraph_opt/cost.py",
            "derive/pde_recurrence/taylor.py",
            "derive/predicates/core.py",
            "derive/series/core.py",
            "derive/structured/core.py",
        }
    ),
    ("ir", "backends"): frozenset(
        {
            "ir/contract/shapes.py",
            "ir/handles/objects.py",
            "ir/interpret/runner.py",
            "ir/kernel/compilation.py",
            "ir/layout/poly.py",
            "ir/library.py",
            "ir/specialize.py",
            "ir/trace/proxies.py",
        }
    ),
    ("ir", "perf"): frozenset({"ir/trace/unrolling.py"}),
    ("ir", "schedule"): frozenset(
        {"ir/handles/scopes.py", "ir/kernel/compilation.py", "ir/layout/blocks.py"}
    ),
    ("ir", "verify"): frozenset(
        {
            "ir/calls.py",
            "ir/compose.py",
            "ir/kernel/facts.py",
            "ir/layout/poly.py",
            "ir/specialize.py",
            "ir/term/term.py",
            "ir/trace/__init__.py",
        }
    ),
    ("schedule", "backends"): frozenset(
        {
            "schedule/_compile_passes.py",
            "schedule/_parallel_passes.py",
            "schedule/batch_lift.py",
            "schedule/buildable.py",
            "schedule/certificate/certify.py",
            "schedule/dependences.py",
            "schedule/guards/codegen.py",
            "schedule/helpers.py",
            "schedule/hoist.py",
            "schedule/mma.py",
            "schedule/pack.py",
            "schedule/precompute.py",
            "schedule/quantize.py",
            "schedule/quantize_facts.py",
            "schedule/quantize_storage.py",
            "schedule/recipes/distributed.py",
            "schedule/recipes/host_vectors.py",
            "schedule/recipes/tiles.py",
            "schedule/recipes/transforms.py",
            "schedule/records.py",
            "schedule/schedule/_backend.py",
            "schedule/split_complex.py",
            "schedule/storage_ops.py",
            "schedule/term_ops/precompute.py",
            "schedule/transforms.py",
            "schedule/waterfall.py",
        }
    ),
    ("schedule", "perf"): frozenset(
        {"schedule/_compile_passes.py", "schedule/recipes/transforms.py"}
    ),
    ("schedule", "pipeline"): frozenset(
        {
            "schedule/_parallel_passes.py",
            "schedule/guards/codegen.py",
            "schedule/recipes/collectives.py",
            "schedule/recipes/distributed.py",
            "schedule/recipes/staging.py",
            "schedule/recipes/warp.py",
        }
    ),
    ("schedule", "runtime"): frozenset(
        {
            "schedule/recipes/collectives.py",
            "schedule/recipes/distributed.py",
            "schedule/recipes/fragments.py",
            "schedule/recipes/partitions.py",
            "schedule/recipes/staging.py",
            "schedule/recipes/symbolic_groups.py",
            "schedule/recipes/transforms.py",
        }
    ),
    ("verify", "backends"): frozenset(
        {
            "verify/address_reader.py",
            "verify/artifact.py",
            "verify/contracts.py",
            "verify/decided.py",
            "verify/execution_evidence.py",
            "verify/isl_bridge.py",
            "verify/lean_files.py",
            "verify/oracle.py",
            "verify/precision/codecs.py",
            "verify/precision/mixed.py",
            "verify/precision/transform.py",
            "verify/read_back.py",
            "verify/reference.py",
            "verify/refusal/core.py",
            "verify/rewriting/compare.py",
            "verify/selection.py",
            "verify/storage_input.py",
            "verify/upstream.py",
        }
    ),
    ("verify", "cli"): frozenset({"verify/faithful.py", "verify/upstream.py"}),
    ("verify", "perf"): frozenset({"verify/contracts.py", "verify/precision/spec.py"}),
    ("verify", "pipeline"): frozenset(
        {"verify/precision/tracer.py", "verify/precision/transform.py"}
    ),
    ("verify", "schedule"): frozenset(
        {
            "verify/cooperative.py",
            "verify/obligations/casts.py",
            "verify/precision/mixed.py",
            "verify/precision/transform.py",
            "verify/proof_gate.py",
            "verify/storage_input.py",
            "verify/typing/assemble.py",
        }
    ),
}

#: Snapshot of legacy eager (module-level) upward imports under TARGET_LAYERS.
LEGACY_EAGER_UPWARD_EDGES: dict[tuple[str, str], frozenset[str]] = {
    ("derive", "backends"): frozenset({"derive/egraph_opt/cost.py"}),
    ("schedule", "backends"): frozenset(
        {
            "schedule/buildable.py",
            "schedule/dependences.py",
            "schedule/helpers.py",
            "schedule/hoist.py",
            "schedule/pack.py",
            "schedule/recipes/distributed.py",
            "schedule/recipes/host_vectors.py",
            "schedule/recipes/tiles.py",
            "schedule/recipes/transforms.py",
            "schedule/records.py",
            "schedule/schedule/_backend.py",
            "schedule/storage_ops.py",
        }
    ),
}


def _layer_of_path(relative: Path) -> str | None:
    if len(relative.parts) == 1:
        return "cli" if relative.name == "cli.py" else None
    pkg = relative.parts[0]
    return pkg if pkg in TARGET_LAYERS else None


def _is_type_checking_if(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
    )


def _extract_imports(
    path: Path,
    relative: Path,
    *,
    eager_only: bool = False,
    skip_type_checking: bool = True,
) -> list[tuple[int, str]]:
    """Extract ``(lineno, module_or_symbol)`` imports via AST inspection."""
    tree = ast.parse(path.read_bytes())
    out: list[tuple[int, str]] = []

    def record(node: ast.AST) -> None:
        if isinstance(node, ast.Import):
            for item in node.names:
                out.append((node.lineno, item.name))
        elif isinstance(node, ast.ImportFrom):
            parent = node.module or ""
            if node.level:
                prefix = ("loopty", *relative.parts[: -node.level])
                parent = ".".join((*prefix, parent)).rstrip(".")
            if parent:
                out.append((node.lineno, parent))
            for item in node.names:
                full = f"{parent}.{item.name}" if parent else item.name
                out.append((node.lineno, full))

    if eager_only:

        def visit_stmts(stmts: list[ast.stmt]) -> None:
            for stmt in stmts:
                record(stmt)
                if isinstance(stmt, ast.If) and not (
                    skip_type_checking and _is_type_checking_if(stmt)
                ):
                    visit_stmts(stmt.body)
                    visit_stmts(stmt.orelse)

        visit_stmts(tree.body)
    else:

        def visit_all(node: ast.AST) -> None:
            if skip_type_checking and _is_type_checking_if(node):
                return
            record(node)
            for child in ast.iter_child_nodes(node):
                visit_all(child)

        visit_all(tree)

    return out


def _collect_upward_edges(
    root: Path, *, eager_only: bool = False
) -> dict[tuple[str, str], set[str]]:
    edges: dict[tuple[str, str], set[str]] = defaultdict(set)
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        src_pkg = _layer_of_path(relative)
        if src_pkg is None:
            continue
        src_rank = TARGET_LAYERS[src_pkg]
        for _lineno, imported in _extract_imports(
            path, relative, eager_only=eager_only
        ):
            if not imported.startswith("loopty."):
                continue
            parts = imported.split(".")
            if len(parts) < 2:
                continue
            tgt_pkg = parts[1]
            if tgt_pkg not in TARGET_LAYERS or tgt_pkg == src_pkg:
                continue
            if TARGET_LAYERS[tgt_pkg] > src_rank:
                edges[(src_pkg, tgt_pkg)].add(relative.as_posix())
    return edges


def test_no_new_upward_subpackage_edges() -> None:
    """Ratchet: zero new upward runtime imports (eager or lazy) across subpackages."""
    root = Path(loopty.__file__).parent
    actual = _collect_upward_edges(root, eager_only=False)
    violations: list[str] = []

    for pair, files in sorted(actual.items()):
        allowed = LEGACY_UPWARD_EDGES.get(pair, frozenset())
        extra = sorted(files - allowed)
        if extra:
            src, tgt = pair
            violations.append(
                f"{src} (L{TARGET_LAYERS[src]}) -> {tgt} (L{TARGET_LAYERS[tgt]}): "
                f"new upward edge(s) in {extra}"
            )

    assert not violations, (
        "New upward subpackage import(s) violate the target DAG "
        "(ir <- verify <- schedule/derive <- backends <- "
        "pipeline/perf/migrate/stdlib/cli):\n  " + "\n  ".join(violations)
    )


def test_no_new_eager_upward_subpackage_edges() -> None:
    """Ratchet: zero new module-level eager upward imports across subpackages."""
    root = Path(loopty.__file__).parent
    actual = _collect_upward_edges(root, eager_only=True)
    violations: list[str] = []

    for pair, files in sorted(actual.items()):
        allowed = LEGACY_EAGER_UPWARD_EDGES.get(pair, frozenset())
        extra = sorted(files - allowed)
        if extra:
            src, tgt = pair
            violations.append(
                f"{src} (L{TARGET_LAYERS[src]}) -> {tgt} (L{TARGET_LAYERS[tgt]}): "
                f"new eager upward edge(s) in {extra}"
            )

    assert not violations, (
        "New eager upward subpackage import(s) detected:\n  "
        + "\n  ".join(violations)
    )


def test_ir_traits_and_visitor_ast_import_isolation() -> None:
    """``ir/traits.py`` and ``ir/visitor.py`` must have zero forbidden imports."""
    root = Path(loopty.__file__).parent
    forbidden_roots = frozenset(
        {
            "loopy",
            "islpy",
            "loopty.backends",
            "loopty.schedule",
            "loopty.perf",
            "loopty.pipeline",
            "loopty.verify",
            "loopty.derive",
            "loopty.migrate",
            "loopty.stdlib",
            "loopty.cli",
        }
    )

    violations: list[str] = []
    for rel_str in ("ir/traits.py", "ir/visitor.py"):
        rel = Path(rel_str)
        path = root / rel
        assert path.is_file(), f"Missing expected module: {rel_str}"
        for lineno, name in _extract_imports(
            path, rel, eager_only=False, skip_type_checking=False
        ):
            if any(name == f or name.startswith(f + ".") for f in forbidden_roots):
                violations.append(f"{rel_str}:{lineno} imports {name}")

    assert not violations, (
        "Forbidden import(s) in core IR foundation modules:\n  "
        + "\n  ".join(violations)
    )


def test_ir_traits_and_visitor_runtime_isolation() -> None:
    """Fresh-interpreter check: importing traits/visitor loads no forbidden mods."""
    probe = """
import sys
import loopty.ir.traits
import loopty.ir.visitor
forbidden = (
    "loopy",
    "islpy",
    "loopty.backends",
    "loopty.schedule",
    "loopty.perf",
    "loopty.pipeline",
)
found = [m for m in forbidden if m in sys.modules]
assert not found, f"Unexpectedly loaded at import time: {found}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)
