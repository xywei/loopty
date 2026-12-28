"""Modularity ratchet tests for decomposed loopty subpackages (#964 Wave M1)."""

from __future__ import annotations

from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a decomposed subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Wave M1 of #964 (formerly >= 4,000 LOC monoliths).
DECOMPOSED_SUBPACKAGES: tuple[str, ...] = (
    "derive/recurrence",
    "backends/c_isa_simd",
    "derive/accuracy",
    "backends/compiled",
)

#: Upper bound on >= 1,500 LOC files across ``src/loopty/`` (dropped from 73 to <= 69).
MAX_REMAINING_LARGE_FILES = 69


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_decomposed_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each Wave M1 decomposed subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in DECOMPOSED_SUBPACKAGES:
        pkg_dir = root / rel_pkg
        old_monolith = pkg_dir.with_suffix(".py")
        assert not old_monolith.exists(), (
            f"Legacy monolith file still exists: {old_monolith.relative_to(root)}"
        )
        assert (pkg_dir / "__init__.py").is_file(), (
            f"Decomposed subpackage missing __init__.py: {rel_pkg}"
        )

        py_files = sorted(pkg_dir.rglob("*.py"))
        assert len(py_files) >= 2, (
            f"Expected multiple submodules in {rel_pkg}, found {len(py_files)}"
        )
        for path in py_files:
            loc = _line_count(path)
            if loc >= DECOMPOSED_MAX_LOC:
                violations.append(
                    f"{path.relative_to(root)}: {loc} LOC (>= {DECOMPOSED_MAX_LOC})"
                )

    assert not violations, (
        "Decomposed subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )


def test_total_large_files_ratchet() -> None:
    """Total >= 1,500 LOC files in ``src/loopty/`` stays <= 69 (down from 73)."""
    root = Path(loopty.__file__).parent
    large = sorted(
        (
            (_line_count(p), p.relative_to(root).as_posix())
            for p in root.rglob("*.py")
            if _line_count(p) >= DECOMPOSED_MAX_LOC
        ),
        reverse=True,
    )
    assert len(large) <= MAX_REMAINING_LARGE_FILES, (
        f"Expected <= {MAX_REMAINING_LARGE_FILES} files with >= {DECOMPOSED_MAX_LOC} "
        f"LOC in src/loopty/, found {len(large)}:\n"
        + "\n".join(f"  {loc:5d}  {rel}" for loc, rel in large[:15])
    )
