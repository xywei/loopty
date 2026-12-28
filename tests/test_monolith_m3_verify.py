"""Modularity ratchet tests for Wave M3 decomposed ``verify/`` subpackages (#964)."""

from __future__ import annotations

from pathlib import Path

import loopty

#: Maximum allowed line count for any Python module in a decomposed subpackage.
DECOMPOSED_MAX_LOC = 1500

#: Subpackages decomposed in Wave M3 of #964 (formerly >= 3,100 LOC monoliths).
WAVE_M3_SUBPACKAGES: tuple[str, ...] = (
    "verify/typing",
    "verify/obligations",
    "verify/rewriting",
    "verify/isl_fastpaths",
)


def _line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as fh:
        return sum(1 for _ in fh)


def test_wave_m3_verify_subpackages_strictly_below_loc_cap() -> None:
    """Every module in each Wave M3 verify/ subpackage is strictly < 1,500 LOC."""
    root = Path(loopty.__file__).parent
    violations: list[str] = []

    for rel_pkg in WAVE_M3_SUBPACKAGES:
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
        "Wave M3 verify/ subpackage files exceed the 1,500 LOC cap:\n"
        + "\n".join(violations)
    )
