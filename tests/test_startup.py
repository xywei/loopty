"""What a process pays before its first kernel: the imports.

An import of loopty with the names a kernel file uses reads numpy, islpy,
pymbolic, loopy and lanky. Compiled to bytecode once, that is a fifth of a
second; from source, in an environment that cannot write bytecode beside
the files, it is several times that, in every process.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_a_checkout_is_synced_with_its_bytecode() -> None:
    # uv compiles no bytecode at install unless asked, where pip does.
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert settings["tool"]["uv"]["compile-bytecode"] is True


def test_the_setup_says_how_to_keep_the_bytecode() -> None:
    setup = (ROOT / "docs" / "setup.md").read_text()
    assert "PYTHONDONTWRITEBYTECODE" in setup
    assert "--compile-bytecode" in setup


def test_importing_loopty_imports_no_loopy() -> None:
    probe = "import sys, loopty; print('loopy' in sys.modules)"
    found = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert found.stdout.strip() == "False"
