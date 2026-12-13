"""What a process pays before its first kernel: the imports.

An import of loopty with the names a kernel file uses reads numpy, islpy,
pymbolic, loopy and lanky. From bytecode compiled once, that is a fraction
of what it is from source, which a process that cannot write bytecode
beside the files pays every time (``docs/setup.md``).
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


def test_importing_loopty_imports_no_loopy() -> None:
    probe = "import sys, loopty; print('loopy' in sys.modules)"
    found = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert found.stdout.strip() == "False"
