"""A reusable schedule must work without the experiments or recipe library."""

import ast
import subprocess
import sys
from pathlib import Path

import loopty


def test_import_direction():
    root = Path(loopty.__file__).parent
    violations = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        forbidden = {"benchmarks", "examples", "tests", "egglog"}
        if relative.parts[0] != "stdlib":
            forbidden.add("loopty.stdlib")
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                parent = node.module or ""
                if node.level:
                    prefix = ("loopty", *relative.parts[:-node.level])
                    parent = ".".join((*prefix, parent)).rstrip(".")
                names = [parent + "." + item.name for item in node.names]
            else:
                continue
            for name in names:
                if any(name == f or name.startswith(f + ".") for f in forbidden):
                    violations.append(f"{relative}:{node.lineno} imports {name}")
    assert not violations, violations


def test_schedule_has_no_workload_frontend():
    # Run in a fresh interpreter so collecting tests cannot preload the recipes.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import sys
import loopty
assert "loopy" not in sys.modules
from loopty import Schedule, kernel
assert not {"specialize", "gemms", "register_tile"}.intersection(vars(Schedule))
assert not {"loopty.stdlib", "benchmarks", "egglog"}.intersection(sys.modules)
""",
        ],
        check=True,
    )
