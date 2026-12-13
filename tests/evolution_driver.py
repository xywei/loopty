"""Load the external policy from its repository skill, outside the wheel."""

from pathlib import Path

from lanky.check import import_path

Evolution = import_path(
    str(
        Path(__file__).resolve().parents[1]
        / ".agents/skills/loopty-evolution/scripts/loopty_evolution.py"
    )
).Evolution
