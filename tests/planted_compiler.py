"""A C compiler for tests that has the fault of #777, hangs, or is right."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

#: The flag that avoids the fault, planted or real.
FLAG = "-fno-split-loops"


def _takes_the_flag(compiler: str) -> bool:
    command = [compiler, FLAG, "-xc", "-fsyntax-only", "/dev/null"]
    return subprocess.run(command, capture_output=True, check=False).returncode == 0


#: What the compiler does with loopty's check, by the kind of compiler. The check
#: is the file ``$source``, and ``$avoided`` says whether the flag is there.
_KINDS = {
    "good": "",
    "faulty": '[ $avoided = 1 ] || sed -i.bak "s/u\\[j - 1\\];/7;/" "$source"',
    "hopeless": 'sed -i.bak "s/u\\[j - 1\\];/7;/" "$source"',
    "crashing": '[ $avoided = 1 ] || echo "int *no; int gone = 0;'
    ' __attribute__((constructor)) void f(void) { *no = 1; }" >> "$source"',
    "hanging": "[ $avoided = 1 ] || sleep 60",
    "foreign": 'for arg; do program="$arg"; done; '
    'printf "\\177ELF of another machine" > "$program"; chmod +x "$program"; exit 0',
    "unstartable": 'for arg; do program="$arg"; done; '
    'printf "#!/bin/sh\nexit 127\n" > "$program"; chmod +x "$program"; exit 0',
}


def plant(program: Path, kind: str, version: str = "14.2.0") -> Path:
    """Write a compiler at ``program`` that logs its commands in ``program.log``."""
    real = shutil.which("gcc") or shutil.which("cc")
    assert real is not None
    # the real one may have the fault, which only the kind decides here
    always = FLAG if _takes_the_flag(real) else ""
    program.parent.mkdir(parents=True, exist_ok=True)
    program.write_text(f"""#!/bin/sh
if [ "$1" = --version ]; then echo "cc (Packager 1.2) {version}"; exit; fi
echo "$*" >> '{log_of(program)}'
avoided=0; source=
for arg; do
  shift
  case "$arg" in
    {FLAG}) avoided=1; continue;;
    *loopty_known_fault_*/check.c) source="$arg";;
  esac
  set -- "$@" "$arg"
done
if [ -n "$source" ]; then
  {_KINDS[kind] or ":"}
fi
exec '{real}' {always} "$@"
""")
    program.chmod(0o755)
    return program


def log_of(program: Path) -> Path:
    return program.with_name(program.name + ".log")


def commands_of(program: Path) -> list[str]:
    log = log_of(program)
    return log.read_text().splitlines() if log.exists() else []
