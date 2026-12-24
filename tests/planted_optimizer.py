"""A C compiler for tests that gets one sum of products wrong, or crashes on it."""

from __future__ import annotations

import shutil
from pathlib import Path

#: The flag that avoids the planted fault, as it does the real one of clang 21.
FLAG = "-ffp-contract=off"

_WRONG = r"s/\(acc_[a-z]*\) + \(x\[[^]]*\]\) \* \(w\[[^]]*\]\);/\1 * \2 + \3;/"
_CRASH = r"s/^\( *\)y\[0\] = acc/\1*(volatile int *)0 = 1; y[0] = acc/"
_ENDLESS = r"s/^\( *\)y\[0\] = acc/\1for (volatile int k = 0; ;) ++k; y[0] = acc/"
_KINDS = {
    "good": ":",
    # wrong from -O1 on, unless the flag is there
    "wrong": f"[ $off = 1 ] || sed -i.bak '{_WRONG}' \"$source\"",
    "crashing": f"[ $off = 1 ] || sed -i.bak '{_CRASH}' \"$source\"",
    "endless": f"[ $off = 1 ] || sed -i.bak '{_ENDLESS}' \"$source\"",
    # wrong at every level, whatever the flags
    "hopeless": f"sed -i.bak '{_WRONG}' \"$source\"",
    # the loader cannot start its programs
    "unstartable": """for arg; do program="$last"; last="$arg"; done
  printf '#!/bin/sh\necho "$0: no libgomp.so.1" >&2; exit 127\n' > "$program"
  chmod +x "$program"; exit 0""",
    "refusing": 'echo "kernel.c:1:1: error: no" >&2; exit 1',
}


def plant(program: Path, kind: str, version: str = "clang version 21.1.8") -> Path:
    """Write a compiler at ``program`` that changes the kernel and then compiles it.

    It leaves all other programs alone, and logs the commands for the kernel.
    """
    real = shutil.which("gcc") or shutil.which("cc")
    assert real is not None
    program.parent.mkdir(parents=True, exist_ok=True)
    program.write_text(f"""#!/bin/sh
if [ "$1" = --version ]; then echo "{version}"; exit; fi
off=0; source=
for arg; do
  case "$arg" in
    {FLAG}|-O0) off=1;;
    */kernel.c|*/fault_*.c) source="$arg";;
  esac
done
if [ -n "$source" ]; then
  echo "$*" >> '{program}.log'
  copy="$source.planted.c"; cp "$source" "$copy"; old="$source"; source="$copy"
  {_KINDS[kind]}
  for arg; do
    shift
    [ "$arg" = "$old" ] && arg="$copy"
    set -- "$@" "$arg"
  done
fi
exec '{real}' "$@"
""")
    program.chmod(0o755)
    return program


def commands_of(program: Path) -> list[str]:
    log = program.with_name(program.name + ".log")
    return log.read_text().splitlines() if log.exists() else []
