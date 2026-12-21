"""Bundled agent skill discovery and installation helpers (stdlib-only)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

SKILL_NAME = "idiomatic-loopty"
AGENT_CHOICES: tuple[str, ...] = ("all", "agy", "claude", "codex", "opencode")
_SKILL_FILES: tuple[str, ...] = ("SKILL.md", "zen.md")


@dataclass(frozen=True)
class SkillInstallResult:
    """Paths written, already up to date, or skipped due to conflict."""

    installed: tuple[Path, ...]
    up_to_date: tuple[Path, ...]
    conflicts: tuple[Path, ...]


def skill_dir() -> Path:
    """Return the directory containing the bundled ``idiomatic-loopty`` skill."""
    return Path(__file__).resolve().parent / "_skills" / SKILL_NAME


def skill_path() -> Path:
    """Return the path to the bundled ``idiomatic-loopty`` ``SKILL.md``."""
    return skill_dir() / "SKILL.md"


def zen_path() -> Path:
    """Return the path to the bundled ``zen.md`` companion guide."""
    return skill_dir() / "zen.md"


def resolve_install_dirs(
    *,
    global_install: bool = False,
    agent: str = "all",
    project_root: Path | None = None,
    home: Path | None = None,
) -> list[Path]:
    """Return deduplicated destination skill directories for the requested scope."""
    if agent not in AGENT_CHOICES:
        raise ValueError(
            f"unknown agent {agent!r}; expected one of {', '.join(AGENT_CHOICES)}"
        )

    if global_install:
        base_home = Path.home() if home is None else Path(home)
        agent_dirs = {
            "agy": base_home / ".gemini" / "config" / "skills" / SKILL_NAME,
            "codex": base_home / ".agents" / "skills" / SKILL_NAME,
            "opencode": base_home / ".agents" / "skills" / SKILL_NAME,
            "claude": base_home / ".claude" / "skills" / SKILL_NAME,
        }
        selected = (
            ("agy", "codex", "claude") if agent == "all" else (agent,)
        )
        raw = [agent_dirs[key] for key in selected]
    else:
        root = Path.cwd() if project_root is None else Path(project_root)
        if agent == "claude":
            raw = [root / ".claude" / "skills" / SKILL_NAME]
        else:
            raw = [root / ".agents" / "skills" / SKILL_NAME]

    out: list[Path] = []
    seen: set[Path] = set()
    for dest in raw:
        if dest not in seen:
            seen.add(dest)
            out.append(dest)
    return out


def install_skill(
    *,
    global_install: bool = False,
    agent: str = "all",
    force: bool = False,
    project_root: Path | None = None,
    home: Path | None = None,
) -> SkillInstallResult:
    """Copy bundled ``SKILL.md`` and ``zen.md`` into target agent skill directories."""
    src_dir = skill_dir()
    sources = [src_dir / name for name in _SKILL_FILES]
    for src in sources:
        if not src.is_file():
            raise FileNotFoundError(f"bundled skill file not found: {src}")

    destinations = resolve_install_dirs(
        global_install=global_install,
        agent=agent,
        project_root=project_root,
        home=home,
    )

    installed: list[Path] = []
    up_to_date: list[Path] = []
    conflicts: list[Path] = []

    for dest_dir in destinations:
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in sources:
            dst = dest_dir / src.name
            if dst.exists() and not force:
                if dst.is_file() and dst.read_bytes() == src.read_bytes():
                    up_to_date.append(dst)
                else:
                    conflicts.append(dst)
                continue
            shutil.copyfile(src, dst)
            installed.append(dst)

    return SkillInstallResult(
        installed=tuple(installed),
        up_to_date=tuple(up_to_date),
        conflicts=tuple(conflicts),
    )
