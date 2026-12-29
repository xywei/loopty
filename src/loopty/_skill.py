"""Bundled agent skill discovery and installation helpers (stdlib-only)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

SKILL_NAME = "idiomatic-loopty"
CONTRIBUTOR_SKILL_NAME = "loopty-contributor"
BUNDLED_SKILLS: tuple[str, ...] = (SKILL_NAME, CONTRIBUTOR_SKILL_NAME)
AGENT_CHOICES: tuple[str, ...] = ("all", "agy", "claude", "codex", "opencode")
_SKILL_FILES: tuple[str, ...] = ("SKILL.md", "zen.md")
_BUNDLED_SKILL_FILES: dict[str, tuple[str, ...]] = {
    SKILL_NAME: _SKILL_FILES,
    CONTRIBUTOR_SKILL_NAME: ("SKILL.md", "checklist.md"),
}


@dataclass(frozen=True)
class SkillInstallResult:
    """Paths written, already up to date, or skipped due to conflict."""

    installed: tuple[Path, ...]
    up_to_date: tuple[Path, ...]
    conflicts: tuple[Path, ...]


def _validate_skill_name(name: str) -> str:
    if name not in _BUNDLED_SKILL_FILES:
        raise ValueError(
            f"unknown skill {name!r}; expected one of {', '.join(BUNDLED_SKILLS)}"
        )
    return name


def list_skills() -> tuple[str, ...]:
    """Return the names of all agent skills bundled with Loopty."""
    return BUNDLED_SKILLS


def skill_dir(name: str = SKILL_NAME) -> Path:
    """Return the directory containing the requested bundled skill."""
    return Path(__file__).resolve().parent / "_skills" / _validate_skill_name(name)


def skill_path(name: str = SKILL_NAME) -> Path:
    """Return the path to the bundled ``SKILL.md`` for ``name``."""
    return skill_dir(name) / "SKILL.md"


def contributor_skill_path() -> Path:
    """Return the path to the bundled ``loopty-contributor`` ``SKILL.md``."""
    return skill_path(CONTRIBUTOR_SKILL_NAME)


def zen_path() -> Path:
    """Return the path to the bundled ``zen.md`` companion guide."""
    return skill_dir(SKILL_NAME) / "zen.md"


def checklist_path() -> Path:
    """Return the path to the bundled ``loopty-contributor`` ``checklist.md`` guide."""
    return skill_dir(CONTRIBUTOR_SKILL_NAME) / "checklist.md"


def resolve_install_dirs(
    *,
    global_install: bool = False,
    agent: str = "all",
    project_root: Path | None = None,
    home: Path | None = None,
    name: str = SKILL_NAME,
) -> list[Path]:
    """Return deduplicated destination skill directories for the requested scope."""
    skill_name = _validate_skill_name(name)
    if agent not in AGENT_CHOICES:
        raise ValueError(
            f"unknown agent {agent!r}; expected one of {', '.join(AGENT_CHOICES)}"
        )

    if global_install:
        base_home = Path.home() if home is None else Path(home)
        agent_dirs = {
            "agy": base_home / ".gemini" / "config" / "skills" / skill_name,
            "codex": base_home / ".agents" / "skills" / skill_name,
            "opencode": base_home / ".agents" / "skills" / skill_name,
            "claude": base_home / ".claude" / "skills" / skill_name,
        }
        selected = (
            ("agy", "codex", "claude") if agent == "all" else (agent,)
        )
        raw = [agent_dirs[key] for key in selected]
    else:
        root = Path.cwd() if project_root is None else Path(project_root)
        if agent == "claude":
            raw = [root / ".claude" / "skills" / skill_name]
        else:
            raw = [root / ".agents" / "skills" / skill_name]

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
    name: str | None = None,
) -> SkillInstallResult:
    """Copy bundled Loopty agent skills into target agent skill directories.

    When ``name`` is ``None`` or ``"all"``, installs every bundled skill
    (``idiomatic-loopty`` and ``loopty-contributor``). Pass a specific skill
    name to install only that skill.
    """
    if name is None or name == "all":
        selected_skills = BUNDLED_SKILLS
    else:
        selected_skills = (_validate_skill_name(name),)

    installed: list[Path] = []
    up_to_date: list[Path] = []
    conflicts: list[Path] = []

    for skill_name in selected_skills:
        src_dir = skill_dir(skill_name)
        sources = [src_dir / fname for fname in _BUNDLED_SKILL_FILES[skill_name]]
        for src in sources:
            if not src.is_file():
                raise FileNotFoundError(f"bundled skill file not found: {src}")

        destinations = resolve_install_dirs(
            global_install=global_install,
            agent=agent,
            project_root=project_root,
            home=home,
            name=skill_name,
        )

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
