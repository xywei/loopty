"""Tests for bundled skill discovery, CLI installation, and idiom guardrails."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import loopty
from loopty.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_skill_path_exists_and_is_lazy() -> None:
    from loopty._skill import (
        BUNDLED_SKILLS,
        checklist_path,
        contributor_skill_path,
        list_skills,
    )

    p = loopty.skill_path()
    assert isinstance(p, Path)
    assert p.is_file()
    assert p.name == "SKILL.md"
    assert (p.parent / "zen.md").is_file()
    assert "skill_path" in loopty.__all__

    cp = loopty.skill_path("loopty-contributor")
    assert cp == contributor_skill_path()
    assert cp.is_file()
    assert cp.name == "SKILL.md"
    assert checklist_path().is_file()
    assert list_skills() == BUNDLED_SKILLS
    assert "loopty-contributor" in list_skills()
    with pytest.raises(ValueError, match="unknown skill"):
        loopty.skill_path("does-not-exist")

    # Fresh interpreter check: calling loopty.skill_path() loads zero heavy deps.
    probe = """import sys
import loopty
p = loopty.skill_path()
c = loopty.skill_path("loopty-contributor")
assert p.is_file(), p
assert c.is_file(), c
heavy = ('numpy', 'loopy', 'islpy', 'pymbolic', 'lanky', 'pyopencl')
loaded = [m for m in heavy if m in sys.modules]
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_skill_cli_prints_skill_and_zen(capsys) -> None:
    assert main(["skill"]) == 0
    out = capsys.readouterr().out
    assert "name: idiomatic-loopty" in out
    assert "# Idiomatic Loopty" in out
    assert "./zen.md" in out
    assert "https://xywei.github.io/loopty/zen.html" in out
    assert "loopty-contributor" in out

    assert main(["skill", "--zen"]) == 0
    zen_out = capsys.readouterr().out
    assert "# The Zen of Loopty" in zen_out
    assert "Write the math, not the machine." in zen_out

    assert main(["skill", "--contributor"]) == 0
    contrib_out = capsys.readouterr().out
    assert "name: loopty-contributor" in contrib_out
    assert "# Loopty Contributor Playbook" in contrib_out
    assert "./checklist.md" in contrib_out

    assert main(["skill", "--checklist"]) == 0
    checklist_out = capsys.readouterr().out
    assert "# Loopty Contributor Checklists & Templates" in checklist_out
    assert "gh issue create --repo xywei/loopty" in checklist_out


def test_discovery_pointers_in_doc_and_help(capsys) -> None:
    doc = loopty.__doc__ or ""
    assert "loopty skill" in doc
    assert "loopty.skill_path()" in doc

    assert main([]) == 0
    help_out = capsys.readouterr().out
    assert "loopty skill" in help_out
    assert "loopty.skill_path()" in help_out
    assert "install-skill" in help_out


def test_install_skill_project_default_and_agents(
    tmp_path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)

    # Default installs both idiomatic-loopty and loopty-contributor
    assert main(["install-skill"]) == 0
    out = capsys.readouterr().out
    expected_skill = tmp_path / ".agents" / "skills" / "idiomatic-loopty" / "SKILL.md"
    expected_zen = tmp_path / ".agents" / "skills" / "idiomatic-loopty" / "zen.md"
    expected_contrib = (
        tmp_path / ".agents" / "skills" / "loopty-contributor" / "SKILL.md"
    )
    expected_checklist = (
        tmp_path / ".agents" / "skills" / "loopty-contributor" / "checklist.md"
    )
    assert expected_skill.is_file()
    assert expected_zen.is_file()
    assert expected_contrib.is_file()
    assert expected_checklist.is_file()
    assert str(expected_skill) in out
    assert str(expected_contrib) in out
    assert expected_skill.read_bytes() == loopty.skill_path().read_bytes()
    assert (
        expected_contrib.read_bytes()
        == loopty.skill_path("loopty-contributor").read_bytes()
    )

    # Re-running is idempotent (up to date, exit 0)
    assert main(["install-skill", "--project"]) == 0
    assert "up to date:" in capsys.readouterr().out

    # Conflicting modification without --force returns 1 and preserves local edit
    expected_skill.write_text("custom local override\n", encoding="utf-8")
    assert main(["install-skill", "--project"]) == 1
    assert "skipped" in capsys.readouterr().out
    assert expected_skill.read_text(encoding="utf-8") == "custom local override\n"

    # --force overwrites cleanly
    assert main(["install-skill", "--project", "--force"]) == 0
    assert expected_skill.read_bytes() == loopty.skill_path().read_bytes()

    # --project --agent claude targets ./.claude/skills/<skill>/
    assert main(["install-skill", "--project", "--agent", "claude"]) == 0
    claude_skill = tmp_path / ".claude" / "skills" / "idiomatic-loopty" / "SKILL.md"
    claude_contrib = tmp_path / ".claude" / "skills" / "loopty-contributor" / "SKILL.md"
    assert claude_skill.is_file()
    assert (claude_skill.parent / "zen.md").is_file()
    assert claude_contrib.is_file()
    assert (claude_contrib.parent / "checklist.md").is_file()

    # --skill loopty-contributor installs only loopty-contributor into a clean dir
    solo = tmp_path / "solo"
    solo.mkdir()
    monkeypatch.chdir(solo)
    assert main(["install-skill", "--project", "--skill", "loopty-contributor"]) == 0
    assert (solo / ".agents" / "skills" / "loopty-contributor" / "SKILL.md").is_file()
    assert (
        solo / ".agents" / "skills" / "loopty-contributor" / "checklist.md"
    ).is_file()
    assert not (solo / ".agents" / "skills" / "idiomatic-loopty").exists()


@pytest.mark.parametrize(
    ("agent", "expected_rels"),
    [
        (
            "all",
            [
                ".gemini/config/skills/idiomatic-loopty",
                ".agents/skills/idiomatic-loopty",
                ".claude/skills/idiomatic-loopty",
            ],
        ),
        ("agy", [".gemini/config/skills/idiomatic-loopty"]),
        ("claude", [".claude/skills/idiomatic-loopty"]),
        ("codex", [".agents/skills/idiomatic-loopty"]),
        ("opencode", [".agents/skills/idiomatic-loopty"]),
    ],
)
def test_install_skill_global_agents(
    tmp_path, monkeypatch, capsys, agent: str, expected_rels: list[str]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert main(["install-skill", "--global", "--agent", agent]) == 0
    out = capsys.readouterr().out
    for rel in expected_rels:
        skill_file = tmp_path / rel / "SKILL.md"
        zen_file = tmp_path / rel / "zen.md"
        assert skill_file.is_file(), f"missing {skill_file}"
        assert zen_file.is_file(), f"missing {zen_file}"
        assert str(skill_file) in out
        assert skill_file.read_bytes() == loopty.skill_path().read_bytes()

        contrib_rel = rel.replace("idiomatic-loopty", "loopty-contributor")
        contrib_file = tmp_path / contrib_rel / "SKILL.md"
        checklist_file = tmp_path / contrib_rel / "checklist.md"
        assert contrib_file.is_file(), f"missing {contrib_file}"
        assert checklist_file.is_file(), f"missing {checklist_file}"
        assert str(contrib_file) in out
        assert (
            contrib_file.read_bytes()
            == loopty.skill_path("loopty-contributor").read_bytes()
        )


def test_check_emits_idiom_hints_without_breaking_exit_code(
    tmp_path, capsys
) -> None:
    # 1. Clean idiomatic code stays silent on [idiom] hints.
    clean = tmp_path / "clean.py"
    clean.write_text(
        """
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, kernel

@kernel
def scale(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = 2.0 * x[i]
""",
        encoding="utf-8",
    )
    assert main(["check", str(clean)]) == 0
    clean_out = capsys.readouterr().out
    assert "[idiom]" not in clean_out

    # 2. Retired Scratch[...] parameter annotation triggers an [idiom] hint.
    scratch_file = tmp_path / "uses_scratch.py"
    scratch_file.write_text(
        """
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin

def copy_via_scratch(
    x: Arr[Fin[n], Real],
    tmp: Scratch[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    for i in tmp.dom:
        tmp[i] = x[i]
    for i in y.dom:
        y[i] = tmp[i]
""",
        encoding="utf-8",
    )
    assert main(["check", str(scratch_file)]) == 0
    scratch_out = capsys.readouterr().out
    assert "[idiom]" in scratch_out
    assert "Scratch[...]" in scratch_out
    assert "loopty skill" in scratch_out

    # 3. Non-empty entry_glue= triggers a non-fatal [idiom] hint; empty stays silent.
    glue_file = tmp_path / "uses_glue.py"
    glue_file.write_text(
        """
def fake_compile(*, entry_glue=""):
    return entry_glue

ok_empty = fake_compile(entry_glue="")
ok_none = fake_compile(entry_glue=None)
bad = fake_compile(entry_glue="void run(void) {}")
""",
        encoding="utf-8",
    )
    assert main(["check", str(glue_file)]) == 0
    glue_out = capsys.readouterr().out
    idiom_lines = [line for line in glue_out.splitlines() if "[idiom]" in line]
    assert len(idiom_lines) == 1
    assert "entry_glue=" in idiom_lines[0]
    assert "loopty skill" in idiom_lines[0]


def test_skill_and_zen_copies_stay_in_sync() -> None:
    skill_paths = [
        REPO_ROOT / "src" / "loopty" / "_skills" / "idiomatic-loopty" / "SKILL.md",
        REPO_ROOT / "skills" / "idiomatic-loopty" / "SKILL.md",
        REPO_ROOT / ".agents" / "skills" / "idiomatic-loopty" / "SKILL.md",
    ]
    canonical_skill = skill_paths[0].read_bytes()
    for p in skill_paths[1:]:
        assert p.is_file(), f"missing {p}"
        assert p.read_bytes() == canonical_skill, f"{p} drifted from {skill_paths[0]}"

    # Trigger phrases are present in frontmatter description
    text = canonical_skill.decode("utf-8")
    for trigger in (
        "make code faster",
        "accelerate",
        "optimize",
        "speed up",
        "WebAssembly",
        "ISL refusals",
        "rooflines",
        "mathematically natural kernel boundary",
        "@loopty.foreign",
        "LIRForeignCall",
    ):
        assert trigger in text

    zen_paths = [
        REPO_ROOT / "docs" / "zen.md",
        REPO_ROOT / "src" / "loopty" / "_skills" / "idiomatic-loopty" / "zen.md",
        REPO_ROOT / "skills" / "idiomatic-loopty" / "zen.md",
        REPO_ROOT / ".agents" / "skills" / "idiomatic-loopty" / "zen.md",
    ]
    canonical_zen = zen_paths[0].read_bytes()
    for p in zen_paths[1:]:
        assert p.is_file(), f"missing {p}"
        assert p.read_bytes() == canonical_zen, f"{p} drifted from {zen_paths[0]}"


def test_contributor_skill_copies_stay_in_sync() -> None:
    skill_paths = [
        REPO_ROOT / "src" / "loopty" / "_skills" / "loopty-contributor" / "SKILL.md",
        REPO_ROOT / "skills" / "loopty-contributor" / "SKILL.md",
        REPO_ROOT / ".agents" / "skills" / "loopty-contributor" / "SKILL.md",
    ]
    canonical_skill = skill_paths[0].read_bytes()
    for p in skill_paths[1:]:
        assert p.is_file(), f"missing {p}"
        assert p.read_bytes() == canonical_skill, f"{p} drifted from {skill_paths[0]}"

    text = canonical_skill.decode("utf-8")
    for required in (
        "name: loopty-contributor",
        "NonPolyhedralError",
        "ISL refusal",
        "AOTExternalCModule",
        "lanky",
        "LIRTarget",
        "CallPlan",
        "LIRKernelCall",
        "LIRForeignCall",
        "@loopty.foreign",
        "ir/foreign.py",
        "backends/foreign_ffi.py",
        "Engineering-imposed kernel-boundary splintering",
        "external-ffi-unverified",
        "test_import_layering.py",
        "test_monolith_ratchet.py",
        "Lean-proved",
        "ISL-decided",
        "readback-checked",
        "structural-checked",
        "numerically tested",
        "0 refuted",
        "gh issue create",
    ):
        assert required in text, f"missing expected content: {required}"

    checklist_paths = [
        (
            REPO_ROOT
            / "src"
            / "loopty"
            / "_skills"
            / "loopty-contributor"
            / "checklist.md"
        ),
        REPO_ROOT / "skills" / "loopty-contributor" / "checklist.md",
        REPO_ROOT / ".agents" / "skills" / "loopty-contributor" / "checklist.md",
    ]
    canonical_checklist = checklist_paths[0].read_bytes()
    for p in checklist_paths[1:]:
        assert p.is_file(), f"missing {p}"
        assert p.read_bytes() == canonical_checklist, (
            f"{p} drifted from {checklist_paths[0]}"
        )
