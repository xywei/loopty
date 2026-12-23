"""The CUDA build's key, its kept builds and the CUTLASS it finds, without nvcc.

The key must change with everything that changes the cubin and that loopty
can read: here nvcc and the host compiler are stand-ins that print a
version, and CUTLASS is a directory of two headers. A build kept in a
directory another user may write is not read. The pinned CUTLASS is fetched
and checked only where ``LOOPTY_CUTLASS_ARCHIVE`` names a copy of its
archive, since CI does not download 49 MB.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import warnings
from pathlib import Path

import pytest
from examples.cuda.hopper import cutlass

from loopty.backends.cuda import build


def _program(path: Path, says: str) -> str:
    path.write_text(f"#!/bin/sh\necho '{says}'\n")
    path.chmod(0o755)
    return str(path)


def _cutlass(root: Path, text: str = "// tensor\n") -> Path:
    (root / "include" / "cute").mkdir(parents=True)
    (root / "include" / "cute" / "tensor.hpp").write_text(text)
    (root / "include" / "cutlass").mkdir()
    (root / "include" / "cutlass" / "cutlass.h").write_text("// cutlass\n")
    return root


@pytest.fixture
def parts(tmp_path: Path) -> dict:
    return {
        "nvcc": _program(tmp_path / "nvcc", "Cuda compilation tools, release 13.1"),
        "ccbin": _program(tmp_path / "g++-15", "g++ (GCC) 15.3.0"),
        "include_dirs": (_cutlass(tmp_path / "cutlass") / "include",),
    }


def test_the_key_changes_with_the_host_compiler(tmp_path: Path, parts: dict) -> None:
    first = build.key("src", ("-O3",), **parts)
    assert build.key("src", ("-O3",), **parts) == first
    other = _program(tmp_path / "g++-14", "g++ (GCC) 14.2.0")
    assert build.key("src", ("-O3",), **{**parts, "ccbin": other}) != first


def test_the_key_changes_with_nvcc_and_its_environment(
        tmp_path: Path, parts: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    first = build.key("src", ("-O3",), **parts)
    other = _program(tmp_path / "nvcc-12", "Cuda compilation tools, release 12.8")
    assert build.key("src", ("-O3",), **{**parts, "nvcc": other}) != first
    monkeypatch.setenv("NVCC_APPEND_FLAGS", "-G")
    assert build.key("src", ("-O3",), **parts) != first


def test_user_header_content_and_names_invalidate_kept_builds(parts: dict) -> None:
    root, = parts["include_dirs"]
    before = build.key("src", (), **parts)
    header = root / "cute" / "tensor.hpp"
    header.write_text("// changed")
    changed = build.key("src", (), **parts)
    assert changed != before
    header.rename(header.with_suffix(".cuh"))
    assert build.key("src", (), **parts) != changed


def test_no_example_dependencies_for_plain_cuda(tmp_path, parts, monkeypatch):
    import loopty.backends.cuda

    assert not hasattr(loopty.backends.cuda, "mma_bf16_64x128")
    monkeypatch.setenv("LOOPTY_BUILD_CACHE", "off")
    monkeypatch.setenv("LOOPTY_NVCC_CCBIN", parts["ccbin"])
    monkeypatch.setenv("LOOPTY_CUTLASS_DIR", str(tmp_path / "absent"))
    fake = tmp_path / "nvcc"
    fake.write_text(
        '#!/bin/sh\nif [ "$1" = "--version" ]; then exit 0; fi\n'
        'while [ "$1" != "-o" ]; do shift; done\n'
        'echo fake > "$2"\n'
    )
    fake.chmod(0o755)
    _program(tmp_path / "cuobjdump", "SASS")
    result = build.build_cubin("src", arch="sm_80", nvcc=str(fake))
    assert result.cubin == b"fake\n"
    assert "-I" not in result.command
    result = build.build_cubin("src", arch="sm_80", nvcc=str(fake),
                               include_dirs=parts["include_dirs"])
    index = result.command.index("-I")
    assert result.command[index + 1] == str(parts["include_dirs"][0])


def test_the_key_reads_the_cutlass_headers_not_a_name(
        tmp_path: Path, parts: dict) -> None:
    first = build.key("src", ("-O3",), **parts)
    changed = cutlass.checkout(_cutlass(tmp_path / "other", "// another tensor\n"))
    assert changed.commit is None and changed.shown_by is None
    other = {**parts, "include_dirs": (changed.include,)}
    assert build.key("src", ("-O3",), **other) != first
    # A commit named in the environment is not taken on trust: it changes nothing.
    os.environ["LOOPTY_CUTLASS_COMMIT"] = cutlass.COMMIT
    try:
        assert build.key("src", ("-O3",), **parts) == first
    finally:
        del os.environ["LOOPTY_CUTLASS_COMMIT"]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_git_checkouts_commit_is_read_from_git(tmp_path: Path) -> None:
    root = _cutlass(tmp_path / "repo")

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
             *args], check=True, capture_output=True, text=True,
            env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull,
                 "GIT_CONFIG_NOSYSTEM": "1"}).stdout.strip()

    git("init", "-q")
    git("add", ".")
    git("commit", "-q", "-m", "headers")
    head = git("rev-parse", "HEAD")
    found = cutlass.checkout(root)
    assert (found.commit, found.shown_by, found.changed) == (head, "git", False)
    (root / "include" / "cute" / "tensor.hpp").write_text("// edited\n")
    edited = cutlass.checkout(root)
    assert edited.changed and edited.include_sha256 != found.include_sha256
    assert "with changes under include/" in edited.describe()


def test_no_cutlass_is_refused_with_the_way_to_get_one(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOOPTY_CUTLASS_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"hopper.cutlass.fetch\(\)"):
        cutlass.find()
    monkeypatch.setenv("LOOPTY_CUTLASS_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="no include/cute/tensor.hpp"):
        cutlass.find()


def test_another_cutlass_is_used_and_said_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOOPTY_CUTLASS_DIR", str(_cutlass(tmp_path / "c")))
    with pytest.warns(cutlass.OtherCutlass, match="not the v4.9.0 release"):
        found = cutlass.find()
    assert not found.pinned
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cutlass.find()


def test_an_archive_that_is_not_the_pinned_one_is_not_unpacked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    fake = tmp_path / "cutlass.tar.gz"
    fake.write_bytes(b"not CUTLASS")
    with pytest.raises(ValueError, match="SHA-256 .* not the pinned"):
        cutlass.fetch(fake)
    kept = tmp_path / "cache" / "loopty" / "cutlass"
    assert list(kept.iterdir()) == []


@pytest.fixture
def fetched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fetched copy as :func:`cutlass.fetch` leaves it, pinned to its own headers."""
    monkeypatch.delenv("LOOPTY_CUTLASS_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    kept = cutlass._fetched_directory()
    kept.parent.mkdir(parents=True, mode=0o700)
    _cutlass(kept)
    for path in (kept, *kept.rglob("*")):
        path.chmod(0o700 if path.is_dir() else 0o600)
    monkeypatch.setattr(cutlass, "INCLUDE_SHA256",
                        cutlass.include_digest(kept / "include"))
    return kept


def test_a_fetched_copy_that_is_the_users_alone_and_pinned_is_used(
        fetched: Path) -> None:
    found = cutlass.find()
    assert found.root == fetched and found.pinned
    assert cutlass.fetch().root == fetched


@pytest.mark.parametrize("where", ["", "include/cute", "include/cute/tensor.hpp",
                                   ".."])
def test_a_fetched_copy_others_may_write_is_refused(fetched: Path, where: str) -> None:
    path = (fetched / where).resolve()
    original = path.stat().st_mode & 0o777
    path.chmod(0o777)
    try:
        for use in (cutlass.find, cutlass.fetch):
            with pytest.raises(PermissionError,
                               match=r"is not used: .* may be written by other users"):
                use()
    finally:
        path.chmod(original)
    assert cutlass.find().root == fetched


def test_a_fetched_copy_with_a_changed_header_is_refused(fetched: Path) -> None:
    header = fetched / "include" / "cute" / "tensor.hpp"
    header.write_text("// a header that is not the pinned commit's\n")
    for use in (cutlass.find, cutlass.fetch):
        with pytest.raises(ValueError, match=(
                r"not the copy loopty made.*python -m examples.cuda.hopper.cutlass")):
            use()


def test_a_fetched_copy_with_an_added_header_is_refused(fetched: Path) -> None:
    added = fetched / "include" / "cute" / "extra.hpp"
    added.write_text("// added\n")
    added.chmod(0o600)  # the user's alone: only its content differs
    with pytest.raises(ValueError, match="a file in it has changed or been added"):
        cutlass.find()


def test_an_unpacked_copy_is_made_the_users_alone_under_a_group_writable_umask(
        tmp_path: Path) -> None:
    old = os.umask(0o002)
    try:
        root = tmp_path / "unpacked"
        (root / "include" / "cute").mkdir(parents=True)
        (root / "include" / "cute" / "tensor.hpp").write_text("// tensor\n")
        assert root.stat().st_mode & 0o020  # as an archive's directories come out
        cutlass._make_private(root)
    finally:
        os.umask(old)
    for path in (root, *root.rglob("*")):
        assert path.stat().st_mode & 0o077 == 0, path


def test_a_header_named_in_the_environment_is_not_held_to_the_fetched_rule(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _cutlass(tmp_path / "mine")
    root.chmod(0o777)
    monkeypatch.setenv("LOOPTY_CUTLASS_DIR", str(root))
    with pytest.warns(cutlass.OtherCutlass):
        assert cutlass.find().root == root.resolve()
    root.chmod(0o700)


@pytest.mark.skipif(not os.environ.get("LOOPTY_CUTLASS_ARCHIVE"),
                    reason="LOOPTY_CUTLASS_ARCHIVE names no copy of the pinned archive")
def test_the_pinned_archive_unpacks_to_the_pinned_headers(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    found = cutlass.fetch(os.environ["LOOPTY_CUTLASS_ARCHIVE"])
    assert found.pinned and found.commit == cutlass.COMMIT
    assert found.shown_by == "the pinned headers"
    assert (found.root / "LICENSE.txt").is_file()
    assert oct(found.root.stat().st_mode & 0o777) == oct(0o700)
    assert sorted(p.name for p in found.root.iterdir()) == [
        "LICENSE.txt", "include", "loopty-cutlass.json"]


def test_a_kept_build_others_may_write_is_not_read(tmp_path: Path) -> None:
    kept = tmp_path / "key"
    kept.mkdir(mode=0o700)
    for name in ("kernel.cubin", "command.txt", "ptxas.log", "kernel.sass"):
        (kept / name).write_bytes(b"x")
        (kept / name).chmod(0o600)
    assert build._kept(kept) is not None
    (kept / "kernel.cubin").chmod(0o666)
    assert build._kept(kept) is None
    (kept / "kernel.cubin").chmod(0o600)
    kept.chmod(0o777)
    assert build._kept(kept) is None
    kept.chmod(0o700)


def test_the_host_compiler_is_the_one_named(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    named = _program(tmp_path / "g++-15", "g++ (GCC) 15.3.0")
    monkeypatch.setenv("LOOPTY_NVCC_CCBIN", named)
    assert build.host_compiler() == str(Path(named).resolve())
    monkeypatch.setenv("LOOPTY_NVCC_CCBIN", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="host C\\+\\+ compiler"):
        build.host_compiler()


def test_gcc16_on_cuda13_auto_selects_gpp15_or_allow_unsupported_compiler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When default g++ > 15 on CUDA 13.x, prefer g++-15 else pass fallback flag."""
    monkeypatch.delenv("LOOPTY_NVCC_CCBIN", raising=False)
    build._version.cache_clear()

    # Fake nvcc reporting CUDA 13.1
    nvcc_bin = tmp_path / "nvcc"
    nvcc_bin.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = "--version" ]; then\n'
        '  echo "Cuda compilation tools, release 13.1, V13.1.0"\n'
        '  exit 0\n'
        'fi\n'
        'while [ "$1" != "-o" ]; do shift; done\n'
        'echo fake > "$2"\n'
    )
    nvcc_bin.chmod(0o755)
    _program(tmp_path / "cuobjdump", "SASS")

    # Case 1: g++ is GCC 16, and g++-15 IS present on PATH -> selects g++-15!
    dir_with_15 = tmp_path / "with15"
    dir_with_15.mkdir()
    _program(dir_with_15 / "g++", "g++ (GCC) 16.0.1 20260401")
    gpp15 = _program(dir_with_15 / "g++-15", "g++ (GCC) 15.3.0")
    monkeypatch.setenv("PATH", f"{dir_with_15}:{os.environ.get('PATH', '')}")
    ccbin, compat = build._select_host_compiler(str(nvcc_bin))
    assert ccbin == str(Path(gpp15).resolve())
    assert compat == ()

    # Case 2: g++ is GCC 16, no g++-15 on PATH -> passes -allow-unsupported-compiler.
    dir_only_16 = tmp_path / "only16"
    dir_only_16.mkdir()
    gpp16 = _program(dir_only_16 / "g++", "g++ (GCC) 16.1.0")
    monkeypatch.setenv("PATH", str(dir_only_16))
    build._version.cache_clear()
    ccbin2, compat2 = build._select_host_compiler(str(nvcc_bin))
    assert ccbin2 == str(Path(gpp16).resolve())
    assert compat2 == ("-allow-unsupported-compiler",)

    # Verify build_cubin wires -allow-unsupported-compiler into the nvcc command
    monkeypatch.setenv("LOOPTY_BUILD_CACHE", "off")
    res = build.build_cubin("src", arch="sm_90a", nvcc=str(nvcc_bin))
    assert "-allow-unsupported-compiler" in res.command
    assert "-ccbin" in res.command
    assert res.command[res.command.index("-ccbin") + 1] == str(Path(gpp16).resolve())
