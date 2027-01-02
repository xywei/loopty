"""The verdict of a build: what was compiled, by what, and who checks its calls."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import re
import warnings
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from loopty.backends.verdict.kernels import (
    ALSO_CALLED_FROM_C,
    CALLED_BY_LOOPTY,
    Checks,
    Parts,
    checked_once,
    described,
    plain_flag,
    plain_text,
)
from loopty.backends.verdict.record import (
    EVERY_CALL,
    NOBODY,
    ONCE,
    SUFFIX,
    THROUGH_LOOPTY,
    Verdict,
    VerdictError,
)

__all__ = ["VerdictNotWritten", "of_library", "remember", "verdict_of", "write_beside"]

#: Where a compiled object keeps what it was built from.
_KEY = "_built_from"


class VerdictNotWritten(UserWarning):
    """A build wrote its files, and its verdict could not be made."""


@dataclass(frozen=True)
class Built:
    """What an object was compiled from, kept until a verdict is asked for."""

    #: The kernels in it, or what gives them.
    sources: tuple[Any, ...] | Callable[[], tuple[Any, ...]]
    #: The waivers in force where it was built.
    waivers: Mapping[str, str] = field(default_factory=dict)
    #: The C compiler, for a build that keeps no note of it otherwise.
    compiler: str = ""

    def __reduce__(self) -> tuple[Any, ...]:
        # A kernel cannot be pickled. What was built from it still can be, and its
        # copy does not know where it came from.
        return (type(None), ())


def remember(
    handle: Any, *sources: Any, later: Any = None, compiler: str = ""
) -> Any:
    """Keep on ``handle`` the schedules it was compiled from, and return it.

    The facts are not asked for here, so that a build costs what it did. ``later``
    is a function that gives the schedules, for a kernel that was loaded and has
    none. An object that takes no attribute is returned as it is, and
    :func:`verdict_of` then says that it does not know.
    """
    from loopty.verify.decided import held_waivers

    kept: Any = (lambda: (later(),)) if later is not None else tuple(
        map(_without_arrays, sources)
    )
    with contextlib.suppress(AttributeError, TypeError):
        object.__setattr__(handle, _KEY, Built(kept, dict(held_waivers()), compiler))
    return handle


def _without_arrays(source: Any) -> Any:
    """``source`` without the example arrays of a schedule, which may be large."""
    if getattr(source, "__dict__", {}).get("_examples") is None:
        return source
    light = source._clone()
    light._examples = None
    return light


# {{{ the tools


def _package(name: str, role: str) -> dict[str, Any]:
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        version = ""
    return {"role": role, "name": name, "version": version, "flags": []}


def _compiler(name: str, version: str, flags: Iterable[Any]) -> dict[str, Any]:
    """The compiler, with its flags and without the folders they name."""
    name = plain_text(re.split(r"[/\\]", name)[-1])
    return {
        "role": "compiles the code",
        "name": name,
        "version": plain_text(version).removeprefix(name).strip(),
        "flags": [plain_flag(flag) for flag in flags],
    }


def _compiler_here(found: str, flags: Iterable[Any]) -> dict[str, Any]:
    """The compiler ``found`` with its version, for a build that kept only its name."""
    import shutil

    from loopty.backends.c_cache import _probe_compiler

    if not found:
        return _compiler("C compiler", "", flags)
    path, version = _probe_compiler(shutil.which(found) or found)[1].split("|")[:2]
    return _compiler(path, version, flags)


def _not_run(what: str) -> dict[str, Any]:
    return _compiler(f"{what}, which loopty does not run", "", ())


def _tools(
    compiler: dict[str, Any] | None,
    *,
    loopy: bool,
    calls_math: bool,
    lean: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Everything that is trusted to do its work, by role."""
    from loopty.backends.toolchain import libm

    out = [
        _package("loopty", "reads the kernel, checks the steps and writes the code"),
        _package("lanky", "keeps the facts and what they rest on"),
        _package("islpy", "decides the facts about index sets (isl)"),
        _package("pymbolic", "holds the expressions"),
    ]
    if loopy:
        out.append(_package("loopy", "generates the code"))
    if compiler is not None:
        out.append(compiler)
    if calls_math:
        out.append({
            "role": "computes the math functions",
            "name": "C library",
            "version": libm(),
            "flags": [],
        })
    for version in lean:
        out.append({
            "role": "checks the proofs",
            "name": "Lean",
            "version": version,
            "flags": [],
        })
    return sorted(out, key=lambda tool: (tool["role"], tool["name"], tool["version"]))


def _lean_version() -> str:
    import shutil
    import subprocess

    lean = shutil.which("lean")
    if lean is None:
        return "unknown"
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        done = subprocess.run(
            [lean, "--version"], capture_output=True, text=True, timeout=60, check=False
        )
        return plain_text(done.stdout) or "unknown"
    return "unknown"


# }}}


# {{{ what each kind of build is


@dataclass
class _Build:
    """What a compiled object says of itself, apart from its kernels."""

    target: str
    checks: Checks
    compiler: dict[str, Any] | None = None
    loopy: bool = True
    #: The hand-written lowerings taken, by kernel, or ``""`` for all of them.
    templates: Mapping[str, Sequence[str]] = field(default_factory=dict)
    #: The labels a build adds, such as ``readback-checked``.
    evidence: tuple[str, ...] = ()
    code: str = ""


def _inner(handle: Any) -> Any:
    """The compiled call inside those that only change its arguments."""
    while True:
        held = getattr(handle, "__dict__", {})
        inner = held.get("_inner", held.get("_compiled"))
        if inner is None or not hasattr(type(inner), "__call__"):
            return handle
        handle = inner


def _values(handle: Any, source_names: Iterable[str], who: str) -> Any:
    """Who checks the values of the arguments of ``handle``."""
    held = handle.__dict__
    contract = held.get("_contract")
    if contract is None or not held.get("_check_contract", True):
        return NOBODY
    once = set(contract.once) | set(held.get("_static_inputs") or ())
    return checked_once(once, contract.types, who)


def _native(handle: Any) -> _Build:
    unit = handle._unit
    if unit is not None:
        compiler = _compiler(
            unit.compiler.compiler, unit.compiler.version_tag, handle.compile_flags
        )
    else:
        compiler = _compiler(
            "C compiler", "", handle.compile_flags
        )
    return _Build(
        target="c",
        checks=replace(
            CALLED_BY_LOOPTY,
            values=_values(handle, (), EVERY_CALL),
            accesses=NOBODY if handle._bounds_checker is None else EVERY_CALL,
            # check_contract=False leaves out the values and the overlap.
            overlap=EVERY_CALL if handle._check_contract else NOBODY,
        ),
        compiler=compiler,
        evidence=handle.evidence,
        code=handle.c_source,
    )


def _cached(handle: Any, loopy: bool) -> _Build:
    cc, version = (*handle.compiler_id.split("|"), "")[:2]
    return _Build(
        target="c",
        checks=replace(
            CALLED_BY_LOOPTY,
            values=_values(handle, (), EVERY_CALL),
            accesses=NOBODY if handle._bounds_checker is None else EVERY_CALL,
        ),
        compiler=_compiler(cc, version, handle.compile_flags),
        loopy=loopy,
        evidence=handle.evidence,
        code=handle.c_source,
    )


def _executed(handle: Any) -> _Build:
    """A call that loopy's executor runs, on the host or on an OpenCL device."""
    options = handle._kernel.default_entrypoint.options.build_options or ()
    device = handle.__dict__.get("_device")
    if device is not None:
        platform = device.platform
        compiler = _compiler(
            f"{platform.name}, {device.name}",
            f"{platform.version}, driver {device.driver_version}",
            options,
        )
    else:
        compiler = _compiler(
            "C compiler", "", options
        )
    return _Build(
        target=handle._target,
        checks=replace(CALLED_BY_LOOPTY, values=_values(handle, (), EVERY_CALL)),
        compiler=compiler,
    )


def _cuda(handle: Any) -> _Build:
    return _Build(
        target="cuda",
        checks=Checks(requires=EVERY_CALL, assumes=EVERY_CALL, arguments=EVERY_CALL),
        compiler=_compiler("nvcc", "", handle.diagnostics.compile_flags),
    )


def _ozaki(handle: Any) -> _Build:
    return _Build(
        target="c",
        checks=Checks(),
        compiler=_compiler("C compiler", "", handle.compile_flags),
        loopy=False,
        templates={"": ("c_ozaki_fp64_gemm",)},
        code=handle.c_source,
    )


def _wasm_compiler(module: Any) -> dict[str, Any]:
    flags = [f"-O{module.opt_level}"]
    flags += ["-msimd128"] * bool(module.simd128)
    flags += ["-mrelaxed-simd"] * bool(module.relaxed_simd)
    flags += ["-ffast-math"] * bool(module.fast_math)
    from loopty.backends.wasm.toolchain import detect_wasm_toolchain

    here = detect_wasm_toolchain()
    if here is None or here.kind != module.toolchain:
        return _compiler(module.toolchain, "", flags)
    made = _compiler_here(here.compiler, flags)
    return {**made, "name": here.kind, "version": f"{made['name']} {made['version']}"}


def _wasm(module: Any) -> _Build:
    # WasmModule.run checks each call, and the exported function checks nothing. With
    # check_contract=False, run still checks shapes and what the kernel requires of
    # its sizes, and copies each array.
    checks = Checks(
        requires=THROUGH_LOOPTY, arguments=THROUGH_LOOPTY, overlap=THROUGH_LOOPTY
    )
    if module._call_checks:
        checks = replace(ALSO_CALLED_FROM_C, symmetry=NOBODY)
    return _Build(
        target="wasm",
        checks=checks,
        compiler=_wasm_compiler(module),
        templates={
            name: (kind,) for name, kind in module.specialized_lowerings.items()
        },
        code=module.c_source,
    )


def _of_stages(pipeline: Any, checked: bool, who: str) -> Checks:
    """What ``who`` checks of the stages of a pipeline."""
    from loopty.pipeline.call_checks import passed_twice, reads_every_value

    if not checked:
        return Checks(arguments=who)
    return Checks(
        requires=who,
        assumes=who,
        arguments=who,
        values=who if reads_every_value(pipeline) else NOBODY,
        overlap=NOBODY if any(passed_twice(pipeline)) else who,
    )


def _pipeline_wasm(handle: Any) -> _Build:
    return replace(
        _wasm(handle.module),
        checks=_of_stages(handle._pipeline, handle.check_contract, THROUGH_LOOPTY),
        code=handle.c_source,
    )


def _pipeline(handle: Any) -> _Build:
    if handle.target == "wasm":
        made = _wasm_compiler(handle.wasm_module)
    else:
        built = handle.__dict__.get(_KEY)
        made = _compiler_here(getattr(built, "compiler", ""), handle.compile_flags)
    return _Build(
        target=handle.target,
        checks=_of_stages(handle.pipeline, handle.check_contract, EVERY_CALL),
        compiler=made,
        code=handle.c_source,
    )


def _pipeline_opencl(handle: Any) -> _Build:
    stages = list(handle.stage_compiled.values())
    built = _executed(_inner(stages[0]))
    once = frozenset(handle.checking_once_params)
    # Every stage is a compiled call of its own, which checks its arguments.
    return replace(
        built, checks=replace(CALLED_BY_LOOPTY, values=ONCE if once else EVERY_CALL)
    )


def _pipeline_cuda(driver: Any) -> _Build:
    # The driver stops where the sizes are others than those assumed.
    return _Build(
        target="cuda",
        checks=Checks(requires=EVERY_CALL, assumes=EVERY_CALL),
        compiler=_not_run("nvcc"),
        code=driver.cuda_source,
    )


#: How to read each kind of compiled object, by the name of its class. The classes
#: are not imported: one that was not loaded made no object.
_KINDS: Mapping[str, Callable[[Any], _Build]] = {
    "NativeCKernel": _native,
    "CachedLoopyCKernel": lambda handle: _cached(handle, True),
    "CachedLIRCKernel": lambda handle: _cached(handle, False),
    "Compiled": _executed,
    "CudaKernel": _cuda,
    "CCompiledOzakiFP64Gemm": _ozaki,
    "WasmModule": _wasm,
    "CompiledPipeline": _pipeline,
    "CompiledCPipeline": lambda handle: _pipeline(handle.compiled),
    "CompiledOpenCLPipeline": _pipeline_opencl,
    "CudaPipelineDriver": _pipeline_cuda,
    "WasmPipelineModule": _pipeline_wasm,
}


# }}}


# {{{ putting it together


def verdict_of(built: Any) -> Verdict:
    """What ``built`` assumes, trusts and has checked.

    ``built`` is what ``compile()``, ``compile_c()``, ``compiled()``,
    ``compile_wasm()`` or a pipeline's compile method returned, the result of
    ``build_library`` or ``build_binary``, or a kernel or a schedule that was not
    compiled. Nothing is built or run to answer, but facts that the build did not
    need may be decided now.
    """
    if isinstance(built, Verdict):
        return built
    if type(built).__name__ == "AOTBuildArtifact":
        if built.verdict is None:
            raise VerdictError(
                f"{built.name} was built with verdict=False, so it has no verdict"
            )
        return built.verdict
    kept = getattr(built, "__dict__", {}).get(_KEY)
    handle = _inner(built)
    if kept is None:
        kept = getattr(handle, "__dict__", {}).get(_KEY)
    reader = _KINDS.get(type(handle).__name__)
    if kept is None and reader is not None:
        raise VerdictError(
            f"this {type(handle).__name__} does not know the schedule it was compiled "
            "from. Ask the object that the compile method returned, or the schedule "
            "itself: verdict_of(schedule)"
        )
    if kept is not None and reader is None:
        kind = type(handle).__name__
        raise VerdictError(f"loopty writes no verdict for a {kind} yet")
    if kept is None:
        return _of_sources((built,), None, None)
    sources = kept.sources if isinstance(kept.sources, tuple) else kept.sources()
    assert reader is not None
    build = reader(handle)
    guarded = EVERY_CALL if _guards_symmetry(built) else NOBODY
    build.checks = replace(build.checks, symmetry=guarded)
    stages = getattr(sources[0], "__dict__", {}).get("_flat_stages")
    if stages is None:
        return _of_sources(sources, build, kept.waivers, name=_name_of(handle))
    # One entry for each schedule, however many stages run it.
    once = {id(each.stage.schedule): each.stage.schedule for each in stages}
    found = _of_sources(
        tuple(once.values()), build, kept.waivers, name=_name_of(handle)
    )
    found.content["kernels"].append(_between_stages(sources[0]))
    return found


def _between_stages(pipeline: Any) -> dict[str, Any]:
    """What a pipeline adds to its stages: their order and the memory they share."""
    said = {
        "id": "pipeline:memory",
        "text": "the stages run in order, and each finds in the memory they share "
        "what the stages before it left there",
    }
    return {
        "name": f"{pipeline.name} (between its stages)",
        "steps": [
            plain_text(each.stage.name or each.term.name)
            for each in pipeline._flat_stages
        ],
        "kernel_sha256": None, "schedule_sha256": None, "assumes": [],
        "not_proved": [{
            **said, "outcome": "undecided", "needed": True,
            "why": "loopty plans the memory, and no oracle is asked about the plan",
        }],
        "facts": [{**said, "tier": "undecided", "by": "", "under": []}],
        "templates": [], "calls": [],
    }


def _guards_symmetry(handle: Any) -> bool:
    """Whether a wrapper of ``handle`` checks the symmetry of its matrices."""
    while handle is not None:
        if type(handle).__name__ == "SymmetryGuardedCompiled":
            return True
        held = getattr(handle, "__dict__", {})
        handle = held.get("_inner", held.get("_compiled"))
    return False


def _name_of(handle: Any) -> str | None:
    for where in ("entry_name", "entrypoint_name"):
        name = getattr(type(handle), where, None) or handle.__dict__.get(where)
        if name is not None:
            return str(getattr(handle, where))
    if type(handle).__name__ == "WasmModule":
        names = list(handle.exports)
        return names[0] if len(names) == 1 else "loopty_kernels"
    return None


def _of_sources(
    sources: Sequence[Any],
    build: _Build | None,
    waivers: Mapping[str, str] | None,
    *,
    name: str | None = None,
    names: Sequence[str] | None = None,
    checks: Sequence[Checks] | None = None,
    labels: Sequence[Iterable[str]] | None = None,
    extra_calls: Iterable[dict[str, Any]] = (),
) -> Verdict:
    """The verdict of the kernels ``sources``, built as ``build`` says.

    ``waivers`` are those the build was made under, or ``None`` for those in force.
    """

    entries: list[dict[str, Any]] = []
    places: dict[str, str] = {}
    axioms: set[str] = set()
    lean: set[str] = set()
    taken: dict[str, int] = {}
    shared = () if build is None else tuple(build.templates.get("", ()))
    with _only_waivers(waivers):
        for position, source in enumerate(sources):
            given = None if names is None else names[position]
            entry, found = described(
                source,
                checks[position] if checks is not None
                else Checks() if build is None else build.checks,
                name=given,
            )
            own = shared if build is None else (
                *shared, *build.templates.get(entry["name"], ())
            )
            entry["templates"] = [{"name": each} for each in sorted(set(own))]
            told = (
                labels[position] if labels is not None
                else () if build is None else build.evidence
            )
            # A label of one step on the lower code is not one of the whole build.
            below = {
                step.evidence
                for step in getattr(Parts.of(source).low, "history", ())
            }
            _add_labels(entry, set(told) - below, axioms, lean)
            count = taken[entry["name"]] = taken.get(entry["name"], 0) + 1
            if count > 1:
                entry["name"] += f"#{count}"
            places.update(
                (f"{entry['name']}/{fact}", at) for fact, at in found.places.items()
            )
            axioms |= found.axioms
            lean |= found.lean
            entries.append(entry)
    target = build.target if build is not None else _target_of(sources)
    # A template that names no kernel here is said of the whole build.
    known = {entry["name"] for entry in entries} | {""}
    if build is not None:
        for other, kinds in build.templates.items():
            if other not in known and entries:
                entries[0]["templates"] += [{"name": kind} for kind in kinds]
    if extra := list(extra_calls):
        entries.append(_outside(extra))
    content = {
        "name": name or entries[0]["name"],
        "target": target,
        "kernels": entries,
        "tools": _tools(
            None if build is None else build.compiler,
            loopy=build is None or build.loopy,
            calls_math=target == "c" and any(
                call["kind"] == "math function"
                for entry in entries for call in entry["calls"]
            ),
            lean=sorted(lean),
        ),
        "lean_axioms": sorted(axioms),
    }
    outputs = {}
    if build is not None and build.code:
        outputs["source code"] = hashlib.sha256(build.code.encode()).hexdigest()
    return Verdict(content=content, places=places, outputs=outputs)


@contextlib.contextmanager
def _only_waivers(waivers: Mapping[str, str] | None) -> Iterator[None]:
    """Read the facts under ``waivers`` and no other, such as one made since."""
    from loopty.verify.decided import _WAIVERS

    token = _WAIVERS.set(_WAIVERS.get() if waivers is None else dict(waivers))
    try:
        yield
    finally:
        _WAIVERS.reset(token)


def _outside(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """An entry for C that was given to loopty and that nobody checked."""
    return {
        "name": "code from outside", "steps": [], "kernel_sha256": None,
        "schedule_sha256": None, "assumes": [], "not_proved": [], "facts": [],
        "templates": [], "calls": sorted(calls, key=lambda call: call["name"]),
    }


def _target_of(sources: Sequence[Any]) -> str:
    target = getattr(sources[0], "__dict__", {}).get("_target")
    return str(target) if target else "not compiled"


def _add_labels(
    entry: dict[str, Any], labels: Iterable[str], axioms: set[str], lean: set[str]
) -> None:
    """The facts a build established of its own code, by the labels it gives."""
    from loopty.schedule.certificate.certify import AXIOMS, LEAN_PROVED

    told = set(labels)
    if LEAN_PROVED in told:
        # The check refuses a proof that rests on any other axiom.
        axioms |= set(AXIOMS)
        lean.add(_lean_version())
        entry["facts"].append({
            "id": "code:steps-keep-memory",
            "text": "the certificate that the steps of the schedule compute what the "
            "kernel does, in exact arithmetic",
            "tier": "certified", "by": "lean", "under": [],
        })
    if "readback-checked" in told:
        entry["facts"].append({
            "id": "code:readback",
            "text": "the C, read back, computes what the schedule says",
            "tier": "decided", "by": "readback", "under": [],
        })
    if "fp_relaxed" in told:
        said = {
            "id": "code:subnormals",
            "text": "subnormal numbers are computed as numpy computes them",
        }
        entry["facts"].append({**said, "tier": "undecided", "by": "", "under": []})
        entry["not_proved"].append({
            **said, "outcome": "undecided", "needed": True,
            "why": "the schedule sets them to zero (with_ftz)",
        })
    for key in ("facts", "not_proved"):
        entry[key].sort(key=lambda each: each["id"])


def _given_code(entry: dict[str, Any], code: str) -> None:
    """Say that the C of a kernel was given, and not written from the kernel."""
    entry["calls"].append({
        "name": entry["name"], "kind": "given C function",
        "sha256": hashlib.sha256(code.encode()).hexdigest(),
    })
    if any(fact["id"] == "code:readback" for fact in entry["facts"]):
        return
    said = {
        "id": "code:given",
        "text": "the C that was given for the kernel computes what the kernel does",
    }
    entry["facts"].append({**said, "tier": "undecided", "by": "", "under": []})
    entry["not_proved"].append({
        **said, "outcome": "undecided", "needed": True,
        "why": "it came with the kernel (c_source_override) and was not written from "
        "it",
    })
    for key in ("facts", "not_proved"):
        entry[key].sort(key=lambda each: each["id"])


def of_library(
    specs: Sequence[Any],
    manifest: Any,
    looked_at: Collection[str] = (),
    main: str | None = None,
) -> Verdict:
    """The verdict of an ahead-of-time build, from its kernels and its manifest.

    ``looked_at`` names the kernels whose undecided accesses are checked by a call
    through loopty. ``main`` is the C that a program was given to start it.
    """
    from loopty.schedule.certificate.certify import LEAN_PROVED
    from loopty.schedule.schedule import _SKIP_LOOPY_BUILDABLE_CTX

    target = manifest.target
    called = target == "c" and manifest.kind == "library"
    checks, labels = [], []
    for evidence in manifest.kernels:
        if called:
            values = {
                each.name: THROUGH_LOOPTY
                for each in evidence.params
                if each.value_check_kind != "none"
            }
            seen = evidence.name in looked_at
            checks.append(replace(
                ALSO_CALLED_FROM_C, values=values, symmetry=NOBODY,
                accesses=THROUGH_LOOPTY if seen else NOBODY,
            ))
        else:
            checks.append(Checks())
        told = set(evidence.evidence_labels)
        labels.append(told & {LEAN_PROVED, "readback-checked", "fp_relaxed"})
    compiler = _compiler(
        manifest.compiler or "C compiler",
        manifest.compiler_version or "",
        (f"-O{manifest.opt_level}", *manifest.compile_flags)
        if target == "wasm" else manifest.compile_flags,
    )
    if target == "wasm" and not manifest.wasm_binary_compiled:
        compiler = _not_run("WebAssembly compiler")
    built = {module.name: module for module in manifest.external_modules}
    outside = [
        {
            "name": each.name, "kind": "foreign function",
            "library": each.module_name, "sha256": each.c_source_sha256,
            "flags": [
                plain_flag(flag)
                for flag in (
                    *built[each.module_name].extra_cflags,
                    *built[each.module_name].link_libs,
                )
            ],
        }
        for each in manifest.external_functions
    ]
    if main is not None:
        outside.append({
            "name": "main", "kind": "given C program",
            "sha256": hashlib.sha256(main.encode()).hexdigest(),
        })
    token = _SKIP_LOOPY_BUILDABLE_CTX.set(True)
    try:
        found = _of_sources(
            [spec.source for spec in specs],
            _Build(
                target=target, checks=Checks(), compiler=compiler, loopy=False
            ),
            None,
            name=manifest.name,
            names=[evidence.name for evidence in manifest.kernels],
            checks=checks,
            labels=labels,
            extra_calls=outside,
        )
    finally:
        _SKIP_LOOPY_BUILDABLE_CTX.reset(token)
    for spec, entry in zip(specs, found.content["kernels"], strict=False):
        if spec.c_source_override is not None:
            _given_code(entry, spec.c_source_override)
    return replace(found, outputs=dict(manifest.artifacts))


def write_beside(
    make: Callable[[], Verdict],
    folder: str | Path,
    name: str,
    files: Iterable[Path] = (),
) -> tuple[Verdict | None, Path | None]:
    """Write the verdict of files that were just written to ``folder``.

    ``files`` are those it is about, whose digests it then holds. A build does not
    fail because its verdict could not be made. It warns, and takes away the verdict
    of an earlier build, which would speak of other files.
    """
    path = Path(folder) / f"{name}{SUFFIX}"
    try:
        found = make()
        digests = {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files
        }
        found = replace(found, outputs={**found.outputs, **digests})
        return found, found.save(folder, name=name)
    except Exception as exc:  # noqa: BLE001 - said in the warning
        path.unlink(missing_ok=True)
        warnings.warn(
            VerdictNotWritten(
                f"{name} was built, and its verdict was not written: "
                f"{type(exc).__name__}: {exc}"
            ),
            stacklevel=3,
        )
        return None, None


# }}}
