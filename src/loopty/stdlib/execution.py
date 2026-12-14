"""A synchronous NumPy and C interpreter for finite execution plans."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from loopty.effects import Event
from loopty.execution import ExecutionPlan
from loopty.flow import statement_accesses
from loopty.launches import LaunchPlan
from loopty.schedule import Schedule


def call_event(name: str, agent: str, call: Schedule | LaunchPlan) -> Event:
    """Summarize a call at whole-argument granularity, ignoring private storage."""
    term = (call._checked_schedule() if isinstance(call, LaunchPlan) else call).term
    params = dict(term.params)
    reads, writes = set(), set()
    for stmt in term.stmts:
        for array, _, kind, _, _ in statement_accesses(stmt, term):
            if array in params:
                if kind != "write":
                    reads.add(array)
                if kind != "read":
                    writes.add(array)
    # Contracts and size inference can inspect otherwise unused arguments.
    reads.update(params.keys() - writes)
    return Event(name, agent, reads=tuple(sorted(reads)), writes=tuple(sorted(writes)))


def host(calls: Mapping[str, Schedule | LaunchPlan | Callable]):
    """Build a serial adapter. Callbacks must finish all declared work on return."""
    bindings = dict(calls)

    def compile_plan(plan: ExecutionPlan):
        plan.check().require()
        if bindings.keys() != {e.name for e in plan.events}:
            raise ValueError("bind exactly one call per event")
        steps = []
        resources = set()
        for event in plan.events:
            if event.asynchronous:
                raise ValueError("host calls must be synchronous")
            call = bindings[event.name]
            if isinstance(call, Schedule | LaunchPlan):
                schedule = (
                    call._checked_schedule() if isinstance(call, LaunchPlan) else call
                )
                if schedule.target != "c":
                    raise ValueError("host requires a C schedule")
                actual = call_event(event.name, event.agent, schedule)
                if set(actual.reads) != set(event.reads) or set(actual.writes) != set(
                    event.writes
                ):
                    raise ValueError(f"{event.name} effects differ from the schedule")
                call = call.compiled()
            if not callable(call):
                raise TypeError(f"{event.name} needs a callable implementation")
            names = tuple(dict.fromkeys(event.reads + event.writes))
            resources.update(names)
            steps.append((call, names))

        def run(**arrays):
            if resources != arrays.keys():
                raise ValueError("supply exactly the declared resources")
            seen = []
            for name, value in arrays.items():
                if not isinstance(value, np.ndarray):
                    raise TypeError(f"{name} must be a NumPy array")
                if any(np.may_share_memory(value, other) for other in seen):
                    raise ValueError(f"{name} may alias another resource")
                seen.append(value)
            for call, names in steps:
                call(**{name: arrays[name] for name in names})

        return run

    return compile_plan


def sequence(*calls):
    """Bind a fixed series of prepared C calls for one native dispatch.

    Each prepare() has already run its kernel once. Building the sequence
    does no additional computation. Calling it repeats the series in order
    and returns the final call's output mapping. Each array object is
    checked once before the first write. Never resize or change permissions
    while a sequence is running.

    Only simple direct host calls with dense FP64 array arguments and
    inferred integer sizes are supported. Runtime safety checks, temporary
    heaps and data-dependent contracts must stay on the ordinary path.
    """
    import ctypes as ct

    from loopty.compiled import Prepared, _check_buffers, _Direct
    from loopty.lower import _process_compiler

    if not calls or any(not isinstance(c, Prepared) for c in calls):
        raise TypeError("supply one or more prepared host calls")
    guards = {}
    functions, values, body = [], [], []
    for i, call in enumerate(calls):
        bind = call._bound
        if not (call._plain and call._layout_only and isinstance(bind, _Direct)):
            raise ValueError(f"{call!r} needs a direct, layout-only host binding")
        for guard in bind.buffers:
            key = id(guard[0])
            if guards.setdefault(key, guard)[1:] != guard[1:]:
                raise ValueError("incompatible prepared layouts, prepare again")
        signature, args = _parameters(bind, len(values))
        # Cast back to the exact C function type before calling. Neither
        # function addresses nor user identifiers enter the compiled source.
        body.append(f"    ((void (*)({signature}))fn[{i}])({args});")
        functions.append(bind.fn)
        values.extend(bind.pointers)

    source = f"""#include <stddef.h>
#include <stdint.h>
typedef void (*kernel)(void);
void loopty_sequence(size_t count, kernel const *fn, void *const *v)
{{
  for (size_t iteration = 0; iteration < count; ++iteration) {{
{"\n".join(body)}
  }}
}}
"""
    lib = _process_compiler().build("loopty_sequence", source)
    run = lib.loopty_sequence
    indirect = ct.CFUNCTYPE(None)
    run.argtypes = (ct.c_size_t, ct.POINTER(indirect), ct.POINTER(ct.c_void_p))
    run.restype = None
    entries = (indirect * len(functions))(*(ct.cast(f, indirect) for f in functions))
    cells = (ct.c_void_p * len(values))(
        *(
            ct.addressof(v)
            if isinstance(v, (ct.c_int32, ct.c_int64))
            else ct.cast(v, ct.c_void_p)
            for v in values
        )
    )
    buffers = tuple(guards.values())

    def invoke(*, repeat=1):
        if (
            type(repeat) is not int
            or repeat <= 0
            or ct.c_size_t(repeat).value != repeat
        ):
            raise ValueError("repeat must be a positive integer fitting size_t")
        _check_buffers(buffers)
        run(repeat, entries, cells)
        # Keep all pointer owners (including size scalar objects) alive.
        return calls[-1].results

    return invoke


def _parameters(binding, start):
    """Accept only known generated C signatures that agree with ctypes."""
    import ctypes as ct
    import re

    fn = binding.fn
    decl = re.findall(
        rf"^void {re.escape(fn.__name__)}\(([^()]*)\)\s*\{{",
        binding.source,
        re.MULTILINE,
    )
    unknown = "sequence supports direct FP64 arrays and integer sizes only"
    if len(decl) != 1 or len(decl[0].split(",")) != len(fn.argtypes):
        raise ValueError(unknown)
    types, args = [], []
    for j, (param, kind) in enumerate(
        zip(decl[0].split(","), fn.argtypes, strict=True)
    ):
        access = f"v[{start + j}]"
        parts = param.strip().rsplit(None, 1)
        if len(parts) != 2 or not parts[1].isidentifier():
            raise ValueError(unknown)
        prefix = parts[0]
        if prefix in ("int32_t const", "int64_t const"):
            scalar = prefix.split()[0]
            expected = ct.c_int32 if scalar == "int32_t" else ct.c_int64
            if kind is not expected:
                raise ValueError(unknown)
            types.append(scalar)
            args.append(f"*({scalar} const *){access}")
        elif prefix in ("double *__restrict__", "double const *__restrict__"):
            if kind is not ct.POINTER(ct.c_double):
                raise ValueError(unknown)
            types.append(prefix.removesuffix("__restrict__"))
            args.append(access)
        else:
            raise ValueError(unknown)
    return ", ".join(types), ", ".join(args)
