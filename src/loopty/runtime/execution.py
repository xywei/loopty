"""A synchronous NumPy and C interpreter for finite execution plans."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from loopty.backends.protocol import get_target_caps
from loopty.ir.flow import statement_accesses
from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan
from loopty.pipeline.launches import LaunchPlan
from loopty.runtime._common import is_dense_arr
from loopty.schedule import Schedule


def _schedule_of(call: Schedule | LaunchPlan) -> Schedule:
    return call._checked_schedule() if isinstance(call, LaunchPlan) else call


def call_event(name: str, agent: str, call: Schedule | LaunchPlan) -> Event:
    """Summarize a call at whole-argument granularity, ignoring private storage."""
    term = _schedule_of(call).term
    params = dict(term.params)
    reads, writes = set(), set()
    for stmt in term.stmts:
        for array, _, kind, _, _ in statement_accesses(stmt, term):
            if array in params:
                if kind != "write":
                    reads.add(array)
                if kind != "read":
                    writes.add(array)
    reads.update(params.keys() - writes)
    return Event(name, agent, reads=tuple(sorted(reads)), writes=tuple(sorted(writes)))


def host(calls: Mapping[str, Schedule | LaunchPlan | Callable]):
    """Build a serial adapter. Callbacks must finish all declared work on return."""
    bindings = dict(calls)

    def compile_plan(plan: ExecutionPlan):
        plan.check().require()
        if bindings.keys() != {e.name for e in plan.events}:
            raise ValueError("bind exactly one call per event")
        steps, resources = [], set()
        for event in plan.events:
            if event.asynchronous:
                raise ValueError("host calls must be synchronous")
            call = bindings[event.name]
            if isinstance(call, Schedule | LaunchPlan):
                schedule = _schedule_of(call)
                if not get_target_caps(schedule.target).host_callable:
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
    """Bind a fixed series of prepared C calls for one native dispatch."""
    import ctypes as ct

    from loopty.backends.compiled import Prepared, check_buffers
    from loopty.backends.lower import process_compiler

    if not calls or any(not isinstance(c, Prepared) for c in calls):
        raise TypeError("supply one or more prepared host calls")
    guards, functions, values, body = {}, [], [], []
    for i, call in enumerate(calls):
        bind = call.direct_binding
        if bind is None:
            raise ValueError(f"{call!r} needs a direct, layout-only host binding")
        for guard in bind.buffers:
            if guards.setdefault(id(guard[0]), guard)[1:] != guard[1:]:
                raise ValueError("incompatible prepared layouts, prepare again")
        signature, args = _parameters(bind, len(values))
        body.append(f"    ((void (*)({signature}))fn[{i}])({args});")
        functions.append(bind.fn)
        values.extend(bind.pointers)

    source = (
        "#include <stddef.h>\n#include <stdint.h>\n"
        "typedef void (*kernel)(void);\n"
        "void loopty_sequence(size_t count, kernel const *fn, void *const *v)\n{\n"
        "  for (size_t iteration = 0; iteration < count; ++iteration) {\n"
        + "\n".join(body)
        + "\n  }\n}\n"
    )
    run = process_compiler().build("loopty_sequence", source).loopty_sequence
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
        check_buffers(buffers)
        run(repeat, entries, cells)
        return calls[-1].results

    return invoke


def _parameters(binding, start):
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
        access, parts = f"v[{start + j}]", param.strip().rsplit(None, 1)
        if len(parts) != 2 or not parts[1].isidentifier():
            raise ValueError(unknown)
        prefix = parts[0]
        if prefix in ("int32_t const", "int64_t const"):
            scalar = prefix.split()[0]
            if kind is not (ct.c_int32 if scalar == "int32_t" else ct.c_int64):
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


def evaluate(computation, /, **inputs) -> np.ndarray:
    """Run a kernel or C schedule with one fresh dense, write-only output."""
    from lanky.terms import evaluate as extent
    from lanky.terms import free_variables

    from loopty.ir.contract import resolve_sizes

    s = computation if isinstance(computation, Schedule) else Schedule(computation)
    if "workers" in inputs and "workers" not in dict(s.term.params):
        from loopty.schedule.recipes.distributed import _evaluate

        return _evaluate(computation, inputs.pop("workers"), inputs)
    if not get_target_caps(s.target).host_callable:
        raise ValueError("evaluate needs a C schedule")
    effects = call_event("evaluate", "host", s)
    if len(effects.writes) != 1 or effects.writes[0] in effects.reads:
        raise ValueError("evaluate needs one write-only output, use compiled()")
    (output,) = effects.writes
    types = dict(s.term.params)
    expected = types.keys() - {output}
    if inputs.keys() != expected:
        raise TypeError(
            f"expected inputs {sorted(expected)}, {output} is allocated automatically"
        )
    typ = types[output]
    if not is_dense_arr(typ):
        raise ValueError(f"{output} needs an explicit layout, use compiled()")
    sizes, shape = resolve_sizes(types, inputs), []
    for axis in typ.axes:
        if free_variables(axis) - sizes.keys():
            raise ValueError(f"cannot infer the shape of {output}, use compiled()")
        n = extent(axis, sizes)
        if not isinstance(n, int | np.integer) or n < 0:
            raise ValueError(f"invalid extent {n} for {output}")
        shape.append(int(n))
    call = s.compiled()
    result = np.zeros(shape, dtype=call.dtypes[output])
    call(**inputs, **{output: result})
    return result
