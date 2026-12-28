"""A kernel, its inputs and a main program in one file that needs no loopty.

:mod:`loopty.backends.cross_check` runs each compiler and device on such a file, in a
process of its own. So a compiler that makes a crashing or endless program cannot
take Python with it, a build with other flags is one more command, and what shows a
fault is already the file to paste into a report.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from loopty.backends import known_faults

__all__ = [
    "CTool",
    "Call",
    "NotCovered",
    "OpenCLTool",
    "Program",
    "Ran",
    "WasmTool",
    "opencl_program",
    "program_for",
]


class NotCovered(ValueError):
    """No such file can be written for this kernel, with the reason."""


# {{{ the text

_C_TYPES = {
    "float32": "float", "float64": "double",
    "complex64": "float _Complex", "complex128": "double _Complex",
    "int8": "signed char", "int16": "short", "int32": "int", "int64": "long long",
    "uint8": "unsigned char", "uint16": "unsigned short", "uint32": "unsigned",
    "uint64": "unsigned long long", "bool": "_Bool",
}


@dataclass(frozen=True)
class Call:
    """The values of one call, in the order of the kernel's parameters."""

    names: tuple[str, ...]
    values: tuple[Any, ...]

    def __getitem__(self, name: str) -> Any:
        return self.values[self.names.index(name)]


def _number(value: Any) -> str:
    """A literal with exactly this value, in C and in Python."""
    if isinstance(value, bool | np.bool_):
        return str(int(value))
    if isinstance(value, int | np.integer):
        # the smallest number of C has no literal of its own
        text = str(int(value))
        return "(-9223372036854775807 - 1)" if text == str(-(2**63)) else text
    if isinstance(value, complex | np.complexfloating):
        return f"{_number(value.real)} + {_number(value.imag)}i"
    number = float(value)
    if not np.isfinite(number):
        raise NotCovered("an input is infinite or not a number")
    if number == int(number) and abs(number) < 1e15:
        return str(int(number)) if number or not np.signbit(number) else "-0.0"
    return repr(number)


def _list(array: np.ndarray, indent: int) -> str:
    """The numbers of ``array`` in braces, in lines of at most 80 characters."""
    numbers = [_number(value) for value in array.reshape(-1)] or ["0"]
    if not np.any(array) and not np.any(np.signbit(np.real(array))):
        return "{0}"
    lines, line = [], "{"
    for at, number in enumerate(numbers):
        piece = number + ("}" if at == len(numbers) - 1 else ", ")
        if len(line) + len(piece) > 80 - indent:
            lines.append(line.rstrip())
            line = ""
        line += piece
    return ("\n" + " " * indent).join([*lines, line])


@dataclass(frozen=True)
class Program:
    """Loopty's code for one target, and the calls to make."""

    #: ``"c"``, ``"wasm"`` or ``"opencl"``.
    target: str
    #: The name of the function in ``code``.
    entry: str
    code: str
    calls: tuple[Call, ...]
    outputs: tuple[str, ...]
    #: The Python function that loopy wrote to launch the kernels of ``code``.
    host: str = field(default="", repr=False)

    def _free(self, wanted: str) -> str:
        """``wanted``, or a name like it that no array and no function has."""
        taken = {*self.calls[0].names, self.entry}
        while wanted in taken or re.search(rf"\b{wanted}\b", self.code):
            wanted += "_"
        return wanted

    def _c_call(self, call: Call) -> list[str]:
        """The arrays and the call. The compiler cannot see through the pointer."""
        lines, given = [], []
        function = self._free("kernel")
        for name, value in zip(call.names, call.values, strict=True):
            if not isinstance(value, np.ndarray):
                given.append(_number(value))
                continue
            kind = _C_TYPES[value.dtype.name]
            head = f"static {kind} {name}[{max(1, value.size)}] = "
            lines.append(f"{head}{_list(value, 4)};")
            given.append(f"(void *){name}")
        lines += [
            f"__typeof__({self.entry}) *volatile {function} = {self.entry};",
            f"{function}({', '.join(given)});",
        ]
        return lines

    def text(self) -> str:
        """The file that makes every call and prints every number of the outputs."""
        if self.target == "opencl":
            return self._python(range(len(self.calls)))
        count = sum(
            call[name].size * (1 + (call[name].dtype.kind == "c"))
            for call in self.calls
            for name in self.outputs
        )
        if self.target == "wasm":
            put = f"""\
static long long loopty_kept[{max(1, count)}];
static int loopty_count;
static void loopty_put(double x)
{{
  union {{ double x; long long bits; }} one = {{x}};
  loopty_kept[loopty_count++] = one.bits;
}}
static void loopty_put_whole(long long x) {{ loopty_kept[loopty_count++] = x; }}
"""
        else:
            put = """\
int printf(const char *, ...);
static void loopty_put(double x) { printf("%a\\n", x); }
static void loopty_put_whole(long long x) { printf("%lld\\n", x); }
"""
        out = [self.code.rstrip(), "", put]
        for at, call in enumerate(self.calls):
            lines = self._c_call(call)
            position = self._free("at")
            for name in self.outputs:
                array = call[name]
                cell = f"{name}[{position}]"
                kind = array.dtype.kind
                puts = {
                    "f": f"loopty_put({cell});",
                    "c": f"{{ loopty_put(__real__ {cell}); "
                    f"loopty_put(__imag__ {cell}); }}",
                }.get(kind, f"loopty_put_whole({cell});")
                lines.append(
                    f"for (int {position} = 0; {position} < {array.size}; "
                    f"++{position}) {puts}"
                )
            body = "\n  ".join(lines)
            out.append(f"static void loopty_call_{at}(void)\n{{\n  {body}\n}}\n")
        calls = "\n  ".join(f"loopty_call_{at}();" for at in range(len(self.calls)))
        if self.target == "wasm":
            out.append(f"""\
__attribute__((export_name("loopty_bits"))) long long loopty_bits(int i)
{{
  if (i == 0) {{
  loopty_count = 0;
  {calls}
  }}
  return loopty_kept[i];
}}
""")
        else:
            out.append(f"int main(void)\n{{\n  {calls}\n  return 0;\n}}\n")
        return "\n".join(out)

    def example(
        self, at: int, cell: tuple[str, int], right: str, header: Sequence[str]
    ) -> str:
        """The file for a report: one call, and the cell that comes out wrong.

        ``cell`` is an array and a position in its memory.
        """
        name, position = cell
        if self.target == "opencl":
            comment = "\n".join(f"# {line}".rstrip() for line in header)
            return comment + "\n" + self._python([at], (name, position, right))
        call = self.calls[at]
        body = "\n  ".join(self._c_call(call))
        value = f"{name}[{position}]"
        if call[name].dtype.kind == "c":
            part, right = right.split(" ")
            value = f"__{part}__ {value}"
        whole = call[name].dtype.kind in "iub"
        shown = ("%lld", "(long long)") if whole else ("%.17g", "(double)")
        said = "\n".join(f"   {line}".rstrip() for line in header).lstrip()
        comment = f"/* {said.replace('*/', '* /')} */"
        if self.target == "wasm":
            tail = f"""\
__attribute__((export_name("check"))) double check(void)
{{
  {body}
  return {value}; /* {right} */
}}
"""
        else:
            said = f"{name}[{position}] is {shown[0]} and has to be {right}\\n"
            tail = f"""\
int printf(const char *, ...);

int main(void)
{{
  {body}
  printf("{said}", {shown[1]}{value});
  return 0;
}}
"""
        return f"{comment}\n{self.code.rstrip()}\n\n{tail}"

    def _python(
        self, calls: Sequence[int], cell: tuple[str, int, str] | None = None
    ) -> str:
        """A script with the OpenCL code, and loopy's own function to launch it."""

        def array(value: np.ndarray) -> str:
            flat = value.reshape(-1)
            if value.size == 0 or not np.any(value):
                return f"np.zeros({max(1, value.size)}, np.{value.dtype.name})"
            return f"np.array({flat.tolist()}, np.{value.dtype.name})"

        def given(call: Call) -> str:
            lines = [
                f"    {name!r}: "
                + (array(value) if isinstance(value, np.ndarray) else repr(value))
                + ","
                for name, value in zip(call.names, call.values, strict=True)
            ]
            return "\n".join(["{", *lines, "}"])

        code = self.code.replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
        out = [_SCRIPT_HEAD.replace("SOURCE_TEXT", code), self.host.strip(), "", ""]
        out.append(_SCRIPT_RUN.replace("ENTRY", self.entry))
        if cell is not None:
            name, position, right = cell
            out.append(f"done = run({given(self.calls[calls[0]])})")
            out.append(
                f'print("{name}[{position}] is", done[{name!r}][{position}], '
                f'"and has to be {right}")'
            )
            return "\n".join(out) + "\n"
        out.append("import json")
        for at in calls:
            out.append(f"done = run({given(self.calls[at])})")
            out.append(
                'print("loopty", json.dumps([done[name].tobytes().hex() '
                f"for name in {list(self.outputs)!r}]), flush=True)"
            )
        return "\n".join(out) + "\n"

    def read(self, numbers: Sequence[Any]) -> tuple[dict[str, np.ndarray], ...]:
        """The outputs of each call, from what the C program printed."""
        left = iter(numbers)
        out = []
        for call in self.calls:
            done = {}
            for name in self.outputs:
                like = call[name]
                if like.dtype.kind == "c":
                    parts = [next(left) for _ in range(2 * like.size)]
                    flat = np.array(parts[::2]) + 1j * np.array(parts[1::2])
                else:
                    flat = np.array([next(left) for _ in range(like.size)])
                done[name] = flat.astype(like.dtype).reshape(like.shape)
            out.append(done)
        return tuple(out)


_SCRIPT_HEAD = '''\
import os
import sys

os.environ["PYOPENCL_NO_CACHE"] = "1"
os.environ["POCL_KERNEL_CACHE"] = "0"
import numpy as np
import pyopencl as cl
import pyopencl.array

_lpy_np, _lpy_cl, _lpy_cl_array = np, cl, cl.array

SOURCE = """
SOURCE_TEXT
"""

'''

_SCRIPT_RUN = '''\
platform, device = (int(word) for word in (sys.argv[1:3] or "00"))
context = cl.Context([cl.get_platforms()[platform].get_devices()[device]])
queue = cl.CommandQueue(context)
program = cl.Program(context, SOURCE).build(sys.argv[3:])


def run(given):
    mode = cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR
    arrays = {k: v for k, v in given.items() if isinstance(v, np.ndarray)}
    buffers = {k: cl.Buffer(context, mode, hostbuf=v) for k, v in arrays.items()}

    def allocate(size):
        return cl.Buffer(context, cl.mem_flags.READ_WRITE, max(1, size))

    _lpy_host_ENTRY(program, queue, **{**given, **buffers}, allocator=allocate)
    for name, buffer in buffers.items():
        cl.enqueue_copy(queue, arrays[name], buffer)
    return arrays


'''


# }}}


# {{{ from a schedule


def _in_c_order(arg: Any, value: np.ndarray, sizes: Mapping[str, int]) -> bool:
    """Whether the code reads ``arg`` in the order numpy keeps ``value``."""
    from loopty.ir.expr import eval_expr

    if arg.shape is None or not arg.dim_tags or value.size == 0:
        return True
    step = 1
    shape = [int(eval_expr(extent, dict(sizes))) for extent in arg.shape]
    for tag, extent in reversed(list(zip(arg.dim_tags, shape, strict=True))):
        stride = getattr(tag, "stride", None)
        if stride is None:  # the lanes of a vector lie side by side
            step *= extent
            continue
        if extent > 1 and int(eval_expr(stride, dict(sizes))) != step:
            return False
        step *= extent
    return True


def _call(
    term: Any, kernel: Any, lowering: Any, supplied: Mapping[str, Any]
) -> Call:
    """What the compiled function gets for the arguments of the kernel."""
    import loopy as lp
    from pymbolic import evaluate

    from loopty.backends.executor import _call_arguments, _declared_layouts
    from loopty.backends.widths import argument_dtype
    from loopty.ir.contract import resolve_sizes

    layouts = _declared_layouts(term, lowering, supplied)
    call = _call_arguments(term, lowering, (), dict(supplied), layouts)
    sizes = dict(resolve_sizes(dict(term.params), supplied))
    sizes.update({k: int(v) for k, v in supplied.items() if k in term.sizes})
    for name, value in call.items():
        if isinstance(value, int | np.integer):
            sizes[name] = int(value)
    names, values = [], []
    for arg in kernel.default_entrypoint.args:
        dtype = arg.dtype.numpy_dtype
        if not isinstance(arg, lp.ArrayArg):
            dtype = argument_dtype(arg, kernel.default_entrypoint)
        if dtype.name not in _C_TYPES:
            raise NotCovered(f"{arg.name} holds {dtype}, which this check cannot print")
        names.append(arg.name)
        if not isinstance(arg, lp.ArrayArg):
            value = call.get(arg.name, sizes.get(arg.name))
            if value is None:
                raise NotCovered(f"no argument gives {arg.name}")
            values.append(np.asarray(value).astype(dtype).item())
            continue
        if arg.name in call:
            array = np.ascontiguousarray(call[arg.name]).astype(dtype)
        else:
            shape = tuple(int(evaluate(each, sizes)) for each in arg.shape or ())
            array = np.zeros(shape, dtype)
        if array.ndim == len(arg.shape or ()) and not _in_c_order(arg, array, sizes):
            raise NotCovered(f"the schedule keeps {arg.name} in an order of its own")
        values.append(array)
    return Call(tuple(names), tuple(values))


@dataclass(frozen=True)
class Stage:
    """A schedule for one target, as loopty lowered it."""

    schedule: Any
    term: Any
    kernel: Any
    lowering: Any

    @classmethod
    def of(cls, schedule: Any, target: str) -> Stage:
        from loopty.backends.wasm import _resolve_stage_for_target
        from loopty.verify.isl_reading import declining

        with declining():
            if schedule.target != target:
                schedule = schedule.retarget(target)
            term, kernel, lowering = _resolve_stage_for_target(schedule, target)
        return cls(schedule, term, kernel, lowering)

    def left(
        self, supplied: Mapping[str, Any], outputs: Mapping[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """The kernel's arrays after a run that left ``outputs``."""
        from loopty.backends.executor import LoopyExecutor, _copy, _declared_layouts

        after = {name: _copy(value) for name, value in supplied.items()}
        done = {k: v for k, v in outputs.items() if k not in self.lowering.checks}
        layouts = _declared_layouts(self.term, self.lowering, after)
        LoopyExecutor._write_back(after, done, self.lowering.storage, layouts)
        return {name: buffer_of(after[name]) for name in done if name in after}


def buffer_of(value: Any) -> np.ndarray:
    if getattr(value, "domain", None) is not None:
        return value.cells()
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


def program_for(
    stage: Stage,
    cases: Sequence[Mapping[str, Any]],
    *,
    relaxed_simd: bool = False,
    fast_math: bool = False,
) -> Program:
    """The C or WebAssembly file of a schedule, which makes one call for each case."""
    from loopty.backends import wasm
    from loopty.verify.isl_reading import declining

    kernel = stage.kernel
    with declining():
        calls = tuple(_call(stage.term, kernel, stage.lowering, each) for each in cases)
        entry = str(kernel.default_entrypoint.name)
        target = stage.schedule.target
        if target == "wasm":
            code, *_ = wasm._generate_bundle_c(
                [(entry, stage.schedule)],
                relaxed_simd=relaxed_simd,
                fast_math=fast_math,
            )
        else:
            code = wasm._cached_loopy_device_code(kernel, stage.lowering)
    return Program(target, entry, code, calls, tuple(stage.lowering.outputs))


def opencl_program(stage: Stage, cases: Sequence[Mapping[str, Any]]) -> Program:
    """The Python file of a schedule for OpenCL."""
    import loopy as lp

    from loopty.verify.isl_reading import declining

    with declining():
        made = lp.generate_code_v2(stage.kernel)
        calls = tuple(
            _call(stage.term, stage.kernel, stage.lowering, each) for each in cases
        )
    return Program(
        "opencl",
        str(stage.kernel.default_entrypoint.name),
        made.device_code(),
        calls,
        tuple(stage.lowering.outputs),
        host=made.host_code(),
    )


# }}}


# {{{ running it


@dataclass(frozen=True)
class Ran:
    """How a run ended: a state of :class:`~loopty.backends.known_faults.Outcome`."""

    #: ``"done"``, ``"crashed"``, ``"timed out"``, ``"not run"`` or ``"not built"``.
    state: str
    outputs: tuple[dict[str, np.ndarray], ...] = ()
    #: The first line of an error.
    said: str = ""


#: Seconds for one build and one run of such a file.
BUILD_LIMIT = 60.0
RUN_LIMIT = 20.0


def _first_error(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    errors = [line for line in lines if "error" in line.lower()]
    said = (errors or lines or [""])[0]
    return re.sub(r"^\S*/", "", said)[:200]


@dataclass(frozen=True)
class CTool:
    """A C compiler."""

    name: str
    kind: str
    path: str
    #: Seconds for one run, where not :data:`RUN_LIMIT`.
    limit: float = 0.0
    target = "c"

    def run(self, program: Program, flags: Sequence[str]) -> Ran:
        with tempfile.TemporaryDirectory(prefix="loopty_cross_check_") as folder:
            source, built = Path(folder) / "kernel.c", Path(folder) / "kernel"
            source.write_text(program.text(), encoding="utf-8")
            command = [self.path, *flags, str(source), "-o", str(built), "-lm"]
            try:
                made = known_faults.limited_run(command, timeout=BUILD_LIMIT)
            except subprocess.TimeoutExpired:
                return Ran("not built", said=f"no end after {BUILD_LIMIT:g} s")
            if made.returncode != 0:
                return Ran("not built", said=_first_error(made.stderr))
            try:
                done = known_faults.limited_run(
                    [str(built)], timeout=self.limit or RUN_LIMIT
                )
            except subprocess.TimeoutExpired:
                return Ran("timed out")
            except OSError as exc:
                return Ran("not run", said=str(exc.strerror))
        if done.returncode in (-signal.SIGTERM, -9):
            return Ran("not run", said="something stopped it from outside")
        if done.returncode == known_faults.NOT_STARTED:
            return Ran("not run", said=_first_error(done.stderr))
        if done.returncode != 0:
            return Ran("crashed", said=_first_error(done.stderr))
        numbers = [
            float.fromhex(line) if "x" in line or "n" in line else int(line)
            for line in done.stdout.split()
        ]
        return Ran("done", program.read(numbers))


@dataclass(frozen=True)
class WasmTool:
    """A WebAssembly toolchain. ``-mrelaxed-simd`` is one of its flags here."""

    name: str
    kind: str
    toolchain: Any
    target = "wasm"

    def run(self, program: Program, flags: Sequence[str]) -> Ran:
        from loopty.backends import wasm

        def limited(command: Sequence[str], **_: Any) -> Any:
            return known_faults.limited_run(command, timeout=2 * BUILD_LIMIT)

        level = next((int(f[2]) for f in flags if re.fullmatch(r"-O\d", f)), 3)
        own = ("-mrelaxed-simd", "-ffast-math")
        try:
            module, _ = wasm._compile_c_to_wasm(
                program.text(),
                relaxed_simd="-mrelaxed-simd" in flags,
                fast_math="-ffast-math" in flags,
                opt_level=level,
                toolchain=self.toolchain,
                check_flags=[
                    f for f in flags if f not in own and not re.fullmatch(r"-O\d", f)
                ],
                run=limited,
            )
        except subprocess.TimeoutExpired:
            return Ran("not built", said=f"no end after {2 * BUILD_LIMIT:g} s")
        except RuntimeError as exc:
            lines = str(exc).partition("--- C source ---")[0]
            return Ran("not built", said=_first_error(lines))
        dtypes = [
            np.dtype(np.float64 if call[name].dtype.kind in "fc" else np.int64)
            for call in program.calls
            for name in program.outputs
            for _ in range(call[name].size * (1 + (call[name].dtype.kind == "c")))
        ]
        state, bits = wasm.run_export(module, "loopty_bits", len(dtypes))
        if state != "done":
            return Ran(state, said="nothing here runs such a module" * (
                state == "not run"
            ))
        numbers = [
            np.int64(one).view(dtype).item()
            for one, dtype in zip(bits, dtypes, strict=True)
        ]
        return Ran("done", program.read(numbers))


@dataclass(frozen=True)
class OpenCLTool:
    """An OpenCL device."""

    device: known_faults.OpenCLDevice
    target = "opencl"

    @property
    def name(self) -> str:
        return self.device.title

    @property
    def kind(self) -> str:
        return self.device.kind

    def run(self, program: Program, flags: Sequence[str]) -> Ran:
        with (
            tempfile.TemporaryDirectory(prefix="loopty_cross_check_") as folder,
            tempfile.TemporaryFile("w+") as output,
        ):
            script = Path(folder) / "kernel_check.py"
            script.write_text(program.text(), encoding="utf-8")
            where = [str(self.device.platform), str(self.device.index)]
            command = [sys.executable, "-P", "-W", "ignore", str(script), *where]
            try:
                done = known_faults.limited_run(
                    [*command, *flags],
                    timeout=known_faults.DEVICE_LIMIT,
                    stdout=output,
                )
            except subprocess.TimeoutExpired:
                return Ran("timed out")
            output.seek(0)
            lines = output.read().splitlines()
        if done.returncode == 1:
            # Python's own error: the program did not build, or it was not launched
            said = done.stderr.strip().splitlines()
            return Ran("not built", said=_first_error(said[-1] if said else ""))
        if done.returncode in (-signal.SIGTERM, -9):
            return Ran("not run", said="something stopped it from outside")
        ours = "loopty "
        answers = [json.loads(x[len(ours) :]) for x in lines if x.startswith(ours)]
        # a driver may crash at exit, after it did its work
        if len(answers) != len(program.calls):
            return Ran("crashed")
        outputs = tuple(
            {
                name: np.frombuffer(bytes.fromhex(text), call[name].dtype)[
                    : call[name].size
                ].reshape(call[name].shape)
                for name, text in zip(program.outputs, texts, strict=True)
            }
            for call, texts in zip(program.calls, answers, strict=True)
        )
        return Ran("done", outputs)


# }}}


def write_example(text: str, stem: str, suffix: str) -> str:
    """Write a file for a report here, or in the folder for temporary files."""
    for folder in (Path.cwd(), Path(tempfile.gettempdir())):
        path = folder / f"{stem}{suffix}"
        try:
            path.write_text(text, encoding="utf-8")
        except OSError:
            continue
        return f".{os.sep}{path.name}" if folder == Path.cwd() else str(path)
    return ""
