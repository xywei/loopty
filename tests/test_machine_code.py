"""What the C compiler made of a kernel's innermost loops (#936).

The texts in ``data/machine_code`` were printed by ``objdump`` for builds with
``-march=x86-64-v3`` and ``-v4``, so that the reading is tested on any machine. The
tests that compile ask for AVX2 code by its flag and never run it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.backends.native_c import probe_c_compiler
from loopty.math import exp
from loopty.perf import machine_code
from loopty.perf.machine_code import NotRead, loops_of, read_disassembly, report_of
from loopty.perf.tools import inspect
from loopty.verify.contracts import (
    PerformanceContractError,
    assert_isa,
    assert_max_barriers,
    assert_no_gathers,
    assert_no_math_calls,
    assert_vector_width,
    assert_zero_spills,
    check_contracts,
    enforce_contracts,
)

DATA = Path(__file__).parent / "data" / "machine_code"
HEAD = "kernel.so:     file format elf64-x86-64\n\n"


def recorded(name: str):
    text = (DATA / f"{name}.txt").read_text()
    return report_of(text, (DATA / f"{name}.c").read_text(), kernel_name=name)


def kinds(report) -> list[str]:
    return [found.kind for found in report.findings]


def written(body: str, source: str = ""):
    """The report on a function ``f`` with these instructions, 16 bytes apart."""
    lines = [
        f"    {16 * n:x}:\t{ins.strip()}"
        for n, ins in enumerate(body.strip().splitlines(), start=1)
    ]
    return report_of(HEAD + "0000000000000010 <f>:\n" + "\n".join(lines), source)


# {{{ recorded texts


def test_a_clean_loop_gives_no_finding():
    report = recorded("clean")
    assert report.clean and "Findings: none" in str(report)
    (loop,) = report.loops
    # clang made a second vector loop and a scalar one for the rest.
    assert (loop.bits, loop.line, loop.copies) == (256, 7, 2)


def test_gathers_are_found_with_the_array_that_makes_them():
    report = recorded("indirect")
    assert kinds(report) == ["gathers"]
    (loop,) = report.loops
    assert loop.gathers == 4 and loop.avx512
    said = str(report.findings[0])
    assert "The loop at line 7 of the C moves its numbers one by one" in said
    assert "4 gather instructions" in said and "from the array p" in said


def test_a_call_of_the_math_library_is_named():
    report = recorded("calls_exp")
    assert kinds(report) == ["math calls"]
    assert dict(report.loops[0].math_calls) == {"exp": 1}
    assert "calls exp of the math library for one number" in str(report)


def test_too_many_live_vectors_are_found_in_the_loop_and_not_before_it():
    report = recorded("horner")
    assert kinds(report) == ["stack"]
    (loop,) = report.loops
    # 35 stores to the stack stand before the loop.
    assert loop.stack_loads and not loop.stack_stores
    assert "It is a guess" in str(report.findings[0])


def test_a_sum_in_order_beside_vectors_is_found():
    report = recorded("dot")
    assert kinds(report) == ["scalar"]
    assert report.loops[0].bits >= 256
    assert "adds its terms one after the other" in str(report)


# }}}


# {{{ the reader

GNU = """\
mov (%rdi),%rax
vmulpd (%rsi,%rax,8),%ymm1,%ymm0
{}
add $0x4,%rax
cmp %rax,%rdx
jne 20 <f+0x10>
ret
"""


@pytest.mark.parametrize(
    ("instruction", "kind", "count"),
    [
        ("vgatherqpd (%rsi,%ymm3,8),%ymm2{%k1}", "gathers", "gathers"),
        ("vpgatherdd %ymm4,(%rsi,%ymm3,4),%ymm2", "gathers", "gathers"),
        ("vscatterdpd %ymm2,(%rsi,%xmm3,8){%k1}", "gathers", "scatters"),
        ("vmovhpd (%rsi,%rcx,8),%xmm2,%xmm2", "gathers", "lane_loads"),
        ("vmovapd %ymm2,0x40(%rsp)", "stack", "stack_stores"),
        ("vfmadd231pd -0x20(%rsp),%ymm2,%ymm3", "stack", "stack_loads"),
        ("vaddpd 0x40(%rsp){1to4},%ymm2,%ymm3", "stack", "stack_loads"),
    ],
)
def test_one_instruction(instruction, kind, count):
    report = written(GNU.format(instruction))
    assert kinds(report) == [kind]
    assert getattr(report.loops[0], count) == 1


@pytest.mark.parametrize(
    "instruction",
    [
        "vmovapd 0x40(%rbp),%ymm2",  # rbp is a pointer like any other here
        "vmovapd 0x40(%rsp,%rcx,8),%ymm2",  # an array on the stack, by its index
        "mov 0x40(%rsp),%rbx",  # no vector
        "vmovhpd %xmm2,(%rsi)",  # a store of one lane
        "vbroadcastsd 0xec1(%rip),%ymm2  # 2000 <_fini+0xe9c>",  # a constant
    ],
)
def test_an_instruction_that_is_no_finding(instruction):
    assert written(GNU.format(instruction)).clean


def test_a_frame_pointer_is_the_stack_too():
    text = "mov %rsp,%rbp\n" + GNU.replace("jne 20", "jne 30")
    assert kinds(written(text.format("vmovapd -0x40(%rbp),%ymm2"))) == ["stack"]


@pytest.mark.parametrize(
    ("symbol", "called"),
    [
        ("exp@plt", ("math_calls", "exp")),
        ("expf@plt", ("math_calls", "exp")),
        ("__pow_finite@plt", ("math_calls", "pow")),
        ("_ZGVdN4v_exp@plt", ("vector_math_calls", "exp")),
        ("_ZGVeN16vv_powf@plt", ("vector_math_calls", "pow")),
        ("__svml_exp8@plt", ("vector_math_calls", "exp")),
        ("__svml_sin4_l9@plt", ("vector_math_calls", "sin")),
        ("loopy_pow_float64_int64", ("other_calls", "loopy_pow_float64_int64")),
        ("memcpy@plt", ("other_calls", "memcpy")),
    ],
)
def test_a_call_is_told_by_its_name(symbol, called):
    (loop,) = written(GNU.format(f"call 1030 <{symbol}>")).loops
    assert dict(getattr(loop, called[0])) == {called[1]: 1}


def test_the_text_of_llvm_is_read_too():
    text = HEAD + (
        "0000000000001100 <f>:\n; f():\n; /build/kernel.c:3\n"
        "    1100: vgatherdpd\t(%rsi,%ymm3,8), %zmm2 {%k1}\n"
        "    1108: jne\t0x1100 <f>\n    110a: retq\n"
    )
    (loop,) = report_of(text, "\n\n  y[i] = x[p[i]];\n").loops
    assert (loop.gathers, loop.line, loop.bits) == (1, 3, 512)


def test_only_the_inner_loop_is_an_innermost_one():
    nested = "nop\nnop\nnop\njne 20 <f>\njne 10 <f>\nret"
    lines = written(nested)  # 10: outer, 20: inner
    assert [loop.instructions for loop in lines.loops] == [3]


def test_an_outer_loop_with_two_entries_hides_no_inner_one():
    """gcc jumps from the head of a function into the middle of the outer loop."""
    text = "je 40 <f>\nnop\nnop\nnop\njne 40 <f>\njne 20 <f>\nret"
    assert [loop.instructions for loop in written(text).loops] == [2]


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("", "no disassembly"),
        ("k.o:     file format elf64-littleaarch64\n", "elf64-littleaarch64"),
        ("k.o:     file format mach-o 64-bit x86-64\n", "mach-o"),
        (HEAD + "0000000000000010 <f>:\n  10:\t(bad)\n  11:\tjmp 10 <f>\n",
         "does not know an instruction"),
        (HEAD + "0000000000000010 <f>:\n  10:\tnotrack jmp *%rax\n", "in a register"),
    ],
)
def test_what_cannot_be_read_is_not_checked(text, why):
    report = report_of(text)
    assert why in report.not_checked and not report.clean
    assert "not checked" in str(report) and "none" not in str(report)


def test_a_function_without_a_loop_is_not_clean():
    report = written("vaddpd %ymm1,%ymm2,%ymm0\nret")
    assert not report.clean and "so none was checked" in str(report)


def test_the_loops_of_a_function_are_given_in_order():
    code = read_disassembly((DATA / "clean.txt").read_text())["clean"]
    assert [body[0].address for body in loops_of(code)] == [0x1140, 0x11C0, 0x11E0]
    with pytest.raises(NotRead, match="file format|ELF"):
        read_disassembly("nothing")


def test_an_unrolled_inner_loop_is_read_in_the_loop_around_it():
    source = (
        "for (int i = 0; i <= n; ++i)\n{\n"
        "  for (int j = 0; j <= 3; ++j)\n    t[j] = x[j] * a;\n"
        "  for (int k = 0; k <= n; ++k)\n    y[k] = y[k] + a;\n}\n"
    )
    text = HEAD + (
        "0000000000000010 <f>:\n/b/kernel.c:4\n  10:\tvmulpd 0x20(%rsp),%ymm1,%ymm2\n"
        "/b/kernel.c:6\n  20:\tvaddpd (%rsi),%ymm1,%ymm2\n/b/kernel.c:5\n"
        "  30:\tjne 20 <f>\n/b/kernel.c:1\n  40:\tjne 10 <f>\n  50:\tret\n"
    )
    unrolled, inner = report_of(text, source).loops
    assert (unrolled.line, unrolled.unrolled, unrolled.stack_loads) == (4, True, 1)
    assert (inner.line, inner.unrolled) == (6, False)


def test_the_scalar_copy_of_an_unrolled_loop_is_left_out():
    """gcc makes it for arrays that overlap, with the outer loop's lines in it."""
    source = (
        "for (int r = 0; r <= n; ++r)\n{\n  w[0] = c[r];\n"
        "  for (int j = 0; j <= 7; ++j)\n    y[j] = y[j] + x[j] * w[0];\n}\n"
    )
    text = HEAD + (
        "0000000000000008 <f>:\n/b/kernel.c:1\n   8:\tje 60 <f>\n"
        "/b/kernel.c:3\n  10:\tvbroadcastsd (%rdx),%zmm1\n"
        "/b/kernel.c:5\n  20:\tvmovupd (%rsi),%zmm2\n"
        "  30:\tvfmadd213pd (%rdi),%zmm1,%zmm2\n  40:\tvmovupd %zmm2,(%rdi)\n"
        "/b/kernel.c:1\n  50:\tjne 10 <f>\n  58:\tret\n"
        "/b/kernel.c:3\n  60:\tvmovsd (%rdx),%xmm1\n  68:\tvmovsd (%rdx),%xmm3\n"
        "/b/kernel.c:5\n  70:\tvmovsd (%rsi),%xmm2\n"
        "  80:\tvfmadd213sd (%rdi),%xmm1,%xmm2\n  90:\tvmovsd %xmm2,(%rdi)\n"
        "/b/kernel.c:1\n  a0:\tjne 60 <f>\n  b0:\tret\n"
    )
    report = report_of(text, source)
    (loop,) = report.loops
    assert (loop.line, loop.bits, loop.unrolled, loop.copies) == (5, 512, False, 1)
    assert report.clean


@pytest.mark.parametrize(("into", "advice"), [("s[0]", "tile_sums"), ("s[j]", "simd")])
def test_only_a_sum_gets_the_advice_for_sums(into, advice):
    source = f"for (int j = 0; j <= n; ++j)\n  {into} = {into} + x[j];\n"
    text = HEAD + (
        "0000000000000010 <f>:\n/b/kernel.c:2\n  10:\tvaddsd (%rsi),%xmm1,%xmm1\n"
        "  20:\tjne 10 <f>\n  30:\tret\n"
    )
    (found,) = report_of(text, source).findings
    assert found.kind == "scalar" and f"Schedule.{advice}" in str(found)


# }}}


# {{{ kernels with one planted fault each


@kernel
def clean(
    a: Real,
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = a * x[i] + y[i]


@kernel
def indirect(
    x: Arr[Fin[m], Real],  # noqa: F821
    p: Arr[Fin[n], Fin[m]],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[p[i]] * x[p[i]] + 1.0


@kernel
def calls_exp(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = exp(-x[i])


@kernel
def too_many(
    c: Arr[Fin[40], Real],
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        value = c[0]
        for q in range(1, 40):
            value = value * x[i] + c[q]
        y[i] = value


@kernel
def left_in(
    c: Arr[Fin[m], Real],  # noqa: F821
    f: Arr[Fin[n], Real],  # noqa: F821
    x: Arr[Fin[m], Fin[nk], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(
            x[a, b] * c[a] * f[i] for a in c.dom for b in x.dom[a]
        )


@kernel
def exp_of_the_row(
    x: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[nk], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[nk], Real],  # noqa: F821
):
    for i, j in y.dom:
        y[i, j] = exp(x[i]) * z[j]


def _can_read() -> bool:
    caps = probe_c_compiler()
    return (
        caps is not None
        and caps.machine in ("x86_64", "AMD64")
        and bool(shutil.which("objdump") or shutil.which("llvm-objdump"))
    )


compiles = pytest.mark.skipif(
    not _can_read(), reason="needs a C compiler and objdump for x86-64"
)


def built(k, cc: str | None = None, **options):
    if cc is not None and shutil.which(cc) is None:
        pytest.skip(f"needs {cc}")
    options = {"extra_flags": ["-march=x86-64-v3"], **options}
    return Schedule(k, target="c").compile_c(explicit_cc=cc, native=False, **options)


@compiles
@pytest.mark.parametrize("cc", ["gcc", "clang"])
@pytest.mark.parametrize(
    ("k", "kind", "contract"),
    [
        (indirect, "gathers", assert_no_gathers()),
        (calls_exp, "math calls", assert_no_math_calls()),
        (too_many, "stack", assert_zero_spills(ask_compiler=True)),
        (left_in, "invariant", None),
    ],
    ids=["gathers", "math calls", "stack", "invariant"],
)
def test_each_planted_fault_is_found(cc, k, kind, contract):
    fast = built(k, cc)
    report = inspect(fast)
    assert kind in kinds(report) and not report.clean
    found = report.findings[kinds(report).index(kind)]
    if kind != "stack":
        assert k.term.stmts[0].where in str(found)
    if contract is not None:
        with pytest.raises(PerformanceContractError, match="line 7|line 8"):
            enforce_contracts(fast, [contract])


@compiles
@pytest.mark.parametrize("cc", ["gcc", "clang"])
def test_a_clean_kernel_has_no_finding_and_keeps_every_contract(cc):
    fast = built(clean, cc)
    report = inspect(fast)
    assert report.clean, str(report)
    assert report.vector_bits == 256 and report.compiler.startswith(cc)
    enforce_contracts(fast, [
        assert_no_gathers(), assert_no_math_calls(),
        assert_zero_spills(ask_compiler=True),
        assert_vector_width(256, ask_compiler=True),
        assert_isa("avx2", ask_compiler=True),
    ])
    wide = check_contracts(
        fast,
        [assert_vector_width(512, ask_compiler=True),
         assert_isa("avx512", ask_compiler=True)],
    )
    assert len(wide.violations) == 2
    assert "the flags allow 256 bits" in wide.violations[0].witness


@compiles
def test_what_can_move_is_said_with_its_factors():
    (found,) = (f for f in inspect(built(left_in)).findings if f.kind == "invariant")
    assert "multiplies by c[a] * f[i] in each turn of the loop over b" in str(found)


@compiles
def test_a_call_that_the_compiler_moved_is_not_reported():
    assert "invariant" not in kinds(inspect(built(exp_of_the_row)))
    slow = inspect(built(exp_of_the_row, opt_level=0))
    (found,) = (f for f in slow.findings if f.kind == "invariant")
    assert "computes exp(x[i]) in each turn of the loop over j" in str(found)
    assert "Schedule.precompute(k.y, over=(k.i,), name='t')" in str(found)
    s = Schedule(exp_of_the_row, target="c").precompute(
        exp_of_the_row.y, over=(exp_of_the_row.i,), name="t"
    )
    fast = s.compile_c(native=False, opt_level=0)
    assert "invariant" not in kinds(inspect(fast))


# }}}


# {{{ not checked is never a pass


@compiles
def test_without_objdump_nothing_passes(monkeypatch):
    fast = built(clean)
    which = shutil.which
    monkeypatch.setattr(
        machine_code.shutil, "which",
        lambda name, **kw: None if "objdump" in name else which(name, **kw),
    )
    report = inspect(fast)
    assert not report.clean and "no objdump on PATH" in str(report)
    asked = [assert_no_gathers(), assert_vector_width(256, ask_compiler=True)]
    said = check_contracts(fast, asked)
    assert not said and not said.violations and len(said.not_checked) == 2
    assert "NOT CHECKED (0/2 satisfied)" in said.summary()
    with pytest.raises(PerformanceContractError, match="no objdump on PATH"):
        enforce_contracts(fast, asked)


@compiles
def test_another_library_than_the_one_in_use_is_not_checked(monkeypatch):
    fast = built(clean)
    monkeypatch.setattr(fast, "compile_flags", (*fast.compile_flags, "-O1"))
    assert "other instructions than the library in use" in inspect(fast).not_checked


@compiles
def test_a_kernel_from_the_cache_says_what_is_missing():
    fast = built(clean)
    fast._unit = None  # as after loading
    report = inspect(fast)
    assert not report.clean
    assert "without its schedule" in report.invariants_not_checked
    said = check_contracts(fast, [assert_max_barriers(0)])
    assert not said and "without its schedule" in said.not_checked[0]


@compiles
def test_a_kernel_without_a_loop_is_not_checked():
    @kernel
    def one(x: Arr[Fin[1], Real], y: Arr[Fin[1], Real]):
        for i in y.dom:
            y[i] = 2.0 * x[i]

    said = check_contracts(built(one), [assert_no_gathers()])
    assert not said and "no loop is left" in said.not_checked[0]


def test_a_schedule_for_a_device_is_not_checked():
    said = check_contracts(Schedule(clean, target="opencl"), [assert_no_gathers()])
    assert not said and "this schedule is for 'opencl'" in said.not_checked[0]


# }}}
