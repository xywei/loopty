"""The C loopty prints, read back and compared with the kernel it came from.

``scripts/read_back.py`` does this for every kernel in the repository. Here are the
changes to the C that have to be refused, the C the reader must not take, and the
rules of C it has to follow. The Lean tests hand both programs to the checker of
``verified/Reorder.lean``.
"""

# ruff: noqa: F821
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pytest
from lanky.prelude import Nat, Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.ir.lean_program import NotExpressible
from loopty.verify import c_reader as c
from loopty.verify.c_reader import NotRead, read_c
from test_lean_program import kernels, lean  # noqa: F401 - lean is a fixture

pytest.importorskip("loopy")

from loopty.backends.executor import emit_code  # noqa: E402
from loopty.verify.read_back import _one_value, read_back  # noqa: E402


@kernel
def halves(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """A quotient of a number that is negative at first."""
    for i in y.dom:
        if (i - 3) // 2 >= 0:
            y[i] = x[(i - 3) // 2]


@kernel
def two(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    """Two statements in one loop."""
    for i in x.dom:
        y[i] = x[i] + 0.5
        z[i] = x[i] / 3


@kernel
def bytes_of(y: Arr[Fin[n], np.int8]):
    """A counter cut to eight bits, as the kernel asks."""
    for i in y.dom:
        y[i] = i


@kernel
def up_to(x: Arr[Fin[40000], Real], y: Arr[Fin[m], Real], last: Nat):
    """A loop that ends at the smaller of a size and an ``int64``."""
    for i in y.dom:
        y[i] = reduce_sum(x[k] for k in x.dom if k <= last)


@kernel
def before(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], last: np.int32):
    """A guard on a number the caller passes in 32 bits."""
    for i in y.dom:
        if i < last - 1:
            y[i] = x[i]


@kernel
def cubes(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """A power, which C has no operator for."""
    for i in y.dom:
        y[i] = x[i] ** 3


# {{{ accepted


@pytest.mark.parametrize(
    "name",
    [name for name in vars(kernels) if hasattr(getattr(kernels, name), "term")],
)
def test_the_printed_c_is_accepted(name: str) -> None:
    result = read_back(getattr(kernels, name))
    assert result.accepted, result.reason
    assert result.statements


def test_schedules_are_accepted_in_their_own_order() -> None:
    first = Schedule(kernels.matvec)
    tiled = first.split(kernels.matvec.i, 4).split(kernels.matvec.j, 3)
    swapped = Schedule(kernels.accumulated)
    for schedule in (first, tiled, swapped):
        result = read_back(schedule)
        assert result.accepted, result.reason
    # and the C of one is not the C of the other
    assert not read_back(tiled, emit_code(first)).accepted


@pytest.mark.parametrize("source", [two, kernels.rows, kernels.largest])
def test_sizes_need_nothing(source: Any) -> None:
    """Sizes, strides and the lengths of rows are in 64 bits."""
    assert read_back(source).needs == ()


def test_the_needs_name_what_has_to_fit() -> None:
    assert read_back(before).needs == ("last + -1 in int32",)


def test_another_target_is_not_read_back() -> None:
    result = read_back(Schedule(two, target="opencl"))
    assert (result.verdict, result.reason) == (
        "not read back", "the target is opencl"
    )


# }}}


# {{{ planted changes


#: A kernel, the text to change, what to put there, and what is said of it.
PLANTED = {
    "a loop bound, one too many": (
        kernels.matvec, "j <= -1 + n", "j <= n", "the C also runs it"),
    "a loop bound, one too few": (
        kernels.matvec, "i <= -1 + m", "i <= -2 + m", "the C does not run it"),
    "a loop that starts late": (
        kernels.matvec, "int64_t i = 0", "int64_t i = 1", "the C does not run it"),
    "a stride": (kernels.matvec, "A[n * i + j]", "A[m * i + j]", r"A\[.*in the C"),
    "a stride of one more": (
        kernels.matvec, "A[n * i + j]", "A[n * i + i + j]", r"A\[.*in the C"),
    "a transposed access": (
        kernels.matvec, "A[n * i + j]", "A[n * j + i]", r"A\[.*in the C"),
    "a counter of 32 bits": (
        kernels.matvec, "int64_t i", "int32_t i", "i is an int32, and may reach"),
    "a counter of 16 bits": (
        two, "int64_t i", "int16_t i", "the counter i is an int16"),
    "a parameter of 16 bits": (
        two, "int64_t const n", "int16_t const n", "the parameters differ"),
    "an address cut to 32 bits": (
        kernels.matvec, "A[n * i + j]", "A[(int32_t) (n * i + j)]", "in int32 may"),
    "a statement twice": (
        two, "z[i] = x[i] / 3.0;", "z[i] = x[i] / 3.0;\n z[i] = x[i] / 3.0;",
        "a statement the schedule does not have"),
    "a statement gone": (two, "z[i] = x[i] / 3.0;", "", "is not in the C"),
    "a statement in a loop of its own": (
        two, "z[i] = x[i] / 3.0;",
        "}\n for (int64_t i = 0; i <= -1 + n; ++i) { z[i] = x[i] / 3.0;",
        "is inside 0 of the loops"),
    "another array written": (two, "z[i] =", "y[i] =", r"y\[i\].* in the C"),
    "another array read": (kernels.matvec, "x[j]", "A[j]", r"A\[j\].* in the C"),
    "a guard gone": (
        kernels.chosen, "if (x[i] > 0.0)", "", "only one side asks"),
    "a guard on data turned round": (
        kernels.chosen, "x[i] > 0.0", "x[i] < 0.0", "only one side asks"),
    "a guard on data without its equality": (
        kernels.mixed, "x[i] > a", "x[i] >= a", ">="),
    "a branch swapped": (
        kernels.mixed, "x[i] * x[i] + -1.0 * a", "-1.0 * a + x[i] * x[i]", "in the C"),
    "an operation": (two, "x[i] + 0.5", "x[i] - 0.5", "in the C"),
    "a product added in another order": (
        kernels.matvec, "acc_j + A[n * i + j] * x[j]", "A[n * i + j] * x[j] + acc_j",
        "in the C"),
    "a literal": (two, "3.0", "3.0000000000000004", "in the C"),
    "a division made a product": (
        two, "x[i] / 3.0", "x[i] * (1.0 / 3.0)", "in the C"),
    "a division in float": (
        two, "x[i] / 3.0", "((float) x[i]) / 3.0f", "in the C"),
    "a literal in double": (
        kernels.accumulated, "0.10000000149011612f", "0.1", "float64"),
    "a cast": (
        kernels.accumulated, "A[n * i + j] *", "(double) A[n * i + j] *", "float64"),
    "a sum in double": (
        kernels.mixed, "float acc_j", "double acc_j", "is a float64, and float32"),
    "a function in float": (kernels.mixed, "sqrt(", "sqrtf(", "in the C"),
    "another function": (kernels.mixed, "sqrt(", "exp(", "in the C"),
}


@pytest.mark.parametrize("what", PLANTED)
def test_a_changed_c_is_refused(what: str) -> None:
    source, old, new, said = PLANTED[what]
    code = emit_code(source, "c")
    assert old in code, code
    result = read_back(source, code.replace(old, new, 1))
    assert result.verdict == "refused", result
    assert re.search(said, result.reason), result.reason


def test_two_statements_swapped_are_refused() -> None:
    code = emit_code(two, "c")
    first, second = "y[i] = x[i] + 0.5;", "z[i] = x[i] / 3.0;"
    assert first in code and second in code, code
    swapped = code.replace(first, "@").replace(second, first).replace("@", second)
    assert read_back(two, swapped).verdict == "refused"


def test_contraction_has_to_stay_off() -> None:
    code = emit_code(kernels.every_other, "c")
    start = code.index("#include")
    assert "FP_CONTRACT OFF" in code[:start]
    result = read_back(kernels.every_other, code[start:])
    assert "rounded once" in result.reason, result


def test_the_quotient_of_c_is_not_the_floor() -> None:
    """At ``i = 2``, ``(i - 3) / 2`` is 0 in C, and ``(i - 3) // 2`` is -1."""
    code = emit_code(halves, "c")
    floor = "loopty_floor_div_int64(i + -3, (int64_t) (2))"
    start, guard = "int64_t i = 3", "(i + -3) / 2 >= 0"
    assert all(part in code for part in (floor, start, guard)), code

    # from 3 on the two quotients agree
    assert read_back(halves, code).accepted
    assert read_back(halves, code.replace(floor, "(i + -3) / 2")).accepted
    # from 0 on C's lets i = 2 in, and the other does not
    early = code.replace(start, "int64_t i = 0")
    assert "also runs it at n = 3, L0 = 2" in read_back(halves, early).reason
    assert read_back(halves, early.replace(guard, f"{floor} >= 0")).accepted


def test_the_start_of_a_packed_row_is_a_whole_number() -> None:
    """``i * (i - 1)`` is even, so C's quotient by 2 is the kernel's floor."""
    from loopty import Where

    @kernel
    def below(f: Arr[Where[i: Fin[n], j: Fin[n], j < i], Real], x: Arr[Fin[n], Real]):
        for i, j in f.dom:
            f[i, j] = x[i] * x[j]

    packed = Schedule(below).pack(below.f)
    code = emit_code(packed, "c")
    half = re.search(r"\(?i \* \(i \+ -1\)\)? / 2", code)
    assert half, code
    assert read_back(packed, code).accepted

    def changed(new: str) -> Any:
        return read_back(packed, code.replace(half.group(), new))

    assert changed("(i + -1) * i / 2").accepted
    # another product, one whose half C would cut, and another divisor
    for new in ("i * (i + 1) / 2", "i * (i + -2) / 2", "i * (i + -1) / 3"):
        assert changed(new).verdict == "refused", new


def test_a_narrow_counter_that_fits_is_accepted() -> None:
    schedule = Schedule(two).split(two.i, 4)
    code = emit_code(schedule)
    assert "int64_t i_inner" in code, code
    narrow = code.replace("int64_t i_inner", "int32_t i_inner")
    assert read_back(schedule, narrow).accepted


def test_the_smaller_of_two_bounds_keeps_a_counter_in_its_type() -> None:
    code = emit_code(up_to, "c")
    assert ": last)" in code, code
    assert read_back(up_to, code).accepted
    result = read_back(up_to, code.replace("int64_t k", "int32_t k"))
    assert result.accepted, result.reason
    result = read_back(up_to, code.replace("int64_t k", "int16_t k"))
    assert "is an int16" in result.reason


def test_a_store_that_cuts_a_counter_is_the_kernels() -> None:
    result = read_back(bytes_of)
    assert result.accepted, result.reason


def test_minus_zero_is_not_zero() -> None:
    assert _one_value(math.nan, math.nan)
    assert not _one_value(0.0, -0.0)


# }}}


# {{{ the reader


def _function(body: str, before: str = "", params: str = "") -> str:
    return (
        f"#include <stdint.h>\n{before}\nvoid f(int32_t const n, "
        f"double *__restrict__ x{params})\n{{\n{body}\n}}"
    )


def _value(text: str, params: str = "") -> c.Expr:
    (stmt,) = read_c(_function(f"x[0] = {text};", params=params)).body
    assert isinstance(stmt, c.Assign)
    return stmt.value


LOOP = "for (int64_t i = 0; i <= -1 + n; ++i)"

REFUSED = {
    "while (n) x[0] = 1.0;": "the statement 'while'",
    "do x[0] = 1.0; while (n);": "the statement 'do'",
    "return;": "the statement 'return'",
    "break;": "the statement 'break'",
    "goto end;": "the statement 'goto'",
    ";": "the statement ';'",
    "if (n > 0) x[0] = 1.0; else x[0] = 2.0;": "else",
    "x[0] += 1.0;": "expected '=', found '\\+='",
    "x[0]++;": "expected '='",
    "x[0] = x[1] = 1.0;": "expected ';'",
    "x[0] = 1.0, x[1] = 2.0;": "expected ';'",
    "n = 3;": "not something to assign to",
    "*x = 1.0;": r"'\*' in an expression",
    "x[0] = *x;": r"'\*' in an expression",
    "x[0] = *(x + 1);": r"'\*' in an expression",
    "x[0] = x;": r"expected '\['",
    "x[0][1] = 1.0;": "expected '='",
    "x[0.5] = 1.0;": "a subscript of type float64",
    "x[0] = y[0];": "y is not declared",
    "x[0] = i;": "i is not declared",
    f"{LOOP} x[i] = 1.0; x[0] = i;": "i is not declared",
    f"{LOOP} {LOOP} x[i] = 1.0;": "i is declared twice",
    "for (int64_t i = 0; i < n; ++i) x[i] = 1.0;": "expected '<=', found '<'",
    "for (int64_t i = 0; i <= n; i++) x[i] = 1.0;": r"expected '\+\+'",
    "for (int64_t i = 0; i <= n; i += 2) x[i] = 1.0;": r"expected '\+\+'",
    "for (int64_t i = n; i >= 0; --i) x[i] = 1.0;": "expected '<='",
    "for (float i = 0; i <= n; ++i) x[0] = 1.0;": "a loop counter of type float32",
    "for (unsigned i = 0; i <= n; ++i) x[i] = 1.0;": "the type 'unsigned'",
    "for (uint32_t i = 0; i <= n; ++i) x[i] = 1.0;": "is compared as uint32",
    "double t = 1.0; x[0] = t;": "t is given a value where it is declared",
    "char t; x[0] = 1.0;": "the type 'char'",
    "x[0] = g(1.0);": "the function g",
    "x[0] = _mm256_set1_pd(1.0);": "the function _mm256_set1_pd",
    "cblas_dgemm(n);": "the function cblas_dgemm",
    "x[0] = sizeof(n);": "the function sizeof",
    "x[0] = sin(1.0, 2.0);": "sin of 2 arguments",
    "x[0] = 1 << n;": "<< on int32 and int32",
    "x[0] = ~n;": "'~' in an expression",
    "x[0] = &x[0];": "'&' in an expression",
    "x[0] = +1.0;": r"'\+' in an expression",
    "x[0] = 5.0 % 2.0;": "% on float64",
    "x[0] = 0x10;": "'0x10;'",
    "x[0] = 010;": "'010;'",
    "x[0] = 1.0L;": "expected ';'",
    "x[0] = 'a';": "\"?'",
    "x[0] = 99999999999999999999;": "the literal 9999",
    "#pragma omp parallel for\nx[0] = 1.0;": "#pragma omp parallel for",
    "#pragma omp simd\nx[0] = 1.0;": "#pragma omp simd",
    "#pragma GCC ivdep\nx[0] = 1.0;": "#pragma GCC ivdep",
    "__asm__(\"nop\");": "'\"nop",
    "x[0] = 1.0; } void g(void) { ": "after the function f",
    "if (n > 0) { x[0] = 1.0;": "ends too early",
}


@pytest.mark.parametrize("body", REFUSED)
def test_the_reader_refuses(body: str) -> None:
    with pytest.raises(NotRead, match=REFUSED[body]):
        read_c(_function(body))


@pytest.mark.parametrize(
    ("before", "said"),
    [
        ("#define n 3", "#define n 3"),
        ("#include <immintrin.h>", "immintrin"),
        ("#if 1\n#endif", "#if 1"),
        ("#pragma STDC FP_CONTRACT ON", "FP_CONTRACT ON"),
        ("static inline int32_t g(int32_t a) { return a; }", "helper function g"),
        ("static int64_t const t[2] = { 1 };", "has 2 cells and 1 values"),
        ("static double const t[1] = { 0.1f + 1 };", "not a literal"),
        ("static float const t[1] = { 0.1 };", "not a literal of its type"),
        ("typedef float real;", "expected 'void'"),
    ],
)
def test_the_reader_refuses_before_the_function(before: str, said: str) -> None:
    with pytest.raises(NotRead, match=said):
        read_c(_function("x[0] = 1.0;", before))


def test_a_helper_function_is_known_word_for_word() -> None:
    (_, _, text), *_ = c._HELPERS
    good = text.format(name="loopty_floor_div_int64", b="64")
    body = "x[loopty_floor_div_int64(n, 2)] = 1.0;"
    (stmt,) = read_c(_function(body, good)).body
    assert isinstance(stmt, c.Assign)
    assert stmt.target.index == c.Op(
        "int64", "//", (c.Cast("int64", c.Var("int32", "n")), c.Num("int64", 2))
    )
    with pytest.raises(NotRead, match="is not one the reader knows"):
        read_c(_function(body, good.replace("q -= 1", "q += 1")))


def test_operators_bind_as_in_c() -> None:
    def shape(node: Any) -> Any:
        if isinstance(node, c.Cast):
            return shape(node.arg)
        if isinstance(node, c.Op):
            return (node.op, *map(shape, node.args))
        return c.show(node)

    assert shape(_value("n - n - n")) == ("-", ("-", "n", "n"), "n")
    assert shape(_value("x[0] + x[1] * x[2] / x[3]")) == (
        "+", "x[0]", ("/", ("*", "x[1]", "x[2]"), "x[3]")
    )
    assert shape(_value("-x[0] * x[1]")) == ("*", ("neg", "x[0]"), "x[1]")
    test = _value("n < 1 == 0 && n > 2 || n != 3 ? 1.0 : 2.0")
    assert isinstance(test, c.Choice)
    assert shape(test.test) == (
        "||", ("&&", ("==", ("<", "n", "1"), "0"), (">", "n", "2")), ("!=", "n", "3")
    )


def test_an_operation_has_the_type_c_gives_it() -> None:
    more = ", float const s, int8_t const b, int64_t const k, uint32_t const u"

    def kind(text: str) -> str:
        value = _value(text, more)
        return value.arg.type if isinstance(value, c.Cast) else value.type

    assert kind("n * k") == "int64"
    assert kind("b + b") == "int32"
    assert kind("n + u") == "uint32"
    assert kind("k + u") == "int64"
    assert kind("s * k") == "float32"
    assert kind("s * 2") == "float32"
    assert kind("s * 2.0") == "float64"
    assert kind("sqrtf(s)") == "float32"
    assert kind("sqrt(s)") == "float64"
    assert kind("2147483647") == "float64"  # exact, so it is kept as a literal
    # the product is an int32 before it is made wider
    wide = _value("(int64_t) (n * n)")
    assert c.show(wide) == "(float64) ((int64) (n * n))"


def test_a_literal_is_rounded_once() -> None:
    assert _value("0.1") == c.Num("float64", 0.1)
    assert _value("0.1f") == c.Num("float64", float(np.float32(0.1)))
    # halfway between two floats, and a little more: by way of a double it is 1
    above = "1.00000005960464477540"
    assert c._floating(above + "f").value > 1.0
    assert float(np.float32(float(above))) == 1.0


# }}}


# {{{ Lean


@pytest.mark.lean
@pytest.mark.parametrize(
    ("name", "sizes"),
    [("matvec", {"m": 2, "n": 3}), ("waves", {"n": 5, "t": 3}), ("nested", None),
     ("triangle", {"n": 3}), ("every_other", {"n": 5}), ("mixed", {"n": 3}),
     ("cubes", {"n": 2})],
)
def test_lean_accepts_what_was_read(
    lean: Any, name: str, sizes: dict[str, int] | None  # noqa: F811
) -> None:
    source = cubes if name == "cubes" else getattr(kernels, name)
    program = read_back(source).lean("p", sizes or {"m": 2, "n": 2})
    lean("--stdin", text=(
        f"import Reorder\nopen Loopty\n{program}\n"
        "example : check p_kernel p_c [] = true := by decide +kernel\n"
        # and it is not that nothing runs
        "example : p_c.code.trace [] ≠ [] := by decide +kernel\n"
    ))


@pytest.mark.lean
@pytest.mark.parametrize(
    ("old", "new"),
    [("(.const 3)", "(.const 2)"), ("(.mul 3 ", "(.mul 2 "), ('"+:', '"-:')],
)
def test_lean_refuses_a_changed_program(
    lean: Any, old: str, new: str  # noqa: F811
) -> None:
    program = read_back(kernels.matvec).lean("p", {"m": 2, "n": 3})
    kernel_text, c_text = program.split("def p_c")
    assert old in c_text, c_text
    changed = f"{kernel_text}def p_c{c_text.replace(old, new, 1)}"
    lean("--stdin", text=(
        f"import Reorder\nopen Loopty\n{changed}\n"
        "example : check p_kernel p_c [] = false := by decide +kernel\n"
    ))


def test_the_lean_quotient_cuts_toward_zero_where_c_does() -> None:
    from loopty.verify.read_back_lean import _Writer

    up_and_down = _Writer.divided("/", {"(.var 0)": 1}, 2)
    assert sorted(up_and_down.values()) == [-1, 1]
    assert all(".max" in part for part in up_and_down)
    assert ".max" not in str(_Writer.divided("//", {"(.var 0)": 1}, 2))


@pytest.mark.parametrize("name", ["gather", "rows", "chosen"])
def test_what_lean_has_no_place_for_is_named(name: str) -> None:
    sizes = {"n": 2, "m": 2}
    with pytest.raises(NotExpressible, match="depend|is not an index"):
        read_back(getattr(kernels, name)).lean("p", sizes)


# }}}
