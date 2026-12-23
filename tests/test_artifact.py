"""The compiled-artifact check: the scans, and what it finds in real builds."""

from __future__ import annotations

import platform as stdlib_platform

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.math import asinh, exp, expm1, hypot, log1p, sqrt
from loopty.verify.artifact import (
    artifact_facts,
    bad_imports,
    gimple_function,
    llvm_function,
    scan_gimple,
    scan_llvm,
    scan_machine_code,
    unsafe_flags,
)


@kernel
def matvec(
    a: Arr[Fin[n], Fin[m], Real.exact],  # noqa: F821
    b: Arr[Fin[m], Real.exact],  # noqa: F821
    y: Arr[Fin[n], Real.exact],  # noqa: F821
):
    """An exact sum: kept in source order, compiled without contraction."""
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] * b[j] for j in b.dom)


@kernel
def axpy(
    a: Arr[Fin[n], Real.exact],  # noqa: F821
    b: Arr[Fin[n], Real.exact],  # noqa: F821
    c: Arr[Fin[n], Real.exact],  # noqa: F821
    y: Arr[Fin[n], Real.exact],  # noqa: F821
):
    """A multiply and an add the kernel keeps apart."""
    for i in y.dom:
        y[i] = a[i] * b[i] + c[i]


@kernel
def axpy_approx(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    c: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """A multiply and an add the kernel lets the compiler fuse."""
    for i in y.dom:
        y[i] = a[i] * b[i] + c[i]


@kernel
def lengths(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    r: Arr[Fin[n], Real],  # noqa: F821
):
    """A square root, an exponential and a length of two coordinates."""
    for i in r.dom:
        r[i] = sqrt(x[i] * x[i] + 1.0) + exp(y[i]) + hypot(x[i], y[i])


@kernel
def small(
    x: Arr[Fin[n], Real],  # noqa: F821
    r: Arr[Fin[n], Real],  # noqa: F821
):
    """The functions accurate near zero, and the inverse hyperbolic sine."""
    for i in r.dom:
        r[i] = asinh(x[i]) + log1p(x[i]) + expm1(x[i])


def lengths_inputs(n: int = 256) -> dict:
    rng = np.random.default_rng(0)
    return {
        "x": Arr.from_numpy(rng.standard_normal(n)),
        "y": Arr.from_numpy(rng.standard_normal(n)),
        "r": Arr.zeros(n),
    }


def small_inputs(n: int = 256) -> dict:
    rng = np.random.default_rng(0)
    return {"x": Arr.from_numpy(rng.random(n) - 0.5), "r": Arr.zeros(n)}


def matvec_inputs(n: int = 64, m: int = 64) -> dict:
    rng = np.random.default_rng(0)
    return {
        "a": Arr.from_numpy(rng.standard_normal((n, m))),
        "b": Arr.from_numpy(rng.standard_normal(m)),
        "y": Arr.zeros(n),
    }


def axpy_inputs(n: int = 256) -> dict:
    rng = np.random.default_rng(0)
    return {
        "a": Arr.from_numpy(rng.standard_normal(n)),
        "b": Arr.from_numpy(rng.standard_normal(n)),
        "c": Arr.from_numpy(rng.standard_normal(n)),
        "y": Arr.zeros(n),
    }


def _compiler() -> str:
    from benchmarks.experiments.platform import c_toolchain

    from loopty.backends.toolchain import compiler_kind

    return compiler_kind(c_toolchain()["version"])


# {{{ the scans, on text


GIMPLE = """\
;; Function loopy_kernel (loopy_kernel, funcdef_no=0, decl_uid=1, symbol_order=0)

loopy_kernel (double * restrict y)
{
  vector(4) double vect_acc_1.7;
  double acc_2;
  _3 = .REDUC_PLUS (vect_acc_1.7);
  _4 = .FOLD_LEFT_PLUS (acc_2, vect_x_5.8);
  _6 = .FMA (_7, _8, _9);
}

;; Function other (other, funcdef_no=1)

other ()
{
  _1 = .REDUC_PLUS (vect_z.1);
}
"""


def test_gimple_finds_a_reassociating_reduction_and_a_fused_multiply_add() -> None:
    block = gimple_function(GIMPLE, "loopy_kernel")
    assert block is not None and "other" not in block.split("\n", 1)[1]
    reassociating, fused = scan_gimple(block)
    assert reassociating == ["_3 = .REDUC_PLUS (vect_acc_1.7);"]
    assert fused == ["_6 = .FMA (_7, _8, _9);"]


LLVM = """\
define void @loopy_kernel(ptr noalias %y) {
  %1 = fadd reassoc double %a, %b
  %2 = fadd double %c, %d
  %3 = call double @llvm.fmuladd.f64(double %x, double %y, double %z)
  %4 = fmul contract double %e, %f
}
define void @other() {
  %1 = fadd fast double %a, %b
}
"""


def test_llvm_finds_reassoc_and_fusable_operations_in_the_function_only() -> None:
    block = llvm_function(LLVM, "loopy_kernel")
    reassociating, fused = scan_llvm(block)
    assert reassociating == ["%1 = fadd reassoc double %a, %b"]
    assert len(fused) == 2


def test_machine_code_finds_fused_instructions() -> None:
    text = (
        "    1130:\tc4 e2 f1 a9 c2 \tvfmadd213sd %xmm2,%xmm1,%xmm0\n"
        "    1135:\tf2 0f 59 c1    \tmulsd  %xmm1,%xmm0\n"
        "    113a:\t1f 20 03 d5    \tfmadd d0, d1, d2, d3\n"
    )
    found = scan_machine_code(text)
    assert len(found) == 2


def test_unsafe_flags_and_imports_are_read() -> None:
    report = (
        "  -fassociative-math          \t[enabled]\n"
        "  -freciprocal-math           \t[disabled]\n"
        "  -ffp-contract=[fast|off|on] \tfast\n"
    )
    found = unsafe_flags(report, contraction_off=True)
    assert len(found) == 2
    assert unsafe_flags(report, contraction_off=False) == [found[0]]
    imported = ["exp@GLIBC_2.29", "__exp_finite@GLIBC_2.15", "_ZGVdN4v_exp"]
    assert bad_imports(imported) == ["__exp_finite@GLIBC_2.15", "_ZGVdN4v_exp"]


# }}}


# {{{ real builds


@pytest.fixture
def compiler() -> str:
    kind = _compiler()
    if kind not in ("gcc", "clang"):
        pytest.skip(f"the C compiler here is neither GCC nor clang: {kind}")
    return kind


def test_an_exact_sum_at_the_default_flags_is_decided(compiler: str) -> None:
    fact, assumption = artifact_facts(Schedule(matvec), matvec_inputs())
    assert fact.status is Status.DECIDED, fact.provenance
    assert "keeps every exact accumulation in source order" in fact.statement
    assert "fuses no multiply-add" in fact.statement
    assert fact.rests_on == (assumption.id,)
    assert assumption.status is Status.ASSUMED


def test_a_fast_math_build_of_the_same_source_is_refuted(compiler: str) -> None:
    fact, _assumption = artifact_facts(
        Schedule(matvec), matvec_inputs(), build_flags=["-O3", "-ffast-math"]
    )
    assert fact.status is Status.REFUTED, fact.provenance
    # the flag alone would refute it: the dump's scan has to find the
    # reduction the vectorizer reassociated, GCC's .REDUC_PLUS or LLVM's
    # reassoc, on its own
    witnesses = fact.provenance["witnesses"]
    assert any(witness.startswith("reassociates:") for witness in witnesses), (
        witnesses
    )


def _fusing_flags() -> list[str]:
    flags = ["-ffp-contract=fast"]
    if stdlib_platform.machine() == "x86_64":
        flags.append("-mfma")
    return flags


def test_a_contracting_build_of_kept_apart_operations_is_refuted(compiler: str) -> None:
    fact, _assumption = artifact_facts(
        Schedule(axpy), axpy_inputs(), build_flags=_fusing_flags()
    )
    assert fact.status is Status.REFUTED, fact.provenance
    witnesses = fact.provenance["witnesses"]
    if compiler == "gcc":
        # the kernel's own pragma, GCC optimize ("fp-contract=off"), holds
        # against the command line: the function is not fused, and the flag
        # is refuted on its own, which errs on the side of refuting
        assert any(witness.startswith("enables:") for witness in witnesses)
        assert not any(witness.startswith("fuses:") for witness in witnesses)
    else:
        # clang's -ffp-contract=fast fuses whatever the pragmas say
        assert any(w.startswith(("fuses:", "enables:")) for w in witnesses)


def test_a_multiply_add_the_compiler_fused_is_found_in_a_real_build(
    compiler: str,
) -> None:
    fact, _assumption = artifact_facts(
        Schedule(axpy_approx), axpy_inputs(), build_flags=_fusing_flags()
    )
    # the kernel allows contraction: what the build fused is recorded, from
    # the dump or the machine code, and refutes nothing
    assert fact.status is Status.DECIDED, fact.provenance
    assert fact.provenance.get("fused"), fact.provenance


def test_the_dump_scan_alone_refutes_a_build_with_clean_flags(
    compiler: str, monkeypatch
) -> None:
    import loopty.verify.artifact as artifact

    real_gimple, real_llvm = artifact.gimple_function, artifact.llvm_function

    def gimple_with_a_reduction(dump: str, symbol: str) -> str | None:
        block = real_gimple(dump, symbol)
        if block is None:
            return None
        return (
            block + "\n  _99 = .REDUC_PLUS (vect_acc_99.9);"
            "\n  _98 = .FMA (_97, _96, _95);\n"
        )

    def llvm_with_a_reduction(ir: str, symbol: str) -> str | None:
        block = real_llvm(ir, symbol)
        if block is None:
            return None
        return (
            block + "\n  %99 = fadd reassoc double %a99, %b99"
            "\n  %98 = call double @llvm.fmuladd.f64(double %a, double %b, double %c)\n"
        )

    monkeypatch.setattr(artifact, "gimple_function", gimple_with_a_reduction)
    monkeypatch.setattr(artifact, "llvm_function", llvm_with_a_reduction)
    fact, _assumption = artifact_facts(Schedule(matvec), matvec_inputs())
    assert fact.status is Status.REFUTED, fact.provenance
    # nothing but the scan saw them: the flags, the machine code and the
    # imports of the default build are clean
    witnesses = fact.provenance["witnesses"]
    assert [witness.split(":", 1)[0] for witness in witnesses] == [
        "reassociates",
        "fuses",
    ], witnesses
    assert "99" in witnesses[0] and "98" in witnesses[1]


def _named(parts: list[str], head: str, tail: str) -> set[str]:
    """The functions one part of the statement names, between ``head`` and ``tail``."""
    for part in parts:
        if part.startswith(head) and tail in part:
            return set(part[len(head) : part.index(tail)].split(", "))
    return set()


def test_a_function_computed_in_the_kernel_is_not_said_to_be_called(
    compiler: str,
) -> None:
    fact, _assumption = artifact_facts(Schedule(lengths), lengths_inputs())
    assert fact.status is Status.DECIDED, fact.provenance
    imported = {name.split("@", 1)[0] for name in fact.provenance["imports"]}
    parts = fact.provenance["parts"]
    called = _named(parts, "calls ", " from the C library")
    own = _named(parts, "computes ", " in its own code")
    # Every C build has -fno-math-errno, so a square root is the processor's
    # instruction, correctly rounded as the library's is, and no import.
    assert "sqrt" not in imported, imported
    assert called == {"exp", "hypot"} & imported, (called, imported)
    assert own == {"exp", "hypot", "sqrt"} - imported, (own, imported)
    assert "sqrt" in own
    assert all(part in fact.statement for part in parts)


def test_every_function_of_the_c_library_a_kernel_calls_is_named(
    compiler: str,
) -> None:
    fact, _assumption = artifact_facts(Schedule(small), small_inputs())
    assert fact.status is Status.DECIDED, fact.provenance
    parts = fact.provenance["parts"]
    named = _named(parts, "calls ", " from the C library") | _named(
        parts, "computes ", " in its own code"
    )
    assert named == {"asinh", "expm1", "log1p"}, parts


def test_a_rebuild_that_does_not_match_declines(compiler: str, monkeypatch) -> None:
    import loopty.verify.artifact as artifact

    monkeypatch.setattr(artifact, "_REBUILD_EXTRA", ("-O0",))
    fact, _assumption = artifact_facts(Schedule(matvec), matvec_inputs())
    assert fact.status is Status.ASSUMED
    assert "could not be bound" in fact.provenance["reason"]


def test_without_example_inputs_the_check_declines() -> None:
    fact, _assumption = artifact_facts(Schedule(matvec))
    assert fact.status is Status.ASSUMED
    assert "no example inputs" in fact.provenance["reason"]


def test_a_device_build_declines() -> None:
    fact, _assumption = artifact_facts(Schedule(matvec, target="opencl"))
    assert fact.status is Status.ASSUMED
    assert "device compiler" in fact.provenance["reason"]


# }}}


def test_loaded_build_observes_one_checked_call_on_private_inputs(monkeypatch) -> None:
    from loopty.backends.executor import LoopyExecutor
    from loopty.verify.artifact import loaded_build

    calls = []
    launch = LoopyExecutor._run_c

    def observe(self, executor, lowering, call):
        calls.append(executor)
        return launch(self, executor, lowering, call)

    monkeypatch.setattr(LoopyExecutor, "_run_c", observe)
    args = matvec_inputs(n=2, m=3)
    args["y"].numpy().fill(-1)
    build = loaded_build(Schedule(matvec), args)
    assert len(calls) == 1
    assert build.declined is None
    assert build.library and build.symbols
    np.testing.assert_array_equal(args["y"].numpy(), [-1, -1])
