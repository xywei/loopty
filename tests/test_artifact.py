"""The compiled-artifact check: the scans, and what it finds in real builds."""

from __future__ import annotations

import platform as stdlib_platform

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.artifact import (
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
    from loopty.platform import c_toolchain, compiler_kind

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


def test_a_contracted_build_of_kept_apart_operations_is_refuted(compiler: str) -> None:
    flags = ["-ffp-contract=fast"]
    if stdlib_platform.machine() == "x86_64":
        flags.append("-mfma")
    fact, _assumption = artifact_facts(Schedule(axpy), axpy_inputs(), build_flags=flags)
    assert fact.status is Status.REFUTED, fact.provenance
    # the fused operation itself, in the dump or the machine code, not the flag
    witnesses = fact.provenance["witnesses"]
    assert any(witness.startswith("fuses:") for witness in witnesses), witnesses


def test_the_dump_scan_alone_refutes_a_build_with_clean_flags(
    compiler: str, monkeypatch
) -> None:
    import loopty.artifact as artifact

    real_gimple, real_llvm = artifact.gimple_function, artifact.llvm_function

    def gimple_with_a_reduction(dump: str, symbol: str) -> str | None:
        block = real_gimple(dump, symbol)
        if block is None:
            return None
        return block + "\n  _99 = .REDUC_PLUS (vect_acc_99.9);\n"

    def llvm_with_a_reduction(ir: str, symbol: str) -> str | None:
        block = real_llvm(ir, symbol)
        if block is None:
            return None
        return block + "\n  %99 = fadd reassoc double %a99, %b99\n"

    monkeypatch.setattr(artifact, "gimple_function", gimple_with_a_reduction)
    monkeypatch.setattr(artifact, "llvm_function", llvm_with_a_reduction)
    fact, _assumption = artifact_facts(Schedule(matvec), matvec_inputs())
    assert fact.status is Status.REFUTED, fact.provenance
    # nothing but the scan saw it: the flags, the machine code and the
    # imports of the default build are clean
    assert fact.provenance["witnesses"] == [
        witness
        for witness in fact.provenance["witnesses"]
        if witness.startswith("reassociates:")
    ]
    assert "99" in fact.provenance["witness"]


def test_a_rebuild_that_does_not_match_declines(compiler: str, monkeypatch) -> None:
    import loopty.artifact as artifact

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
