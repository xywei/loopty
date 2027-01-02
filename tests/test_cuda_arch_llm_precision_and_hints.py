# ruff: noqa: F821
# pyright: reportInvalidTypeArguments=false, reportUnboundVariable=false
# pyright: reportAttributeAccessIssue=false
"""Comprehensive tests for cross-architecture CUDA codegen, compiler hints,
and mixed-precision ``PrecisionBudget`` / roofline helpers on ``stdlib.llm``
and ``stdlib.linalg``.

Covers:
- All 5 NVIDIA CUDA architectures (``sm_80``, ``sm_89``, ``sm_90a``,
  ``sm_100a``, ``sm_120a``) across all 7 ``loopty.stdlib.llm`` primitives
  and ``loopty.stdlib.linalg`` batched kernels (``batched_gemm``,
  ``batched_cholesky``), including FP64 DMMA and FP16 WMMA duplicate-include
  checks.
- ``CudaArchSpec`` validation, ``supports_dtype``, vector/scalar FP16/BF16/
  FP8/FP4 header gating, and output-dtype capability checks on PTX emitters.
- ``CompilerQuirkSpec`` / ``with_compiler_hint`` forwarding through
  ``emit_code``, ``build_cubin``, ``build_kernel``, ``CudaKernel``, and
  ``CompiledCudaKernel`` (symbol renaming, ``__launch_bounds__``,
  ``__restrict__``, ``-maxrregcount``, flag deduplication).
- Declarative ``llm_precision_budget``, ``llm_cuda_schedule``, and
  ``llm_roofline`` ergonomics, strict ``PrecisionBudgetError`` enforcement,
  ``0 REFUTED`` ISL facts, and ``0`` ``lint_numerics`` findings.
- CPU numerical agreement via ``check_backends_agree`` across ``float32``,
  ``float64``, and ``bfloat16``-emulated inputs for all 7 LLM primitives.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    Dim,
    Fin,
    IslOracle,
    PrecisionBudget,
    PrecisionBudgetError,
    Schedule,
    decided_facts,
    dims,
    emit_code,
    facts_for,
    kernel,
    lint_numerics,
    propagate_precision_budget,
    reduce_sum,
)
from loopty.backends.cuda import (
    CudaArchSpec,
    CudaKernel,
    CudaTarget,
    build,
    compile_emitted_cuda,
    cuda_type_headers_for_names,
    emit_decode_fp16_gqa_cuda,
    emit_fa2_mma_sync_cuda,
    fp64_dmma_gemm_schedule,
    get_cuda_arch,
    resolve_cuda_arch,
    temporary_cuda_arch,
)
from loopty.backends.cuda.build import Build
from loopty.backends.cuda.launcher import _normalize_dtype_name
from loopty.backends.cuda.wmma import check_wmma_contract
from loopty.ir.compiler_hints import (
    CompilerQuirkSpec,
    cuda_fast_math_safe,
    cuda_launch_bounds,
    cuda_restrict_ptrs,
    cuda_use_fast_math,
    ptxas_cutlass_symbol,
    ptxas_maxrregcount,
)
from loopty.math import exp
from loopty.stdlib import linalg, llm
from loopty.stdlib.llm import (
    llm_cuda_schedule,
    llm_precision_budget,
    llm_roofline,
    schedule_llm_cuda,
)
from loopty.testing import check_backends_agree

TARGET_ARCHES: tuple[str, ...] = (
    "sm_80",
    "sm_89",
    "sm_90a",
    "sm_100a",
    "sm_120a",
)

ALL_LLM_OPS: tuple[str, ...] = (
    "rms_norm",
    "fused_residual_rms_norm",
    "rope_apply",
    "swiglu",
    "paged_gqa_decode",
    "moe_grouped_gemm",
    "splitk_gemv",
)


def _emulate_bf16(arr: np.ndarray) -> np.ndarray:
    """Round ``float32`` array values to IEEE round-to-nearest-even BF16."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round to nearest even on the upper 16 bits.
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16_bits = rounded & np.uint32(0xFFFF0000)
    return bf16_bits.view(np.float32)


def _includes_in(source: str) -> list[str]:
    return [
        line.strip()
        for line in source.splitlines()
        if line.strip().startswith("#include")
    ]


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in sys.path if p]
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _fake_nvcc_script(tmp_path: Path) -> Path:
    """Create a minimal fake ``nvcc`` capturing its invocation args and source."""
    nvcc = tmp_path / "nvcc"
    nvcc.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        '  echo "Cuda compilation tools, release 12.8, V12.8.0"\n'
        "  exit 0\n"
        "fi\n"
        'args_file="$(dirname "$0")/last_nvcc_args.txt"\n'
        'src_copy="$(dirname "$0")/last_kernel.cu"\n'
        'printf "%s\\n" "$@" > "$args_file"\n'
        'out_path=""\n'
        'last_arg=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "-o" ]; then\n'
        '    out_path="$2"\n'
        "    shift 2\n"
        "    continue\n"
        "  fi\n"
        '  last_arg="$1"\n'
        "  shift\n"
        "done\n"
        'cp "$last_arg" "$src_copy"\n'
        'echo fake-cubin > "$out_path"\n'
    )
    nvcc.chmod(0o755)
    gpp = tmp_path / "g++-14"
    gpp.write_text("#!/bin/sh\necho 'g++ (GCC) 14.2.0'\n")
    gpp.chmod(0o755)
    cuobjdump = tmp_path / "cuobjdump"
    cuobjdump.write_text("#!/bin/sh\necho 'SASS'\n")
    cuobjdump.chmod(0o755)
    return nvcc


# ---------------------------------------------------------------------------
# 1. CudaArchSpec validation, dtype capabilities, and header deduplication
# ---------------------------------------------------------------------------


def test_cuda_arch_spec_validation_and_supports_dtype() -> None:
    base = get_cuda_arch("sm_90a")
    with pytest.raises(ValueError, match="does not match"):
        replace(base, sm_major=8, sm_minor=0)
    with pytest.raises(ValueError, match="conflicts with arch suffix"):
        replace(base, arch_accelerated=False)
    with pytest.raises(ValueError, match="family must be non-empty"):
        replace(base, family="   ")
    with pytest.raises(ValueError, match="min_ptx_isa must be non-empty"):
        replace(base, min_ptx_isa="")
    with pytest.raises(ValueError, match="max_smem_per_block_kb"):
        replace(base, max_smem_per_block_kb=-1)
    with pytest.raises(ValueError, match="tmem_per_sm_kb"):
        replace(base, tmem_per_sm_kb=-4)
    with pytest.raises(ValueError, match="registers_per_sm"):
        replace(base, registers_per_sm=0)

    sm70 = get_cuda_arch("sm_70")
    sm80 = get_cuda_arch("sm_80")
    sm89 = get_cuda_arch("sm_89")
    sm90a = get_cuda_arch("sm_90a")
    sm100a = get_cuda_arch("sm_100a")
    sm120a = get_cuda_arch("sm_120a")

    assert sm70.supports_dtype("fp16") and not sm70.supports_dtype("bf16")
    assert sm80.supports_dtype("bf16") and not sm80.supports_dtype("fp8_e4m3")
    assert sm89.supports_dtype("fp8_e4m3") and sm89.supports_dtype("fp8_e5m2")
    assert not sm89.supports_dtype("nvfp4")
    assert sm90a.supports_dtype("fp8_e4m3") and not sm90a.supports_dtype("fp4_e2m1")
    assert sm100a.supports_dtype("nvfp4") and sm120a.supports_dtype("fp4_e2m1")
    with pytest.raises(ValueError, match="unknown CUDA dtype"):
        sm100a.supports_dtype("int3_custom")


def test_cuda_vector_type_headers_deduplicated_and_gated() -> None:
    hdrs_89 = cuda_type_headers_for_names(
        "sm_89",
        (
            "__half",
            "__half2",
            "__nv_bfloat162",
            "__nv_fp8x2_e4m3",
            "__nv_fp8x4_e5m2",
        ),
    )
    assert hdrs_89 == (
        ("00_loopty_cuda_fp16", "#include <cuda_fp16.h>"),
        ("00_loopty_cuda_bf16", "#include <cuda_bf16.h>"),
        ("00_loopty_cuda_fp8", "#include <cuda_fp8.h>"),
    )

    hdrs_100a = cuda_type_headers_for_names(
        "sm_100a", ("__nv_fp4_e2m1", "__nv_fp4x2_e2m1", "__nv_fp4x4_e2m1")
    )
    assert hdrs_100a == (("00_loopty_cuda_fp4", "#include <cuda_fp4.h>"),)

    with pytest.raises(ValueError, match="sm_80.*fp8_e4m3"):
        cuda_type_headers_for_names("sm_80", ("__nv_fp8x2_e4m3",))
    with pytest.raises(ValueError, match="sm_90a.*fp4_e2m1"):
        cuda_type_headers_for_names("sm_90a", ("__nv_fp4x2_e2m1",))


@pytest.mark.parametrize("arch", TARGET_ARCHES)
def test_wmma_fp16_and_dmma_fp64_have_zero_duplicate_includes(
    arch: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOOPTY_BUILD_CACHE", "off")
    m, n, k = dims("m n k")

    @kernel
    def gemm_f16_wmma_dedup(
        a: Arr[Fin[m], Fin[k], np.float16],
        b: Arr[Fin[k], Fin[n], np.float16],
        c: Arr[Fin[m], Fin[n], np.float32],
    ):
        for i, j in c.dom:
            c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])

    s_wmma = (
        Schedule(gemm_f16_wmma_dedup, target=f"cuda:{arch}")
        .assume(gemm_f16_wmma_dedup.m % 16 == 0)
        .assume(gemm_f16_wmma_dedup.n % 16 == 0)
        .assume(gemm_f16_wmma_dedup.k % 16 == 0)
        .mma_tile(gemm_f16_wmma_dedup.c, m=16, n=16, k=16, dtype=np.float16)
    )
    code_wmma = emit_code(s_wmma)
    incs = _includes_in(code_wmma)
    assert "#include <cuda_fp16.h>" in incs
    assert "#include <mma.h>" in incs
    assert len(incs) == len(set(incs)), f"duplicate includes on {arch}: {incs}"

    s_dmma = fp64_dmma_gemm_schedule(linalg.batched_gemm[np.float64], arch=arch)
    code_dmma = emit_code(s_dmma)
    incs_dmma = _includes_in(code_dmma)
    assert "#include <mma.h>" in incs_dmma
    assert len(incs_dmma) == len(set(incs_dmma))


def test_ptx_emitters_and_wmma_contract_gate_output_dtype_and_caps() -> None:
    B, H, N, D = Dim("B"), Dim("H"), Dim("N"), Dim("D")

    @kernel
    def dense_gqa(
        q: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
        k: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
        v: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
        sink: Arr[Fin[4 * H], np.float32],
        scale: np.float32,
        o: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
    ):
        s: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[N], np.float32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h // 4, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h // 4, j, e] for j in s.dom[b, h, i]
            ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))

    # Volta sm_70 supports fp16 inputs, but MUST refuse bfloat16 output dtype.
    with pytest.raises(ValueError, match="sm_70.*bf16"):
        emit_decode_fp16_gqa_cuda(
            dense_gqa, dtype="float16", out_dtype="bfloat16", group_size=4, arch="sm_70"
        )

    # Custom sm_80-like arch without bf16 is refused by check_wmma_contract too.
    no_bf16 = CudaArchSpec(
        arch="sm_82",
        family="custom",
        sm_major=8,
        sm_minor=2,
        capabilities=frozenset({"fp16", "wmma"}),
    )
    with temporary_cuda_arch(no_bf16):
        with pytest.raises(ValueError, match="bf16"):
            check_wmma_contract(
                m=16,
                n=16,
                k=16,
                dtype="bfloat16",
                arch=no_bf16.arch,
                acc_dtype=np.float32,
            )
    with pytest.raises(ValueError, match="sm_70.*dmma"):
        check_wmma_contract(
            m=8, n=8, k=4, dtype="float64", arch="sm_70", acc_dtype=np.float64
        )


# ---------------------------------------------------------------------------
# 2. Cross-architecture LLM & linalg CUDA codegen + compiler hints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", TARGET_ARCHES)
@pytest.mark.parametrize("op_name", ALL_LLM_OPS)
def test_llm_cuda_schedule_across_all_5_arches_and_hints(
    arch: str, op_name: str
) -> None:
    sched = llm_cuda_schedule(
        op_name,
        arch=arch,
        dtype="float32",
        compiler_hint=(
            ptxas_cutlass_symbol,
            cuda_launch_bounds(128, 2),
            cuda_restrict_ptrs,
            ptxas_maxrregcount(64),
        ),
    )
    assert sched.buildable == (True, "")
    assert sched.kernel.target.arch == arch

    # 0 REFUTED ISL facts & 0 lint_numerics cancellation findings.
    refuted = [f for f in sched.facts() if f.status.name == "REFUTED"]
    assert not refuted, f"{op_name}@{arch} had REFUTED facts: {refuted}"
    lint_rep = lint_numerics(getattr(llm, op_name))
    assert lint_rep.passed and len(lint_rep.findings) == 0

    code = emit_code(sched)
    assert 'extern "C" __global__ void' in code
    assert f"cutlass_{op_name}" in code
    assert "__launch_bounds__(128, 2)" in code
    assert "__restrict__" in code
    incs = _includes_in(code)
    assert len(incs) == len(set(incs))


@pytest.mark.parametrize("arch", TARGET_ARCHES)
@pytest.mark.parametrize(
    "kernel_name,factory_name",
    [
        ("batched_gemm", "schedule_batched_gemm"),
        ("batched_cholesky", "schedule_batched_cholesky"),
    ],
)
def test_stdlib_linalg_batched_cuda_codegen_across_5_arches_with_hints(
    arch: str, kernel_name: str, factory_name: str
) -> None:
    knl = getattr(linalg, kernel_name)[np.float32]
    factory = getattr(linalg, factory_name)
    sched = factory(knl, target=f"cuda:{arch}").with_compiler_hint(
        ptxas_cutlass_symbol,
        cuda_launch_bounds(256, 2),
        cuda_restrict_ptrs,
        cuda_fast_math_safe,
    )
    assert sched.buildable == (True, "")
    assert sched.kernel.target.arch == arch
    code = emit_code(sched)
    assert 'extern "C" __global__ void' in code
    assert f"cutlass_{kernel_name}" in code
    assert "__launch_bounds__(256, 2)" in code
    assert "__restrict__" in code
    incs = _includes_in(code)
    assert len(incs) == len(set(incs))


def test_cuda_build_executor_and_launcher_compiler_hints_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    nvcc = _fake_nvcc_script(tmp_path)
    monkeypatch.setenv("LOOPTY_BUILD_CACHE", "off")
    monkeypatch.setenv("LOOPTY_NVCC_CCBIN", str(tmp_path / "g++-14"))
    build._version.cache_clear()

    sched = llm_cuda_schedule(
        "swiglu",
        arch="sm_100a",
        dtype="float32",
        compiler_hint=(
            ptxas_cutlass_symbol,
            cuda_launch_bounds(128, 2),
            cuda_restrict_ptrs,
            ptxas_maxrregcount(64),
        ),
    )

    # build_kernel forwards hints through build_cubin and deduplicates flags.
    res = build.build_kernel(
        sched.kernel,
        nvcc=str(nvcc),
        extra_flags=("-maxrregcount=64",),
        compiler_hints=sched.compiler_hints,
    )
    assert res.cubin == b"fake-cubin\n"
    assert res.command.count("-maxrregcount=64") == 1
    assert "-arch=sm_100a" in res.command
    emitted_src = (tmp_path / "last_kernel.cu").read_text()
    assert "cutlass_swiglu" in emitted_src
    assert "__launch_bounds__(128, 2)" in emitted_src
    assert "__restrict__" in emitted_src

    # CudaKernel resolves _launch_symbol for both symbol_prefix and custom
    # source_transform-only symbol renames.
    fake_build = Build("k", None, b"cubin", (), "", "", cached=False)
    monkeypatch.setattr(build, "build_kernel", lambda t_unit, **kw: fake_build)

    ck_prefixed = CudaKernel(sched.kernel, compiler_hints=(ptxas_cutlass_symbol,))
    assert ck_prefixed._launch_symbol == f"cutlass_{ck_prefixed.name}"
    assert len(ck_prefixed.compiler_hints) == 1

    custom_rename = CompilerQuirkSpec(
        name="custom_cuda_rename_test",
        target="cuda",
        category="symbol_naming",
        semantics="exact",
        description="Rename __global__ symbol via source_transform only.",
        source_transform=lambda s: s.replace("void ", "void custom_"),
    )
    ck_custom = CudaKernel(sched.kernel, compiler_hints=(custom_rename,))
    assert ck_custom._launch_symbol == f"custom_{ck_custom.name}"

    # CompiledCudaKernel / compile_emitted_cuda also forwards compiler_hints
    # and resolves canonical FP8/FP4 aliases in _normalize_dtype_name.
    B, H, N, D = Dim("B"), Dim("H"), Dim("N"), Dim("D")

    @kernel
    def attn_demo(
        q: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
        k: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
        v: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
        sink: Arr[Fin[4 * H], np.float32],
        scale: np.float32,
        o: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
    ):
        s: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[N], np.float32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h // 4, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h // 4, j, e] for j in s.dom[b, h, i]
            ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))

    emitted = emit_fa2_mma_sync_cuda(attn_demo, arch="sm_90a")
    ck_emitted = compile_emitted_cuda(
        emitted,
        nvcc=str(nvcc),
        compiler_hints=(ptxas_cutlass_symbol, ptxas_maxrregcount(128)),
    )
    assert ck_emitted.name == f"cutlass_{emitted.name}"
    assert f"cutlass_{emitted.name}" in ck_emitted.source
    built = ck_emitted.compile()
    assert "-maxrregcount=128" in built.command

    assert _normalize_dtype_name("__nv_fp8_e4m3") == "float8_e4m3fn"
    assert _normalize_dtype_name("fp8_e4m3") == "float8_e4m3fn"
    assert _normalize_dtype_name("__nv_fp8_e5m2") == "float8_e5m2"
    assert _normalize_dtype_name("__nv_fp4_e2m1") == "float4_e2m1fn"


# ---------------------------------------------------------------------------
# 3. Declarative llm_precision_budget, llm_cuda_schedule, and llm_roofline
# ---------------------------------------------------------------------------


def test_llm_helpers_lazy_import_hygiene_and_alias() -> None:
    assert schedule_llm_cuda is llm_cuda_schedule
    code = (
        "import sys\n"
        "from loopty.stdlib.llm import (\n"
        "    llm_cuda_schedule, llm_precision_budget, llm_roofline, schedule_llm_cuda\n"
        ")\n"
        "assert schedule_llm_cuda is llm_cuda_schedule\n"
        "heavy = ('numpy', 'loopy', 'islpy', 'pyopencl', 'lanky')\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'Unexpected heavy top-level imports: {loaded}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_subprocess_env(),
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


@pytest.mark.parametrize("op_name", ALL_LLM_OPS)
def test_llm_precision_budget_and_mixed_precision_codegen(op_name: str) -> None:
    # BF16 storage + FP32 accumulation passes a loose tol and fails tight tol.
    b_ok = llm_precision_budget(op_name, dtype="bf16_fp32acc", target_tol=5e-2)
    assert isinstance(b_ok, PrecisionBudget)
    sched_bf16 = llm_cuda_schedule(
        op_name,
        arch="sm_90a",
        dtype="bf16_fp32acc",
        precision_budget=b_ok,
    )
    assert sched_bf16.buildable == (True, "")
    assert 'extern "C" __global__ void' in emit_code(sched_bf16)

    # Tight tol=1e-5 refuses BF16 storage floor (u_bf16 = 2^-8 ~ 3.9e-3).
    with pytest.raises(PrecisionBudgetError):
        llm_cuda_schedule(
            op_name,
            arch="sm_90a",
            dtype="bf16_fp32acc",
            target_tol=1e-5,
        )

    # FP64 passes tight tol=1e-10 cleanly.
    sched_f64 = llm_cuda_schedule(
        op_name,
        arch=CudaTarget("sm_100a"),
        dtype="float64",
        target_tol=1e-10,
    )
    assert 'extern "C" __global__ void' in emit_code(sched_f64)

    # FP16 mixed-precision emits <cuda_fp16.h> on every op supporting FP16 I/O.
    sched_f16 = llm_cuda_schedule(op_name, arch="sm_89", dtype="fp16_fp32acc")
    code_f16 = emit_code(sched_f16)
    assert 'extern "C" __global__ void' in code_f16
    if op_name != "swiglu":
        assert "#include <cuda_fp16.h>" in code_f16
        assert _includes_in(code_f16).count("#include <cuda_fp16.h>") == 1


def test_llm_cuda_schedule_arch_dtype_gating_and_fp_relaxed_guard() -> None:
    # sm_70 lacks bf16; sm_80 lacks fp8; sm_90a lacks fp4; sm_89/100a/120a allow them.
    with pytest.raises(ValueError, match="sm_70.*bf16"):
        llm_cuda_schedule("rms_norm", arch="sm_70", dtype="bfloat16")
    with pytest.raises(ValueError, match="sm_80.*fp8_e4m3"):
        llm_cuda_schedule("moe_grouped_gemm", arch="sm_80", dtype="fp8_e4m3")
    with pytest.raises(ValueError, match="sm_90a.*fp4_e2m1"):
        llm_cuda_schedule("splitk_gemv", arch="sm_90a", dtype="nvfp4")

    s_fp8 = llm_cuda_schedule("moe_grouped_gemm", arch="sm_89", dtype="fp8_e4m3")
    assert s_fp8.kernel.target.arch == "sm_89"
    assert 'extern "C" __global__ void' in emit_code(s_fp8)

    for bw_arch in ("sm_100a", "sm_120a"):
        s_fp4 = llm_cuda_schedule(
            "splitk_gemv", arch=resolve_cuda_arch(bw_arch), dtype="nvfp4"
        )
        assert s_fp4.kernel.target.arch == bw_arch
        assert 'extern "C" __global__ void' in emit_code(s_fp4)

    # fp_relaxed hints require explicit allow_fp_relaxed=True.
    with pytest.raises(ValueError, match="allow_fp_relaxed=True"):
        llm_cuda_schedule(
            "swiglu", arch="sm_90a", compiler_hint=cuda_use_fast_math
        )
    s_relaxed = llm_cuda_schedule(
        "swiglu",
        arch="sm_90a",
        compiler_hint=cuda_use_fast_math,
        allow_fp_relaxed=True,
    )
    assert any(h.name == "cuda_use_fast_math" for h in s_relaxed.compiler_hints)

    with pytest.raises(ValueError, match="unknown LLM op"):
        llm_cuda_schedule("not_an_llm_op")
    with pytest.raises(ValueError, match="unsupported LLM dtype"):
        llm_precision_budget("rms_norm", dtype="int2_bogus")


@pytest.mark.parametrize(
    "arch,expected_profile",
    [
        ("sm_80", "generic_gpu"),
        ("sm_89", "generic_gpu"),
        ("sm_90a", "hopper_gpu"),
        ("sm_100a", "blackwell_gpu"),
        ("sm_120a", "blackwell_gpu"),
    ],
)
def test_llm_roofline_wires_cuda_arch_to_hardware_profile(
    arch: str, expected_profile: str
) -> None:
    rep = llm_roofline("moe_grouped_gemm", arch=arch, dtype="float32")
    assert rep.profile.name == expected_profile
    assert rep.arithmetic_intensity > 0.0
    assert rep.bottleneck in ("bandwidth_bound", "compute_bound", "latency_bound")
    assert rep.resolved_shapes["m"] == 4096

    # Also verify propagate_precision_budget across a multi-op LLM pipeline.
    s_norm = llm_cuda_schedule("rms_norm", arch=arch, dtype="float32")
    s_act = llm_cuda_schedule("swiglu", arch=arch, dtype="float32")
    budget = PrecisionBudget(
        target_tol=1e-3,
        input_formats={"rms_norm.x": "fp32", "swiglu.up": "fp32"},
        flows=[("rms_norm.out", "swiglu.gate")],
    )
    prep = propagate_precision_budget({"rms_norm": s_norm, "swiglu": s_act}, budget)
    assert prep.passed


# ---------------------------------------------------------------------------
# 4. CPU backend agreement across float32, float64, and bfloat16-emulated
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["float32", "float64", "bf16_emulated"])
def test_all_7_llm_kernels_check_backends_agree(mode: str) -> None:
    rng = np.random.default_rng(2027)
    is_f64 = mode == "float64"
    dt = np.float64 if is_f64 else np.float32
    rtol = 1e-11 if is_f64 else 1e-5
    atol = 1e-12 if is_f64 else 1e-5

    def _arr(shape: tuple[int, ...], scale: float = 1.0) -> np.ndarray:
        raw = (rng.standard_normal(shape) * scale).astype(dt)
        return _emulate_bf16(raw) if mode == "bf16_emulated" else raw

    # 1. rms_norm
    nt, d = 5, 16
    x = _arr((nt, d))
    x[0, :] = dt(0.0)
    w = _arr((d,))
    rep = check_backends_agree(
        llm.rms_norm[dt],
        {"x": x, "weight": w, "eps": dt(1e-5), "out": np.zeros((nt, d), dtype=dt)},
        backends=("python", "loopy", "lir"),
        rtol=rtol,
        atol=atol,
    )
    assert rep.backends_checked == ("python", "loopy", "lir")

    # 2. fused_residual_rms_norm
    res = _arr((nt, d))
    rep = check_backends_agree(
        llm.fused_residual_rms_norm[dt],
        {
            "x": x,
            "residual": res,
            "weight": w,
            "eps": dt(1e-5),
            "h_out": np.zeros((nt, d), dtype=dt),
            "out": np.zeros((nt, d), dtype=dt),
        },
        backends=("python", "loopy", "lir"),
        rtol=rtol,
        atol=atol,
    )
    assert rep.backends_checked == ("python", "loopy", "lir")

    # 3. rope_apply
    nh, hd_half, max_pos = 4, 8, 32
    x_rope = _arr((nt, nh, 2 * hd_half))
    cos_c = _arr((max_pos, hd_half))
    sin_c = _arr((max_pos, hd_half))
    pos_ids = np.array([15, 0, 31, 7, 3], dtype=np.int32)
    rep = check_backends_agree(
        llm.rope_apply[dt],
        {
            "x": x_rope,
            "cos_cache": cos_c,
            "sin_cache": sin_c,
            "pos_ids": pos_ids,
            "out": np.zeros_like(x_rope),
        },
        backends=("python", "loopy", "lir"),
        rtol=rtol,
        atol=atol,
    )
    assert rep.backends_checked == ("python", "loopy", "lir")

    # 4. swiglu
    gate = _arr((nt, d), scale=2.0)
    up = _arr((nt, d))
    rep = check_backends_agree(
        llm.swiglu[dt],
        {"gate": gate, "up": up, "out": np.zeros((nt, d), dtype=dt)},
        backends=("python", "loopy", "lir"),
        rtol=rtol,
        atol=atol,
    )
    assert rep.backends_checked == ("python", "loopy", "lir")

    # 5. paged_gqa_decode
    bs, n_kv, g, hd, num_blks, blk_sz = 2, 2, 4, 8, 8, 4
    q = _arr((bs, n_kv, g, hd))
    k_cache = _arr((num_blks, n_kv, blk_sz, hd))
    v_cache = _arr((num_blks, n_kv, blk_sz, hd))
    block_tables = np.array([[5, 1, 7], [3, 0, 4]], dtype=np.int32)
    seq_lens = np.array([10, 4], dtype=np.int32)
    inv_sqrt_d = dt(1.0 / np.sqrt(hd))
    rep = check_backends_agree(
        llm.paged_gqa_decode[dt],
        {
            "q": q,
            "k_cache": k_cache,
            "v_cache": v_cache,
            "block_tables": block_tables,
            "seq_lens": seq_lens,
            "inv_sqrt_d": inv_sqrt_d,
            "out": np.zeros_like(q),
        },
        backends=("python", "loopy", "lir"),
        rtol=rtol,
        atol=atol,
    )
    assert rep.backends_checked == ("python", "loopy", "lir")

    # 6. moe_grouped_gemm
    n_exp, m_out, k_in = 4, 12, 10
    x_moe = _arr((nt, k_in))
    w_moe = _arr((n_exp, m_out, k_in))
    expert_ids = np.array([3, 0, 2, 1, 3], dtype=np.int32)
    rep = check_backends_agree(
        llm.moe_grouped_gemm[dt],
        {
            "x": x_moe,
            "w": w_moe,
            "expert_ids": expert_ids,
            "out": np.zeros((nt, m_out), dtype=dt),
        },
        backends=("python", "loopy", "lir"),
        rtol=rtol,
        atol=atol,
    )
    assert rep.backends_checked == ("python", "loopy", "lir")

    # 7. splitk_gemv
    x_gemv = _arr((bs, k_in))
    w_gemv = _arr((m_out, k_in))
    rep = check_backends_agree(
        llm.splitk_gemv[dt],
        {"x": x_gemv, "w": w_gemv, "out": np.zeros((bs, m_out), dtype=dt)},
        backends=("python", "loopy", "lir"),
        rtol=rtol,
        atol=atol,
    )
    assert rep.backends_checked == ("python", "loopy", "lir")

    # Confirm 0 REFUTED ISL facts on every concrete specialized kernel.
    oracle = IslOracle()
    for op_name in ALL_LLM_OPS:
        term = getattr(llm, op_name)[dt].term
        oracle_facts = [oracle.establish(c) for c in facts_for(term)]
        assert not [f for f in oracle_facts if f.status.name == "REFUTED"]
        assert all(f.status.name == "DECIDED" for f in decided_facts(term))
