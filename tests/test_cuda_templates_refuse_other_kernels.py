"""A hand-written CUDA template is used only for the kernel it computes.

Every refused kernel here differs from the accepted one in one place. Before,
it was accepted and the generated text was that of the accepted kernel, so at
most one of them was right. No GPU is used: the tests look at the statements
the steps accept and at the generated text.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from loopty import Schedule, emit_code
from loopty.backends.cuda.launcher import CompiledCudaKernel
from loopty.verify.tcb_gate import UnsupportedTemplateLowering

pytest.importorskip("loopy")

ATTENTION = """
from __future__ import annotations
import numpy as np
from loopty import Arr, Fin, Where, dims, kernel, reduce_max, reduce_sum
from loopty.math import exp

nb, nkv, n, nk, d = dims("nb nkv n nk d")

@kernel
def attention(
    q: Arr[Fin[nb], Fin[2 * nkv], Fin[n], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[COLUMNS], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[COLUMNS], Fin[d], np.float32],
    sink: Arr[Fin[2 * nkv], np.float32],
    scale: np.float32,
    o: Arr[Fin[nb], Fin[2 * nkv], Fin[n], Fin[d], np.float32],
):
    s: Arr[SCORES, np.float32]
    for b, h, i, j in s.dom:
        s[b, h, i, j] = SCALE * reduce_sum(
            QUERY * KEY for e in DEPTH
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            WEIGHT * VALUE for j in s.dom[b, h, i]
        ) / (BELOW)
"""

PLAIN = {
    "COLUMNS": "n",
    "SCORES": "Fin[nb], Fin[2 * nkv], Fin[n], Fin[COLUMNS]",
    "SCALE": "scale",
    "QUERY": "q[b, h, i, e]",
    "KEY": "k[b, h // 2, j, e]",
    "DEPTH": "q.dom[b, h, i]",
    "WEIGHT": "exp(s[b, h, i, j])",
    "VALUE": "v[b, h // 2, j, e]",
    "BELOW": "exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])",
}

CAUSAL = "Where[b : Fin[nb], h : Fin[2 * nkv], i : Fin[n], j : Fin[COLUMNS], j <= i]"
WINDOW = CAUSAL.replace("j <= i", "i - 16 < j, j <= i")

#: One change each. The generated text did not show any of them.
OTHER = {
    "key_fixed": {"KEY": "k[b, h // 2, 0, e]"},
    "key_head_fixed": {"KEY": "k[b, 0, j, e]"},
    "query_reversed": {"QUERY": "q[b, h, n - 1 - i, e]"},
    "value_reversed": {"VALUE": "v[b, h // 2, j, d - 1 - e]"},
    "value_is_the_key": {"VALUE": "k[b, h // 2, j, e]"},
    "scale_doubled": {"SCALE": "2 * scale"},
    "scale_left_out": {"SCALE": "1"},
    "short_sum": {"DEPTH": "Fin[d - 1]"},
    "weight_doubled": {"WEIGHT": "exp(2 * s[b, h, i, j])"},
    "sink_not_exp": {
        "BELOW": "sink[h] + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])"
    },
    "sink_fixed": {
        "BELOW": "exp(sink[0]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])"
    },
    "sum_of_another_row": {
        "BELOW": "exp(sink[h]) + reduce_sum(exp(s[b, h, 0, j]) for j in Fin[COLUMNS])"
    },
    "largest_weight": {
        "BELOW": "exp(sink[h]) + reduce_max(exp(s[b, h, i, j]) for j in s.dom[b, h, i])"
    },
    "not_normalized": {"BELOW": "1 + exp(sink[h])"},
}

#: The same attention, written another way.
SAME = {
    "plain": {},
    "factors_swapped": {
        "QUERY": "k[b, h // 2, j, e]",
        "KEY": "q[b, h, i, e]",
        "WEIGHT": "v[b, h // 2, j, e]",
        "VALUE": "exp(s[b, h, i, j])",
    },
    "sink_last": {
        "BELOW": "reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]) + exp(sink[h])"
    },
}

MASKS = {
    "dense": PLAIN["SCORES"],
    "causal": CAUSAL,
    "sliding_window": WINDOW,
}


def _kernel(source: str, name: str):
    """The kernel of ``source``, traced while the file it reads is there."""
    names: dict = {}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"written_{name}.py"
        path.write_text(source)
        exec(compile(source, str(path), "exec"), names)
        assert names[name].term
    return names[name]


def _attention(**changes: str):
    source = ATTENTION
    for name, text in {**PLAIN, **changes}.items():
        source = source.replace(name, text)
    # SCORES names COLUMNS
    source = source.replace("COLUMNS", changes.get("COLUMNS", PLAIN["COLUMNS"]))
    return _kernel(source, "attention")


def _fused(knl):
    from loopty.backends.cuda.attention import lower_cuda_fused_wmma_stages

    schedule = Schedule(knl, target="cuda:sm_90a").assume(knl.d == 64)
    return lower_cuda_fused_wmma_stages(schedule.assume(knl.n % 16 == 0))


def _emit(name: str, knl):
    from loopty.backends.cuda import (
        emit_decode_fp16_gqa_cuda,
        emit_fa2_mma_sync_cuda,
        emit_fa3_wgmma_cuda,
    )

    if name == "fa2":
        return emit_fa2_mma_sync_cuda(knl)
    if name == "fa3":
        return emit_fa3_wgmma_cuda(knl)
    return emit_decode_fp16_gqa_cuda(knl, group_size=2)


@pytest.mark.parametrize("case", OTHER)
@pytest.mark.parametrize("emitter", ["fa2", "fa3", "decode"])
def test_an_emitter_refuses_another_kernel(emitter: str, case: str) -> None:
    with pytest.raises(UnsupportedTemplateLowering, match="computes another kernel"):
        _emit(emitter, _attention(**OTHER[case]))


@pytest.mark.parametrize("case", SAME)
@pytest.mark.parametrize("mask", MASKS)
@pytest.mark.parametrize("emitter", ["fa2", "fa3", "decode"])
def test_an_emitter_takes_its_attention(emitter: str, mask: str, case: str) -> None:
    if (emitter, mask) == ("decode", "causal"):
        pytest.skip("the decode template has no causal mask")
    emitted = _emit(emitter, _attention(SCORES=MASKS[mask], **SAME[case]))
    assert emitted.metadata["mask"] == mask
    assert emitted.metadata["sink"] is True
    assert emitted.source == _emit(emitter, _attention(SCORES=MASKS[mask])).source


def test_another_number_of_keys() -> None:
    assert _emit("fa2", _attention(COLUMNS="nk")).metadata["mask"] == "dense"


def test_a_kernel_without_a_sink_is_launched_without_one() -> None:
    """The template takes a null pointer for the sink; the launch must agree."""
    bare = _attention(BELOW="reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])")
    emitted = _emit("fa2", bare)
    assert emitted.metadata["sink"] is False
    tensor = np.zeros((1, 2, 64, 64), np.float16)
    with pytest.raises(ValueError, match="has no sink argument"):
        CompiledCudaKernel(emitted).run_attention(
            tensor, tensor, tensor, sink=np.zeros(2, np.float32)
        )
    with pytest.raises(ValueError, match="needs its sink argument"):
        CompiledCudaKernel(_emit("fa2", _attention())).run_attention(
            tensor, tensor, tensor
        )


def test_the_decode_template_has_one_group_size() -> None:
    from loopty.backends.cuda import emit_decode_fp16_gqa_cuda

    with pytest.raises(UnsupportedTemplateLowering, match="2 query heads share"):
        emit_decode_fp16_gqa_cuda(_attention(), group_size=4)


# A kernel that never reads v has no CUDA program at all.
@pytest.mark.parametrize("case", [case for case in OTHER if case != "value_is_the_key"])
def test_the_fused_step_refuses_another_kernel(case: str) -> None:
    with pytest.raises(UnsupportedTemplateLowering, match="computes another kernel"):
        _fused(_attention(**OTHER[case]))


@pytest.mark.parametrize("mask", MASKS)
def test_the_fused_step_takes_its_attention(mask: str) -> None:
    code = emit_code(_fused(_attention(SCORES=MASKS[mask])))
    assert code.count("wmma::mma_sync") == 2


def test_the_fused_step_needs_whole_tiles() -> None:
    from loopty.backends.cuda.attention import lower_cuda_fused_wmma_stages

    knl = _attention()
    schedule = Schedule(knl, target="cuda:sm_90a")
    with pytest.raises(UnsupportedTemplateLowering, match="multiple of 16"):
        lower_cuda_fused_wmma_stages(schedule)
    with pytest.raises(UnsupportedTemplateLowering, match="d = 64"):
        lower_cuda_fused_wmma_stages(
            schedule.assume(knl.n % 16 == 0).assume(knl.d == 32)
        )


GEMM = """
from __future__ import annotations
import numpy as np
from loopty import Arr, Fin, dims, kernel, reduce_sum

nb, n, m, p = dims("nb n m p")

@kernel
def gemm(
    a: Arr[AXES_A, np.DTYPE],
    b: Arr[AXES_B, np.DTYPE],
    c: Arr[AXES_C, np.DTYPE],
):
    for LOOPS in c.dom:
        c[LOOPS] = BODY
"""

DENSE = {
    "AXES_A": "Fin[n], Fin[p]",
    "AXES_B": "Fin[p], Fin[m]",
    "AXES_C": "Fin[n], Fin[m]",
    "DTYPE": "float64",
    "LOOPS": "i, j",
    "BODY": "reduce_sum(a[i, r] * b[r, j] for r in Fin[p])",
}
TURNED = {
    "AXES_B": "Fin[m], Fin[p]",
    "BODY": "reduce_sum(a[i, r] * b[j, r] for r in Fin[p])",
}
BATCHED = {
    "AXES_A": "Fin[nb], Fin[n], Fin[p]",
    "AXES_B": "Fin[nb], Fin[p], Fin[m]",
    "AXES_C": "Fin[nb], Fin[n], Fin[m]",
    "LOOPS": "t, i, j",
    "BODY": "reduce_sum(a[t, i, r] * b[t, r, j] for r in Fin[p])",
}


def _dmma(options: dict, **changes: str):
    from loopty.backends.cuda import emit_dmma_multiwarp_cuda

    source = GEMM
    for name, text in {**DENSE, **changes}.items():
        source = source.replace(name, text)
    return emit_dmma_multiwarp_cuda(_kernel(source, "gemm"), **options)


@pytest.mark.parametrize(
    ("options", "changes"),
    [
        ({}, {}),
        ({}, {"BODY": "reduce_sum(b[r, j] * a[i, r] for r in Fin[p])"}),
        ({"trans_b": True}, TURNED),
        ({"batched": True}, BATCHED),
    ],
)
def test_the_dmma_template_takes_its_product(options: dict, changes: dict) -> None:
    assert "mma.sync.aligned.m8n8k4" in _dmma(options, **changes).source


@pytest.mark.parametrize(
    ("options", "changes"),
    [
        ({"trans_b": True}, {}),
        ({}, TURNED),
        ({"batched": True}, {}),
        ({}, BATCHED),
        ({}, {"DTYPE": "float32"}),
        ({}, {"BODY": "2 * reduce_sum(a[i, r] * b[r, j] for r in Fin[p])"}),
        ({}, {"BODY": "reduce_sum(a[i, r] * b[p - 1 - r, j] for r in Fin[p])"}),
        ({}, {"BODY": "reduce_sum(a[i, r] * b[r, j] for r in Fin[p - 1])"}),
        ({}, {"BODY": "reduce_sum(a[i, r] + b[r, j] for r in Fin[p])"}),
        ({}, {"BODY": "reduce_sum(a[i, r] * b[0, j] for r in Fin[p])"}),
        (
            {"batched": True},
            {**BATCHED, "BODY": BATCHED["BODY"].replace("b[t,", "b[0,")},
        ),
    ],
)
def test_the_dmma_template_refuses_another_product(
    options: dict, changes: dict
) -> None:
    with pytest.raises(UnsupportedTemplateLowering, match="computes another kernel"):
        _dmma(options, **changes)
