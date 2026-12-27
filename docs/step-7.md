# Step 7. Compiling a transformer classifier to WebAssembly

A real-time financial news feed needs to classify incoming headlines as
negative, neutral or positive inside a serverless edge worker. The model
is a distilled 6-layer `MiniLM-L6` FinBERT classifier with **22.7 million
parameters** (`d_model = 384`, `d_ff = 1536`, 12 attention heads,
`head_dim = 32`, Post-LN LayerNorm, GELU, and a `[CLS]` `tanh` pooler
feeding a 3-class head).

The edge runtime sets three hard limits per request on the free tier:

- **CPU time:** at most **10 ms** per HTTP request,
- **Memory:** at most **128 MiB** linear memory and isolate RAM,
- **Bundle size:** at most **3 MiB** gzipped upload, with static
  `CompiledWasm` modules only (no runtime `WebAssembly.compile`).

General-purpose browser inference engines ship 3–14 MB WebAssembly
runtimes and allocate hundreds of megabytes of working memory, which
exceeds those limits before the first token runs. This step builds the
opposite approach following [The Zen of Loopty](zen.md) (and the
[`idiomatic-loopty` skill](../skills/idiomatic-loopty/SKILL.md)):

- **Zero custom `@kernel` definitions:** import textbook, shape-polymorphic
  5–20 line primitives directly from `loopty.stdlib.ml` (`linear`,
  `multi_head_attention`, `residual_layernorm`, `gelu`, `quant_row_i8`,
  `pooler_tanh_classifier`).
- **Zero hand-rolled quantized GEMMs or fused epilogues:** derive shifted
  7-bit WebAssembly Relaxed-SIMD GEMM via
  `Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)` and
  compose epilogue quantizers via `Pipeline.fuse_stages(...)`.
- **Zero hand-written `[CLS]`-only forks:** bind `IndexView("pool_pre", 0)` at
  the classifier head and let `Pipeline.prune_dead_slices(...)` prove with ISL
  which upstream rows are dead.
- **Zero `Scratch[...]` parameters and zero hand-written C glue:** compile the
  pruned `Pipeline` directly with `pruned.compile_wasm(...)` into a kilobyte-scale
  freestanding `.wasm` binary with a statically planned, liveness-colored arena.

## 1. Start from shape-polymorphic `loopty.stdlib.ml` primitives

Create `solver_7.py` in an empty directory with [Loopty, Lanky and
NumPy](setup.md) installed. Append the Python blocks in order and run
`python solver_7.py` after each check. Sections 1 through 4 verify every
kernel, contraction, quantization identity, stage fusion, ISL slice, and
hardware budget on the CPU with no external Wasm tools. Section 5 emits the
zero-glue C driver and—when `pip install "loopty[wasm]"` (or `clang` +
`wasm-ld` / `zig`) is installed—compiles and runs the standalone `.wasm`
binary live in V8.

Every primitive in `loopty.stdlib.ml` keeps its parameter list strictly
I/O-only (declaring internal temporaries in the body as `name: Arr[...]`),
uses symbolic `Dim` axes with no hardcoded model dimensions, runs natively on
NumPy, and discharges `0 REFUTED` under `IslOracle()`. For example,
`ml.linear` is literally a three-line textbook specification:

```text
@kernel
def linear(x: Arr[Fin[nt], Fin[k], np.float32], w: Arr[Fin[m], Fin[k], np.float32],
           b: Arr[Fin[m], np.float32], out: Arr[Fin[nt], Fin[m], np.float32]):
    for p, o in out.dom:
        out[p, o] = b[o] + reduce_sum(x[p, j] * w[o, j] for j in w.dom[o])
```

Start by importing the standard primitives and verifying all six kernels
under `IslOracle()`, then running `ml.multi_head_attention` and
`ml.pooler_tanh_classifier` natively in Python against independent NumPy
references. Filling outputs with `NaN` ensures every output cell is written.

```python
from __future__ import annotations

import gzip
from typing import Any

import numpy as np
from lanky.ledger import Status

from loopty import Schedule, decided_facts
from loopty.pipeline.arena import Pipeline, Stage
from loopty.pipeline.blocks import encoder_stack
from loopty.pipeline import (
    BufferSpec,
    IndexView,
    ReshapeView,
    SliceReport,
    emit_wasm_pipeline_driver,
)
from loopty.stdlib import ml
from loopty.backends.wasm import detect_wasm_runtime, detect_wasm_toolchain

N_HEADS = 2
HEAD_DIM = 8
DIM = N_HEADS * HEAD_DIM  # 16 (divisible by 4 and 16 for W7A8 packing)
FFN_DIM = 32
N_CLASSES = 3
T = 6

primitives = (
    ml.linear,
    ml.multi_head_attention,
    ml.residual_layernorm,
    ml.gelu,
    ml.quant_row_i8,
    ml.pooler_tanh_classifier,
)
total_facts = 0
for knl in primitives:
    facts = decided_facts(knl.term)
    refuted = [f for f in facts if f.status is Status.REFUTED]
    assert not refuted, (knl.term.name, refuted)
    total_facts += len(facts)
print(f"Verified 6 stdlib.ml kernels: {total_facts} ISL obligations, 0 REFUTED")

rng = np.random.default_rng(7)
q = (rng.standard_normal((T, N_HEADS, HEAD_DIM)) * 0.5).astype(np.float32)
k = (rng.standard_normal((T, N_HEADS, HEAD_DIM)) * 0.5).astype(np.float32)
v = (rng.standard_normal((T, N_HEADS, HEAD_DIM)) * 0.5).astype(np.float32)
inv_sqrt_d = np.float32(1.0 / np.sqrt(HEAD_DIM))

attn_out = np.full((T, N_HEADS, HEAD_DIM), np.nan, dtype=np.float32)
ml.multi_head_attention(q, k, v, inv_sqrt_d, attn_out)

scores_ref = np.einsum("ihd,jhd->hij", q, k) * inv_sqrt_d
scores_ref -= scores_ref.max(axis=-1, keepdims=True)
probs_ref = np.exp(scores_ref)
probs_ref /= probs_ref.sum(axis=-1, keepdims=True)
attn_ref = np.einsum("hij,jhd->ihd", probs_ref, v).astype(np.float32)
np.testing.assert_allclose(attn_out, attn_ref, atol=1e-5, rtol=1e-5)

cls_w_demo = (rng.standard_normal((N_CLASSES, DIM)) * 0.3).astype(np.float32)
cls_b_demo = (rng.standard_normal((N_CLASSES,)) * 0.1).astype(np.float32)
logits_demo = np.full((N_CLASSES,), np.nan, dtype=np.float32)
probs_demo = np.full((N_CLASSES,), np.nan, dtype=np.float32)
ml.pooler_tanh_classifier(
    attn_out[0].reshape(DIM), cls_w_demo, cls_b_demo, logits_demo, probs_demo
)
print("Native Python MHA parity OK | [CLS] probs:", np.round(probs_demo, 4))
```

```text
Verified 6 stdlib.ml kernels: 116 ISL obligations, 0 REFUTED
Native Python MHA parity OK | [CLS] probs: [0.4196 0.2618 0.3186]
```

## 2. Fuse & contract attention scratch with `ml.schedule_mha`

As written in `loopty.stdlib.ml`, `multi_head_attention` keeps five
body-local arrays spanning all heads and query rows: `scores[nh, seq, seq]`,
`exps[nh, seq, seq]`, `probs[nh, seq, seq]`, `m_buf[nh, seq]`, and
`inv_l[nh, seq]`. Every `(head, query_row)` pair is independent, so fusing
the three outer `(h, i)` nests finishes row `i` of head `h` completely before
row `i + 1` begins. Once fused, ISL proves we can contract all three 3D
buffers down to 1D `[seq]` windows and collapse `m_buf` and `inv_l` into
scalar registers:

```text
Unfused     for h, i: build scores[h,i,:]  →  softmax  →  accum out[i,h,:]
            scratch: 3 · nh · seq² + 2 · nh · seq  floats

Fused +     for h, i:
Contracted    build scores[:]  →  scalar m, inv_l  →  probs[:]  →  out[i,h,:]
            scratch: O(seq) floats + 2 scalar registers  (independent of nh and seq²!)
```

`ml.schedule_mha(ml.multi_head_attention, target="wasm")` applies those exact
checked steps plus inner-loop vectorization (`.vectorize(knl.e3)`). Inspect
the contracted schedule and confirm ISL discharges every schedule obligation
with `0 REFUTED`.

<!-- include: contracted_mha_schedule -->
```python
def contracted_mha_schedule() -> Schedule:
    """Fuse (head, query) loops and contract O(nh * seq^2) attention scratch."""
    knl = ml.multi_head_attention
    return (
        Schedule(knl, target="wasm")
        .fuse(knl.i1, knl.i2, knl.i3)
        .contract(knl.scores)
        .contract(knl.m_buf)
        .contract(knl.exps)
        .contract(knl.inv_l)
        .contract(knl.probs)
    )
```

```python
mha_sched = ml.schedule_mha(ml.multi_head_attention, target="wasm")
refuted_mha = [f for f in mha_sched.facts() if f.status is Status.REFUTED]
assert not refuted_mha, refuted_mha
print(f"Scheduled MHA: {len(mha_sched.facts())} schedule facts, 0 REFUTED")
```

```text
Scheduled MHA: 14 schedule facts, 0 REFUTED
```

Step through the trace below to follow slot `3` of `scores`. In the fused
schedule, query row `0` writes `scores[3]`, reads it during the max and
exponential passes, and finishes before query row `1` overwrites the exact
same slot.

<div id="trace"></div>

## 3. Derive Relaxed-SIMD `W7A8` from 3-line `ml.linear`

Matrix multiplications account for more than 85% of transformer inference
time. Standard FP32 weights for `MiniLM-L6` take ~91 MiB and stream too slowly
across single-threaded edge DRAM. Quantizing weights to signed 8-bit integers
cuts memory by 4×, but WebAssembly Relaxed SIMD's fastest integer dot-product
instruction, `i32x4.relaxed_dot_i8x16_i7x16_add_s` (opcode `0x113`, lowering
to `vpdpbusd` on x86 AVX-VNNI and `sdot`/`udot` on ARM), multiplies a
**signed** 8-bit lane by an **unsigned 7-bit** lane in `[0, 127]`.

Storing symmetric signed 7-bit weights `w_s7 ∈ [-64, 63]` shifted offline by
`+64` into `w_u7 = w_s7 + 64 ∈ [0, 127]` splits the dot product cleanly by
linearity:

```text
Σ_k x_q[k] · w_s7[k]  =  Σ_k x_q[k] · (w_u7[k] − 64)
                      =  dot(x_q, w_u7) − 64 · Σ_k x_q[k]
```

Instead of hand-writing a packed `w7a8_gemm` kernel, apply Loopty's checked
quantization transform directly to textbook 3-line `ml.linear`:

```python
lin_q = Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)
refuted_q = [f for f in lin_q.facts() if f.status is Status.REFUTED]
assert not refuted_q, refuted_q

w_fp32 = (rng.standard_normal((DIM, DIM)) * 0.4).astype(np.float32)
b_fp32 = (rng.standard_normal((DIM,)) * 0.05).astype(np.float32)
pw = lin_q.pack_weights(w_fp32)
b_r4 = np.ascontiguousarray(b_fp32.reshape(DIM // 4, 4))
assert int(pw.w_q.min()) >= 0 and int(pw.w_q.max()) <= 127

x_fp32 = (rng.standard_normal((T, DIM)) * 0.5).astype(np.float32)
x_q = np.empty((T, DIM), dtype=np.int8)
x_scale = np.empty((T,), dtype=np.float32)
x_sum = np.empty((T,), dtype=np.int32)
ml.quant_row_i8(x_fp32, x_q, x_scale, x_sum)

# Shifted 7-bit identity is bit-exact in int32 arithmetic
w_u7_2d = pw.w_q.transpose(0, 2, 1, 3).reshape(DIM, DIM).astype(np.int32)
np.testing.assert_array_equal(
    x_q.astype(np.int32) @ w_u7_2d.T - 64 * x_sum[:, None],
    x_q.astype(np.int32) @ (w_u7_2d - 64).T,
)

y_q = np.empty((T, DIM // 4, 4), dtype=np.float32)
lin_q.kernel(
    pw.w_q, pw.w_scale, b_r4, x_q.reshape(T, DIM // 16, 16), x_scale, x_sum, y_q
)
y_fp32 = (x_fp32 @ w_fp32.T + b_fp32).astype(np.float32)
cos = float(
    np.dot(y_q.ravel(), y_fp32.ravel())
    / (np.linalg.norm(y_q) * np.linalg.norm(y_fp32))
)
assert cos > 0.999
print(
    f"Quantized ml.linear -> W7A8 ({len(lin_q.facts())} facts, 0 REFUTED) | "
    f"cosine vs FP32: {cos:.6f}"
)
```

```text
Quantized ml.linear -> W7A8 (15 facts, 0 REFUTED) | cosine vs FP32: 0.999955
```

`Schedule.quantize("w", "W7A8", k_tile=16)` proves the `[m/4, k/16, 4, 16]`
packing bijection with ISL, checks `int32` accumulator non-overflow through
`loopty.backends.dot_isa`, records a quantization error bound, and lowers directly to a
spill-free Relaxed-SIMD `0x113` microkernel.

## 4. Compose, fuse, and ISL-slice a Transformer classifier `Pipeline`

Now wire a complete Transformer encoder block, `[CLS]` pooler, and 3-class
head using only `loopty.stdlib.ml` schedules and zero-copy views:

```text
h_in[T, D] ─→ q_in ─→ Q, K, V (W7A8) ─→ mha ─→ o_proj ─→ rln1+q ─→ fc1 ─→ gelu+q ─→ fc2 ─→ rln2+q ─→ pooler ─→ classifier(row 0)
                                          │                                                                       ▲
                                          └───────── ISL propagates [CLS] row-0 demand backward ──────────────────┘
                                                     (prunes 10 stages to row 0; keeps full K, V!)
```

Notice three idiomatic Loopty features working together in
`build_mini_classifier_pipeline`:

1. **Zero-copy `ReshapeView` and `IndexView`:** reinterprets `[T, D]` as
   `[T, D/16, 16]` for `W7A8` activations or `[T, N_HEADS, HEAD_DIM]` for MHA,
   and slices token `0` (`IndexView("pool_pre", 0)`) at the classifier head
   with zero copies and zero raw stride math.
2. **Checked `Pipeline.fuse_stages(...)`:** fuses `rln1 + q_rln1`,
   `gelu + q_ffn`, and `rln2 + q_rln2` into single-pass epilogue quantizers
   without copy-pasting kernel bodies.
3. **Exact ISL backward demand slicing (`prune_dead_slices`):** because
   `classifier` reads only row `0` of `pool_pre`, ISL propagates that demand
   backward across every stage and automatically narrows `q_proj`, `mha`,
   `q_attn`, `o_proj`, `rln1_q`, `fc1`, `gelu_q`, `fc2`, `rln2_q`, and
   `pooler` to token `0` while keeping full-sequence `k_proj` and `v_proj`
   intact—eliminating any need to hand-write a separate `cls_only_mha` kernel.

<!-- include: build_mini_classifier_pipeline -->
```python
def build_mini_classifier_pipeline(
    seq_len: int = 6,
) -> tuple[Pipeline, SliceReport]:
    """Compose, fuse, and ISL-slice a Transformer classifier using stdlib.ml."""
    d4, f4 = DIM // 4, FFN_DIM // 4
    dk, fk = DIM // 16, FFN_DIM // 16
    inv_sqrt_d = np.float32(1.0 / np.sqrt(HEAD_DIM))
    inv_d = np.float32(1.0 / DIM)
    eps = np.float32(1e-12)

    lin_q = Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)
    mha_sched = ml.schedule_mha(ml.multi_head_attention, target="wasm")
    qrow_w = Schedule(ml.quant_row_i8, target="wasm")
    rln_w = Schedule(ml.residual_layernorm, target="wasm")
    gelu_w = Schedule(ml.gelu, target="wasm")
    cls_w = Schedule(ml.pooler_tanh_classifier, target="wasm")

    xq_view = ReshapeView("x_q", ("T", dk, 16))

    pipe = Pipeline(
        "mini_transformer_classifier",
        stages=[
            Stage(
                qrow_w,
                name="q_in",
                args={"x": "h_in", "x_q": "x_q", "x_scale": "x_s", "x_sum": "x_sum"},
            ),
            Stage(
                lin_q,
                name="q_proj",
                args={
                    "w_u7": "wq_u7",
                    "w_scale": "wq_s",
                    "b": "wq_b",
                    "x_q": xq_view,
                    "x_scale": "x_s",
                    "x_sum": "x_sum",
                    "out": ReshapeView("q_flat", ("T", d4, 4)),
                },
            ),
            Stage(
                lin_q,
                name="k_proj",
                args={
                    "w_u7": "wk_u7",
                    "w_scale": "wk_s",
                    "b": "wk_b",
                    "x_q": xq_view,
                    "x_scale": "x_s",
                    "x_sum": "x_sum",
                    "out": ReshapeView("k_flat", ("T", d4, 4)),
                },
            ),
            Stage(
                lin_q,
                name="v_proj",
                args={
                    "w_u7": "wv_u7",
                    "w_scale": "wv_s",
                    "b": "wv_b",
                    "x_q": xq_view,
                    "x_scale": "x_s",
                    "x_sum": "x_sum",
                    "out": ReshapeView("v_flat", ("T", d4, 4)),
                },
            ),
            Stage(
                mha_sched,
                name="mha",
                args={
                    "q": ReshapeView("q_flat", ("T", N_HEADS, HEAD_DIM)),
                    "k": ReshapeView("k_flat", ("T", N_HEADS, HEAD_DIM)),
                    "v": ReshapeView("v_flat", ("T", N_HEADS, HEAD_DIM)),
                    "inv_sqrt_d": inv_sqrt_d,
                    "out": "attn_3d",
                },
            ),
            Stage(
                qrow_w,
                name="q_attn",
                args={
                    "x": ReshapeView("attn_3d", ("T", DIM)),
                    "x_q": "a_q",
                    "x_scale": "a_s",
                    "x_sum": "a_sum",
                },
            ),
            Stage(
                lin_q,
                name="o_proj",
                args={
                    "w_u7": "wo_u7",
                    "w_scale": "wo_s",
                    "b": "wo_b",
                    "x_q": ReshapeView("a_q", ("T", dk, 16)),
                    "x_scale": "a_s",
                    "x_sum": "a_sum",
                    "out": ReshapeView("o_out", ("T", d4, 4)),
                },
            ),
            Stage(
                rln_w,
                name="rln1",
                args={
                    "x": "h_in",
                    "residual": ReshapeView("o_out", ("T", DIM)),
                    "weight": "ln1_g",
                    "bias": "ln1_b",
                    "inv_d": inv_d,
                    "eps": eps,
                    "out": "h_mid",
                },
            ),
            Stage(
                qrow_w,
                name="q_rln1",
                args={"x": "h_mid", "x_q": "m_q", "x_scale": "m_s", "x_sum": "m_sum"},
            ),
            Stage(
                lin_q,
                name="fc1",
                args={
                    "w_u7": "w1_u7",
                    "w_scale": "w1_s",
                    "b": "w1_b",
                    "x_q": ReshapeView("m_q", ("T", dk, 16)),
                    "x_scale": "m_s",
                    "x_sum": "m_sum",
                    "out": ReshapeView("ffn_h", ("T", f4, 4)),
                },
            ),
            Stage(
                gelu_w,
                name="gelu",
                args={"x": ReshapeView("ffn_h", ("T", FFN_DIM)), "out": "ffn_act"},
            ),
            Stage(
                qrow_w,
                name="q_ffn",
                args={"x": "ffn_act", "x_q": "f_q", "x_scale": "f_s", "x_sum": "f_sum"},
            ),
            Stage(
                lin_q,
                name="fc2",
                args={
                    "w_u7": "w2_u7",
                    "w_scale": "w2_s",
                    "b": "w2_b",
                    "x_q": ReshapeView("f_q", ("T", fk, 16)),
                    "x_scale": "f_s",
                    "x_sum": "f_sum",
                    "out": ReshapeView("ffn_out", ("T", d4, 4)),
                },
            ),
            Stage(
                rln_w,
                name="rln2",
                args={
                    "x": "h_mid",
                    "residual": ReshapeView("ffn_out", ("T", DIM)),
                    "weight": "ln2_g",
                    "bias": "ln2_b",
                    "inv_d": inv_d,
                    "eps": eps,
                    "out": "h_out",
                },
            ),
            Stage(
                qrow_w,
                name="q_rln2",
                args={"x": "h_out", "x_q": "h_q", "x_scale": "h_s", "x_sum": "h_sum"},
            ),
            Stage(
                lin_q,
                name="pooler",
                args={
                    "w_u7": "pool_u7",
                    "w_scale": "pool_s",
                    "b": "pool_b",
                    "x_q": ReshapeView("h_q", ("T", dk, 16)),
                    "x_scale": "h_s",
                    "x_sum": "h_sum",
                    "out": ReshapeView("pool_pre", ("T", d4, 4)),
                },
            ),
            Stage(
                cls_w,
                name="classifier",
                args={
                    "pool_pre": IndexView("pool_pre", 0),
                    "cls_w": "cls_w",
                    "cls_b": "cls_b",
                    "logits": "logits",
                    "probs": "probs",
                },
            ),
        ],
        inputs={
            "h_in": BufferSpec(np.float32, ("T", DIM)),
            "wq_u7": BufferSpec(np.uint8, (d4, dk, 4, 16)),
            "wq_s": BufferSpec(np.float32, (d4, 4)),
            "wq_b": BufferSpec(np.float32, (d4, 4)),
            "wk_u7": BufferSpec(np.uint8, (d4, dk, 4, 16)),
            "wk_s": BufferSpec(np.float32, (d4, 4)),
            "wk_b": BufferSpec(np.float32, (d4, 4)),
            "wv_u7": BufferSpec(np.uint8, (d4, dk, 4, 16)),
            "wv_s": BufferSpec(np.float32, (d4, 4)),
            "wv_b": BufferSpec(np.float32, (d4, 4)),
            "wo_u7": BufferSpec(np.uint8, (d4, dk, 4, 16)),
            "wo_s": BufferSpec(np.float32, (d4, 4)),
            "wo_b": BufferSpec(np.float32, (d4, 4)),
            "ln1_g": BufferSpec(np.float32, (DIM,)),
            "ln1_b": BufferSpec(np.float32, (DIM,)),
            "w1_u7": BufferSpec(np.uint8, (f4, dk, 4, 16)),
            "w1_s": BufferSpec(np.float32, (f4, 4)),
            "w1_b": BufferSpec(np.float32, (f4, 4)),
            "w2_u7": BufferSpec(np.uint8, (d4, fk, 4, 16)),
            "w2_s": BufferSpec(np.float32, (d4, 4)),
            "w2_b": BufferSpec(np.float32, (d4, 4)),
            "ln2_g": BufferSpec(np.float32, (DIM,)),
            "ln2_b": BufferSpec(np.float32, (DIM,)),
            "pool_u7": BufferSpec(np.uint8, (d4, dk, 4, 16)),
            "pool_s": BufferSpec(np.float32, (d4, 4)),
            "pool_b": BufferSpec(np.float32, (d4, 4)),
            "cls_w": BufferSpec(np.float32, (N_CLASSES, DIM)),
            "cls_b": BufferSpec(np.float32, (N_CLASSES,)),
        },
        outputs={
            "logits": BufferSpec(np.float32, (N_CLASSES,)),
            "probs": BufferSpec(np.float32, (N_CLASSES,)),
        },
        buffers={"pool_pre": BufferSpec(np.float32, ("T", DIM))},
        size_hints={"T": seq_len},
        alignment=16,
    )

    fused = (
        pipe.fuse_stages(
            ["rln1", "q_rln1"],
            name="rln1_q",
            keep_intermediates=True,
            contract_intermediates=False,
        )
        .fuse_stages(
            ["gelu", "q_ffn"],
            name="gelu_q",
            contract_intermediates=False,
        )
        .fuse_stages(
            ["rln2", "q_rln2"],
            name="rln2_q",
            keep_intermediates=True,
            contract_intermediates=False,
        )
    )
    return fused.prune_dead_slices({"probs": {0: (0, N_CLASSES)}})
```

Run the mini classifier's ISL slicing pass, then check the full 6-layer
`MiniLM-L6` encoder geometry (`n_layers = 6`, `d_model = 384`, `d_ff = 1536`,
`seq_len = 28`) against the `wasm_relaxed_simd` roofline via `fit_budget(...)`
to confirm the quantized model clears the **10 ms CPU / 128 MiB RAM** ceiling
before compiling.

```python
pruned, slice_rep = build_mini_classifier_pipeline(seq_len=T)
assert slice_rep.verified
print(
    f"Mini classifier ISL [CLS] slice: {len(slice_rep.pruned_stages)} stages pruned "
    f"({', '.join(slice_rep.pruned_stages)})"
)

stack = encoder_stack(
    "minilm_l6",
    n_layers=6,
    d_model=384,
    d_ff=1536,
    seq_len=28,
    norm="layernorm",
    activation="gelu",
    pre_norm=False,
    eps=1e-12,
)
out_name = stack.outputs[-1]
pruned_6l, rep_6l = stack.prune_dead_slices(
    {out_name: {0: (0, 1)}},
    size_hints={"T": 28, "D": 384, "D_ff": 1536},
)
flop_cut_pct = round(100.0 * rep_6l.flop_reduction_ratio, 2)
assert len(rep_6l.pruned_stages) == 11
assert flop_cut_pct == 14.09

budget = pruned_6l.fit_budget(
    max_ms=10.0,
    max_mem_mb=128.0,
    device="wasm_relaxed_simd",
    shape_hints={"T": 28, "D": 384, "D_ff": 1536},
    precision_candidates=("Q8_0", "Q4_0"),
    output_demand={out_name: {0: (0, 1)}},
)
assert budget.fits
print(
    f"MiniLM-L6 ISL [CLS] slice: {len(rep_6l.pruned_stages)} stages pruned, "
    f"{flop_cut_pct:.2f}% FLOP cut"
)
print(
    f"Roofline budget ({budget.device}): fits={budget.fits}, "
    f"est={budget.est_ms:.2f} ms / 10.00 ms, "
    f"mem={budget.est_mem_mb:.2f} MB / 128.00 MB, tiles={budget.tile_widths}"
)
```

```text
Mini classifier ISL [CLS] slice: 10 stages pruned (q_proj, mha, q_attn, o_proj, rln1_q, fc1, gelu_q, fc2, rln2_q, pooler)
MiniLM-L6 ISL [CLS] slice: 11 stages pruned, 14.09% FLOP cut
Roofline budget (wasm_relaxed_simd): fits=True, est=4.63 ms / 10.00 ms, mem=10.24 MB / 128.00 MB, tiles=(12, 4, 1)
```

## 5. Compile the pruned `Pipeline` directly to WebAssembly

`Pipeline` infers every internal buffer automatically, computes exact
`[first_write, last_read]` liveness intervals, graph-colors non-overlapping
buffers onto shared 16-byte-aligned linear-memory offsets, and synthesizes a
freestanding C99 driver invoking every fused and ISL-sliced kernel inside
WebAssembly with zero host↔Wasm crossings.

First inspect the static 16-byte-aligned arena plan (which needs no external
compiler). Then, when a WebAssembly toolchain (`ziglang` via
`pip install "loopty[wasm]"`, or `clang` + `wasm-ld`) is available, call
`pruned.compile_wasm(...)` directly on the sliced pipeline, verify every
compiled schedule under `IslOracle()`, decode the binary's `0xFD` SIMD128 /
Relaxed-SIMD opcodes, and run it live in V8 against the **full unpruned**
native Python reference.

```python
_, driver_c, layout = emit_wasm_pipeline_driver(
    pruned,
    entry_name="classify_mini",
    alignment=16,
    weight_table_arg=False,
)
layout.verify()
assert layout.scratch_bytes < layout.naive_scratch_bytes
print(
    f"Static 16B-aligned arena: {layout.total_bytes} B total | "
    f"scratch {layout.scratch_bytes} B vs {layout.naive_scratch_bytes} B naive"
)

if detect_wasm_toolchain() is not None:
    mod = pruned.compile_wasm(
        entry_name="classify_mini",
        alignment=16,
        weight_table_arg=False,
        relaxed_simd=True,
        fast_math=True,
    )
    assert mod.verify_layout()
    compiled_facts = 0
    for sched in mod.unique_schedules.values():
        all_f = decided_facts(sched.term) + list(sched.facts())
        assert not [f for f in all_f if f.status is Status.REFUTED]
        compiled_facts += len(all_f)
    gz = len(gzip.compress(mod.wasm_bytes, 9))
    rdot = mod.simd_opcode_breakdown.get("i32x4.relaxed_dot_i8x16_i7x16_add_s", 0)
    rmadd = mod.simd_opcode_breakdown.get("f32x4.relaxed_madd", 0)
    assert rdot > 0 and rmadd > 0
    print(
        f"Compiled Wasm: {mod.size_bytes} B raw / {gz} B gz | "
        f"{mod.simd_opcode_count} v128 ops (relaxed_dot={rdot}, relaxed_madd={rmadd}) | "
        f"{compiled_facts} obligations, 0 REFUTED"
    )

    if detect_wasm_runtime() is not None:
        rng_run = np.random.default_rng(7)

        def pack_layer(out_dim: int, in_dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            w = (rng_run.standard_normal((out_dim, in_dim)) * 0.35).astype(np.float32)
            b = (rng_run.standard_normal((out_dim,)) * 0.05).astype(np.float32)
            p = lin_q.pack_weights(w)
            return p.w_q, p.w_scale, np.ascontiguousarray(b.reshape(out_dim // 4, 4))

        layers = {
            "wq": pack_layer(DIM, DIM),
            "wk": pack_layer(DIM, DIM),
            "wv": pack_layer(DIM, DIM),
            "wo": pack_layer(DIM, DIM),
            "w1": pack_layer(FFN_DIM, DIM),
            "w2": pack_layer(DIM, FFN_DIM),
            "pool": pack_layer(DIM, DIM),
        }
        h_in = (rng_run.standard_normal((T, DIM)) * 0.5).astype(np.float32)
        ln1_g = (1.0 + rng_run.standard_normal((DIM,)) * 0.1).astype(np.float32)
        ln1_b = (rng_run.standard_normal((DIM,)) * 0.05).astype(np.float32)
        ln2_g = (1.0 + rng_run.standard_normal((DIM,)) * 0.1).astype(np.float32)
        ln2_b = (rng_run.standard_normal((DIM,)) * 0.05).astype(np.float32)
        cls_w = (rng_run.standard_normal((N_CLASSES, DIM)) * 0.3).astype(np.float32)
        cls_b = (rng_run.standard_normal((N_CLASSES,)) * 0.1).astype(np.float32)

        run_kwargs: dict[str, Any] = {
            "h_in": h_in,
            "ln1_g": ln1_g,
            "ln1_b": ln1_b,
            "ln2_g": ln2_g,
            "ln2_b": ln2_b,
            "cls_w": cls_w,
            "cls_b": cls_b,
            "T": T,
        }
        for key, (u7, sc, bi) in layers.items():
            run_kwargs[f"{key}_u7"] = u7
            run_kwargs[f"{key}_s"] = sc
            run_kwargs[f"{key}_b"] = bi
        res = mod.run(**run_kwargs)

        # Full unpruned native Python reference (runs all T rows, reads row 0 at head)
        inv_d = np.float32(1.0 / DIM)
        eps = np.float32(1e-12)

        def q_linear(x: np.ndarray, key: str) -> np.ndarray:
            u7, sc, bi = layers[key]
            m4, nk, _, _ = u7.shape
            xq = np.empty((T, nk * 16), dtype=np.int8)
            xs = np.empty((T,), dtype=np.float32)
            xsm = np.empty((T,), dtype=np.int32)
            ml.quant_row_i8(x, xq, xs, xsm)
            out = np.empty((T, m4, 4), dtype=np.float32)
            lin_q.kernel(u7, sc, bi, xq.reshape(T, nk, 16), xs, xsm, out)
            return out.reshape(T, m4 * 4)

        q_r = q_linear(h_in, "wq").reshape(T, N_HEADS, HEAD_DIM)
        k_r = q_linear(h_in, "wk").reshape(T, N_HEADS, HEAD_DIM)
        v_r = q_linear(h_in, "wv").reshape(T, N_HEADS, HEAD_DIM)
        a_r = np.empty_like(q_r)
        ml.multi_head_attention(q_r, k_r, v_r, inv_sqrt_d, a_r)
        o_r = q_linear(a_r.reshape(T, DIM), "wo")
        h_mid_r = np.empty_like(h_in)
        ml.residual_layernorm(h_in, o_r, ln1_g, ln1_b, inv_d, eps, h_mid_r)
        ffn_h_r = q_linear(h_mid_r, "w1")
        ffn_a_r = np.empty_like(ffn_h_r)
        ml.gelu(ffn_h_r, ffn_a_r)
        ffn_o_r = q_linear(ffn_a_r, "w2")
        h_out_r = np.empty_like(h_in)
        ml.residual_layernorm(h_mid_r, ffn_o_r, ln2_g, ln2_b, inv_d, eps, h_out_r)
        pool_pre_r = q_linear(h_out_r, "pool")
        logits_ref = np.full((N_CLASSES,), np.nan, dtype=np.float32)
        probs_ref = np.full((N_CLASSES,), np.nan, dtype=np.float32)
        ml.pooler_tanh_classifier(pool_pre_r[0], cls_w, cls_b, logits_ref, probs_ref)

        np.testing.assert_allclose(res["logits"], logits_ref, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(res["probs"], probs_ref, atol=1e-4, rtol=1e-4)
        err = float(np.max(np.abs(res["probs"] - probs_ref)))
        print(f"Live Wasm parity OK: max_abs_err(probs) = {err:.2e}")
else:
    print("Install loopty[wasm] (or clang + wasm-ld) to compile and run .wasm live.")
```

With `ziglang` and Node.js V8 installed, the full fused and ISL-sliced
Transformer classifier compiles and verifies live:

```text
Static 16B-aligned arena: 6768 B total | scratch 2560 B vs 8144 B naive
Compiled Wasm: 14642 B raw / 5142 B gz | 585 v128 ops (relaxed_dot=16, relaxed_madd=49) | 249 obligations, 0 REFUTED
Live Wasm parity OK: max_abs_err(probs) = 2.98e-08
```

Notice three concrete checks from the output above:

1. **Liveness coloring** shrinks the intermediate scratch from 8,144 B to
   2,560 B (a **69% reduction**), with every buffer slot verified disjoint and
   16-byte aligned by `layout.verify()`.
2. **Real Relaxed-SIMD codegen** is verified directly on the WebAssembly
   Code section: `16` `i32x4.relaxed_dot_i8x16_i7x16_add_s` (`0x113`)
   instructions and `49` `f32x4.relaxed_madd` instructions inside a
   `5.02 KiB` gzipped binary, with `249` formal obligations and `0 REFUTED`.
3. **Exact slicing parity**: live V8 WebAssembly probabilities from the
   10-stage ISL-sliced binary match the full unpruned native Python reference
   to `2.98e-08`.

The full example `step_7.py` also accepts `--emit-driver` to print the
synthesized freestanding C99 driver and `--save dist/mini_cls` to write
`.wasm`, `.layout.json`, `.mjs`, `.worker.js` and `wrangler.toml`.

## 6. Full-scale case study: TapePulse & 5-engine edge comparison

**[TapePulse](https://github.com/xywei/tape-pulse)** (MIT) applies this
exact pure-idiomatic Loopty pipeline to a full 6-layer `MiniLM-L6` financial
headline sentiment classifier (`22.7M` parameters, distilled to `86.44%`
Financial PhraseBank held-out test accuracy / `85.09%` Macro-F1 /
`92.48%` teacher agreement) deployed live on the **Cloudflare Workers
Free Plan** with **0 custom `@kernel`s** and **0 lines of hand-written C**.

```text
Public financial RSS feeds  ──(1-min Cron)──→  Cloudflare Worker (Free Plan ≤ 10 ms CPU)
                                                ├── finbert_l6_w7.wasm (11.49 KiB gz, 0 custom @kernels, 0 lines C)
                                                ├── finbert_l6_w7.layout.json (22.52 MiB arena)
                                                ├── finbert_l6_w7.bin (21.81 MiB Static Asset)
                                                └── POST /api/score → 6–9 ms CPU, 0 DB writes
```

### Live Cloudflare Workers Free Plan measurements (`TapePulse`)

These numbers were written here on 2026-12-21, for the TapePulse deployment of
that time. Nothing in this repository builds that binary or repeats the timing. The CPU time is the server-side `cpuTime` of
`wrangler tail --format json` on the Free Plan (`HTTP 200`, `outcome: "ok"`):

| Metric / Resource | Free Plan Limit | TapePulse (Pure-Idiomatic Loopty `W7A8`) |
| --- | --- | --- |
| Custom `@kernel`s / hand-written C glue | — | **`0` custom `@kernel`s, `0` lines of C** (100% `loopty.stdlib.ml`) |
| Formal ISL obligations | — | **`711` obligations, `0 REFUTED`** |
| `.wasm` binary (`finbert_l6_w7.wasm`) | — | **`11.49 KiB` gz** (`43.78 KiB` raw, `1,447` SIMD128 / Relaxed-SIMD ops) |
| Packed `W7A8` weight file (`TPW7`) | `25.00 MiB` asset | **`21.81 MiB`** (served free via Static Assets) |
| Wasm linear memory | `128 MiB` RAM | **`22.52 MiB`** (`736 KiB` liveness-colored scratch vs `2,057 KiB` naive, **`-64%`**) |
| `POST /api/score` (`T=19..28`, `L2→14`) | `10 ms` CPU | **`6–9 ms` CPU** (`0` DB writes, stateless in-memory Wasm) |
| Parity vs FP32 6L student (canonical 15) | — | **`15/15` (100.0%)** agreement (`1.80 pt` mean score diff) |
| Parity vs FP32 6L student (long 20, `T=14..28`) | — | **`19/20` (95.0%)** agreement (`1.55 pt` mean score diff) |

### Neutral 5-engine WebAssembly edge comparison

To put those numbers in context, the table below compares five real
WebAssembly inference engines measured against Cloudflare Workers' Free
Plan constraints (`<= 3 MiB` gzipped bundle, `<= 128 MiB` RAM,
`<= 10 ms` CPU, static `CompiledWasm` only). Because each engine targets
its own model family (TapePulse's 6-layer `MiniLM-L6` encoder,
`all-MiniLM-L6-v2` INT8, and `Stories-15M` 6-layer decoder from the
[WebAssembly & SIMD128 benchmarks](wasm.md)), the scope column states
the exact workload measured for each row. The TapePulse row is the record of
2026-12-21 above.

| Engine | Measured Workload | `.wasm` Gzip | RAM / Wasm Mem | Live CF Free Plan (`<= 10 ms` CPU) | Free Plan Fit (`3 MiB` gz / `128 MiB` / Static Wasm) |
| --- | --- | ---: | ---: | --- | :---: |
| **Loopty (`TapePulse` `W7A8`)** | 6L `MiniLM-L6` FinBERT (`22.7M`, `T=19..28`) | **`11.49 KiB`** | **`22.52 MiB` Wasm** | **`6–9 ms` / headline** | **PASS** |
| **Loopty (Gen-4 `Q8_0`)** | 6L `Stories-15M` (`32K` vocab, decode) | **`9.52 KiB`** | **`19.1 MiB` Wasm** | **`2,400 tok/s`** (`10 ms` / 24 tok) | **PASS** |
| `llama2.c` (`runq.c` SIMD128) | 6L `Stories-15M` (`32K` vocab, decode) | `3.63 KiB` | `~19 MiB` Wasm | `533 tok/s` (`15 ms` / 8 tok; ~5 tok in `10 ms`) | **PASS** *(hand-written C, Llama-only)* |
| HuggingFace `Candle` (Rust `+simd128`) | 6L `Stories-15M` (`32K` vocab, decode) | `294.2 KiB` | `93 MiB` RSS | `500 tok/s` (`8 ms` / 4 tok) | **PASS** *(tight RAM; OOM on larger models)* |
| `@wllama/wllama` (`llama.cpp` Wasm) | 6L `Stories-15M` (`32K` vocab, decode) | `2.84 MiB` | `297.6 MiB` RSS | Blocked *(dynamic compile / >128 MiB RSS)* | **FAIL** |
| `onnxruntime-web` (INT8 Wasm) | 6L `all-MiniLM-L6-v2` (`22.7M`, `T=16`) | `3.62 MiB` | `388.1 MiB` RSS | Blocked *(>3 MiB gz / dynamic compile / >128 MiB)* | **FAIL** |

Each engine occupies a different trade-off point:

- **`onnxruntime-web`** and **`@wllama/wllama`** support broad model
  catalogs in browsers and desktop runtimes, but their multi-megabyte
  runtimes, dynamic compilation paths and >290 MiB working sets exceed
  serverless free-tier limits.
- **HuggingFace `Candle`** compiles cleanly to static Rust Wasm and runs
  small models on Workers, though its general tensor allocator leaves
  less memory headroom (~93 MiB for a 15M model) and lacks Relaxed-SIMD
  shifted-7-bit lowering.
- **`llama2.c`** is tiny and static, but requires hand-writing C for
  every new architecture and delivers ~4.5× lower edge throughput than
  Loopty's Relaxed-SIMD schedule.
- **Loopty** keeps the model specification in composable `loopty.stdlib.ml`
  primitives, proves every contraction, fusion, layout, demand slice and arena
  bound with ISL, and compiles directly to a 10–12 KiB static `.wasm` binary
  that fits comfortably inside the 10 ms / 128 MiB / 3 MiB serverless envelope.

See [The Zen of Loopty](zen.md) and the
[`idiomatic-loopty` skill](../skills/idiomatic-loopty/SKILL.md) for the
underlying design principles, [WebAssembly & SIMD128](wasm.md) for the full
decoder, embedding and 12-layer FinBERT roofline tables, and [Pipelines &
quantization](pipelines-and-quantization.md) for reference documentation on
`Pipeline`, `fuse_stages`, `prune_dead_slices`, `W7A8` quantization and
`fit_budget`.
