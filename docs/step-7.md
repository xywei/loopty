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
opposite approach: author the classifier kernels in typed Python with
zero hand-written C, verify every loop transformation and memory layout
with ISL, lower shifted 7-bit weights directly to WebAssembly Relaxed
SIMD, and emit a single kilobyte-scale freestanding `.wasm` binary with
a statically planned, liveness-colored arena.

## 1. Write clean kernels with body-local `Arr[...]`

Create `solver_7.py` in an empty directory with [Loopty, Lanky and
NumPy](setup.md) installed. Append the Python blocks in order and run
`python solver_7.py` after each check. Sections 1 through 4 verify every
kernel, contraction, quantization identity and hardware budget on the
CPU with no external Wasm tools. Section 5 emits the zero-glue C driver
and—when `pip install "loopty[wasm]"` (or `clang` + `wasm-ld` / `zig`)
is installed—compiles and runs the standalone `.wasm` binary.

Start with the final two kernels of a BERT sequence classifier: exact
`[CLS]`-only multi-head attention (`cls_only_mha`) and the fused
`tanh` pooler, linear head and softmax (`pooler_tanh_classifier`). A
sequence classifier only consumes token `0` (`[CLS]`) after the last
encoder layer, so the final attention stage only needs row `0` of the
`seq × seq` score matrix:

```text
q0[1, D]  ──┐
            ├──→  cls_only_mha  ──→  out0[1, D]  ──→  tanh(out0)  ──→  logits[3]  ──→  probs[3]
kv[T, 2D] ──┘       (row 0)                           pooler_tanh_classifier
```

Notice the parameter lists below: they contain **only** true inputs and
outputs. Kernel-local temporaries (`s`, `m_buf`, `p`, `l_buf`, `pooled`,
`max_l`, `exps`, `inv_s`) are declared inside the kernel body as
`name: Arr[...]`. Loopty tracks their shapes and lifetimes internally
without leaking scratch buffers into the caller's signature.

```python
from __future__ import annotations

import gzip

import numpy as np
from lanky.ledger import Status
from lanky.terms import dims

from loopty import (
    Arr,
    Fin,
    IslOracle,
    Pipeline,
    Schedule,
    facts_for,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.blocks import encoder_stack, pack_w7a8_r4k16
from loopty.math import abs as l_abs
from loopty.math import exp, fmax, fmin, rint, tanh
from loopty.pipeline import Stage, emit_wasm_pipeline_driver
from loopty.wasm import detect_wasm_runtime, detect_wasm_toolchain

N_HEADS = 2
HEAD_DIM = 8
DIM = N_HEADS * HEAD_DIM  # 16 (divisible by 4 and 16 for W7A8 packing)
N_CLASSES = 3

seq, d, nc, nt, k, m4, nk = dims("seq d nc nt k m4 nk")
```

<!-- include: cls_only_mha -->
```python
@kernel
def cls_only_mha(
    q0: Arr[Fin[1], Fin[DIM], np.float32],
    kv: Arr[Fin[seq], Fin[2 * DIM], np.float32],
    inv_sqrt_d: np.float32,
    out0: Arr[Fin[1], Fin[DIM], np.float32],
):
    """Exact [CLS]-only multi-head attention (row 0 of [seq, seq])."""
    s: Arr[Fin[N_HEADS], Fin[seq], np.float32]
    m_buf: Arr[Fin[N_HEADS], np.float32]
    p: Arr[Fin[N_HEADS], Fin[seq], np.float32]
    l_buf: Arr[Fin[N_HEADS], np.float32]
    for h, j in s.dom:
        s[h, j] = inv_sqrt_d * reduce_sum(
            q0[0, h * HEAD_DIM + e] * kv[j, h * HEAD_DIM + e] for e in Fin[HEAD_DIM]
        )
    for h in m_buf.dom:
        if s.dom[h].size > 0:
            m_buf[h] = reduce_max(s[h, j] for j in s.dom[h])
    for h, j in p.dom:
        p[h, j] = exp(s[h, j] - m_buf[h])
    for h in l_buf.dom:
        if p.dom[h].size > 0:
            l_buf[h] = np.float32(1.0) / reduce_sum(p[h, j] for j in p.dom[h])
    for h in l_buf.dom:
        for e in Fin[HEAD_DIM]:
            out0[0, h * HEAD_DIM + e] = np.float32(0.0)
    for h, j in p.dom:
        for e in Fin[HEAD_DIM]:
            if p.dom[h].size > 0:
                out0[0, h * HEAD_DIM + e] += (p[h, j] * l_buf[h]) * kv[
                    j, DIM + h * HEAD_DIM + e
                ]
```

<!-- include: pooler_tanh_classifier -->
```python
@kernel
def pooler_tanh_classifier(
    pool_pre: Arr[Fin[1], Fin[d], np.float32],
    cls_w: Arr[Fin[nc], Fin[d], np.float32],
    cls_b: Arr[Fin[nc], np.float32],
    logits: Arr[Fin[nc], np.float32],
    probs: Arr[Fin[nc], np.float32],
):
    """Fused BERT [CLS] tanh pooler, linear head, and softmax."""
    pooled: Arr[Fin[d], np.float32]
    max_l: Arr[Fin[1], np.float32]
    exps: Arr[Fin[nc], np.float32]
    inv_s: Arr[Fin[1], np.float32]
    for e in pooled.dom:
        pooled[e] = tanh(pool_pre[0, e])
    for c in logits.dom:
        logits[c] = (
            reduce_sum(pooled[e] * cls_w[c, e] for e in pooled.dom) + cls_b[c]
        )
    for k0 in max_l.dom:
        if logits.dom.size > 0:
            max_l[k0] = reduce_max(logits[c] for c in logits.dom)
    for c in exps.dom:
        exps[c] = exp(logits[c] - max_l[0])
    for k0 in inv_s.dom:
        if exps.dom.size > 0:
            inv_s[k0] = np.float32(1.0) / reduce_sum(exps[c] for c in exps.dom)
    for c in probs.dom:
        probs[c] = exps[c] * inv_s[0]
```

Before touching any schedule, ask `IslOracle` to check every domain
guard and array bound in both kernels, then run them natively in Python
on a small `seq = 6`, `DIM = 16` fixture and compare against an
independent NumPy expression. Filling outputs with `NaN` ensures every
output entry is actually written.

```python
for knl in (cls_only_mha, pooler_tanh_classifier):
    facts = facts_for(knl.term, IslOracle())
    refuted = [f for f in facts if f.status is Status.REFUTED]
    assert not refuted, refuted
    print(f"{knl.term.name}: {len(facts)} ISL obligations, 0 REFUTED")

rng = np.random.default_rng(7)
T = 6
q0 = (rng.standard_normal((1, DIM)) * 0.5).astype(np.float32)
kv = (rng.standard_normal((T, 2 * DIM)) * 0.5).astype(np.float32)
inv_sqrt_d = np.float32(1.0 / np.sqrt(HEAD_DIM))

out0 = np.full((1, DIM), np.nan, dtype=np.float32)
cls_only_mha(q0, kv, inv_sqrt_d, out0)

qh = q0.reshape(N_HEADS, HEAD_DIM)
kh = kv[:, :DIM].reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
vh = kv[:, DIM:].reshape(T, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
scores_ref = np.einsum("hd,hjd->hj", qh, kh) * inv_sqrt_d
scores_ref -= scores_ref.max(axis=-1, keepdims=True)
probs_attn = np.exp(scores_ref)
probs_attn /= probs_attn.sum(axis=-1, keepdims=True)
out0_ref = np.einsum("hj,hjd->hd", probs_attn, vh).reshape(1, DIM).astype(np.float32)
np.testing.assert_allclose(out0, out0_ref, atol=1e-5, rtol=1e-5)

cls_w = (rng.standard_normal((N_CLASSES, DIM)) * 0.3).astype(np.float32)
cls_b = (rng.standard_normal((N_CLASSES,)) * 0.1).astype(np.float32)
logits = np.full((N_CLASSES,), np.nan, dtype=np.float32)
probs = np.full((N_CLASSES,), np.nan, dtype=np.float32)
pooler_tanh_classifier(out0, cls_w, cls_b, logits, probs)

pooled_ref = np.tanh(out0_ref[0])
logits_ref = pooled_ref @ cls_w.T + cls_b
exps_ref = np.exp(logits_ref - logits_ref.max())
probs_ref = exps_ref / exps_ref.sum()
np.testing.assert_allclose(logits, logits_ref, atol=1e-5, rtol=1e-5)
np.testing.assert_allclose(probs, probs_ref, atol=1e-5, rtol=1e-5)
print("Native Python probs:", np.round(probs, 4))
```

```text
cls_only_mha: 79 ISL obligations, 0 REFUTED
pooler_tanh_classifier: 32 ISL obligations, 0 REFUTED
Native Python probs: [0.3477 0.3348 0.3175]
```

## 2. Contract temporaries & fuse loops

As written, `cls_only_mha` executes six separate loops over `h` and
keeps four head-indexed temporaries alive across all heads: `s[nh, seq]`,
`p[nh, seq]`, `m_buf[nh]` and `l_buf[nh]`. Every head is independent, so
fusing the six `h` loops finishes head `0` completely before head `1`
begins. Once fused, ISL proves we can contract `s` and `p` from
`[nh, seq]` down to `[seq]` and collapse `m_buf` and `l_buf` into scalar
registers:

```text
Unfused     for h: build s[h,:]  →  for h: max m[h]  →  for h: exp p[h,:]  → ...
            scratch: 2 · nh · seq + 2 · nh  floats

Fused +     for h:
Contracted    build s[:]  →  scalar m  →  exp p[:]  →  scalar l  →  accum out0[h]
            scratch: 2 · seq  floats + 2 scalar registers  (independent of nh!)
```

Construct `Schedule(cls_only_mha, target="wasm")`, fuse the six `h`
loops, contract all four body-local arrays, and vectorize the
exponential loop over `j`. Check that ISL discharges every schedule
obligation with `0 REFUTED`.

```python
kc = cls_only_mha
s_cls_contracted = (
    Schedule(kc, target="wasm")
    .fuse(kc.h[0], kc.h[1], kc.h[2], kc.h[3], kc.h[4], kc.h[5])
    .contract(kc.s, lambda h, j: j)
    .contract(kc.m_buf, lambda h: 0)
    .contract(kc.p, lambda h, j: j)
    .contract(kc.l_buf, lambda h: 0)
)
s_cls = s_cls_contracted.vectorize(kc.p.j)
refuted_s = [f for f in s_cls.facts() if f.status is Status.REFUTED]
assert not refuted_s, refuted_s
print(f"Contracted cls_only_mha: {len(s_cls.facts())} schedule facts, 0 REFUTED")
```

```text
Contracted cls_only_mha: 12 schedule facts, 0 REFUTED
```

Step through the trace below to follow slot `3` of `s`. In the fused
schedule, head `0` writes `s[3]`, reads it during the max and
exponential passes, and finishes before head `1` overwrites the same
slot.

<div id="trace"></div>

## 3. Shift 7-bit weights for Relaxed SIMD (`W7A8`)

Matrix multiplications account for more than 85% of transformer
inference time. Standard FP32 weights for `MiniLM-L6` take ~91 MiB and
stream too slowly across single-threaded edge DRAM. Quantizing weights
to signed 8-bit integers cuts memory by 4×, but WebAssembly Relaxed
SIMD's fastest integer dot-product instruction,
`i32x4.relaxed_dot_i8x16_i7x16_add_s` (opcode `0x113`, mapping to
`vpdpbusd` on x86 AVX-VNNI and `sdot`/`udot` on ARM), multiplies a
**signed** 8-bit lane by an **unsigned 7-bit** lane in `[0, 127]`.

We can quantize every weight row symmetrically to signed 7-bit integers
`w_s7 ∈ [-64, 63]` and shift them offline into unsigned 7-bit storage
`w_u7 = w_s7 + 64 ∈ [0, 127]`. For any quantized activation row
`x_q ∈ [-127, 127]`, the dot product splits cleanly by linearity:

```text
Σ_k x_q[k] · w_s7[k]  =  Σ_k x_q[k] · (w_u7[k] − 64)
                      =  dot(x_q, w_u7) − 64 · Σ_k x_q[k]
```

Because `x_sum[p] = Σ_k x_q[p, k]` depends only on the activation row
`p`, it is computed once during per-row activation quantization
(`quant_row_i8`). Every inner 16-byte dot product in `w7a8_gemm` now
takes signed `int8` activations and unsigned 7-bit `uint8` weights in
`[0, 127]`—unlocking `i32x4.relaxed_dot_i8x16_i7x16_add_s` across four
packed output rows at a time with **no per-lane sign-extension** and
**no inner-loop horizontal sums**.

<!-- include: quant_row_i8 -->
```python
@kernel
def quant_row_i8(
    x: Arr[Fin[nt], Fin[k], np.float32],
    x_q: Arr[Fin[nt], Fin[k], np.int8],
    x_scale: Arr[Fin[nt], np.float32],
    x_sum: Arr[Fin[nt], np.int32],
):
    """Per-row dynamic symmetric int8 quantization and int32 row sum."""
    amax: Arr[Fin[nt], np.float32]
    inv_s: Arr[Fin[nt], np.float32]
    for p in x_scale.dom:
        amax[p] = np.float32(0.0)
        for j1 in x.dom[p]:
            amax[p] = fmax(amax[p], l_abs(x[p, j1]))
        x_scale[p] = fmax(amax[p] / np.float32(127.0), np.float32(1e-30))
        inv_s[p] = np.float32(1.0) / x_scale[p]
        for j2 in x_q.dom[p]:
            x_q[p, j2] = np.int8(0) + rint(
                fmin(
                    fmax(x[p, j2] * inv_s[p], np.float32(-127.0)),
                    np.float32(127.0),
                )
            )
        x_sum[p] = reduce_sum(np.int32(0) + x_q[p, j3] for j3 in x_q.dom[p])
```

<!-- include: w7a8_gemm -->
```python
@kernel
def w7a8_gemm(
    w_u7: Arr[Fin[m4], Fin[nk], Fin[4], Fin[16], np.uint8],
    w_scale: Arr[Fin[m4], Fin[4], np.float32],
    bias: Arr[Fin[m4], Fin[4], np.float32],
    x_q: Arr[Fin[nt], Fin[16 * nk], np.int8],
    x_scale: Arr[Fin[nt], np.float32],
    x_sum: Arr[Fin[nt], np.int32],
    out: Arr[Fin[nt], Fin[4 * m4], np.float32],
):
    """Shifted 7-bit weight x int8 activation GEMM on 4x16 packed tiles."""
    for t in w_scale.dom:
        for p in x_scale.dom:
            for r in w_scale.dom[t]:
                out[p, 4 * t + r] = bias[t, r] + (
                    w_scale[t, r]
                    * x_scale[p]
                    * (
                        reduce_sum(
                            (np.int32(0) + w_u7[t, kb, r, j])
                            * (np.int32(0) + x_q[p, 16 * kb + j])
                            for kb in w_u7.dom[t]
                            for j in w_u7.dom[t, kb, r]
                        )
                        - np.int32(64) * x_sum[p]
                    )
                )
```

Pack an FP32 weight matrix into the `[m4, nk, 4, 16]` tile layout with
`pack_w7a8_r4k16`, verify that the shifted integer identity is bit-exact,
and check `quant_row_i8` + `w7a8_gemm` against FP32 `out0 @ w_fp32.T +
b_fp32`.

```python
for knl in (quant_row_i8, w7a8_gemm):
    facts = facts_for(knl.term, IslOracle())
    assert not [f for f in facts if f.status is Status.REFUTED]

w_fp32 = (rng.standard_normal((DIM, DIM)) * 0.4).astype(np.float32)
b_fp32 = (rng.standard_normal((DIM,)) * 0.05).astype(np.float32)
w_u7, w_scale = pack_w7a8_r4k16(w_fp32)
b_r4 = np.ascontiguousarray(b_fp32.reshape(DIM // 4, 4))
assert int(w_u7.min()) >= 0 and int(w_u7.max()) <= 127

x_q = np.empty((1, DIM), dtype=np.int8)
x_scale = np.empty((1,), dtype=np.float32)
x_sum = np.empty((1,), dtype=np.int32)
quant_row_i8(out0, x_q, x_scale, x_sum)

# Shifted 7-bit identity is bit-exact in int32 arithmetic
w_u7_2d = w_u7.transpose(0, 2, 1, 3).reshape(DIM, DIM).astype(np.int32)
dot_u7 = x_q.astype(np.int32) @ w_u7_2d.T
dot_s7 = x_q.astype(np.int32) @ (w_u7_2d - 64).T
np.testing.assert_array_equal(dot_u7 - 64 * x_sum[:, None], dot_s7)

pool_pre = np.empty((1, DIM), dtype=np.float32)
w7a8_gemm(w_u7, w_scale, b_r4, x_q, x_scale, x_sum, pool_pre)
pool_pre_ref = (out0 @ w_fp32.T + b_fp32).astype(np.float32)
cos = float(
    np.dot(pool_pre.ravel(), pool_pre_ref.ravel())
    / (np.linalg.norm(pool_pre) * np.linalg.norm(pool_pre_ref))
)
assert cos > 0.999
print(f"W7A8 shifted identity exact | cosine vs FP32: {cos:.6f}")
```

```text
W7A8 shifted identity exact | cosine vs FP32: 0.999966
```

## 4. Compose a multi-layer `Pipeline` with ISL `[CLS]` demand slicing

Now scale up to the full 6-layer `MiniLM-L6` encoder geometry
(`n_layers = 6`, `d_model = 384`, `d_ff = 1536`, `seq_len = 28`,
Post-LN LayerNorm, GELU) using `encoder_stack(...)`. Notice that we
declare zero `ScratchBuffer` objects and pass zero `scratch=` arguments:
`Pipeline` auto-infers every internal buffer directly from stage
connections.

Because the sentiment head reads only token `0` (`[CLS]`) from the
encoder output, call `pipe.prune_dead_slices({out_name: {0: (0, 1)}})`.
ISL propagates that single-row demand backward through the layer loop,
peels the final layer, and narrows every dead token slice—cutting
**14.09% of total encoder FLOPs** across 11 pruned stages with zero
approximation. Next, run `fit_budget(...)` against the
`wasm_relaxed_simd` hardware roofline to confirm the quantized model
clears the **10 ms CPU / 128 MiB RAM** ceiling before compiling.

```python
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
pruned, slice_report = stack.prune_dead_slices(
    {out_name: {0: (0, 1)}},
    size_hints={"T": 28, "D": 384, "D_ff": 1536},
)
flop_cut_pct = round(100.0 * slice_report.flop_reduction_ratio, 2)
assert len(slice_report.pruned_stages) == 11
assert flop_cut_pct == 14.09

budget = pruned.fit_budget(
    max_ms=10.0,
    max_mem_mb=128.0,
    device="wasm_relaxed_simd",
    shape_hints={"T": 28, "D": 384, "D_ff": 1536},
    precision_candidates=("Q8_0", "Q4_0"),
    output_demand={out_name: {0: (0, 1)}},
)
assert budget.fits
print(
    f"ISL [CLS] slicing: {len(slice_report.pruned_stages)} stages pruned, "
    f"{flop_cut_pct:.2f}% FLOP cut"
)
print(
    f"Roofline budget ({budget.device}): fits={budget.fits}, "
    f"est={budget.est_ms:.2f} ms / 10.00 ms, "
    f"mem={budget.est_mem_mb:.2f} MB / 128.00 MB, tiles={budget.tile_widths}"
)
```

```text
ISL [CLS] slicing: 11 stages pruned, 14.09% FLOP cut
Roofline budget (wasm_relaxed_simd): fits=True, est=4.63 ms / 10.00 ms, mem=10.24 MB / 128.00 MB, tiles=(12, 4, 1)
```

## 5. Compile to freestanding WebAssembly with zero glue

Now wire our four verified kernels—`cls_only_mha`, `quant_row_i8`,
`w7a8_gemm` and `pooler_tanh_classifier`—into a single multi-stage
`Pipeline` with `alignment=16`. Again, internal buffers (`attn_out`,
`act_q`, `act_scale`, `act_sum`, `pool_pre`) are inferred automatically
with zero `ScratchBuffer` boilerplate.

`Pipeline` computes each internal buffer's liveness interval
`[first_write, last_read]`, graph-colors non-overlapping buffers onto
shared 16-byte-aligned linear-memory offsets, and synthesizes a
freestanding C99 driver invoking every kernel inside WebAssembly with
zero host↔Wasm crossings.

```text
Stage 0  cls_attn      writes attn_out [64 B] ──┐
Stage 1  quant_attn    reads attn_out, writes act_q/scale/sum [48 B] ──┐
Stage 2  pool_dense    reads act_*, writes pool_pre [64 B] (reuses attn_out slot!)
Stage 3  head          reads pool_pre, writes logits[3], probs[3]
```

First inspect the static 16-byte-aligned arena plan and synthesized C
driver (which needs no external compiler). Then, when a WebAssembly
toolchain (`ziglang` via `pip install "loopty[wasm]"`, or `clang` +
`wasm-ld`) is available, call `mini_pipe.compile_wasm(relaxed_simd=True)`,
decode the binary's `0xFD` SIMD128 / Relaxed-SIMD opcodes, and run it
live against our native Python reference.

```python
s_pool = Schedule(pooler_tanh_classifier, target="wasm").vectorize(
    pooler_tanh_classifier.pooled.e
)
mini_pipe = Pipeline(
    "mini_cls_classifier",
    stages=[
        Stage(
            s_cls,
            args={
                "q0": "q0",
                "kv": "kv",
                "inv_sqrt_d": "inv_sqrt_d",
                "out0": "attn_out",
            },
            name="cls_attn",
        ),
        Stage(
            Schedule(quant_row_i8, target="wasm"),
            args={
                "x": "attn_out",
                "x_q": "act_q",
                "x_scale": "act_scale",
                "x_sum": "act_sum",
            },
            name="quant_attn",
        ),
        Stage(
            Schedule(w7a8_gemm, target="wasm"),
            args={
                "w_u7": "pool_w_u7",
                "w_scale": "pool_w_scale",
                "bias": "pool_b",
                "x_q": "act_q",
                "x_scale": "act_scale",
                "x_sum": "act_sum",
                "out": "pool_pre",
            },
            name="pool_dense",
        ),
        Stage(
            s_pool,
            args={
                "pool_pre": "pool_pre",
                "cls_w": "cls_w",
                "cls_b": "cls_b",
                "logits": "logits",
                "probs": "probs",
            },
            name="head",
        ),
    ],
    inputs=("q0", "kv", "pool_w_u7", "pool_w_scale", "pool_b", "cls_w", "cls_b"),
    outputs=("logits", "probs"),
    alignment=16,
)

hints = {
    "seq": T,
    "nt": 1,
    "k": DIM,
    "m4": DIM // 4,
    "nk": DIM // 16,
    "d": DIM,
    "nc": N_CLASSES,
}
unique_scheds, driver_c, layout = emit_wasm_pipeline_driver(
    mini_pipe,
    entry_name="classify_mini",
    shape_hints=hints,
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
    mod = mini_pipe.compile_wasm(
        entry_name="classify_mini",
        shape_hints=hints,
        alignment=16,
        weight_table_arg=False,
        relaxed_simd=True,
    )
    assert mod.verify_layout()
    gz = len(gzip.compress(mod.wasm_bytes, 9))
    rdot = mod.simd_opcode_breakdown.get("i32x4.relaxed_dot_i8x16_i7x16_add_s", 0)
    rmadd = mod.simd_opcode_breakdown.get("f32x4.relaxed_madd", 0)
    assert rdot > 0 and rmadd > 0
    print(
        f"Compiled Wasm: {mod.size_bytes} B raw / {gz} B gz | "
        f"{mod.simd_opcode_count} v128 ops (relaxed_dot={rdot}, relaxed_madd={rmadd})"
    )
    if detect_wasm_runtime() is not None:
        res = mod.run(
            q0=q0,
            kv=kv,
            pool_w_u7=w_u7,
            pool_w_scale=w_scale,
            pool_b=b_r4,
            cls_w=cls_w,
            cls_b=cls_b,
            inv_sqrt_d=inv_sqrt_d,
            seq=T,
            nt=1,
            k=DIM,
            m4=DIM // 4,
            nk=DIM // 16,
            d=DIM,
            nc=N_CLASSES,
        )
        logits_q_ref = np.full((N_CLASSES,), np.nan, dtype=np.float32)
        probs_q_ref = np.full((N_CLASSES,), np.nan, dtype=np.float32)
        pooler_tanh_classifier(pool_pre, cls_w, cls_b, logits_q_ref, probs_q_ref)
        np.testing.assert_allclose(res["logits"], logits_q_ref, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(res["probs"], probs_q_ref, atol=1e-4, rtol=1e-4)
        err = float(np.max(np.abs(res["probs"] - probs_q_ref)))
        print(f"Live Wasm parity OK: max_abs_err(probs) = {err:.2e}")
else:
    print("Install loopty[wasm] (or clang + wasm-ld) to compile and run .wasm live.")
```

With `ziglang` and Node.js V8 installed, the four-stage classifier
compiles and verifies live:

```text
Static 16B-aligned arena: 1648 B total | scratch 192 B vs 448 B naive
Compiled Wasm: 9518 B raw / 3637 B gz | 533 v128 ops (relaxed_dot=12, relaxed_madd=31)
Live Wasm parity OK: max_abs_err(probs) = 5.96e-08
```

Notice three concrete checks from the output above:

1. **Liveness coloring** shrinks the intermediate scratch from 448 B to
   192 B (a 57% reduction), with every buffer slot verified disjoint and
   16-byte aligned by `layout.verify()`.
2. **Real Relaxed-SIMD codegen** is verified directly on the WebAssembly
   Code section: `12` `i32x4.relaxed_dot_i8x16_i7x16_add_s` (`0x113`)
   instructions and `31` `f32x4.relaxed_madd` instructions inside a
   `3.55 KiB` gzipped binary.
3. **Bit-level parity**: live V8 WebAssembly probabilities match the
   native Python specification to `5.96e-08`.

The full example `step_7.py` also accepts `--emit-driver` to print the
synthesized freestanding C99 driver and `--save dist/mini_cls` to write
`.wasm`, `.layout.json`, `.mjs`, `.worker.js` and `wrangler.toml`.

## 6. Full-scale case study: TapePulse & 5-engine edge comparison

**[TapePulse](https://github.com/xywei/tape-pulse)** (MIT) applies this
exact Loopty pipeline to a full 6-layer `MiniLM-L6` financial headline
sentiment classifier (`22.7M` parameters, distilled to `86.44%`
Financial PhraseBank held-out test accuracy / `85.09%` Macro-F1 /
`92.48%` teacher agreement) deployed live on the **Cloudflare Workers
Free Plan** with **0 lines of hand-written C**.

```text
Public financial RSS feeds  ──(1-min Cron)──→  Cloudflare Worker (Free Plan ≤ 10 ms CPU)
                                                ├── finbert_l6_w7.wasm (13.73 KiB gz, 0 lines C)
                                                ├── finbert_l6_w7.layout.json (22.43 MiB arena)
                                                ├── finbert_l6_w7.bin (21.81 MiB Static Asset)
                                                └── POST /api/score → 6–9 ms CPU, 0 DB writes
```

### Live Cloudflare Workers Free Plan measurements (`TapePulse`)

Every resource below was measured live via `wrangler tail --format json`
server-side `cpuTime` on Cloudflare Workers Free Plan (`HTTP 200`,
`outcome: "ok"`):

| Metric / Resource | Free Plan Limit | TapePulse (Loopty `W7A8`) |
| --- | --- | --- |
| Hand-written C / glue code | — | **`0` lines** (`10` Loopty `@kernel`s) |
| Formal ISL obligations | — | **`716` obligations, `0 REFUTED`** |
| `.wasm` binary (`finbert_l6_w7.wasm`) | — | **`13.73 KiB` gz** (`42.40 KiB` raw, `2,833` SIMD128 ops) |
| Total Worker bundle upload | `3,072 KiB` gz | **`29.71 KiB` gz** (`124.84 KiB` raw, `0.97%` of cap) |
| Packed `W7A8` weight file (`TPW7`) | `25.00 MiB` asset | **`21.81 MiB`** (served free via Static Assets) |
| Wasm linear memory | `128 MiB` RAM | **`22.56 MiB`** (`656 KiB` liveness-colored scratch vs `1,395 KiB` naive, `-53%`) |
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
the exact workload measured for each row.

| Engine | Measured Workload | `.wasm` Gzip | RAM / Wasm Mem | Live CF Free Plan (`<= 10 ms` CPU) | Free Plan Fit (`3 MiB` gz / `128 MiB` / Static Wasm) |
| --- | --- | ---: | ---: | --- | :---: |
| **Loopty (`TapePulse` `W7A8`)** | 6L `MiniLM-L6` FinBERT (`22.7M`, `T=19..28`) | **`13.73 KiB`** | **`22.56 MiB` Wasm** | **`6–9 ms` / headline** | **PASS** |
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
- **Loopty** keeps the model specification in typed Python, proves every
  contraction, layout and arena bound with ISL, and compiles directly to
  a 10–14 KiB static `.wasm` binary that fits comfortably inside the
  10 ms / 128 MiB / 3 MiB serverless envelope.

See [WebAssembly & SIMD128](wasm.md) for the full decoder, embedding and
12-layer FinBERT roofline tables, and [Pipelines &
quantization](pipelines-and-quantization.md) for reference documentation
on `Pipeline`, `prune_dead_slices`, `W7A8` quantization and `fit_budget`.
