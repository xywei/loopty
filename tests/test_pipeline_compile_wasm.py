"""Tests for Pipeline.compile_wasm, static Wasm arena planning, and V8 parity."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from loopty import (
    Arr,
    Dim,
    Pipeline,
    Schedule,
    dims,
    encoder_stack,
    kernel,
    reduce_sum,
)
from loopty.pipeline import (
    BufferSpec,
    DynamicDimHook,
    LoopStage,
    ScratchBuffer,
    SliceRef,
    Stage,
    WasmArenaLayout,
    WasmBufferSlot,
    WasmPipelineModule,
    compile_pipeline_wasm,
    emit_wasm_pipeline_driver,
    plan_wasm_arena,
)
from loopty.wasm import detect_wasm_toolchain

HAS_TOOLCHAIN = detect_wasm_toolchain() is not None
HAS_NODE = shutil.which("node") is not None

N = Dim("N")
T, D = dims("T D")


# ---------------------------------------------------------------------------
# Test kernels
# ---------------------------------------------------------------------------


@kernel
def scale_1d(
    x: Arr[N, np.float32],
    alpha: np.float32,
    out: Arr[N, np.float32],
):
    for i in out.dom:
        out[i] = x[i] * alpha


@kernel
def add_bias_1d(
    x: Arr[N, np.float32],
    bias: Arr[N, np.float32],
    out: Arr[N, np.float32],
):
    for i in out.dom:
        out[i] = x[i] + bias[i]


@kernel
def relu_1d(
    x: Arr[N, np.float32],
    out: Arr[N, np.float32],
):
    for i in out.dom:
        out[i] = x[i] if x[i] > np.float32(0.0) else np.float32(0.0)


@kernel
def linear_bias_relu_1d(
    x: Arr[D, np.float32],
    w: Arr[D, D, np.float32],
    bias: Arr[D, np.float32],
    out: Arr[D, np.float32],
):
    for o in out.dom:
        out[o] = bias[o] + reduce_sum(x[k] * w[o, k] for k in x.dom)
    for o in out.dom:
        out[o] = out[o] if out[o] > np.float32(0.0) else np.float32(0.0)


@kernel
def row_scale_2d(
    x: Arr[T, D, np.float32],
    scale: np.float32,
    out: Arr[T, D, np.float32],
):
    for t, d in out.dom:
        out[t, d] = x[t, d] * scale


@kernel
def row_add_const_2d(
    x: Arr[T, D, np.float32],
    c: np.float32,
    out: Arr[T, D, np.float32],
):
    for t, d in out.dom:
        out[t, d] = x[t, d] + c


def _make_three_stage_pipeline() -> Pipeline:
    return Pipeline(
        "scale_bias_relu",
        [
            Stage(
                Schedule(scale_1d, target="wasm").vectorize(scale_1d.out.i),
                args={"x": "x", "alpha": "alpha", "out": "t1"},
                name="scale",
            ),
            Stage(
                Schedule(add_bias_1d, target="wasm").vectorize(add_bias_1d.out.i),
                args={"x": "t1", "bias": "bias", "out": "t2"},
                name="add_bias",
            ),
            Stage(
                Schedule(relu_1d, target="wasm").vectorize(relu_1d.out.i),
                args={"x": "t2", "out": "out"},
                name="relu",
            ),
        ],
        inputs={
            "x": BufferSpec("x", shape=("N",), dtype=np.float32),
            "bias": BufferSpec("bias", shape=("N",), dtype=np.float32),
            "alpha": BufferSpec("alpha", dtype=np.float32, is_scalar=True),
        },
        outputs={"out": BufferSpec("out", shape=("N",), dtype=np.float32)},
        scratch={
            "t1": ScratchBuffer("t1", shape=("N",), dtype=np.float32),
            "t2": ScratchBuffer("t2", shape=("N",), dtype=np.float32),
        },
    )


def _make_deep_chain_pipeline(n_stages: int = 5) -> Pipeline:
    """Sequential chain with non-overlapping scratch buffers for reuse tests."""
    stages = []
    scratch: dict[str, ScratchBuffer] = {}
    prev = "x"
    for i in range(n_stages):
        is_last = i == n_stages - 1
        dst = "out" if is_last else f"s{i}"
        if not is_last:
            scratch[dst] = ScratchBuffer(dst, shape=("N",), dtype=np.float32)
        stages.append(
            Stage(
                relu_1d if i % 2 == 1 else add_bias_1d,
                args=(
                    {"x": prev, "out": dst}
                    if i % 2 == 1
                    else {"x": prev, "bias": "bias", "out": dst}
                ),
                name=f"st_{i}",
            )
        )
        prev = dst
    return Pipeline(
        "deep_chain",
        stages,
        inputs={
            "x": BufferSpec("x", shape=("N",), dtype=np.float32),
            "bias": BufferSpec("bias", shape=("N",), dtype=np.float32),
        },
        outputs={"out": BufferSpec("out", shape=("N",), dtype=np.float32)},
        scratch=scratch,
    )


def _make_unrolled_mlp_pipeline(n_layers: int = 4, d: int = 8) -> Pipeline:
    """Multi-layer flat pipeline with distinct per-layer weights w_0..w_{L-1}."""
    stages: list[Stage] = []
    inputs: dict[str, BufferSpec] = {
        "x": BufferSpec("x", shape=(d,), dtype=np.float32),
    }
    scratch: dict[str, ScratchBuffer] = {}
    prev = "x"
    for i in range(n_layers):
        inputs[f"w_{i}"] = BufferSpec(f"w_{i}", shape=(d, d), dtype=np.float32)
        inputs[f"bias_{i}"] = BufferSpec(f"bias_{i}", shape=(d,), dtype=np.float32)
        dst = "out" if i == n_layers - 1 else f"h_{i}"
        if dst != "out":
            scratch[dst] = ScratchBuffer(dst, shape=(d,), dtype=np.float32)
        stages.append(
            Stage(
                linear_bias_relu_1d,
                args={"x": prev, "w": f"w_{i}", "bias": f"bias_{i}", "out": dst},
                name=f"layer_{i}",
            )
        )
        prev = dst
    return Pipeline(
        "unrolled_mlp",
        stages,
        inputs=inputs,
        outputs={"out": BufferSpec("out", shape=(d,), dtype=np.float32)},
        scratch=scratch,
        size_hints={"D": d},
    )


def _np_encoder_reference(
    h_in: np.ndarray,
    weights: dict[str, np.ndarray],
    *,
    eps: float = 1e-5,
) -> np.ndarray:
    """Pure-NumPy post-norm BERT/FinBERT encoder reference."""
    h = h_in.astype(np.float32).copy()
    n_layers = weights["w_q"].shape[0]
    d_model = h.shape[1]
    inv_sqrt_d = np.float32(1.0 / np.sqrt(float(d_model)))

    def ln(x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + np.float32(eps)) * g + b

    def gelu(x: np.ndarray) -> np.ndarray:
        return (
            np.float32(0.5)
            * x
            * (
                np.float32(1.0)
                + np.tanh(
                    np.float32(0.79788456)
                    * (x + np.float32(0.044715) * x * x * x)
                )
            )
        )

    for li in range(n_layers):
        q = h @ weights["w_q"][li].T
        k = h @ weights["w_k"][li].T
        v = h @ weights["w_v"][li].T
        scores = (q @ k.T) * inv_sqrt_d
        m = scores.max(axis=-1, keepdims=True)
        e = np.exp(scores - m)
        probs = e / e.sum(axis=-1, keepdims=True)
        sv = probs @ v
        attn_out = sv @ weights["w_o"][li].T
        mid = ln(attn_out + h, weights["ln1_g"][li], weights["ln1_b"][li])
        ffn_hid = mid @ weights["w_up"][li].T
        ffn_act = gelu(ffn_hid)
        ffn_out = ffn_act @ weights["w_down"][li].T
        h = ln(ffn_out + mid, weights["ln2_g"][li], weights["ln2_b"][li])
    return h


def _run_wasm_in_node_from_layout(
    wasm_bytes: bytes,
    layout_json: dict[str, Any],
    *,
    entry_name: str,
    buffers: dict[str, np.ndarray],
    scalars: list[int | float],
    separate_weight_table: bool = False,
) -> dict[str, np.ndarray]:
    """Execute compiled pipeline ``.wasm`` live in Node V8 using ``layout_json``."""
    import tempfile

    node_bin = shutil.which("node")
    assert node_bin is not None

    node_script = r"""
const fs = require("fs");
const meta = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const wasmBytes = fs.readFileSync(meta.wasmPath);
const layout = meta.layout;

(async () => {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const exports = instance.exports;
  const memory = exports.memory;
  const fn = exports[meta.entryName];
  if (typeof fn !== "function") {
    throw new Error("Missing Wasm export: " + meta.entryName);
  }
  const align = layout.alignment;
  const alignUp = (x) => (x + align - 1) & ~(align - 1);
  const heapBase = exports.__heap_base ? Number(exports.__heap_base.value) : 65536;
  const arenaPtr = alignUp(heapBase);
  let cursor = alignUp(arenaPtr + Math.max(layout.total_bytes, align));

  let wtPtr = 0;
  const separateWeightPtrs = {};
  if (meta.separateWeightTable && layout.weight_table.length > 0) {
    for (const wName of layout.weight_table) {
      const slot = layout.slots[wName];
      separateWeightPtrs[wName] = cursor;
      cursor = alignUp(cursor + Math.max(slot.nbytes, align));
    }
    wtPtr = cursor;
    cursor = alignUp(wtPtr + layout.weight_table.length * 4);
  }

  if (cursor > memory.buffer.byteLength) {
    memory.grow(Math.ceil((cursor - memory.buffer.byteLength) / 65536));
  }
  const memU8 = new Uint8Array(memory.buffer);
  memU8.fill(0, arenaPtr, cursor);

  for (const [name, binPath] of Object.entries(meta.inputFiles)) {
    const raw = fs.readFileSync(binPath);
    const slot = layout.slots[name];
    if (meta.separateWeightTable && separateWeightPtrs[name] !== undefined) {
      // Write weight ONLY to the separate weight region (leaving arena slot zeroed!)
      memU8.set(raw, separateWeightPtrs[name]);
    } else {
      memU8.set(raw, arenaPtr + slot.offset);
    }
  }

  if (wtPtr !== 0) {
    const wtView = new Int32Array(memory.buffer, wtPtr, layout.weight_table.length);
    for (let i = 0; i < layout.weight_table.length; i++) {
      wtView[i] = separateWeightPtrs[layout.weight_table[i]];
    }
  }

  fn(arenaPtr, wtPtr, ...meta.scalars);

  const memOut = new Uint8Array(memory.buffer);
  for (const outName of layout.outputs) {
    const slot = layout.slots[outName];
    const start = arenaPtr + slot.offset;
    const slice = memOut.subarray(start, start + slot.nbytes);
    fs.writeFileSync(meta.outputFiles[outName], Buffer.from(slice));
  }
})().catch((err) => {
  process.stderr.write(String(err && err.stack || err) + "\n");
  process.exit(1);
});
"""

    with tempfile.TemporaryDirectory(prefix="loopty_v8_pipe_") as tmpdir:
        tmp = Path(tmpdir)
        wasm_path = tmp / "pipeline.wasm"
        script_path = tmp / "run.cjs"
        meta_path = tmp / "meta.json"
        wasm_path.write_bytes(wasm_bytes)
        script_path.write_text(node_script, encoding="utf-8")

        input_files: dict[str, str] = {}
        for name, arr in buffers.items():
            p = tmp / f"in_{name}.bin"
            p.write_bytes(np.ascontiguousarray(arr).tobytes(order="C"))
            input_files[name] = str(p)

        output_files: dict[str, str] = {}
        for out_name in layout_json["outputs"]:
            output_files[out_name] = str(tmp / f"out_{out_name}.bin")

        meta = {
            "wasmPath": str(wasm_path),
            "entryName": entry_name,
            "layout": layout_json,
            "inputFiles": input_files,
            "outputFiles": output_files,
            "scalars": scalars,
            "separateWeightTable": separate_weight_table,
        }
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

        proc = subprocess.run(
            [node_bin, str(script_path), str(meta_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Node V8 execution failed:\n{proc.stderr}")

        out: dict[str, np.ndarray] = {}
        for out_name in layout_json["outputs"]:
            slot = layout_json["slots"][out_name]
            raw = Path(output_files[out_name]).read_bytes()
            out[out_name] = (
                np.frombuffer(raw, dtype=np.dtype(slot["dtype"]))
                .reshape(tuple(slot["shape"]))
                .copy()
            )
        return out


# ---------------------------------------------------------------------------
# 1. Lazy import boundary tests
# ---------------------------------------------------------------------------


def test_wasm_driver_lazy_import_boundary() -> None:
    """Importing ``loopty._pipeline.wasm_driver`` loads zero heavy dependencies."""
    probe = """import sys
import loopty._pipeline.wasm_driver as wd
heavy = ('loopy', 'islpy', 'numpy', 'pyopencl', 'lanky', 'wasmtime', 'ziglang')
loaded = [m for m in heavy if m in sys.modules]
assert not loaded, f"unexpected eager imports: {loaded}"
assert hasattr(wd, 'WasmBufferSlot')
assert hasattr(wd, 'WasmArenaLayout')
assert hasattr(wd, 'plan_wasm_arena')
assert hasattr(wd, 'emit_wasm_pipeline_driver')
assert hasattr(wd, 'compile_pipeline_wasm')
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# ---------------------------------------------------------------------------
# 2. Static 16-byte-aligned Wasm arena planning tests
# ---------------------------------------------------------------------------


def test_plan_wasm_arena_alignment_reuse_and_json() -> None:
    pipe = _make_deep_chain_pipeline(n_stages=5)
    layout = pipe.wasm_arena_layout(shape_hints={"N": 17}, alignment=16)
    assert isinstance(layout, WasmArenaLayout)
    assert layout.alignment == 16
    assert layout.total_bytes % 16 == 0
    assert layout.verify() is True

    # Every slot must be strictly 16-byte aligned (even though N=17 -> 68 bytes!).
    for slot in layout.slots:
        assert isinstance(slot, WasmBufferSlot)
        assert slot.offset % 16 == 0
        assert slot.offset + slot.nbytes <= layout.total_bytes
        assert layout.offset_of(slot.name) == slot.offset

    # Role classification
    assert [s.name for s in layout.input_slots] == ["x"]
    assert [s.name for s in layout.weight_slots] == ["bias"]
    assert [s.name for s in layout.output_slots] == ["out"]
    assert len(layout.scratch_slots) == 4  # s0, s1, s2, s3

    # Liveness reuse: 4 sequential intermediates need at most 2 ping-pong slots!
    assert layout.scratch_bytes < layout.naive_scratch_bytes
    sum_all_aligned = sum(
        ((max(s.nbytes, 1) + 15) & ~15) for s in layout.slots
    )
    assert layout.total_bytes < sum_all_aligned
    assert layout.offset_of("s0") == layout.offset_of("s2")
    assert layout.offset_of("s1") == layout.offset_of("s3")
    assert layout.offset_of("s0") != layout.offset_of("s1")

    # JSON serializability for JS / Cloudflare Worker hosts
    d = layout.to_dict()
    roundtripped = json.loads(json.dumps(d))
    assert roundtripped == d
    assert roundtripped["total_bytes"] == layout.total_bytes
    assert roundtripped["alignment"] == 16
    assert set(roundtripped["offsets"]) == {s.name for s in layout.slots}


def test_plan_wasm_arena_explicit_weights_and_validation() -> None:
    pipe = _make_three_stage_pipeline()
    layout_default = plan_wasm_arena(pipe, shape_hints={"N": 16})
    assert [s.name for s in layout_default.weight_slots] == ["bias"]
    assert [s.name for s in layout_default.input_slots] == ["x"]

    layout_explicit = plan_wasm_arena(
        pipe, shape_hints={"N": 16}, weights=()
    )
    assert layout_explicit.weight_slots == ()
    assert [s.name for s in layout_explicit.input_slots] == ["x", "bias"]

    with pytest.raises(ValueError, match="power of two"):
        plan_wasm_arena(pipe, shape_hints={"N": 16}, alignment=12)

    with pytest.raises(ValueError, match="unknown pipeline inputs"):
        plan_wasm_arena(pipe, shape_hints={"N": 16}, weights=("nonexistent",))


# ---------------------------------------------------------------------------
# 3. Freestanding Wasm C driver synthesis tests (zero toolchain needed)
# ---------------------------------------------------------------------------


def test_emit_driver_three_stage_sequential() -> None:
    pipe = _make_three_stage_pipeline()
    unique_scheds, driver_c, layout = emit_wasm_pipeline_driver(
        pipe, entry_name="run_scale_bias_relu", shape_hints={"N": 32}
    )

    assert len(unique_scheds) == 3
    assert set(unique_scheds) == {"scale_1d", "add_bias_1d", "relu_1d"}
    assert '__attribute__((export_name("run_scale_bias_relu")))' in driver_c
    assert "uint8_t *__restrict__ arena" in driver_c
    assert "int32_t const *__restrict__ weights_table" in driver_c
    assert "weights_table[0]" in driver_c
    assert "scale_1d(" in driver_c
    assert "add_bias_1d(" in driver_c
    assert "relu_1d(" in driver_c
    assert layout.verify() is True

    # Explicit pointer ABI mode (weight_table_arg=False)
    _u2, driver_explicit, _l2 = emit_wasm_pipeline_driver(
        pipe,
        entry_name="run_explicit",
        shape_hints={"N": 32},
        weight_table_arg=False,
    )
    assert "weights_table" not in driver_explicit
    assert "float const *__restrict__ x" in driver_explicit
    assert "float const *__restrict__ bias" in driver_explicit
    assert "float *__restrict__ out" in driver_explicit


def test_emit_driver_deduplicates_unrolled_and_loop_layers() -> None:
    # (1) Flat unrolled 4-layer pipeline: kernel emitted ONCE, rolled into a C loop!
    mlp = _make_unrolled_mlp_pipeline(n_layers=4, d=8)
    unique_dedup, driver_dedup, layout = emit_wasm_pipeline_driver(
        mlp, entry_name="run_mlp", deduplicate_layers=True
    )
    assert len(unique_dedup) == 1
    assert "for (int32_t _layer_0 = 0; _layer_0 < 4; ++_layer_0)" in driver_dedup
    assert "weights_table[" in driver_dedup
    # 4 layer weights + 4 layer biases = 8 weight table entries
    assert len(layout.weight_slots) == 8

    # Without deduplication, all 4 stages are emitted separately without loop rolling
    unique_raw, driver_raw, _ = emit_wasm_pipeline_driver(
        mlp, entry_name="run_mlp", deduplicate_layers=False
    )
    assert len(unique_raw) == 4
    assert "for (int32_t _layer_" not in driver_raw

    # (2) 6-layer encoder_stack (LoopStage): deduplicates shared linear/norm kernels!
    enc = encoder_stack(
        "enc6",
        n_layers=6,
        d_model=8,
        d_ff=16,
        seq_len=4,
        norm="layernorm",
        activation="gelu",
        pre_norm=False,
    )
    enc_unique, enc_driver, enc_layout = emit_wasm_pipeline_driver(
        enc, entry_name="run_enc6"
    )
    # 6 layers * 12 stages + 2 copies = 74 dynamic stage runs, only 7 unique kernels!
    assert len(enc_unique) == 7
    assert "for (int32_t layer = 0; layer < (int32_t)(6); ++layer)" in enc_driver
    assert len(enc_layout.weight_slots) == 10
    assert enc_layout.scratch_bytes < enc_layout.naive_scratch_bytes
    assert enc_layout.verify() is True


def test_emit_driver_isl_pruned_cls_tail_dispatch() -> None:
    enc = encoder_stack(
        "enc_prune",
        n_layers=4,
        d_model=8,
        d_ff=16,
        seq_len=6,
        norm="layernorm",
        activation="gelu",
        pre_norm=False,
    )
    pruned, report = enc.prune_dead_slices({"H_out": {"t": 0}})
    assert report.verified is True

    unique_scheds, driver_c, layout = emit_wasm_pipeline_driver(
        pruned, entry_name="run_enc_cls"
    )
    assert layout.verify() is True
    # Earlier 3 layers run in a compact loop calling full-sequence kernels
    assert "for (int32_t layer = 0; layer < (int32_t)(3); ++layer)" in driver_c
    # Final peeled layer dispatches to sliced [CLS]-only kernels (deduplicated!)
    sliced_names = [k for k in unique_scheds if "_s" in k]
    assert len(sliced_names) >= 5
    # Verify all 4 sliced linear projections deduplicated into ONE sliced linear kernel
    sliced_linears = [k for k in unique_scheds if k.startswith("linear_2d_s")]
    assert len(sliced_linears) == 1
    # Full-sequence linear_2d is still called for earlier layers + K/V of final layer
    assert "linear_2d" in unique_scheds
    assert driver_c.count(f"{sliced_linears[0]}(") == 4


def test_emit_driver_dynamic_dim_hook_for_token_pruning() -> None:
    pipe = Pipeline(
        "tok_prune_pipe",
        [
            Stage(
                row_scale_2d,
                args={"x": "H_in", "scale": 2.0, "out": "mid"},
                name="stage_a",
            ),
            Stage(
                row_add_const_2d,
                args={"x": "mid", "c": 1.0, "out": "H_out"},
                name="stage_b",
            ),
        ],
        inputs={"H_in": BufferSpec("H_in", shape=("T", "D"), dtype=np.float32)},
        outputs={"H_out": BufferSpec("H_out", shape=("T", "D"), dtype=np.float32)},
        scratch={"mid": ScratchBuffer("mid", shape=("T", "D"), dtype=np.float32)},
        size_hints={"T": 8, "D": 4},
    )
    hook = DynamicDimHook(
        dim_name="T",
        after_stage="stage_a",
        update_expr="T / 2",
        condition="T > 2",
    )
    _uniq, driver_c, layout = emit_wasm_pipeline_driver(
        pipe, entry_name="run_pruned_tokens", dim_hooks=[hook]
    )
    assert layout.verify() is True
    # T must be mutable (not const) because the hook updates it at runtime
    assert "int32_t T" in driver_c
    assert "int32_t const T" not in driver_c
    assert "if (T > 2) {" in driver_c
    assert "T = (int32_t)(T / 2);" in driver_c

    with pytest.raises(ValueError, match="dimension parameter"):
        emit_wasm_pipeline_driver(
            pipe,
            dim_hooks=[
                DynamicDimHook(
                    dim_name="NO_SUCH_DIM",
                    after_stage="stage_a",
                    update_expr="1",
                )
            ],
        )


# ---------------------------------------------------------------------------
# 4. Live end-to-end .wasm compilation & Node V8 execution parity tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js V8 runtime",
)
def test_compile_wasm_three_stage_live_node_v8_parity(tmp_path: Path) -> None:
    """Compile 3-stage pipeline with ZERO hand-written C and run LIVE in Node V8."""
    pipe = _make_three_stage_pipeline()
    n = 24
    mod = pipe.compile_wasm(
        entry_name="run_pipeline",
        shape_hints={"N": n},
        simd128=True,
        relaxed_simd=True,
        fast_math=True,
    )
    assert isinstance(mod, WasmPipelineModule)
    assert mod.wasm_bytes[:4] == b"\x00asm"
    assert mod.verify_layout() is True
    assert "run_pipeline" in mod.exports

    rng = np.random.default_rng(7)
    x = rng.standard_normal(n).astype(np.float32)
    bias = rng.standard_normal(n).astype(np.float32)
    alpha = np.float32(1.75)
    expected = np.maximum(x * alpha + bias, np.float32(0.0))

    layout_json = json.loads(json.dumps(mod.arena_layout.to_dict()))

    # (a) Run LIVE in Node V8 with weights in arena (weights_table = 0)
    out_arena = _run_wasm_in_node_from_layout(
        mod.wasm_bytes,
        layout_json,
        entry_name="run_pipeline",
        buffers={"x": x, "bias": bias},
        scalars=[float(alpha), n],
        separate_weight_table=False,
    )
    np.testing.assert_allclose(out_arena["out"], expected, atol=1e-5, rtol=1e-5)

    # (b) Run LIVE in Node V8 with separate weight region + Int32Array weights_table!
    out_wtable = _run_wasm_in_node_from_layout(
        mod.wasm_bytes,
        layout_json,
        entry_name="run_pipeline",
        buffers={"x": x, "bias": bias},
        scalars=[float(alpha), n],
        separate_weight_table=True,
    )
    np.testing.assert_allclose(out_wtable["out"], expected, atol=1e-5, rtol=1e-5)

    # (c) Run via WasmPipelineModule.run() helper on Node
    out_helper = mod.run(
        runtime="node", use_weight_table=True, x=x, bias=bias, alpha=float(alpha), N=n
    )
    np.testing.assert_allclose(out_helper["out"], expected, atol=1e-5, rtol=1e-5)

    # (d) Save bundle (.wasm + .layout.json + .mjs + .worker.js + wrangler.toml)
    saved = mod.save(tmp_path, name="scale_bias_relu")
    assert saved["wasm"].exists()
    assert saved["layout"].exists()
    assert saved["mjs"].exists()
    assert saved["worker"].exists()
    assert saved["wrangler"].exists()
    saved_layout = json.loads(saved["layout"].read_text(encoding="utf-8"))
    assert saved_layout["entry_name"] == "run_pipeline"
    assert saved_layout["total_bytes"] == mod.arena_layout.total_bytes


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js V8 runtime",
)
def test_compile_wasm_unrolled_multilayer_rolled_loop_live_v8() -> None:
    """Rolled 4-layer MLP runs live in Node V8 with 1 kernel and weights_table."""
    n_layers, d = 4, 8
    mlp = _make_unrolled_mlp_pipeline(n_layers=n_layers, d=d)
    mod = mlp.compile_wasm(entry_name="run_mlp4")
    assert mod.verify_layout() is True
    assert len(mod.unique_schedules) == 1

    rng = np.random.default_rng(42)
    x = rng.standard_normal(d).astype(np.float32)
    buffers: dict[str, np.ndarray] = {"x": x}
    cur = x.copy()
    for i in range(n_layers):
        w = (rng.standard_normal((d, d)) * 0.25).astype(np.float32)
        b = (rng.standard_normal(d) * 0.1).astype(np.float32)
        buffers[f"w_{i}"] = w
        buffers[f"bias_{i}"] = b
        cur = np.maximum(cur @ w.T + b, np.float32(0.0))

    layout_json = json.loads(json.dumps(mod.arena_layout.to_dict()))
    # Test both arena-packed weights and separate weights_table pointer array!
    for sep_wt in (False, True):
        res = _run_wasm_in_node_from_layout(
            mod.wasm_bytes,
            layout_json,
            entry_name="run_mlp4",
            buffers=buffers,
            scalars=[d],
            separate_weight_table=sep_wt,
        )
        np.testing.assert_allclose(res["out"], cur, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js V8 runtime",
)
def test_compile_wasm_encoder_stack_and_pruned_cls_live_v8() -> None:
    """Compile full & ISL-pruned multi-layer Transformer encoder to .wasm in V8."""
    n_layers, seq_len, d_model, d_ff = 3, 6, 8, 16
    enc = encoder_stack(
        "tiny_finbert",
        n_layers=n_layers,
        d_model=d_model,
        d_ff=d_ff,
        seq_len=seq_len,
        norm="layernorm",
        activation="gelu",
        pre_norm=False,
    )
    pruned, report = enc.prune_dead_slices({"H_out": {"t": 0}})
    assert report.verified is True

    mod_full = enc.compile_wasm(entry_name="run_encoder_full")
    mod_cls = pruned.compile_wasm(entry_name="run_encoder_cls")
    assert mod_full.verify_layout() is True
    assert mod_cls.verify_layout() is True
    # Deduplicated 3-layer encoder binary should stay compact (< 64 KiB)
    assert mod_full.size_bytes < 65536
    assert mod_cls.size_bytes < 65536
    assert mod_full.simd_opcode_count > 0

    rng = np.random.default_rng(99)
    h_in = rng.standard_normal((seq_len, d_model)).astype(np.float32)
    def _rand_w(shape: tuple[int, ...]) -> np.ndarray:
        return (rng.standard_normal(shape) * 0.2).astype(np.float32)

    weights = {
        "w_q": _rand_w((n_layers, d_model, d_model)),
        "w_k": _rand_w((n_layers, d_model, d_model)),
        "w_v": _rand_w((n_layers, d_model, d_model)),
        "w_o": _rand_w((n_layers, d_model, d_model)),
        "w_up": _rand_w((n_layers, d_ff, d_model)),
        "w_down": _rand_w((n_layers, d_model, d_ff)),
        "ln1_g": np.ones((n_layers, d_model), dtype=np.float32),
        "ln1_b": np.zeros((n_layers, d_model), dtype=np.float32),
        "ln2_g": np.ones((n_layers, d_model), dtype=np.float32),
        "ln2_b": np.zeros((n_layers, d_model), dtype=np.float32),
    }
    ref = _np_encoder_reference(h_in, weights)

    out_full = _run_wasm_in_node_from_layout(
        mod_full.wasm_bytes,
        mod_full.arena_layout.to_dict(),
        entry_name="run_encoder_full",
        buffers={"H_in": h_in, **weights},
        scalars=[seq_len],
        separate_weight_table=True,
    )["H_out"]
    np.testing.assert_allclose(out_full, ref, atol=1e-4, rtol=1e-4)

    out_cls = _run_wasm_in_node_from_layout(
        mod_cls.wasm_bytes,
        mod_cls.arena_layout.to_dict(),
        entry_name="run_encoder_cls",
        buffers={"H_in": h_in, **weights},
        scalars=[seq_len],
        separate_weight_table=True,
    )["H_out"]
    # ISL-pruned [CLS]-only row matches full Wasm run and NumPy reference!
    np.testing.assert_allclose(out_cls[0], out_full[0], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(out_cls[0], ref[0], atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js V8 runtime",
)
def test_compile_wasm_dynamic_dim_hook_live_v8() -> None:
    """DynamicDimHook compacts T mid-pipeline inside freestanding Wasm."""
    pipe = Pipeline(
        "dyn_prune",
        [
            Stage(
                row_scale_2d,
                args={"x": "H_in", "scale": 2.0, "out": "mid"},
                name="step1",
            ),
            Stage(
                row_add_const_2d,
                args={"x": "mid", "c": 10.0, "out": "H_out"},
                name="step2",
            ),
        ],
        inputs={"H_in": BufferSpec("H_in", shape=("T", "D"), dtype=np.float32)},
        outputs={"H_out": BufferSpec("H_out", shape=("T", "D"), dtype=np.float32)},
        scratch={"mid": ScratchBuffer("mid", shape=("T", "D"), dtype=np.float32)},
        size_hints={"T": 8, "D": 4},
    )
    hook = DynamicDimHook(
        dim_name="T",
        after_stage="step1",
        update_expr="T / 2",
    )
    mod = compile_pipeline_wasm(
        pipe, entry_name="run_dyn", dim_hooks=[hook]
    )
    assert mod.verify_layout() is True

    h_in = np.arange(32, dtype=np.float32).reshape(8, 4)
    out = _run_wasm_in_node_from_layout(
        mod.wasm_bytes,
        mod.arena_layout.to_dict(),
        entry_name="run_dyn",
        buffers={"H_in": h_in},
        scalars=[8, 4],
    )["H_out"]

    # First 4 rows computed as 2 * H_in + 10; pruned tail rows untouched (0)
    np.testing.assert_allclose(out[:4], h_in[:4] * 2.0 + 10.0, atol=1e-5)
    np.testing.assert_array_equal(out[4:], np.zeros((4, 4), dtype=np.float32))


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js V8 runtime",
)
def test_compile_wasm_explicit_pointer_abi_and_loop_stage_live_v8() -> None:
    """Verify weight_table_arg=False explicit pointer ABI with LoopStage."""
    n_layers, d = 3, 8
    pipe = Pipeline(
        "loop_mlp",
        [
            Stage(
                relu_1d,
                args={"x": "x", "out": "cur"},
                name="init_relu",
            ),
            LoopStage(
                "layer",
                n_layers,
                [
                    Stage(
                        linear_bias_relu_1d,
                        args={
                            "x": "cur",
                            "w": SliceRef("w_all", "layer * 64"),
                            "bias": SliceRef("b_all", "layer * 8"),
                            "out": "nxt",
                        },
                        name="mlp_layer",
                    ),
                    Stage(
                        relu_1d,
                        args={"x": "nxt", "out": "cur"},
                        name="copy_back",
                    ),
                ],
                name="layers",
            ),
            Stage(relu_1d, args={"x": "cur", "out": "out"}, name="final_copy"),
        ],
        inputs={
            "x": BufferSpec("x", shape=(d,), dtype=np.float32),
            "w_all": BufferSpec("w_all", shape=(n_layers, d, d), dtype=np.float32),
            "b_all": BufferSpec("b_all", shape=(n_layers, d), dtype=np.float32),
        },
        outputs={"out": BufferSpec("out", shape=(d,), dtype=np.float32)},
        scratch={
            "cur": ScratchBuffer("cur", shape=(d,), dtype=np.float32),
            "nxt": ScratchBuffer("nxt", shape=(d,), dtype=np.float32),
        },
        size_hints={"D": d, "N": d},
    )
    mod = pipe.compile_wasm(entry_name="run_loop_explicit", weight_table_arg=False)
    assert mod.verify_layout() is True

    rng = np.random.default_rng(11)
    x = rng.standard_normal(d).astype(np.float32)
    w_all = (rng.standard_normal((n_layers, d, d)) * 0.25).astype(np.float32)
    b_all = (rng.standard_normal((n_layers, d)) * 0.1).astype(np.float32)

    ref = np.maximum(x, np.float32(0.0))
    for i in range(n_layers):
        ref = np.maximum(ref @ w_all[i].T + b_all[i], np.float32(0.0))

    res = mod.run(runtime="node", x=x, w_all=w_all, b_all=b_all, N=d, D=d)
    np.testing.assert_allclose(res["out"], ref, atol=1e-5, rtol=1e-5)
