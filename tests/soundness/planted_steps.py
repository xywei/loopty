"""For each transform, a step it takes, and the same with one bug, to refuse.

A pair differs in one place, which is what makes the second one compute
something else. That the first is accepted shows that the refusal is about the
bug and not about the form of the kernel.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["NO_BUG_TO_PLANT", "OPEN", "PLANTED", "Pair"]


@dataclass(frozen=True)
class Pair:
    """A kernel text and a step with ``@@`` where the two versions differ."""

    good: str
    bad: str
    source: str
    step: str
    #: What the refusal of the bad version says.
    says: str
    target: str = "c"

    def version(self, good: bool) -> tuple[str, str]:
        text = self.good if good else self.bad
        return self.source.replace("@@", text), self.step.replace("@@", text)


def _kernel(*body: str, element: str = "Real", also: str = "") -> str:
    """``f`` over ``x``, ``y``, ``z`` and the matrices ``body`` or ``also`` names."""
    text = "".join(f"    {line}\n" for line in body)
    # every array is used, so that no version is refused for one that is not
    text += "    for last in Fin[n]:\n        z[last] = x[last]\n"
    text += "".join(f"        {name}[last, 0] = 1.0\n" for name in also)
    shapes = {name: "Fin[n]" for name in "xyz"}
    shapes |= {name: "Fin[n], Fin[n]" for name in "ABUWY"}
    head = ", ".join(
        f"{name}: Arr[{shape}, {element}]" for name, shape in shapes.items()
        if name in "xyz" or f"{name}[" in text
    )
    if "y[" not in text:
        text += "        y[last] = x[last]\n"
    return f"@kernel\ndef f({head}):\n{text}"


#: One loop whose step reads an input, or what the step before it wrote.
CARRIED = _kernel(
    "for i in Fin[n]:", "    if i > 0:", "        y[i] = @@[i - 1] + 1.0",
)
_ORDER = ("x", "y", CARRIED)
#: Two loops, where swapping them turns a dependence round.
CROSSED = _kernel(
    "for i in Fin[n]:", "    for j in Fin[n]:", "        if (i > 0) & (j + 1 < n):",
    "            Y[i, j] = @@[i - 1, j + 1] + 1.0", also="B",
)
_SWAP = ("B", "Y", CROSSED)
#: One loop fills ``t`` and the next reads it in the same order, or backwards.
STAGES = _kernel(
    "t: Arr[Fin[n], Real]", "for i in Fin[n]:", "    t[i] = 2.0 * x[i]",
    "for j in Fin[n]:", "    y[j] = t[@@]",
)
#: A sum over a matrix the loop leaves alone, or changes.
PRODUCT = _kernel(
    "for i in Fin[n]:", "    y[i] = reduce_sum(W[i, j] * x[j] for j in Fin[n])",
    "    @@[i, i] = 2.0", also="B",
)
#: A factor of a sum that is one number, or a new one in each round.
FACTOR = _kernel(
    "t: Arr[Fin[1], Real]", "t[0] = 2.0", "for i in Fin[n]:", "    @@ = x[i]",
    "    y[i] = reduce_sum(t[0] * x[j] for j in Fin[n])",
)
#: A sum over stored values, exact or not.
SUM = "@kernel\ndef f(x: Arr[Fin[n], @@], y: Arr[Fin[n], @@]):\n" \
    "    for i in Fin[n]:\n        y[i] = reduce_sum(x[j] for j in Fin[n])\n"
#: A read inside the array, or one past its end.
BOUND = _kernel("for i in Fin[n]:", "    y[i] = 2.0 * x[@@]")
#: ``exp`` of a table the loop leaves alone, or changes.
TABLE = _kernel(
    "for i in Fin[n]:", "    for j in Fin[n]:",
    "        Y[i, j] = (2.0 * x[i] + 1.0) * W[i, j]", "    @@[n - 1 - i] = 1.0",
)

_REVERSE = "s.affine({k.i: k.sizes.n - 1 - k.i})"
_INSIDE_OUT = "s.split(k.i, 2).interchange(k.i.inner, k.i.outer)"
_RING = ".ring_buffer('u', 'j', mode='modulo')"
_STAGED = "staged(s, s.part(k.Y.read(k.x), over=(k.i,)), at=(k.i,))"

#: A matrix product, over exact elements or not.
MATMUL = """\
@kernel
def f(
    a: Arr[Fin[m], Fin[k], @@], b: Arr[Fin[k], Fin[n], @@],
    c: Arr[Fin[m], Fin[n], np.float32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])
"""
#: A product of bytes that is added in 32 bits, or in 16.
BYTES = """\
@kernel
def f(
    a: Arr[Fin[m], Fin[k], np.uint8], b: Arr[Fin[n], Fin[k], np.int8],
    c: Arr[Fin[m], Fin[n], np.int32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(
            (@@(0) + a[i, r]) * (@@(0) + b[j, r]) for r in a.dom[i])
"""
#: A matrix-vector product that reads its vector in order, or backwards.
QUANTIZED = """\
@kernel
def f(
    W: Arr[Fin[n], Fin[m], np.float32], x: Arr[Fin[m], np.float32],
    y: Arr[Fin[n], np.float32],
):
    for r in Fin[n]:
        y[r] = reduce_sum(W[r, j] * x[@@] for j in Fin[m])
"""
#: A weighted mean, which a common factor of the weights leaves as it is.
MEAN = """\
@kernel
def f(a: Arr[Fin[n], Fin[m], Real], v: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    s: Arr[Fin[n], Fin[m], Real]
    for i in Fin[n]:
        for j in Fin[m]:
            s[i, j] = a[i, j]
        y[i] = reduce_sum(exp(s[i, j]) * v[j] for j in Fin[m]) / (
            reduce_sum(@@ for j in Fin[m]))
"""
_WHOLE = "s" + "".join(f".assume(k.{size} % 16 == 0)" for size in "mnk")

#: The pair of each method. A method with more than one says after a comma what
#: the others are about.
PLANTED: dict[str, Pair] = {
    "affine": Pair(*_ORDER, _REVERSE, "illegal"),
    "assume": Pair(
        "2", "3", _kernel("for i in Fin[n]:", "    y[i] = x[i]"),
        "s.assume(k.sizes.n % 2 == 0).split(k.i, 2)"
        ".compiled()(**{name: np.zeros(@@) for name in 'xyz'})", "n % 2",
    ),
    "atomic": Pair(
        "y[0] +=", "y[0] = 2.0 *", _kernel("for i in Fin[n]:", "    @@ x[i]"),
        "s.atomic(k.y)", "atomic", "opencl",
    ),
    "auto_tile": Pair(
        "i", "i + 1", BOUND, "s.auto_tile(small, host_isa=False).compiled()",
        "out-of-bounds",
    ),
    "batch": Pair("i", "i + 1", BOUND, "s.batch('copy', 3)", "x[i + 1"),
    "batch, shared output": Pair(
        "x", "y", BOUND.replace("@@", "i"),
        "s.batch('copy', 3, shared_arrays=(k.@@,))", "race on the same output cells",
    ),
    "beside": Pair(
        "x[j]", "t[j]", _kernel(
            "t: Arr[Fin[n], Real]", "for i in Fin[n]:", "    t[i] = 2.0 * x[i]",
            "for j in Fin[n]:", "    y[j] = @@",
        ), "s.beside(k.i, k.j)", "illegal", "opencl",
    ),
    "cache_local": Pair(
        "z", "x", _kernel("for i in Fin[n]:", "    @@[i] = 1.0", "    y[i] = x[i]"),
        "s.cache_local(k.x, at=k.i, name='held')", "written", "opencl",
    ),
    "cache_private": Pair(
        "z", "x", _kernel("for i in Fin[n]:", "    @@[i] = 1.0", "    y[i] = x[i]"),
        "s.cache_private(k.x, at=k.i, name='held')", "written",
    ),
    "apply_preset": Pair(
        "i", "i + 1", BOUND, "s.apply_preset('cpu_fast').compile()", "out-of-bounds"
    ),
    "compile": Pair("i", "i + 1", BOUND, "s.compile()", "out-of-bounds"),
    "compile_c": Pair("i", "i + 1", BOUND, "s.compile_c()", "out-of-bounds"),
    "compiled": Pair("i", "i + 1", BOUND, "s.compiled()", "out-of-bounds"),
    "contract": Pair(
        "t[i - 1]", "t[0]", _kernel(
            "t: Arr[Fin[n], Real]", "for i in Fin[n]:", "    t[i] = 2.0 * x[i]",
            "    if i > 0:", "        y[i] = @@",
        ), "s.contract(k.t, lambda i: i % 2, memory='private')", "",
    ),
    "contract, after a loop step": Pair(
        ".skew(k.j, by=k.i)", ".interchange(k.j, k.i)", _kernel(
            "t: Arr[Fin[n], Fin[n], Real]", "for i in Fin[n]:", "    for j in Fin[n]:",
            "        t[i, j] = 2.0 * W[i, j]", "        if j > 0:",
            "            Y[i, j] = t[i, j - 1]",
        ), "s@@.contract(k.t, lambda i, j: (0, j % 2), memory='private')", "",
    ),
    "expand_reduction": Pair(
        "z[i]", "t[0]", FACTOR, "s.expand_reduction(k.y.j)", "illegal",
    ),
    "fast_path": Pair(
        *_ORDER, f"s.fast_path(Divisible('n', 2), lambda s: {_INSIDE_OUT})", "illegal",
    ),
    "fold_symmetric": Pair(
        "B", "W", PRODUCT, "s.fold_symmetric('j', parity='even')", "W[",
    ),
    "fold_symmetric, input": Pair(
        "z", "x", _kernel(
            "for i in Fin[n]:", "    y[i] = reduce_sum(W[i, j] * x[j] for j in Fin[n])",
            "    @@[i] = y[i]",
        ), "s.fold_symmetric('j', parity='even')", "illegal",
    ),
    "fuse": Pair("j", "n - 1 - j", STAGES, "s.fuse(k.i, k.j)", "illegal"),
    "fuse_stages": Pair(
        "j", "n - 1 - j", STAGES,
        "s.fuse_stages((k.i, k.j), shared=(k.t,), memory='private')", "illegal",
        "opencl",
    ),
    "implement": Pair(
        "+", "-", _kernel("for i in Fin[n]:", "    y[i] = x[i] * z[i] @@ x[i]"),
        "s.implement(k.y, using=fused, inputs=(k.x, k.z, k.x))", "does not match",
    ),
    "interchange": Pair(*_SWAP, "s.interchange(k.j, k.i)", "illegal"),
    "interchange, accumulate": Pair(
        "z[i]", "t[0]", FACTOR, "s.interchange(k.j, k.i, accumulate=True)", "illegal",
    ),
    "materialize": Pair("z", "x", TABLE, _STAGED, "nothing writes"),
    "mma_tile": Pair(
        "np.float16", "Real.exact", MATMUL,
        f"{_WHOLE}.mma_tile(k.c, m=16, n=16, k=16, dtype='float16')", "exact",
        "cuda:sm_90a",
    ),
    "mma_tile, another sum": Pair(
        "] * b", "] + b", MATMUL.replace("@@", "np.float16").replace("] * b", "@@"),
        f"{_WHOLE}.mma_tile(k.c, m=16, n=16, k=16, dtype='float16')",
        "not the plain product", "cuda:sm_90a",
    ),
    "offset": Pair(
        "exp(s[i, j])", "s[i, j]", MEAN,
        "s.split(k.y.j, 2).running(k.y.j.outer, keep=('O', 'l'))"
        ".offset(k.s, by=running_max, keep='top')", "",
    ),
    "on_groups": Pair(*_ORDER, "s.on_groups(k.i)", "illegal", "opencl"),
    "on_items": Pair(*_ORDER, "s.on_items(k.i)", "illegal", "opencl"),
    "pack": Pair(
        "B", "W", PRODUCT, "s.pack(k.W, tile=(4, 4), micro_tile=(2, 2))", "written",
    ),
    "parallel": Pair(*_ORDER, "s.parallel(k.i)", "illegal"),
    "parallelize": Pair(*_ORDER, "s.parallelize(k.i)", "illegal"),
    "parallel_for": Pair(
        *_ORDER, "s.parallel_for(k.i, local_size=2)", "illegal", "opencl",
    ),
    "parallel_reduce": Pair(
        "Real", "Real.exact", SUM, "s.parallel_reduce(k.j, 2)", "exact", "opencl",
    ),
    "part": Pair("z", "x", TABLE, _STAGED, "nothing writes"),
    "precision": Pair(
        "1.0", "1e-9", PRODUCT.replace("@@", "B"),
        "s.precision('fp16', tol=@@, reduction_len=64)", "tol",
    ),
    "precompute": Pair(
        "z", "x", TABLE, "s.precompute(k.Y.read(k.x), over=k.i, name='held')",
        "nothing writes",
    ),
    "prioritize": Pair(*_SWAP, "s.prioritize(k.j, k.i)", "illegal"),
    "quantize": Pair(
        "j", "m - 1 - j", QUANTIZED, "s.quantize('W', 'Q8_0')", "",
    ),
    "realize": Pair(
        "Real", "Real.exact", SUM,
        "s.split(k.j, 4).simd(k.j.inner).realize(k.y)", "exact",
    ),
    "tile_sums": Pair(
        "z", "y", _kernel(
            "for i in Fin[n]:", "    if i > 0:",
            "        y[i] = @@[i - 1] + reduce_sum(W[i, j] * x[j] for j in Fin[n])",
        ), "s.tile_sums(k.i, 4)", "illegal",
    ),
    "tile_sums, a sum of its own rows": Pair(
        "n", "i", _kernel(
            "for i in Fin[n]:",
            "    y[i] = reduce_sum(W[i, j] * x[j] for j in Fin[@@])",
        ), "s.tile_sums(k.i, 4)", "other terms",
    ),
    "reorder": Pair(*_SWAP, "s.reorder(k.j, k.i)", "illegal"),
    "retarget": Pair(*_ORDER, "s.retarget('opencl').on_items(k.i)", "illegal"),
    "require_buildable": Pair(
        "4", "n", _kernel(
            "for i in Fin[n]:", "    w = scratch((@@,), dtype=np.float64)",
            "    w[0] = x[i]", "    y[i] = w[0]",
        ), "s.require_buildable() or s", "finite constant bound", "opencl",
    ),
    "rewrite": Pair(
        "B[j, s]", "B[s, r]", _kernel(
            "for i in Fin[n]:", "    for j in Fin[n]:",
            "        Y[i, j] = reduce_sum(A[i, r] * @@ * U[r, s] "
            "for r in Fin[n] for s in Fin[n])", also="B",
        ), "s.rewrite(k.Y, by=two_passes)", "nowhere",
    ),
    "rewrite, keep": Pair(
        "B", "U", _kernel(
            "for i in Fin[n]:", "    for j in Fin[n]:",
            "        Y[i, j] = reduce_sum(A[i, r] * W[j, s] * U[r, s] "
            "for r in Fin[n] for s in Fin[n])", "    @@[0, i] = 0.5 * Y[i, 0]",
            also="B",
        ), "s.rewrite(k.Y, by=two_passes, keep=('V',))", "illegal",
    ),
    "rename": Pair(
        "t", "y", _kernel(
            "t: Arr[Fin[n], Real]",
            "for i in Fin[n]:", "    t[i] = 2.0 * x[i]",
            "for i in Fin[n]:", "    y[i] = t[i] + 1.0",
            "for i in Fin[n]:", "    t[i] = 3.0 * x[i]",
            "for i in Fin[n]:", "    z[i] = t[i] + 2.0",
        ), "s.rename(k.@@)", "illegal",
    ),
    "ring_buffer": Pair(
        "j - 1", "0", _kernel(
            "u: Arr[Fin[n], Real]", "for i in Fin[1]:", "    for j in Fin[n]:",
            "        if j == 0:", "            u[j] = 1.0", "        else:",
            "            u[j] = u[@@] + x[j]", "        y[j] = u[j]",
        ), "s.ring_buffer('u', 'j', mode='modulo')", "lookback",
    ),
    "ring_buffer, after a loop step": Pair(
        f"{_RING}.split(k.last, 2)", f".split(k.last, 2){_RING}", _kernel(
            "u: Arr[Fin[n], Real]", "for i in Fin[1]:", "    for j in Fin[n]:",
            "        if j == 0:", "            u[j] = 1.0", "        else:",
            "            u[j] = u[j - 1] + x[j]", "        y[j] = u[j]",
        ), "s@@", "comes after",
    ),
    "running": Pair(
        "Real", "Real.exact", SUM,
        "s.split(k.y.j, 2).running(k.y.j.outer, keep='R')", "exact",
    ),
    "scale_output": Pair(
        "i", "i + 1", BOUND, "s.scale_output(2.0, output='y')", "x[i + 1]",
    ),
    "set_memory": Pair(
        "private", "local", _kernel(
            "for i in Fin[n]:", "    w = scratch((1,), dtype=np.float64)",
            "    w[0] = x[i]", "    y[i] = w[0]",
        ), "s.set_memory(k.w, '@@').on_items(k.i)", "share local memory", "opencl",
    ),
    "simd": Pair(*_ORDER, "s.simd(k.i)", "illegal"),
    "skew": Pair(*_SWAP, "s.skew(k.i, by=k.j)", "illegal"),
    "specialize": Pair(
        "np.float64", "np.int64", _kernel(
            "for i in Fin[n]:", "    y[i] = 0.5 * x[i]", element="T",
        ), "s.specialize({T: @@})", "",
    ),
    "specialize_when": Pair(
        *_ORDER, f"s.specialize_when(Divisible('n', 2), lambda s: {_INSIDE_OUT})",
        "illegal",
    ),
    "split": Pair(
        *_ORDER, _INSIDE_OUT, "illegal",
    ),
    "quantize_storage": Pair(
        "i", "i + 1", BOUND, "s.quantize_storage(k.x, scale=None)", "x_fp16[i + 1]",
    ),
    "split_complex": Pair(
        "i", "i + 1", BOUND.replace("Real", "np.complex128"), "s.split_complex()",
        "x_re[i + 1]",
    ),
    "split_reduce": Pair(
        "Real", "Real.exact", SUM,
        "s.split(k.y.j, 2).running(k.y.j.outer, keep='R')"
        ".split_reduce(k.y.j.outer, parts=2)", "exact",
    ),
    "storage": Pair("z", "x", TABLE, _STAGED, "nothing writes"),
    "substitute": Pair(
        "z", "x", _kernel(
            "t: Arr[Fin[n], Real]", "for i in Fin[n]:", "    t[i] = 2.0 * x[i]",
            "for j in Fin[n]:", "    @@[j] = 1.0", "    y[j] = t[j]",
        ), "s.substitute(k.t)", "illegal",
    ),
    "substitute, after a loop step": Pair(
        "W", "Y", """\
@kernel
def f(W: Arr[Fin[n], Fin[4], Real], Y: Arr[Fin[n], Fin[4], Real],
      Z: Arr[Fin[n], Fin[4], Real]):
    t: Arr[Fin[n], Fin[4], Real]
    for i in Z.dom:
        for j in Z.dom[i]:
            t[i, j] = 2.0 * Y[i, j]
    for p in Z.dom:
        for q in Z.dom[p]:
            if p > 0:
                @@[p, q] = 3.0
    for r in Z.dom:
        for s in Z.dom[r]:
            Z[r, s] = t[r, s] + W[r, s] + Y[r, s]
""", "s.skew(k.q, by=k.p, factor=4).substitute(k.t)", "illegal",
    ),
    "swizzle_local": Pair(
        "3", "0", MATMUL.replace("@@", "np.float16"),
        "s.swizzle_local(k.a, bits=3, base=3, shift=@@, cols=64, elem_bytes=2)",
        "disjoint", "cuda:sm_90a",
    ),
    "tabulate": Pair(
        "Real", "Real.exact", BOUND.replace("2.0 * x[@@]", "exp(x[i])")
        .replace("Real", "@@"),
        "s.tabulate(k.y, exp, domain=(-4.0, 0.0), degree=10, panels=16)", "exact",
    ),
    "tag": Pair(*_ORDER, "s.split(k.i, 2).tag(k.i.inner, 'vec')", "illegal"),
    "tile": Pair(*_SWAP, "s.tile(k.i, k.j, 2, 2)", "illegal"),
    "tile_image": Pair(
        *_SWAP, "s.tile_image({k.loops.u: k.j}, {k.loops.u: 2}, within=(k.i, k.j))",
        "illegal",
    ),
    "tile_waterfall": Pair(
        "1", "3", BOUND.replace("@@", "i"), "s.tile_waterfall('i', widths=(4, @@))",
        "uncovered",
    ),
    "unroll": Pair("i", "i + 1", BOUND, "s.unroll(k.i, 2).compiled()", "out-of-bounds"),
    "use_tensor_core": Pair(
        "np.int32", "np.int16", BYTES, "s.use_tensor_core(k.c)", "adds in int32",
    ),
    "vectorize": Pair(*_ORDER, "s.vectorize(k.i, 4)", "illegal"),
    "with_compiler_hint": Pair(
        "i", "i + 1", BOUND, "s.with_compiler_hint('c_ivdep_pragma').compiled()",
        "out-of-bounds",
    ),
    "with_epilogue": Pair(
        "i", "i + 1", BOUND, "s.with_epilogue(lambda v: v + 1.0, output='y')",
        "x[i + 1]",
    ),
    "with_ftz": Pair(
        "i", "i + 1", BOUND, "s.with_ftz('on').compiled()", "out-of-bounds",
    ),
    "with_host_isa": Pair(
        "i", "i + 1", BOUND, "s.with_host_isa().compiled()", "out-of-bounds",
    ),
    "with_prologue": Pair(
        "i", "i + 1", BOUND, "s.with_prologue('x', lambda v: 2.0 * v)", "x[i + 1]",
    ),
    "warp_specialize": Pair(
        "2", "1", MATMUL.replace("@@", "np.float16"),
        "s.warp_specialize(producer_warps=1, consumer_warpgroups=1, stages=@@)",
        "stages", "cuda:sm_90a",
    ),
}

_READS = "it reads the schedule and changes no kernel"
NO_BUG_TO_PLANT: dict[str, str] = {
    **dict.fromkeys(
        (
            "arena_plan", "artifact_facts", "audit_conditioning", "build_aot",
            "check_cancellation", "compile_cuda", "compile_opencl", "compile_wasm",
            "conditioning_report", "cross_check", "emit_c", "emit_cuda_driver",
            "example", "explain", "fact_id", "facts", "fit_budget", "listing",
            "loop", "loop_names", "minimal_order", "precision_report",
            "profile", "prove_value",
            "region", "region_lineage", "regions", "roofline",
            "scheduled_facts", "show_regions", "storage_facts",
            "strict_soundness", "suggest_optimizations", "to_aot_spec",
            "tolerance_report", "verify_numerics", "waive", "wasm_arena_layout",
        ),
        _READS,
    ),
    **dict.fromkeys(
        ("check_contracts", "enforce_contracts"),
        "it compares measured speed with a limit; the kernel stays as it is",
    ),
    "alias_scratchpads": "windows it finds in use together keep their own cells, "
    "which is no refusal; the random kernels compare what it returns",
    "certify": "it changes no kernel; test_certificate plants bugs in what Lean reads",
    "distribute_mpi": "it wraps an unchanged schedule in an MPI runtime; "
    "test_mpi_distributed checks partition and overlap refusals",
    "overlap_mpi_halo": "it wraps a compiled schedule in an overlapped MPI halo "
    "runtime; test_mpi_distributed and test_mpi_halo_soundness_992 check refusals",
    "launch": "it needs a device, and builds what compiled builds",
    "store": "it changes no kernel; test_quantize_storage compares what it rounds",
    **dict.fromkeys(
        (
            "chunk_ragged", "double_buffer", "fission", "hoist_invariant",
            "on_region", "optimize_lir", "overlap_comm", "parallelize_disjoint",
            "schedule_dynamic", "split_roles", "stage_gather",
        ),
        "it transforms enclosing LIR regions under Lanky/ISL legality checks; "
        "test_lir_schedule.py, test_u2a_unified_kernel_and_regions.py, and "
        "test_non_polyhedral_ux_and_multilayer.py test refusals",
    ),
    **dict.fromkeys(
        ("equilibrate_edges", "propagate_layouts", "prune_dead_slices"),
        "it transforms multi-stage schedules; multi-stage test suites check refusals",
    ),
}

#: Bugs of the table that are taken today, with the issue.
OPEN: dict[str, int] = {}
