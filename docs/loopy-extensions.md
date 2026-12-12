# Loopy extensions inside Loopty

Keep Loopy unmodified. Put experimental transforms, code generation and
capability checks in `loopty.loopy_ext`. Keep existing schedules and dispatch
unchanged while we validate the new paths. Use a direct, minimal upstream
proposal only after a reproducer shows that a local solution cannot preserve
the required semantics. We will maintain no fork.

## Priorities

Earlier [BLAS comparisons](https://github.com/xywei/loopty/pull/520) and
[blocked kernels](https://github.com/xywei/loopty/pull/522) motivate two
parallel experiments. On CPU, generated code already used wide instructions
on a losing case. Test how long we can reuse packed operands and keep sums
in registers. On recent NVIDIA GPUs the vendor kernel used FP64 matrix
instructions while the scalar OpenCL path did not. First establish that we
can emit the same instruction family, then measure utilization and data reuse.

| Priority | Desirable | Evidence and next acceptance test |
|---|---|---|
| P0 CPU | Register tiling | `registers.register_tile(unit, rows, cols)` splits the output of a single rectangular GEMM and tags both inner loops for ILP. Tests check private accumulators, transposes and tails. Inspect spills and reuse through the entire reduction. |
| P0 CPU | Pack once per reused panel | [Executable example](../tests/test_ext_packing.py) uses substitution and precompute to copy B[j,s] into panel[s,j_inner] with unit inner stride. It checks the exact fill domain for 7 and 8 columns. Integrate with fused kernels as described below. |
| P0 CPU | Explicit vector arithmetic | `simd.outer_update(rows, width)` builds one FP64 rank-one update with 2, 4 or 8 lanes. Compose successive updates with live accumulators. Compare compiler vectorization and explicit vectors with identical packing and FP flags. |
| P0 GPU | Warp matrix multiply | `mma.tile()` emits one FP64 8×8×4 multiply-add. Next map a longer K loop to that warp and retain two accumulators per lane. Check fragment maps, full participation and edge handling before composing warps. |
| P0 both | Numerical contracts and dispatch | Require the permitted rounding, contraction and reduction order, layout, alias and ISA conditions. Retain the existing path on rejection. Compare with BLAS under the same contract. |
| P1 GPU | Cooperative staging and subgroup reductions | Start with synchronous shared-memory tiles. Check one owner per fill, active lanes, neutral elements, unique writers and barriers. Test non-power-of-two widths and tails. |
| P1 GPU | Overlap copies with compute | Validate two buffers synchronously before adding target-specific async intrinsics. Track issue, completion, wait, read, release and reuse by phase. Reject stale waits, divergent collectives and early reuse. |
| P1 both | Search and measured selection | Use [e-graphs](egraphs.md) for equivalent contractions, then search tile sizes, packing, vector width and pipeline depth separately. Replay legality checks and compare generated assembly, traffic, spills and wall time. Keep a vendor option for shapes where it wins. |

### First integration problem

The packing example has one rectangular domain. In the fused contraction,
the output and reduction inames can belong to separate leaf domains. Direct
precompute over both hits Loopy's domain-tree restriction. Combining the
entire tree also risks changing which statements execute on empty reductions.

Try packing before fusion or isolating the affected producer and consumer
in a local rectangular domain. Check that projection recovers both original
iteration sets, including zero extents. Verify the fill map, its scope across
reused rows, the consumer indices and the last read before overwrite. Measure
packing cost both included and amortized. This is the first CPU milestone.

### What a tag should mean

A Loopty schedule request should carry width or tile shape, target capabilities
and a numerical contract. Match it to a supported operation and discharge its
conditions before selecting a lowering. Record refusals. These prototypes
do not enable a general `c_vec` or tensorization tag. Loopy sees the memory
operations. The vector expression and inline PTX in `CInstruction` remain
opaque to its analysis. Neither instruction is certified by Lanky.

Keep algebraic identities and index coverage separate from floating-point
claims. For example, a blocked-sum identity alone gives no permission to fuse
a multiply and add. Require a separate license for contraction or a compatible
reference semantics. Mutation tests should reject swapped fragment coordinates,
missing lane predicates and changed accumulation order.

## Reproduce the probes

Run the focused tests in a Loopty development environment with a C compiler.
Inspect a four-lane tile with GCC on x86. The assembly example permits FMA.

```sh
pytest -q tests/test_ext_*.py
python - <<'PY' > outer.c
import loopy as lp
from loopty.loopy_ext.simd import outer_update
print(lp.generate_code_v2(outer_update(4, 4)).device_code())
PY
gcc -O3 -mavx2 -mfma -ffp-contract=fast -S outer.c -o outer.s
grep vfmadd outer.s
```

Use separate, dense row-major buffers for all four arguments. One observed
GCC build emitted four packed FP64 FMAs. A compiler may split or scalarize
vectors. Inspect each build.

For CUDA, choose the architecture of the device running the test. This
example targets SM90. The FP64 instruction requires SM80 or newer.

```sh
python -m loopty.loopy_ext.mma --sm 90 --smoke > check.cu
nvcc -arch=sm_90 check.cu -o check
./check
cuobjdump --dump-sass check | grep DMMA
```

The driver launches one block of 32 threads and compares 320 FP64 outputs
across four isolated reduction coordinates and one dense input, all with
exactly representable integer arithmetic. On SM90 the check passed and
the disassembly contained `DMMA.8x8x4`. See the [PTX fragment
layout](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-884-f64).
These are correctness and instruction checks. A throughput comparison needs
a complete K loop, multiple tiles, matching input layouts, warmups and
repeated timings against the vendor library.
