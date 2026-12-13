---
name: loopty-gpu-profiling
description: Diagnose GPU performance in Loopty CUDA and OpenCL kernels. Use for inspecting emitted code, profiling tensor-core GEMM with Nsight Compute, comparing pipeline schedules, checking device resources and distinguishing launch, compute and data movement costs.
---

# Explain a GPU timing gap

Choose an idle device and record model, compute capability, driver, toolkit,
clock conditions and competing activity. Establish a [timing control](../loopty-benchmarking/SKILL.md)
with synchronized GPU events or synchronized wall time before profiling.
Distinguish kernel time from dispatch and whole-operation time.

## Inspect one checked CUDA schedule

The [SM90 driver](../../../benchmarks/profile_mma.py) computes a double
precision product with column bias and ReLU. Inspect generated CUDA offline
with the first command. Run the second on compatible hardware with profiling
access. It skips the first launch and captures one matching kernel.

```sh
python -m benchmarks.profile_mma 1024 1024 1024 --tiles 2 4 --depth 8 \
  --swizzle AB --group 8 --stages 3 --unroll 3 --emit > tile.cu
ncu --set detailed --kernel-name mma_gemm --launch-skip 1 --launch-count 1 \
  python -m benchmarks.profile_mma 1024 1024 1024 --tiles 2 4 --depth 8 \
  --swizzle AB --group 8 --stages 3 --unroll 3
```

- Compare with `--unroll 1` holding everything else fixed. Check dynamic
  instructions, tensor pipeline utilization and scheduler stalls. Look for
  extra loop control, barriers and address arithmetic in the generated code.
- Compare DRAM traffic, cache hits and shared bank conflicts before changing
  tile shape, staging or swizzle. Check register spills and shared memory use.
  With `problem.tune(..., resources=True)` inspect `trial.resources` for
  register count, active blocks per SM and grid waves. Occupancy alone
  cannot establish a bottleneck.
- Confirm the hypothesis with an unprofiled repeat. Compare eager and graph
  execution separately using [fused GEMM](../../../benchmarks/fused_gemm.py).
  Report each architecture and size separately. Keep raw counters beside
  the precise schedule and measured change.

## OpenCL

Select `PYOPENCL_CTX` explicitly and run `loopty run examples/spmv.py --target opencl`.
Inspect retargeting refusals and record device identity. Time device schedules
separately from single-thread C search. Exact outputs request contraction
off, but the compiled-artifact check declines on OpenCL. See
[device runs](../../../docs/device-runs.md).
