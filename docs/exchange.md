# Measure a GPU swap

Four workers each hold one number. Swap each pair of neighbors.

```text
Before     8     3       9     6
            ↘   ↙         ↘   ↙
            ↗   ↖         ↗   ↖
After      3     8       6     9
```

The [instruction example](instructions.md) lets us compare ways to coordinate the workers. The [CUDA experiment](../benchmarks/exchange.py) expands the same idea to 128 workers per group, called a block. Each block contains four groups of 32, called warps.

- **Block**. Each worker leaves its number on a shared shelf. All 128 wait before picking up their neighbor’s number.
- **Warp**. Each pair belongs to one warp, so only those 32 workers need to meet.
- **Shuffle**. Each worker takes a number directly from its neighbor’s register, a small storage location next to the arithmetic hardware. This instruction exchanges values. Other shared memory accesses still need their own ordering.
- **Indexed**. Each worker reads the neighbor’s input position directly. This is possible here because the numbers already exist in memory. A result computed privately in a register would change the problem.
- **Two copies**. Use the cuBLAS library to copy even positions into odd ones and odd positions into even ones. Each call skips every other element.

## What changed the time?

<div class="timings" role="img" aria-label="8,388,608 numbers. Block, warp, shuffle and indexed each about 227 microseconds. Two copies about 453 microseconds.">
<div>Block <span style="width:50.2%"></span>227</div>
<div>Warp <span style="width:50.2%"></span>227</div>
<div>Shuffle <span style="width:50.2%"></span>227</div>
<div>Indexed <span style="width:50.1%"></span>227</div>
<div>Two copies <span style="width:100%"></span>453</div>
</div>

Median GPU time in microseconds. Shorter is faster. One microsecond is a millionth of a second.

| FP64 numbers | Block | Warp | Shuffle | Indexed | Two cuBLAS copies |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 65,536 | 3.328 | 3.296 | 3.328 | 3.264 | 6.880 |
| 1,048,576 | 30.832 | 30.832 | 30.848 | 30.736 | 62.416 |
| 8,388,608 | 227.234 | 227.232 | 227.232 | 227.040 | 452.576 |

A narrower wait saved no clear time in the largest case. Reading and writing each eight-byte number once accounts for about 134 MB. All four single-kernel implementations moved that useful data at about 591 GB/s. That is consistent with a limit on data movement. This experiment alone cannot separate memory traffic, scheduling and launch costs.

Two strided calls were roughly twice as slow as one kernel. This is a comparison with a particular use of the library. It says nothing about matrix multiplication performance.

## Reproduce the measurement

The run used CUDA 11.4, native `sm_70` code and one GPU. Use a GPU supporting the selected target. From the checkout, run the following with a CUDA toolkit and cuBLAS installed.

```sh
python -m benchmarks.exchange > swap.cu
nvcc -std=c++14 -O3 -arch=sm_70 swap.cu -lcublas -o swap
./swap
cuobjdump -sass swap
```

The [harness](../benchmarks/exchange.cu) prints length, method, first time, warm median, minimum and maximum in microseconds. It rotates method order across 20 rounds of 32 repetitions. CUDA events time work on the device, excluding host transfers. The output is checked exactly after each batch and after the first invocation. The largest case’s first times were 229.376, 229.376, 229.376, 229.376 and 453.632 microseconds in table order.

## What did the compiler actually emit?

The adapter accepts only the exact supported event and handoff patterns. Examining the machine instructions showed `BAR.SYNC` for the block, two `SHFL.BFLY` instructions for the double-precision shuffle, and shared stores and loads without a distinct warp barrier opcode for the warp version. Compiler output can vary. Keep the source synchronization required by [CUDA’s rules](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html).

For the separate [asynchronous matrix multiplication template](../benchmarks/kernels/async_cuda.py), Loopty checks the generated source for the expected copies, commit, wait, barriers, loads and tensor instruction. This guards a specific renderer against regressions. The swap timings above only measure the neighbor exchange.
