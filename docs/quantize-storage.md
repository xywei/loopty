# Inputs in 16 or 8 bits

A kernel that spends its time reading a large array is faster if the array is smaller.
`quantize_storage()` keeps one input in fewer bits. The kernel stays as you wrote it:

```python
import numpy as np

from loopty import Arr, Fin, Schedule, dims, kernel, reduce_sum

n, m = dims("n m")


@kernel
def matvec(
    w: Arr[Fin[n], Fin[m], np.float32],
    x: Arr[Fin[m], np.float32],
    y: Arr[Fin[n], np.float32],
):
    for t in y.dom:
        y[t] = reduce_sum(w[t, j] * x[j] for j in x.dom)


schedule = Schedule(matvec, target="c").quantize_storage(matvec.w, "fp16")
run = schedule.parallel(matvec.t).simd(matvec.j).with_host_isa().compiled()
```

Pass `w` as before, and it is rounded at every call. To round it once, use `store`:

```python
w = np.array([[1e10, 3e10], [0, 0], [0.1, 0.3]], np.float32)
x, y = np.ones(2, np.float32), np.zeros(3, np.float32)

w16 = schedule.store(w=w)
run(w=w16, x=x, y=y)
assert np.allclose(y, [4e10, 0, 0.4], rtol=2**-10)
print(w16.error, schedule.facts()[-1])
```

`w16.values` and `w16.scale` are plain numpy arrays, and `run(w=(values, scale))` takes
arrays of your own, for example on a device.

## Which storage

| `storage_dtype` | the numbers | how far a stored number is from `w` |
|---|---|---|
| `"fp16"` | 11 bits | `2**-11 * abs(w)`, or `2**-25 * scale` for the smallest ones |
| `"bf16"` | 8 bits | `2**-8 * abs(w)`, or `2**-134 * scale` |
| `"int8"` | -127 to 127 | `scale / 2`, which is 1/254 of the largest number of the row |

All three round to nearest, and a tie to the even neighbour. `int8` clips to
[-127, 127] and never stores -128.

`scale="per_row"` has one factor for each run of the last index, `"per_array"` one in
all, and `None` none. For fp16 and bf16 it is a power of two, so the scaling does not
round. A row of zeros has the factor 1. An infinity or nan stays one, and `int8`, which
has none, refuses it. A finite number that would become an infinity is refused, and the
message names it. `compute_dtype` is `"fp32"` or `"fp64"`.

The bound is about the stored numbers. `schedule.precision_report()` carries it into its
estimate for the sum. A condition that reads `w` is refused, because a rounded number
can decide it the other way, and so is an array the kernel stores into.

## What runs

| target | fp16 | bf16 |
|---|---|---|
| C, clang 15 or later with F16C | `VCVTPH2PS` | a shift by 16 bits |
| C, other compilers | C99, which gcc vectorizes | a shift by 16 bits |
| OpenCL | `vload_half` | `as_float` of the shift |
| CUDA | `__half2float` | `__uint_as_float` of the shift |

All of them give the same numbers for all 65,536 inputs, also for subnormals. gcc does
not turn a loop into the vector form of `VCVTPH2PS`, and one number at a time was slower
than its vectorized C99 loop, so gcc does not use the instruction here.

The bf16 instructions of AVX-512 are not used. `VCVTNEPS2BF16` treats subnormals as
zero, and a bfloat16 is the upper half of a float32, so reading one needs no conversion.
