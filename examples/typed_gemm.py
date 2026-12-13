"""Dense matrix multiplication, on its own and with a column bias and ReLU.

Run with Python to compare against NumPy, with ``lanky check`` to inspect the
obligations, or with ``loopty run`` to compare the compiled and native kernels.
"""

from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, kernel, reduce_sum
from loopty.stdlib.activations import relu


@kernel
def matmul(
    A: Arr[Fin[m], Fin[k], Real],
    B: Arr[Fin[k], Fin[n], Real],
    C: Arr[Fin[m], Fin[n], Real],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])


@kernel
def linear(
    A: Arr[Fin[m], Fin[k], Real],
    B: Arr[Fin[k], Fin[n], Real],
    b: Arr[Fin[n], Real],
    C: Arr[Fin[m], Fin[n], Real],
):
    for i, j in C.dom:
        x = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i]) + b[j]
        C[i, j] = relu(x)


def example_inputs() -> dict:
    A = Arr.from_numpy(np.arange(8.0).reshape(2, 4))
    B = Arr.from_numpy(np.arange(12.0).reshape(4, 3))
    b = Arr.from_numpy(np.array([2.0, -80.0, -20.0]))
    return {
        "matmul": dict(A=A, B=B, C=Arr.zeros((2, 3))),
        "linear": dict(A=A, B=B, b=b, C=Arr.zeros((2, 3))),
    }


if __name__ == "__main__":
    inputs = example_inputs()
    plain, fused = inputs["matmul"], inputs["linear"]
    product = plain["A"].numpy() @ plain["B"].numpy()
    matmul(**plain)
    linear(**fused)
    np.testing.assert_allclose(plain["C"].numpy(), product)
    np.testing.assert_allclose(
        fused["C"].numpy(), np.maximum(product + fused["b"].numpy(), 0)
    )
    print("A @ B", plain["C"].numpy(), "ReLU(A @ B + b)", fused["C"].numpy(), sep="\n")
