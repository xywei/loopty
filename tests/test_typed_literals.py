"""Subexpressions equal in Python can have different C and OpenCL types."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Int, Real

from loopty import Arr, Fin, kernel
from loopty.backends.executor import LoopyExecutor, emit_code


@pytest.mark.parametrize("unsigned_first", [False, True])
def test_same_subexpression_keeps_its_literal_dtype(unsigned_first):
    @kernel
    def mixed(
        k: Arr[Fin[n], Int], u: Arr[Fin[n], np.uint64],  # noqa: F821
        z: Arr[Fin[n], Real], w: Arr[Fin[n], np.uint64],  # noqa: F821
    ):
        for i in k.dom:
            if unsigned_first:
                w[i] = u[i] - np.uint64(1)
                z[i] = k[i] - np.uint64(1)
            else:
                z[i] = k[i] - np.uint64(1)
                w[i] = u[i] - np.uint64(1)

    k = np.array([-4, 2, 7], np.int64)
    u = np.array([0, 7, 2**63 + 1], np.uint64)
    compiled = LoopyExecutor().run(
        mixed, k=k, u=u, z=np.zeros(3), w=np.zeros(3, np.uint64)
    )
    np.testing.assert_array_equal(compiled["z"], k - np.uint64(1))
    np.testing.assert_array_equal(compiled["w"], u - np.uint64(1))
    for target in ("c", "opencl"):
        source = emit_code(mixed, target=target)
        (written,) = [line for line in source.splitlines() if "w[i] =" in line]
        assert "1.0" not in written and "1ul" in written.lower()
