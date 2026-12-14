"""Host benchmark inputs, without collecting timings in CI."""

import numpy as np
import pytest


def test_tensor_reference_and_target_use_real_buffers():
    from benchmarks.host_suite import case

    _, data, output, reference = case("tensor", 4, 17)
    assert all(a.numpy().dtype == np.float64 for a in data.values())
    assert data[output].numpy().shape == reference.shape
    assert reference.dtype == np.float64


def test_host_binding_refuses_lossy_complex_conversion():
    from types import SimpleNamespace

    from benchmarks.host_suite import bindings

    call = SimpleNamespace(dtypes={"x": np.dtype("float64")})
    with pytest.raises(ValueError, match="complex input"):
        dict(bindings(call, {"x": np.array([1 + 2j])}))
