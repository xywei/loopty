import numpy as np
import pytest
from examples.applications.rays import batch


@pytest.mark.parametrize("width", [7, 8])
def test_quadrature_rays(width):
    values = batch(width)
    np.testing.assert_allclose(values, values[::-1], rtol=1e-14)
    if width % 2:
        assert values[width // 2] == pytest.approx(2.0)
