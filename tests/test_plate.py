import numpy as np
import pytest
from examples.steps.step_52 import cool, reference, sample, simulate

from loopty.stdlib.distributed import advance


def test_guarded_columns_require_explicit_widening():
    x = sample()
    with pytest.raises(ValueError, match="complete contiguous"):
        advance(cool, x, workers=(None, None), steps=1)
    result = advance(
        cool,
        x,
        workers=(None, None, None),
        cuts=(0, 8, 9, 17),
        steps=3,
        whole_rows=True,
    )
    np.testing.assert_array_equal(result, reference(x, 3))


def test_resume_and_first_sample(tmp_path):
    data = sample()
    path = tmp_path / "plate.chk"
    assert simulate(data, steps=20, checkpoint=path)[0] == 20
    tick, result = simulate(data, checkpoint=path)
    assert tick == 40
    np.testing.assert_allclose(result, reference(data, 40))
    assert simulate(data, every=1)[0] == 36
    data[1, 1] = 5
    with pytest.raises(ValueError, match="key"):
        simulate(data, checkpoint=path)
    data[0, 0] = 1
    with pytest.raises(ValueError, match="rim"):
        simulate(data)
