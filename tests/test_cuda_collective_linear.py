"""Thread layout contracts on complete and partial 2D and 3D blocks."""

import loopy as lp
import numpy as np
import pytest
from examples.cuda.warp_exchange import exchange, kernel
from loopy.diagnostic import LoopyError

from loopty.backends.cuda import CudaTarget, collective


def test_one_register_per_lane_across_rows():
    values = np.arange(64, dtype=np.float32).reshape(2, 32, 1)
    np.testing.assert_array_equal(
        exchange(values[0], 0), values[0].reshape(16, 2)[:, ::-1].reshape(32, 1)
    )
    np.testing.assert_array_equal(
        exchange(values[1], 1), values[1].reshape(2, 16)[::-1].reshape(32, 1)
    )
    with pytest.raises(ValueError, match="has tiles for 2 groups"):
        exchange(values[0], 2)
    source = lp.generate_code_v2(kernel()).device_code()
    assert '#include "exchange.cuh"' in source
    assert "warp::exchange(&(tmp[0]), (tIdx(x) + 16 * tIdx(y)) / 32);" in source


def _source(*, depth=2, group="(x + 8*y + 32*z) // 32", extra="", slot=0):
    dest = "r+1" if slot else "r"
    unit = lp.make_kernel(
        f"{{ [z,x,y,r] : 0 <= x < 8 and 0 <= y < 4 and 0 <= z < {depth} "
        f"and 0 <= r < 1 {extra} }}",
        f"""
        for z, x, y
            tmp[0] = a[z,y,x] {{id=load}}
            [r]: tmp[{dest}] = exchange([r]: tmp[r], {group}) {{id=swap, dep=load}}
            b[z,y,x] = tmp[{slot}] {{dep=swap}}
        end
        """,
        [
            lp.GlobalArg("a,b", np.float32, shape=(depth, 4, 8)),
            lp.TemporaryVariable(
                "tmp", np.float32, shape=(2,), address_space=lp.AddressSpace.PRIVATE
            ),
        ],
        target=CudaTarget("sm_80"),
        lang_version=(2018, 2),
    )
    tagged = lp.tag_inames(unit, {"x": "l.0", "y": "l.1", "z": "l.2"})
    return lp.generate_code_v2(exchange.register(tagged)).device_code()


def test_hardware_axes_determine_group_order():
    assert "warp::exchange(" in _source()
    with pytest.raises(LoopyError, match="the calling thread's group"):
        _source(group="(x + 8*y) // 32")
    with pytest.raises(LoopyError, match="has tiles for 2 groups"):
        _source(depth=3)


def test_no_implicit_copy_between_registers():
    with pytest.raises(LoopyError, match="updates item in place"):
        _source(slot=1)


def test_missing_corner_despite_full_axis_projections():
    with pytest.raises(LoopyError, match="does not cover the whole block"):
        _source(extra="and x + y + z < 11")


@pytest.mark.parametrize("threads", [True, 0, -1, 1.5])
def test_invalid_group_size(threads):
    with pytest.raises(ValueError, match="positive integer"):
        collective("f", header="f.cuh", threads=threads, archs=("sm_80",))


def test_unknown_thread_order():
    with pytest.raises(ValueError, match="thread_order"):
        collective(
            "f", header="f.cuh", threads=32, archs=("sm_80",), thread_order="columns"
        )
