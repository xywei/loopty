"""Two warps exchanging register values in a 16 by 4 block.

Run with Python to print CUDA source without compiling or launching it.
The device function lives in the adjacent include directory.
"""

from __future__ import annotations

import loopy as lp
import numpy as np

from loopty.backends.cuda import CudaTarget, collective, group_index, registers


@collective(
    "warp::exchange",
    header="exchange.cuh",
    threads=32,
    thread_order="linear",
    archs=("sm_80", "sm_90a"),
    item=registers("float32", 1, written=True),
    warp=group_index(count=2),
)
def exchange(item, warp):
    """Swap neighbors in warp zero and corresponding columns in warp one."""
    return item[np.arange(32) ^ (1 if warp == 0 else 16)]


def kernel():
    unit = lp.make_kernel(
        "{ [x, y, r] : 0 <= x < 16 and 0 <= y < 4 and 0 <= r < 1 }",
        """
        for x, y
            tmp[0] = a[y, x] {id=load}
            [r]: tmp[r] = exchange([r]: tmp[r], (x + 16*y) // 32) {id=swap, dep=load}
            b[y, x] = tmp[0] {dep=swap}
        end
        """,
        [
            lp.GlobalArg("a,b", np.float32, shape=(4, 16)),
            lp.TemporaryVariable(
                "tmp", np.float32, shape=(1,), address_space=lp.AddressSpace.PRIVATE
            ),
        ],
        target=CudaTarget("sm_80"),
        lang_version=(2018, 2),
    )
    return exchange.register(lp.tag_inames(unit, {"x": "l.0", "y": "l.1"}))


if __name__ == "__main__":
    print(lp.generate_code_v2(kernel()).device_code())
