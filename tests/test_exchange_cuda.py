from dataclasses import replace

import pytest
from benchmarks.exchange import emit, plan


def test_cuda_exchange_requires_the_matching_communication_pattern():
    warp = plan("warp")
    shuffle = plan("shuffle")
    assert "__syncwarp()" in emit("warp", warp)
    assert "__shfl_xor_sync" in emit("shuffle", shuffle)
    with pytest.raises(ValueError, match="unsupported exchange"):
        emit("warp", shuffle)
    with pytest.raises(ValueError, match="unordered"):
        emit("shuffle", replace(shuffle, syncs=shuffle.syncs[1:]))
