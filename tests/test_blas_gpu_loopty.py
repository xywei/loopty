"""Check OpenCL kernels and launch bindings without an OpenCL device."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from lanky.check import import_path

bench = import_path(
    str(Path(__file__).resolve().parents[1] / "benchmarks/blas_gpu_loopty.py")
)


@pytest.mark.parametrize("variant", bench.variants)
def test_generated_stages(variant):
    for fn, names in ((bench.right, "UBV"), (bench.left, "AVY")):
        text = bench._source(fn, variant, 128)
        head = text.split(f" {fn.__name__}(", 1)[1].split(")", 1)[0]
        assert [arg.split()[-1] for arg in head.split(",")] == (
            ([] if variant in {"local16", "reg32", "reg64"} else ["n"]) + list(names)
        )
        assert head.count("double") == 3
        if variant in {"local16", "reg32", "reg64"}:
            assert text.count("__local double") == 2
            assert text.count("barrier(CLK_LOCAL_MEM_FENCE)") >= 2


def test_complete_tiles_and_replay():
    with pytest.raises(ValueError, match="multiple"):
        bench._source(bench.right, "local16", 17)
    pytest.importorskip("egglog")
    pytest.importorskip("lanky.known")
    if not hasattr(sys.modules["lanky.known"], "two_passes"):
        pytest.skip("needs Lanky two_passes")
    evidence = bench.evidence()
    assert evidence["stage_mapping_facts"] == "decided"
    assert evidence["retained_rewrite"] in {"tested", "decided", "proved", "certified"}


@pytest.mark.parametrize("variant,n", [("wide32", 35), ("local16", 64), ("reg32", 128)])
def test_bound_launches(monkeypatch, variant, n):
    cl = MagicMock()
    cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE = 1
    cl.Kernel.side_effect = [MagicMock(), MagicMock()]
    cl.enqueue_nd_range_kernel.side_effect = ["first", "last"]
    monkeypatch.setitem(sys.modules, "pyopencl", cl)
    monkeypatch.setattr(bench, "_source", lambda *args: "")
    queue = SimpleNamespace(context=None, properties=0)
    data = {
        name: SimpleNamespace(
            shape=(n, n),
            dtype=np.float64,
            flags=SimpleNamespace(c_contiguous=True),
            offset=0,
            data=SimpleNamespace(int_ptr=index),
        )
        for index, name in enumerate("AUBVY")
    }
    launch = bench.build(queue, data, variant)
    assert launch() == ("first", "last")
    for spec, call, names in zip(
        launch.enqueue_specs,
        cl.enqueue_nd_range_kernel.call_args_list,
        ("UBV", "AVY"),
        strict=True,
    ):
        kernel, grid, local = spec
        assert call.args == (queue, *spec)
        assert (
            grid
            == {"wide32": (64, 40), "local16": (64, 64), "reg32": (32, 32)}[variant]
        )
        assert (
            local == {"wide32": (32, 8), "local16": (16, 16), "reg32": (8, 8)}[variant]
        )
        args = [] if variant in {"local16", "reg32", "reg64"} else [np.int32(n)]
        kernel.set_args.assert_called_once_with(*args, *(data[k].data for k in names))
    data["V"] = data["U"]
    with pytest.raises(ValueError, match="independent"):
        bench.build(queue, data, variant)


def test_eligible():
    assert bench.eligible(0) == ()
    assert bench.eligible(8) == ("tile16", "wide32", "unroll8")
    assert bench.eligible(16) == bench.variants[:4]
    assert bench.eligible(32) == bench.variants[:5]
    assert bench.eligible(64) == bench.variants
