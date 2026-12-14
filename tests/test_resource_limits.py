"""Resource comparisons and CuPy adapter checks without a device."""

from types import SimpleNamespace

import pytest
from benchmarks.panel_assembly import _device_report, resource_rows

from loopty.stdlib.resources import Amount, Resource, compare_resources


def test_resource_names_are_open_and_units_and_scopes_must_match():
    cache = Resource("line cache", "bytes", "cluster")
    unit = Resource("permuter", "ops/cycle", "core")
    link = Resource("mesh", "bytes/cycle", "east link")
    demands = [Amount(r, 16, "layout model") for r in (cache, unit, link)]
    limits = [
        Amount(Resource("line cache", "bytes", "device"), 32, "spec"),
        Amount(Resource("line cache", "KiB", "cluster"), 32, "spec"),
        Amount(unit, 16, "spec"),
        Amount(link, 8, "simulator"),
    ]
    result = compare_resources(demands, limits)
    assert [p.fits for p in result] == [None, True, False]
    assert result[2].limit.source == "simulator"
    assert result[2].demand.source == "layout model"
    with pytest.raises(ValueError, match="duplicate"):
        compare_resources(demands * 2, limits)
    with pytest.raises(ValueError, match="duplicate"):
        compare_resources(demands, limits * 2)


@pytest.mark.parametrize("bad", [True, -1, float("nan"), float("inf"), "1"])
def test_invalid_amount(bad):
    with pytest.raises(ValueError, match="finite"):
        Amount(Resource("sram", "bytes", "group"), bad, "test")


def test_panel_sources_and_limits(tmp_path):
    stage = SimpleNamespace(launch=(16, 128), entrypoint="gemm", shared_bytes=49152)
    assembly = {"registers": 124}
    offline = resource_rows(stage, assembly)
    assert all(row["fits"] is None for row in offline)
    assert offline[1]["demand"] == 124 * 128
    assert "ptxas" in offline[1]["source"]
    raw = SimpleNamespace(
        kernel=SimpleNamespace(ptr=9),
        num_regs=125,
        shared_size_bytes=16,
        local_size_bytes=8,
        max_threads_per_block=256,
    )
    attrs = dict(
        MaxSharedMemoryPerBlock=49152,
        MaxSharedMemoryPerBlockOptin=98304,
        MultiProcessorCount=4,
        MaxRegistersPerBlock=65536,
    )

    def occupancy(ptr, threads, shared):
        assert (ptr, threads, shared) == (9, 128, 49152)
        assert raw.max_dynamic_shared_size_bytes == shared
        return 2

    cubin = tmp_path / "panel.cubin"

    def load(*, path):
        assert path == str(cubin)
        return SimpleNamespace(get_function={"gemm": raw}.__getitem__)

    cp = SimpleNamespace(
        RawModule=load,
        __version__="fake",
        cuda=SimpleNamespace(
            Device=lambda: SimpleNamespace(attributes=attrs, compute_capability="90"),
            driver=SimpleNamespace(occupancyMaxActiveBlocksPerMultiprocessor=occupancy),
            runtime=SimpleNamespace(driverGetVersion=lambda: 12090),
        ),
    )
    report, limits = _device_report(cp, stage, cubin)
    assert report["active_blocks_per_sm"] == 2
    assert report["local_bytes_per_thread"] == 8
    rows = resource_rows(stage, assembly, report, limits)
    assert all(row["fits"] for row in rows)
    assert rows[1]["demand"] == 125 * 128
    assert "RawKernel" in rows[1]["source"]
    assert rows[2]["demand"] == 49152 + 16
    assert rows[2]["limit"] == 98304
    stage.shared_bytes = 98304
    with pytest.raises(ValueError, match="shared memory"):
        _device_report(cp, stage, cubin)
