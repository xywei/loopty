"""Explicit device selection for a trusted worker script, local or remote.

The script supplies a builder from Device to a synchronous array function.
Only a selector and array data cross the wire. The same script owns the
schedules and host/device transfers at both ends.
"""

from __future__ import annotations

import json
import platform
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from loopty.stdlib.workers import Session


@dataclass(frozen=True)
class Device:
    """One entry in a worker's inventory. Keys are local to that worker."""

    key: str
    kind: str
    name: str
    platform: str
    driver: str
    fp64: bool
    max_group: int | None
    memory_bytes: int | None

    def queue(self):
        """Create an explicit OpenCL queue, or return None for native C."""
        if self.key == "cpu":
            return None
        import pyopencl as cl

        for info, device in _opencl():
            if info == self:
                return cl.CommandQueue(cl.Context(devices=[device]), device=device)
        raise ValueError("selected OpenCL device unavailable or changed")


def _opencl():
    import pyopencl as cl

    for i, vendor in enumerate(cl.get_platforms()):
        for j, device in enumerate(vendor.get_devices()):
            yield (
                Device(
                    f"opencl:{i}:{j}",
                    cl.device_type.to_string(device.type),
                    device.name.strip(),
                    vendor.name.strip(),
                    device.driver_version,
                    bool(device.double_fp_config),
                    int(device.max_work_group_size),
                    int(device.global_mem_size),
                ),
                device,
            )


def _encode(data):
    return np.frombuffer(json.dumps(data).encode("ascii"), dtype=np.uint8)


def discover(
    *, peer: Session | None = None, opencl: bool = False
) -> tuple[Device, ...]:
    """List native CPU and optionally OpenCL devices without creating contexts."""
    if peer is not None:
        data = peer.invoke("device_list", np.array([opencl], dtype=np.uint8))
        return tuple(Device(**item) for item in json.loads(data.tobytes()))
    cpu = Device(
        "cpu", "CPU", platform.machine(), platform.system(), "", True, None, None
    )
    return (cpu, *(info for info, _ in _opencl())) if opencl else (cpu,)


Builder = Callable[[Device], Callable]


def bind(device: Device, build: Builder, *, peer: Session | None = None) -> Callable:
    """Prepare a local callable or request the worker script's registered builder."""
    if peer is None:
        return build(device)
    selector = _encode(asdict(device))

    def run(*arrays):
        return peer.invoke("device_run", selector, *arrays)

    return run


def operations(build: Builder) -> dict[str, Callable]:
    """Register one workload, caching each selected implementation per session."""
    compiled = {}

    def inventory(flag):
        if flag.shape != (1,) or flag.dtype != np.uint8 or flag[0] > 1:
            raise ValueError("expected one OpenCL discovery flag")
        return _encode([asdict(d) for d in discover(opencl=bool(flag[0]))])

    def run(selector, *arrays):
        device = Device(**json.loads(selector.tobytes()))
        if device not in compiled:
            if device not in discover(opencl=device.key != "cpu"):
                raise ValueError("unknown or changed device")
            compiled[device] = build(device)
        return compiled[device](*arrays)

    return {"device_list": inventory, "device_run": run}
