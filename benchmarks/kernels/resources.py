"""Optional CUDA compiler and driver observations for inspected launches."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LaunchResources:
    """Static capacity on the active GPU. No runtime counters are sampled."""

    entrypoint: str
    blocks: int
    threads: int
    multiprocessors: int
    registers_per_thread: int
    local_bytes_per_thread: int
    static_shared_bytes: int
    dynamic_shared_bytes: int
    active_blocks_per_sm: int

    @property
    def resident_capacity(self) -> int:
        """Driver limit across the device for this kernel in isolation."""
        return self.active_blocks_per_sm * self.multiprocessors

    @property
    def grid_waves(self) -> float:
        """Grid size in units of one full resident grid."""
        return self.blocks / self.resident_capacity


def inspect_launch(xp, stage, raw):
    blocks, threads = stage.launch
    active = xp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(
        raw.kernel.ptr, threads, stage.shared_bytes
    )
    if active < 1:
        raise ValueError("no resident block fits on the active CUDA device")
    return LaunchResources(
        stage.entrypoint,
        blocks,
        threads,
        xp.cuda.Device().attributes["MultiProcessorCount"],
        raw.num_regs,
        raw.local_size_bytes,
        raw.shared_size_bytes,
        stage.shared_bytes,
        active,
    )
