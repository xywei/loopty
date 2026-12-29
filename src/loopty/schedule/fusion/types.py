"""Public fusion result and refusal types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lanky.ledger import Fact

from loopty.schedule import IllegalCast


class FusionError(IllegalCast):
    """Raised when producer-consumer fusion is unsound or unsupported.

    Subclasses :class:`~loopty.schedule.IllegalCast` so callers handling
    schedule refusals also catch fusion refusals. ``witness`` carries a
    structured ISL counterexample whenever ISL refutes coverage, injectivity,
    or dependence preservation.
    """

    def __init__(
        self,
        message: str,
        *,
        witness: dict[str, Any] | None = None,
        producer: str = "",
        consumer: str = "",
        buffer: str = "",
    ) -> None:
        super().__init__(message)
        self.witness = witness
        self.reason = message
        self.producer = producer
        self.consumer = consumer
        self.buffer = buffer


@dataclass(frozen=True)
class FusedKernelResult:
    """Result of checked producer-consumer fusion."""

    kernel: Any
    source: str
    obligations: tuple[Fact, ...]
    eliminated_buffer: str
    eliminated_buffers: tuple[str, ...] = ()
    isl_proved: bool = True
    producer_write_domain: Any = None
    consumer_read_domain: Any = None
    fusion_fact: Fact | None = None

    def __post_init__(self) -> None:
        if not self.eliminated_buffers and self.eliminated_buffer:
            object.__setattr__(self, "eliminated_buffers", (self.eliminated_buffer,))

