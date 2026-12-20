"""Internal modular implementation of :mod:`loopty.pipeline`.

Splits the two independent subsystems cleanly:

- :mod:`loopty._pipeline.protocol`: asynchronous TMA happens-before protocol
  checker.
- :mod:`loopty._pipeline.arena`: whole-pipeline single-entrypoint lowering,
  liveness-colored scratch arena planning, and ISL backward demand slicing.

All public and backward-compatible symbols remain re-exported by
:mod:`loopty.pipeline`.
"""

from __future__ import annotations
