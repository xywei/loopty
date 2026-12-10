"""Loading a cubin and launching a loopy kernel from it, with CuPy.

The grid and the block are loopy's (``get_grid_size_upper_bounds_as_exprs``),
evaluated on the call's integer arguments; the block must be the size loopy
wrote into ``__launch_bounds__``. Arrays are CuPy arrays and the arguments
go in loopy's order. CuPy is imported here and nowhere else in loopty.

This is the pilot's executor. The one the package is meant to have loads
through ``cuda.core`` and takes any array with ``__cuda_array_interface__``,
so that loopty depends on no array library.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from loopty.cuda.build import Build


def grid_and_block(t_unit: Any, values: Mapping[str, int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """loopy's grid and block for ``t_unit``'s entry point, at ``values``."""
    from pymbolic import evaluate

    kernel = t_unit.default_entrypoint
    gsize, lsize = kernel.get_grid_size_upper_bounds_as_exprs(t_unit.callables_table)

    def sizes(exprs: Any) -> tuple[int, ...]:
        out = tuple(int(evaluate(e, dict(values))) for e in exprs)
        return out + (1,) * (3 - len(out))

    return sizes(gsize), sizes(lsize)


class Launcher:
    """A kernel of a cubin, launched with loopy's arguments in loopy's order."""

    def __init__(self, build: Build, t_unit: Any) -> None:
        import cupy

        self.t_unit = t_unit
        kernel = t_unit.default_entrypoint
        self.name = kernel.name
        self.args = [arg.name for arg in kernel.args]
        self.dtypes = {
            arg.name: getattr(arg.dtype, "numpy_dtype", None) for arg in kernel.args
        }
        self.module = cupy.RawModule(path=str(build.cubin))
        self.function = self.module.get_function(self.name)

    def __call__(self, stream: Any = None, **arguments: Any) -> None:
        missing = [name for name in self.args if name not in arguments]
        if missing:
            raise TypeError(f"{self.name} needs {', '.join(missing)}")
        values = {
            name: int(value) for name, value in arguments.items()
            if isinstance(value, (int, np.integer))
        }
        grid, block = grid_and_block(self.t_unit, values)
        packed = []
        for name in self.args:
            value = arguments[name]
            if isinstance(value, (int, np.integer)):
                packed.append(self.dtypes[name].type(value))
            else:
                packed.append(value)
        if stream is None:
            self.function(grid, block, tuple(packed))
        else:
            with stream:
                self.function(grid, block, tuple(packed))
