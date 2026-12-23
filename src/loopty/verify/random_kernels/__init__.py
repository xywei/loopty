"""Random small kernels with known results, to compare compilers and backends on.

:func:`~loopty.verify.random_kernels.families.kernel_of` writes the kernel of a seed as
source text, :func:`~loopty.verify.random_kernels.kernels.plain` computes it without
loopty, and :func:`~loopty.verify.random_kernels.kernels.shrink` makes it smaller.
``loopty doctor --minutes`` and ``tests/soundness`` use them.
"""
