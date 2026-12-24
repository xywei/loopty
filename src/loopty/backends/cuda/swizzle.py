"""Checked CuTe-style XOR swizzle layouts and ``cp.async`` CUDA emitters.

Zero heavy top-level imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "SwizzleLayout",
    "cp_async_swizzle_preamble",
    "swizzle_cuda_preamble",
]


@dataclass(frozen=True)
class SwizzleLayout:
    """CuTe-style ``Swizzle<B, M, S>`` XOR shared-memory layout."""

    bits: int
    base: int
    shift: int
    cols: int
    elem_bytes: int = 2

    def __post_init__(self) -> None:
        if self.bits < 0 or self.bits > 6:
            raise ValueError(f"bits must be in [0, 6], got {self.bits}")
        if self.base < 0 or self.base > 10:
            raise ValueError(f"base must be in [0, 10], got {self.base}")
        if self.shift < 0 or self.shift > 16:
            raise ValueError(f"shift must be in [0, 16], got {self.shift}")
        if self.bits > 0 and self.shift < self.bits:
            raise ValueError(
                f"Swizzle<{self.bits}, {self.base}, {self.shift}> requires "
                f"shift >= bits so XOR source and target bitfields are disjoint"
            )
        if self.cols <= 0:
            raise ValueError(f"cols must be positive, got {self.cols}")
        if self.elem_bytes not in (1, 2, 4, 8):
            raise ValueError(
                f"elem_bytes must be one of (1, 2, 4, 8), got {self.elem_bytes}"
            )
        span = 1 << (self.base + self.bits)
        if self.bits > 0 and self.cols % span != 0:
            raise ValueError(
                f"cols={self.cols} must be a multiple of 2^(base+bits)={span} "
                f"for row-preserving bijection"
            )

    @classmethod
    def smem_128b_f16(cls, cols: int = 64) -> SwizzleLayout:
        """128-byte XOR swizzle for FP16/BF16 tiles (``cols`` in ``{64, 128}``)."""
        if cols == 64:
            return cls(bits=3, base=3, shift=3, cols=64, elem_bytes=2)
        if cols == 128:
            return cls(bits=3, base=3, shift=4, cols=128, elem_bytes=2)
        if cols % 64 != 0 or cols <= 0:
            raise ValueError(
                f"smem_128b_f16 requires cols a positive multiple of 64, got {cols}"
            )
        shift = (cols.bit_length() - 1) - 3
        if cols & (cols - 1) != 0 or shift < 3:
            raise ValueError(
                f"smem_128b_f16 requires power-of-two cols >= 64, got {cols}"
            )
        return cls(bits=3, base=3, shift=shift, cols=cols, elem_bytes=2)

    @classmethod
    def smem_64b_f16(cls, cols: int = 32) -> SwizzleLayout:
        """64-byte XOR swizzle for 32-col FP16/BF16 tiles (``Swizzle<2, 3, 3>``)."""
        return cls(bits=2, base=3, shift=3, cols=cols, elem_bytes=2)

    @classmethod
    def smem_32b_f16(cls, cols: int = 16) -> SwizzleLayout:
        """32-byte XOR swizzle for 16-col FP16/BF16 tiles (``Swizzle<1, 3, 3>``)."""
        return cls(bits=1, base=3, shift=3, cols=cols, elem_bytes=2)

    @classmethod
    def smem_fp64(cls, cols: int = 16) -> SwizzleLayout:
        """128-byte XOR swizzle for FP64 tiles (16B chunks = 2 doubles)."""
        return cls(bits=3, base=1, shift=3, cols=cols, elem_bytes=8)

    @property
    def bit_mask(self) -> int:
        """Target bitmask ``((1 << bits) - 1) << base``."""
        return ((1 << self.bits) - 1) << self.base

    @property
    def chunk_elems(self) -> int:
        """Number of contiguous elements per indivisible swizzle chunk."""
        return 1 << self.base

    @property
    def chunk_bytes(self) -> int:
        """Byte width of one indivisible swizzle chunk."""
        return self.chunk_elems * self.elem_bytes

    @property
    def row_bytes(self) -> int:
        """Byte stride of one logical row."""
        return self.cols * self.elem_bytes

    @property
    def c_func_name(self) -> str:
        """Canonical emitted CUDA device function name."""
        return f"swizzle_offset_{self.bits}_{self.base}_{self.shift}"

    def apply_linear(self, linear_offset: int) -> int:
        """Apply the XOR swizzle to a flat element offset."""
        if self.bits == 0:
            return linear_offset
        return linear_offset ^ ((linear_offset >> self.shift) & self.bit_mask)

    def offset(self, row: int, col: int) -> int:
        """Return the swizzled flat element offset for logical ``(row, col)``."""
        return self.apply_linear(row * self.cols + col)

    def byte_offset(self, row: int, col: int) -> int:
        """Return the swizzled byte offset for logical ``(row, col)``."""
        return self.offset(row, col) * self.elem_bytes

    def to_spec(self) -> Any:
        """Convert to a byte-indexed
        :class:`~loopty.backends.cuda.hw_layout.SwizzleSpec`."""
        from loopty.backends.cuda import hw_layout

        if self.bits == 0:
            return hw_layout.SwizzleSpec(bits=0, base=0, shift=0)
        log2_eb = self.elem_bytes.bit_length() - 1
        byte_base = self.base + log2_eb
        byte_shift = byte_base + self.shift
        return hw_layout.SwizzleSpec(
            bits=self.bits, base=byte_base, shift=byte_shift
        )

    def check_bijection(self, rows: int) -> bool:
        """Return ``True`` iff this is an involution/bijection via :mod:`hw_layout`."""
        from loopty.backends.cuda import hw_layout

        if rows <= 0:
            raise ValueError(f"rows must be positive, got {rows}")
        proof = hw_layout.check_swizzle_bijection(
            self.to_spec(), domain_size=rows * self.cols * self.elem_bytes
        )
        return bool(proof.is_bijection and proof.is_involution)

    def check_bank_conflicts(
        self,
        rows: int = 8,
        *,
        access_bytes: int = 16,
        num_banks: int = 32,
        bank_bytes: int = 4,
    ) -> dict[str, Any]:
        """Verify 32-bank conflict freedom via :mod:`loopty.backends.cuda.hw_layout`."""
        from loopty.backends.cuda import hw_layout

        if rows < 8:
            raise ValueError(f"rows must be >= 8 for ldmatrix check, got {rows}")
        chunk_e = max(1, access_bytes // self.elem_bytes)
        if self.cols % chunk_e != 0:
            raise ValueError(
                f"cols={self.cols} must be a multiple of access chunk {chunk_e}"
            )
        spec = self.to_spec()
        row_rep = hw_layout.analyze_bank_conflicts(
            spec,
            rows=rows,
            cols=self.cols,
            elem_bytes=self.elem_bytes,
            access_pattern="row",
            n_banks=num_banks,
            bank_bytes=bank_bytes,
        )
        col_pattern = "ldmatrix_x4" if access_bytes == 16 else "col"
        col_rep = hw_layout.analyze_bank_conflicts(
            spec,
            rows=rows,
            cols=self.cols,
            elem_bytes=self.elem_bytes,
            access_pattern=col_pattern,
            n_banks=num_banks,
            bank_bytes=bank_bytes,
        )
        max_ways = max(row_rep.max_ways, col_rep.max_ways)
        return {
            "spec": spec,
            "row_ways": int(row_rep.max_ways),
            "col_ways": int(col_rep.max_ways),
            "max_ways": int(max_ways),
            "conflict_free": (row_rep.max_ways == 1 and col_rep.max_ways == 1),
            "bank_fact": col_rep.fact,
        }

    def emit_cuda_helper(self) -> str:
        """Emit ``__device__ __forceinline__ int swizzle_offset_<B>_<M>_<S>(r, c)``."""
        fn = self.c_func_name
        mask_hex = f"0x{self.bit_mask:x}"
        if self.bits == 0:
            body_expr = "off"
        else:
            body_expr = f"off ^ ((off >> {self.shift}) & {mask_hex})"
        return (
            f"__device__ __forceinline__ int {fn}(int row, int col)\n"
            "{\n"
            f"    const int off = row * {self.cols} + col;\n"
            f"    return {body_expr};\n"
            "}\n"
            f"__device__ __forceinline__ int {fn}_strided(int row, int col, int cols)\n"
            "{\n"
            "    const int off = row * cols + col;\n"
            f"    return {body_expr};\n"
            "}"
        )


def swizzle_cuda_preamble(layout: SwizzleLayout) -> tuple[str, str]:
    """Return a ``(key, cuda_source)`` preamble with ``swizzle_offset_<B>_<M>_<S>``."""
    key = f"04_loopty_swizzle_{layout.bits}_{layout.base}_{layout.shift}_c{layout.cols}"
    return (key, layout.emit_cuda_helper())


def cp_async_swizzle_preamble(layout: SwizzleLayout) -> tuple[str, str]:
    """Return a ``(key, cuda_source)`` preamble with XOR swizzle + ``cp.async``."""
    from loopty.backends.cuda._ptx_common import cp_async_ptx_helpers

    b, m, s = layout.bits, layout.base, layout.shift
    fn = layout.c_func_name
    elems_per_16b = 16 // layout.elem_bytes
    if 16 % layout.elem_bytes != 0 or layout.cols % elems_per_16b != 0:
        raise ValueError(
            f"cp.async 16B transfer requires cols={layout.cols} * elem_bytes="
            f"{layout.elem_bytes} to be a multiple of 16 bytes"
        )
    vec_cols = layout.cols // elems_per_16b
    key = f"05_loopty_cp_async_swizzle_{b}_{m}_{s}_c{layout.cols}_e{layout.elem_bytes}"
    code = f"""{layout.emit_cuda_helper()}

{cp_async_ptx_helpers()}

template <typename T>
__device__ __forceinline__ void cp_async_load_tile_swizzled_{b}_{m}_{s}(
    T *__restrict__ smem_tile,
    const T *__restrict__ gmem_tile,
    int tile_rows, int gmem_row_stride, int valid_rows, int tid, int n_threads)
{{
    constexpr int VEC_COLS = {vec_cols}, ELEMS_PER_VEC = {elems_per_16b};
    const int total_vecs = tile_rows * VEC_COLS;
    for (int v = tid; v < total_vecs; v += n_threads) {{
        const int r = v / VEC_COLS, c = (v % VEC_COLS) * ELEMS_PER_VEC;
        const int sw_off = {fn}(r, c);
        if (r < valid_rows)
            cp_async_cg_16(
                smem_tile + sw_off, gmem_tile + (size_t)r * gmem_row_stride + c);
        else
            *reinterpret_cast<uint4 *>(smem_tile + sw_off) = make_uint4(0u, 0u, 0u, 0u);
    }}
}}"""
    return (key, code)
