"""Checked CuTe-style XOR swizzle layouts and ``cp.async`` CUDA emitters.

Provides :class:`SwizzleLayout` with built-in exact bijection and 32-bank
shared-memory conflict checking (plus optional ``lanky.hw_layout`` hook when
installed), and emits inline CUDA C++ swizzle offset and 16-byte coalesced
``cp.async.cg.shared.global`` helpers.

Zero heavy top-level imports: importing this module never pulls in ``numpy``,
``islpy``, ``loopy``, ``pyopencl``, or ``lanky``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SwizzleLayout",
    "cp_async_swizzle_preamble",
    "swizzle_cuda_preamble",
]


@dataclass(frozen=True)
class SwizzleLayout:
    """CuTe-style ``Swizzle<B, M, S>`` XOR shared-memory layout.

    For a 2D row-major tile of width ``cols`` elements (each ``elem_bytes``
    bytes), the linear element index ``off = row * cols + col`` is mapped via:

    .. code-block:: text

        swizzled = off ^ ((off >> shift) & (((1 << bits) - 1) << base))

    Standard 16-byte chunk (``base=3`` for 2-byte FP16/BF16, ``base=1`` for
    8-byte FP64) presets:

    * 128B swizzle on 64 FP16 cols: ``SwizzleLayout(3, 3, 3, cols=64, elem_bytes=2)``
    * 128B swizzle on 128 FP16 cols: ``SwizzleLayout(3, 3, 4, cols=128, elem_bytes=2)``
    * 64B swizzle on 32 FP16 cols: ``SwizzleLayout(2, 3, 3, cols=32, elem_bytes=2)``
    * 32B swizzle on 16 FP16 cols: ``SwizzleLayout(1, 3, 3, cols=16, elem_bytes=2)``
    """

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

    def check_bijection(self, rows: int) -> bool:
        """Return ``True`` iff this is a bijection/involution on ``rows x cols``."""
        if rows <= 0:
            raise ValueError(f"rows must be positive, got {rows}")
        total = rows * self.cols
        seen: set[int] = set()
        for r in range(rows):
            for c in range(self.cols):
                lin = r * self.cols + c
                sw = self.apply_linear(lin)
                if sw < 0 or sw >= total or sw in seen:
                    return False
                if self.apply_linear(sw) != lin:
                    return False
                seen.add(sw)
        return len(seen) == total

    def bank_of(
        self,
        row: int,
        col: int,
        *,
        num_banks: int = 32,
        bank_bytes: int = 4,
    ) -> int:
        """Return the shared-memory bank index ``[0, num_banks)`` for ``(row, col)``."""
        return (self.byte_offset(row, col) // bank_bytes) % num_banks

    def max_bank_conflict_ways(
        self,
        coords: Sequence[tuple[int, int]],
        *,
        access_bytes: int | None = None,
        num_banks: int = 32,
        bank_bytes: int = 4,
    ) -> int:
        """Compute exact NVIDIA shared-memory bank-conflict degree for ``coords``.

        Models 32-bit bank broadcasts: multiple accesses to the *same* 32-bit
        word address count once (broadcast), while distinct word addresses
        landing in the same bank increment that bank's conflict way count.
        Returns ``1`` when completely conflict-free.
        """
        width = self.elem_bytes if access_bytes is None else access_bytes
        if width <= 0:
            raise ValueError(f"access_bytes must be positive, got {width}")
        n_words = max(1, (width + bank_bytes - 1) // bank_bytes)
        bank_to_words: dict[int, set[int]] = {}
        for r, c in coords:
            base_word = self.byte_offset(r, c) // bank_bytes
            for w in range(n_words):
                word_addr = base_word + w
                bank = word_addr % num_banks
                bank_to_words.setdefault(bank, set()).add(word_addr)
        if not bank_to_words:
            return 0
        return max(len(words) for words in bank_to_words.values())

    def check_bank_conflicts(
        self,
        rows: int = 8,
        *,
        access_bytes: int = 16,
        num_banks: int = 32,
        bank_bytes: int = 4,
    ) -> dict[str, Any]:
        """Verify 32-bank conflict freedom for row ``cp.async`` and col ``ldmatrix``.

        Checks:
        - Row-wise 128-byte (8 x 16B) transactions across each row.
        - Column-wise 8-row x 16B ``ldmatrix.m8n8`` transactions across every
          16-byte column group.
        """
        if rows < 8:
            raise ValueError(f"rows must be >= 8 for ldmatrix check, got {rows}")
        chunk_e = max(1, access_bytes // self.elem_bytes)
        if self.cols % chunk_e != 0:
            raise ValueError(
                f"cols={self.cols} must be a multiple of access chunk {chunk_e}"
            )
        n_chunks = self.cols // chunk_e
        chunks_per_phase = min(n_chunks, (num_banks * bank_bytes) // access_bytes)

        max_row_ways = 1
        for r in range(min(rows, 16)):
            for c0 in range(0, n_chunks, chunks_per_phase):
                coords = [
                    (r, (c0 + k) * chunk_e)
                    for k in range(min(chunks_per_phase, n_chunks - c0))
                ]
                ways = self.max_bank_conflict_ways(
                    coords,
                    access_bytes=access_bytes,
                    num_banks=num_banks,
                    bank_bytes=bank_bytes,
                )
                if ways > max_row_ways:
                    max_row_ways = ways

        max_col_ways = 1
        for c_idx in range(n_chunks):
            for r0 in range(0, rows - 7, 8):
                coords = [(r0 + dr, c_idx * chunk_e) for dr in range(8)]
                ways = self.max_bank_conflict_ways(
                    coords,
                    access_bytes=access_bytes,
                    num_banks=num_banks,
                    bank_bytes=bank_bytes,
                )
                if ways > max_col_ways:
                    max_col_ways = ways

        return {
            "row_ways": max_row_ways,
            "col_ways": max_col_ways,
            "conflict_free": (max_row_ways == 1 and max_col_ways == 1),
        }

    def verify_with_lanky(self, rows: int = 8) -> dict[str, Any] | None:
        """Optional ``lanky.hw_layout`` verification hook when ``lanky`` is installed.

        Converts this element-indexed ``Swizzle<B, M, S>`` layout into
        ``lanky.hw_layout.SwizzleSpec`` (byte-indexed) and runs
        ``check_swizzle_bijection`` and ``analyze_bank_conflicts``.
        Returns ``None`` gracefully when ``lanky.hw_layout`` is unavailable.
        """
        try:
            import importlib

            hw_layout = importlib.import_module("lanky.hw_layout")
        except ImportError:
            return None
        spec_cls = getattr(hw_layout, "SwizzleSpec", None)
        bij_fn = getattr(hw_layout, "check_swizzle_bijection", None)
        bank_fn = getattr(hw_layout, "analyze_bank_conflicts", None)
        if spec_cls is None or bij_fn is None or bank_fn is None:
            return None
        log2_eb = self.elem_bytes.bit_length() - 1
        byte_base = self.base + log2_eb
        byte_shift = byte_base + self.shift
        spec = spec_cls(bits=self.bits, base=byte_base, shift=byte_shift)
        bij = bij_fn(spec, domain_size=rows * self.cols * self.elem_bytes)
        pattern = "ldmatrix_x4" if self.chunk_bytes == 16 else "row"
        banks = bank_fn(
            spec,
            rows=rows,
            cols=self.cols,
            elem_bytes=self.elem_bytes,
            access_pattern=pattern,
        )
        return {
            "spec": spec,
            "is_bijection": bool(getattr(bij, "is_bijection", True)),
            "is_involution": bool(getattr(bij, "is_involution", True)),
            "max_ways": int(getattr(banks, "max_ways", 1)),
            "conflict_free": int(getattr(banks, "max_ways", 1)) == 1,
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
    """Return a ``(key, cuda_source)`` preamble with XOR swizzle + ``cp.async`` helpers.

    Emits:
    - ``swizzle_offset_<B>_<M>_<S>(int row, int col)``
    - ``cp_async_cg_16(void *smem_ptr, const void *gmem_ptr)``
    - ``cp_async_commit_group()``
    - ``template <int N> cp_async_wait_group()``
    - ``cp_async_wait_all()``
    - ``cp_async_load_tile_swizzled_<B>_<M>_<S>(...)`` (16B coalesced tile loader)
    """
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void cp_async_cg_16(
    void *smem_ptr, const void *gmem_ptr)
{{
    unsigned smem_addr = static_cast<unsigned>(
        __cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n"
                 :: "r"(smem_addr), "l"(gmem_ptr));
}}

__device__ __forceinline__ void cp_async_commit_group()
{{
    asm volatile("cp.async.commit_group;\\n" ::: "memory");
}}

template <int N>
__device__ __forceinline__ void cp_async_wait_group()
{{
    asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory");
}}

__device__ __forceinline__ void cp_async_wait_all()
{{
    asm volatile("cp.async.wait_all;\\n" ::: "memory");
}}
#else
__device__ __forceinline__ void cp_async_cg_16(
    void *smem_ptr, const void *gmem_ptr)
{{
    *reinterpret_cast<uint4 *>(smem_ptr) =
        *reinterpret_cast<const uint4 *>(gmem_ptr);
}}

__device__ __forceinline__ void cp_async_commit_group() {{}}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {{}}

__device__ __forceinline__ void cp_async_wait_all() {{}}
#endif

template <typename T>
__device__ __forceinline__ void cp_async_load_tile_swizzled_{b}_{m}_{s}(
    T *__restrict__ smem_tile,
    const T *__restrict__ gmem_tile,
    int tile_rows,
    int gmem_row_stride,
    int valid_rows,
    int tid,
    int n_threads)
{{
    constexpr int VEC_COLS = {vec_cols};
    constexpr int ELEMS_PER_VEC = {elems_per_16b};
    const int total_vecs = tile_rows * VEC_COLS;
    for (int v = tid; v < total_vecs; v += n_threads) {{
        const int r = v / VEC_COLS;
        const int c = (v % VEC_COLS) * ELEMS_PER_VEC;
        const int sw_off = {fn}(r, c);
        if (r < valid_rows) {{
            cp_async_cg_16(smem_tile + sw_off, gmem_tile + r * gmem_row_stride + c);
        }} else {{
            *reinterpret_cast<uint4 *>(smem_tile + sw_off) = make_uint4(0u, 0u, 0u, 0u);
        }}
    }}
}}"""
    return (key, code)
