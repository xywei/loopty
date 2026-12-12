"""Fixed-shape FP64 GEMM with explicit host vectors on unmodified Loopy."""

import loopy as lp
import numpy as np
from loopy.target.c.c_execution import CCompiler


def _microkernel(m, n, k, rows, width, pack, transpose_a):
    """Emit one rows-by-width tile, keeping each vector live over the sum."""
    code = [
        "{",
        f"typedef double vec __attribute__((vector_size({8 * width})));",
        f"const int64_t ii = {rows} * tile_r;",
        *(f"vec acc{r} = {{0}};" for r in range(rows)),
        f"for (int t = 0; t < {k}; ++t) {{",
        "  vec b = {0};",
    ]
    if pack:
        code.append(f"  __builtin_memcpy(&b, panel + t * {width}, sizeof b);")
    else:
        code.extend(
            [
                f"  const int64_t jj = {width} * tile_c;",
                f"  const int lanes = {n} - jj < {width} ? {n} - jj : {width};",
                f"  __builtin_memcpy(&b, B + t * {n} + jj, lanes * sizeof(double));",
            ]
        )
    outputs = []
    for r in range(rows):
        index = f"t * {m} + ii + {r}" if transpose_a else f"(ii + {r}) * {k} + t"
        code.append(f"  if (ii + {r} < {m}) acc{r} += A[{index}] * b;")
    code.append("}")
    for r in range(rows):
        for lane in range(width):
            name = f"out_{r}_{lane}"
            outputs.append(name)
            code.append(f"{name} = acc{r}[{lane}];")
    code.append("}")
    return lp.CInstruction(
        "tile_r,tile_c",
        "\n".join(code),
        read_variables=frozenset(["A", "panel" if pack else "B"]),
        assignees=tuple(outputs),
        within_inames=frozenset(["tile_c", "tile_r"]),
        id="accumulate",
        depends_on=frozenset(["fill"]) if pack else frozenset(),
    )


def gemm(
    m: int,
    n: int,
    k: int,
    *,
    rows: int,
    width: int,
    pack: bool = False,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> lp.TranslationUnit:
    """Build C[m,n] = A[m,k] @ B[k,n] on disjoint, contiguous C-order arrays.

    The JIT requests separate FP64 multiply and add in increasing K order.
    Compile exported C with GCC/Clang -fno-fast-math -ffp-contract=off.
    No vector alignment is required. Packing copies a column panel of B
    once per tile column, using at most 512 KiB of stack space. The inner
    vector calculation and its input reads are opaque to Loopy. Keep the
    dense layouts and tile ordering intact when composing transforms.
    """
    if type(transpose_a) is not bool or type(transpose_b) is not bool:
        raise ValueError("transpose_a and transpose_b must be boolean")
    if any(type(size) is not int or size < 1 for size in (m, n, k)):
        raise ValueError("m, n and k must be positive integers")
    if max(m * k, k * n, m * n) >= 2**31:
        raise ValueError("each matrix must fit in signed 32-bit indexing")
    if type(rows) is not int or not 1 <= rows <= 16:
        raise ValueError("rows must be an integer in [1, 16]")
    if type(width) is not int or width not in (2, 4, 8):
        raise ValueError("width must be 2, 4 or 8 doubles")
    if type(pack) is not bool:
        raise ValueError("pack must be a boolean")
    if transpose_b and not pack:
        raise ValueError("transposed B needs Simd(pack=True)")
    if pack and k * width * 8 > 512 * 1024:
        raise ValueError("packed panel exceeds 512 KiB, use pack=False")
    nr, nc = (m + rows - 1) // rows, (n + width - 1) // width
    args = [
        lp.GlobalArg(v, np.float64, shape=shape, order="C")
        for v, shape in zip(
            "ABC",
            [
                (k, m) if transpose_a else (m, k),
                (n, k) if transpose_b else (k, n),
                (m, n),
            ],
            strict=True,
        )
    ]
    domains = [f"{{[tile_c,tile_r]: 0<=tile_c<{nc} and 0<=tile_r<{nr}}}"]
    insns = []
    if pack:
        args.append(
            lp.TemporaryVariable(
                "panel",
                np.float64,
                shape=(k, width),
                order="C",
                address_space=lp.AddressSpace.PRIVATE,
            )
        )
        domains.append(f"{{[s,lane]: 0<=s<{k} and 0<=lane<{width}}}")
        col = f"({width}*tile_c+lane)"
        index = f"{col},s" if transpose_b else f"s,{col}"
        insns.append(
            f"panel[s,lane] = (B[{index}] if {col} < {n} else 0.0) {{id=fill}}"
        )
    insns.append(_microkernel(m, n, k, rows, width, pack, transpose_a))
    for r in range(rows):
        for lane in range(width):
            name = f"out_{r}_{lane}"
            args.append(
                lp.TemporaryVariable(
                    name, np.float64, shape=(), address_space=lp.AddressSpace.PRIVATE
                )
            )
            i, j = f"({rows}*tile_r+{r})", f"({width}*tile_c+{lane})"
            insns.append(f"C[{i},{j}] = {name} {{if={i}<{m} and {j}<{n}}}")
    compiler = CCompiler(
        cflags=["-std=c99", "-O3", "-fPIC", "-fno-fast-math", "-ffp-contract=off"]
    )
    unit = lp.make_kernel(
        domains,
        insns,
        args,
        name="vector_gemm",
        index_dtype=np.int64,
        target=lp.ExecutableCTarget(compiler=compiler),
        lang_version=(2018, 2),
    )
    if pack:
        unit = lp.prioritize_loops(unit, "tile_c,s,lane")
    return lp.prioritize_loops(unit, "tile_c,tile_r")
