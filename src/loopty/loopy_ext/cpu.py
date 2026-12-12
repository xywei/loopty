"""Fixed-shape FP64 GEMM with explicit host vectors on unmodified Loopy."""

import loopy as lp
import numpy as np
from loopy.target.c.c_execution import CCompiler


def compiler_flags(*, contract: bool = False, native: bool = False) -> tuple[str, ...]:
    """GCC/Clang math and ISA flags shared by the JIT and exported C."""
    if type(contract) is not bool:
        raise ValueError("contract must be a boolean")
    if type(native) is not bool:
        raise ValueError("native must be a boolean")
    flags = (
        "-fno-fast-math",
        "-ffp-contract=fast" if contract else "-ffp-contract=off",
    )
    return flags + ("-march=native",) if native else flags


def _microkernel(m, n, k, rows, width, vectors, pack, transpose_a, block_k):
    """Reuse each A input across the vectors of a row of the output tile."""
    cols = width * vectors
    code = [
        "{",
        f"typedef double vec __attribute__((vector_size({8 * width})));",
        f"const int64_t ii = {rows} * tile_r;",
        *(f"vec acc{r}_{v} = {{0}};" for r in range(rows) for v in range(vectors)),
    ]
    axes = ["tile_r", "tile_c"]
    reads = ["A", "panel" if pack else "B"]
    if block_k is not None:
        axes.append("tile_k")
        reads.append("C")
        code.extend(
            [
                f"const int64_t base = {block_k} * tile_k;",
                f"const int64_t jj = {cols} * tile_c;",
                "if (tile_k > 0) {",
            ]
        )
        # Partial edge tiles can have entire vectors outside C. Only form
        # the pointer when its first element lies in the allocation.
        for v in range(vectors):
            code.extend(
                [
                    f"  if (jj + {v * width} < {n}) {{",
                    f"    const int left = {n} - jj - {v * width};",
                    f"    const int lanes = left < {width} ? left : {width};",
                    *(
                        f"    if (ii + {r} < {m}) __builtin_memcpy(&acc{r}_{v}, "
                        f"C + (ii + {r}) * {n} + jj + {v * width}, "
                        "lanes * sizeof(double));"
                        for r in range(rows)
                    ),
                    "  }",
                ]
            )
        code.extend(
            [
                "}",
                f"for (int t = 0; t < {block_k} && base + t < {k}; ++t) {{",
            ]
        )
    else:
        code.append(f"for (int t = 0; t < {k}; ++t) {{")
    if pack:
        for v in range(vectors):
            code.append(f"  vec b{v};")
            code.append(
                f"  __builtin_memcpy(&b{v}, panel + t * {cols} + {v * width}, "
                f"sizeof b{v});"
            )
    else:
        code.extend(
            [
                "  vec b0 = {0};",
                f"  const int64_t jj = {width} * tile_c;",
                f"  const int lanes = {n} - jj < {width} ? {n} - jj : {width};",
                f"  __builtin_memcpy(&b0, B + t * {n} + jj, lanes * sizeof(double));",
            ]
        )
    outputs = []
    coord = "t" if block_k is None else "(base + t)"
    for r in range(rows):
        index = (
            f"{coord} * {m} + ii + {r}"
            if transpose_a
            else f"(ii + {r}) * {k} + {coord}"
        )
        code.extend(
            [
                f"  if (ii + {r} < {m}) {{",
                f"    const double a = A[{index}];",
                *(f"    acc{r}_{v} += a * b{v};" for v in range(vectors)),
                "  }",
            ]
        )
    code.append("}")
    for r in range(rows):
        for lane in range(cols):
            name = f"out_{r}_{lane}"
            outputs.append(name)
            v, offset = divmod(lane, width)
            code.append(f"{name} = acc{r}_{v}[{offset}];")
    code.append("}")
    return lp.CInstruction(
        axes,
        "\n".join(code),
        read_variables=frozenset(reads),
        assignees=tuple(outputs),
        within_inames=frozenset(axes),
        # A read of C consumes the previous sequential K iteration,
        # so it must not introduce a dependency on the current stores.
        depends_on_is_final=True,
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
    vectors: int = 1,
    block_k: int | None = None,
    contract: bool = False,
    native: bool = False,
    transpose_a: bool = False,
    transpose_b: bool = False,
) -> lp.TranslationUnit:
    """Build C[m,n] = A[m,k] @ B[k,n] on disjoint, contiguous C-order arrays.

    The JIT uses -fno-fast-math and -ffp-contract=off for separate FP64
    multiplication and addition in increasing K order. contract=True allows
    FMA with -ffp-contract=fast. native=True selects the build host ISA.
    Use compiler_flags() with the same options on exported C.

    Packing copies B once per tile column and K block for all row tiles.
    Each row covers width * vectors columns. Set block_k to bound the
    panel to min(k, block_k) * width * vectors doubles
    (512 KiB maximum). The first block starts from zero. Each subsequent
    block continues from the previous C tile. No vector alignment is needed.

    The vector calculation and its reads are opaque to Loopy. Keep the dense
    layouts and sequential tile_k order intact when composing transforms.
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
    if type(vectors) is not int or vectors not in (1, 2, 4):
        raise ValueError("vectors must be 1, 2 or 4")
    if vectors > 1 and not pack:
        raise ValueError("vectors > 1 requires pack=True")
    cols = width * vectors
    if transpose_b and not pack:
        raise ValueError("transposed B needs Simd(pack=True)")
    flags = compiler_flags(contract=contract, native=native)
    if block_k is not None:
        if type(block_k) is not int or block_k <= 0:
            raise ValueError("block_k must be a positive integer")
        if not pack:
            raise ValueError("block_k requires pack=True")
        block_k = min(k, block_k)
    bk = block_k or k
    if pack and bk * cols * 8 > 512 * 1024:
        raise ValueError("packed panel exceeds 512 KiB, reduce block_k")
    nr, nc = (m + rows - 1) // rows, (n + cols - 1) // cols
    args = [
        lp.GlobalArg(
            v, np.float64, shape=shape, order="C", is_input=v != "C", is_output=v == "C"
        )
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
    outer = "tile_c"
    if block_k is not None:
        domains.append(f"{{[tile_k]: 0<=tile_k<{(k + bk - 1) // bk}}}")
        outer += ",tile_k"
    if pack:
        args.append(
            lp.TemporaryVariable(
                "panel",
                np.float64,
                shape=(bk, cols),
                order="C",
                address_space=lp.AddressSpace.PRIVATE,
            )
        )
        domains.append(f"{{[s,lane]: 0<=s<{bk} and 0<=lane<{cols}}}")
        col = f"({cols}*tile_c+lane)"
        coord = "s" if block_k is None else f"({bk}*tile_k+s)"
        valid = f"{col} < {n}"
        if block_k is not None:
            valid += f" and {coord} < {k}"
        index = f"{col},{coord}" if transpose_b else f"{coord},{col}"
        insns.append(f"panel[s,lane] = (B[{index}] if {valid} else 0.0) {{id=fill}}")
    insns.append(
        _microkernel(m, n, k, rows, width, vectors, pack, transpose_a, block_k)
    )
    store_axes = outer.replace(",", ":") + ":tile_r"
    for r in range(rows):
        for lane in range(cols):
            name = f"out_{r}_{lane}"
            args.append(
                lp.TemporaryVariable(
                    name, np.float64, shape=(), address_space=lp.AddressSpace.PRIVATE
                )
            )
            i, j = f"({rows}*tile_r+{r})", f"({cols}*tile_c+{lane})"
            insns.append(
                f"C[{i},{j}] = {name} {{if={i}<{m} and {j}<{n}, inames={store_axes}}}"
            )
    compiler = CCompiler(cflags=["-std=c99", "-O3", "-fPIC", *flags])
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
        unit = lp.prioritize_loops(unit, f"{outer},s,lane")
    return lp.prioritize_loops(unit, f"{outer},tile_r")
