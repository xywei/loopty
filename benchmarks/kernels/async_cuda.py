"""Render a checked FP64 Hopper panel program directly as CUDA C++.

The async copy group protocol is explicit here. The per-thread commit
includes empty drain groups. The first block barrier makes the completed
copies visible across warps and the second protects slot reuse.
"""

from __future__ import annotations

from string import Template
from textwrap import indent

from .async_checks import check
from .async_program import AsyncProgram


def source(program: AsyncProgram) -> str:
    """Emit a checked FP64 GEMM tile for a flat grid of 128-thread blocks.

    Supply disjoint dense row-major FP64 matrices A, B and C with 16-byte
    aligned inputs. If requested, pass a disjoint FP64 bias vector of
    length N immediately before C. Launch with program.shared_bytes dynamic
    shared memory.
    """
    check(program)
    body = "\n".join(_action(program, name) for name in program.actions)
    if program.group_rows == 1:
        block_i = f"(blockIdx.x / (N / {program.block_n}))"
        block_j = f"(blockIdx.x % (N / {program.block_n}))"
    else:
        block_i, block_j = program.traversal.cuda_coords()
    warp_j = f"((t / 32) % {program.warp_cols})"
    code = _KERNEL.substitute(
        block_i=block_i,
        block_j=block_j,
        block_m=program.block_m,
        block_n=program.block_n,
        warp_i=f"(t / {32 * program.warp_cols})",
        warp_j=warp_j,
        warp_m=program.warp_m,
        warp_n=program.warp_n,
        tiles_m=program.tiles_m,
        tiles_n=program.tiles_n,
        bias_arg="const double *bias, " if program.epilogue.bias else "",
        store=_store(program, warp_j),
        n=program.n,
        k=program.k,
        depth=program.depth,
        stages=program.stages,
        unroll=program.unroll,
        pitch_a=program.pitch_a,
        pitch_b=program.pitch_b,
        body=indent(body, "    "),
    )

    check_realization(program, code)
    return code


def check_realization(program: AsyncProgram, code: str) -> None:
    """Check this renderer's source shape against the validated action list.

    This is a regression guard for a fixed template. It checks neither
    arbitrary CUDA control flow nor compiled machine instructions.
    """

    def require(ok, part):
        if not ok:
            raise ValueError(f"CUDA panel realization differs at {part}")

    p = program
    header = "  for (int q = 0; q < steps + S - 1; q++) {\n"
    prefix, _, rest = code.partition(header)
    body, end, _ = rest.partition("\n  }\n")
    require(end and code.count(header) == 1, "pipeline loop")
    require(
        f"constexpr int K = {p.k}, N = {p.n}, DEPTH = {p.depth}, S = {p.stages};"
        in prefix
        and "constexpr int steps = K / DEPTH;" in prefix,
        "pipeline bounds",
    )
    require(
        'asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"' in prefix,
        "copy instruction",
    )

    # Verify the unconditional operations at loop depth one, independently
    # of _action. The copy guards are the only blocks before the commit.
    top = []
    for line in body.splitlines():
        if "transfer_pair(" in line:
            top.append(line.split("[row]", 1)[0])
        elif line.startswith("    ") and line[4:5] not in (" ", "#"):
            top.append(line[4:])
    expected = []
    for action in p.actions[:2]:
        operand = action[-1]
        threads = p.copy_threads(operand.upper())
        guard = f" && t < {threads}" if threads < 128 else ""
        expected.extend(
            [
                f"if (q < steps{guard}) {{",
                f"        transfer_pair(&s{operand}[q % S]",
                "}",
            ]
        )
    expected.extend(
        [
            'asm volatile("cp.async.commit_group;" ::: "memory");',
            "if (q < S - 1) continue;",
            'asm volatile("cp.async.wait_group %0;" '
            f':: "n"({p.wait_groups}) : "memory");',
            "__syncthreads();",
            f"int slot = (q + {p.slot_offset}) % S;",
            "for (int k0 = 0; k0 < DEPTH; k0 += 8) {",
            "}",
            "__syncthreads();",
        ]
    )
    require(
        top == expected
        and code.count("__syncthreads") == 2
        and body.count("if (") == 3
        and body.count("continue;") == 1,
        "copy-group order",
    )
    compute = body.split("__syncthreads();")[1]
    mma = 'asm volatile("mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64.rn "'
    loads, found, _ = compute.partition(mma)
    require(
        found and "= sa[slot]" in loads and "= sb[slot]" in loads,
        "tensor step",
    )
    require(code.count("asm volatile") == 4, "instruction count")


def _store(program, warp_j):
    epilogue = program.epilogue
    row = "i0 + i + 16 * x + 8 * (r / 2)"
    col = f"j0 + {program.warp_n} * {warp_j} +"
    tail = "8 * y + 2 * (lane % 4) + r % 2"
    if epilogue.identity:
        return f"\n        C[({row}) * N + {col}\n          {tail}] = c[x][y][r];"
    lines = [
        f"int col = {col} {tail};",
        "double value = c[x][y][r];",
    ]
    lines.extend(output_steps(epilogue))
    lines.append(f"C[({row}) * N + col] = value;")
    return " {\n" + indent("\n".join(lines), "        ") + "\n      }"


def output_steps(epilogue):
    lines = []
    if epilogue.scale != 1.0:
        lines.append(f"value = __dmul_rn({epilogue.scale!r}, value);")
    if epilogue.bias:
        lines.append("value = __dadd_rn(value, bias[col]);")
    if epilogue.relu:
        lines.append("value = value < 0.0 ? 0.0 : value;")
    return lines


def _action(program, name):
    if name in ("copy_a", "copy_b"):
        operand = "A" if name == "copy_a" else "B"
        row, col = program.cuda_coords(operand)
        offset = (
            "(i0 + row) * K + q * DEPTH + col"
            if operand == "A"
            else "(q * DEPTH + row) * N + j0 + col"
        )
        # Predicate only the transfers. Every warp still commits its group.
        threads = program.copy_threads(operand)
        return _COPY.substitute(
            guard=f" && t < {threads}" if threads < 128 else "",
            rounds=program.rounds(operand),
            row=row,
            col=col,
            dst_col=program.cuda_col(operand, "row", "col"),
            offset=offset,
            src=operand,
            dst="s" + operand.lower(),
        )
    if name == "commit":
        return 'asm volatile("cp.async.commit_group;" ::: "memory");'
    if name == "wait":
        return (
            "if (q < S - 1) continue;\n"
            'asm volatile("cp.async.wait_group %0;" '
            f':: "n"({program.wait_groups}) : "memory");'
        )
    if name in ("ready", "release"):
        return "__syncthreads();"
    if name == "compute":
        a_row = "i + x * 16 + 8 * (r % 2)"
        b_row = "k0 + lane % 4 + 4 * r"
        # Square register grids can share the A and B load loop. A
        # rectangular grid needs independent bounds for each operand.
        next_loop = ""
        if program.tiles_m != program.tiles_n:
            next_loop = (
                "\n  }\n#pragma unroll\n"
                f"  for (int x = 0; x < {program.tiles_n}; x++) {{"
            )
        return _COMPUTE.substitute(
            tiles_m=program.tiles_m,
            tiles_n=program.tiles_n,
            next_loop=next_loop,
            slot_offset=program.slot_offset,
            a_row=a_row,
            a_col=program.cuda_col("A", a_row, "k0 + lane % 4 + 4 * (r / 2)"),
            b_row=b_row,
            b_col=program.cuda_col("B", b_row, "j + 8 * x"),
        )
    raise ValueError(f"unsupported CUDA panel action {name!r}")


_COPY = Template(r"""if (q < steps$guard) {
#pragma unroll
  for (int r = 0; r < $rounds; r++) {
    int row = $row, col = $col;
    transfer_pair(&$dst[q % S][row][$dst_col], $src + $offset);
  }
}""")

_COMPUTE = Template(r"""int slot = (q + $slot_offset) % S;
#pragma unroll
for (int k0 = 0; k0 < DEPTH; k0 += 8) {
  double a[$tiles_m][4], b[$tiles_n][2];
#pragma unroll
  for (int x = 0; x < $tiles_m; x++) {
#pragma unroll
    for (int r = 0; r < 4; r++)
      a[x][r] = sa[slot][$a_row][$a_col];$next_loop
#pragma unroll
    for (int r = 0; r < 2; r++)
      b[x][r] = sb[slot][$b_row][$b_col];
  }
#pragma unroll
  for (int x = 0; x < $tiles_m; x++) {
#pragma unroll
    for (int y = 0; y < $tiles_n; y++) {
      double *d = c[x][y];
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f64.f64.f64.f64.rn "
                   "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                   : "+d"(d[0]), "+d"(d[1]), "+d"(d[2]), "+d"(d[3])
                   : "d"(a[x][0]), "d"(a[x][1]), "d"(a[x][2]), "d"(a[x][3]),
                     "d"(b[y][0]), "d"(b[y][1]));
    }
  }
}""")

_KERNEL = Template(r"""__device__ __forceinline__ void transfer_pair(
    double *dst, const double *src) {
  unsigned smem = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :: "r"(smem), "l"(src) : "memory");
}

extern "C" __global__ void __launch_bounds__(128) mma_gemm(
    const double *A, const double *B, ${bias_arg}double *C) {
  constexpr int K = $k, N = $n, DEPTH = $depth, S = $stages;
  constexpr int steps = K / DEPTH;
  constexpr int saPitch = $pitch_a, sbPitch = $pitch_b;
  extern __shared__ __align__(16) double pool[];
  auto sa = reinterpret_cast<double (*)[$block_m][saPitch]>(pool);
  auto sb =
      reinterpret_cast<double (*)[DEPTH][sbPitch]>(pool + S * $block_m * saPitch);
  int t = threadIdx.x, lane = t % 32;
  int i0 = $block_i * $block_m;
  int j0 = $block_j * $block_n;
  int i = $warp_i * $warp_m + lane / 4, j = $warp_j * $warp_n + lane / 4;
  double c[$tiles_m][$tiles_n][4] = {};
#pragma unroll $unroll
  for (int q = 0; q < steps + S - 1; q++) {
$body
  }
#pragma unroll
  for (int x = 0; x < $tiles_m; x++) {
#pragma unroll
    for (int y = 0; y < $tiles_n; y++) {
#pragma unroll
      for (int r = 0; r < 4; r++)$store
    }
  }
}
""")
