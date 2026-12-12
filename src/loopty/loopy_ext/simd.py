"""FP64 rank-one update D = A[:, None] * B[None, :] + C for one CPU tile."""

import loopy as lp
import numpy as np


def outer_update(rows: int = 4, width: int = 4) -> lp.TranslationUnit:
    """Build a GCC/Clang vector update on separate dense row-major arrays.

    Loopy sees each scalar load and store. Only the arithmetic is opaque.
    No vector alignment required. Compile with -ffp-contract=off when the
    multiply and add must round separately.
    """
    if type(width) is not int or width not in (2, 4, 8):
        raise ValueError("width must be 2, 4 or 8 doubles")
    if type(rows) is not int or not 1 <= rows <= 16:
        raise ValueError("rows must be an integer in [1, 16]")
    b, c, d = [[f"{v}{j}" for j in range(width)] for v in "bcd"]
    code = [
        "{",
        f"typedef double vec __attribute__((vector_size({8 * width})));",
        "vec vb = {" + ", ".join(b) + "};",
        "vec vc = {" + ", ".join(c) + "};",
        "vec vd = a * vb + vc;",
        *(f"{name} = vd[{j}];" for j, name in enumerate(d)),
        "}",
    ]
    insns = [
        "a = A[i]",
        *(f"{name} = B[{j}]" for j, name in enumerate(b)),
        *(f"{name} = C[i,{j}]" for j, name in enumerate(c)),
        lp.CInstruction(
            (),
            "\n".join(code),
            read_variables=frozenset(["a", *b, *c]),
            assignees=tuple(d),
            within_inames=frozenset(["i"]),
            id="update",
        ),
        *(f"D[i,{j}] = {name}" for j, name in enumerate(d)),
    ]
    args = [
        lp.GlobalArg(v, np.float64, shape=shape, order="C")
        for v, shape in zip(
            "ABCD", [(rows,), (width,), (rows, width), (rows, width)], strict=True
        )
    ]
    args.extend(
        lp.TemporaryVariable(
            v, np.float64, shape=(), address_space=lp.AddressSpace.PRIVATE
        )
        for v in ["a", *b, *c, *d]
    )
    return lp.make_kernel(
        f"{{[i]: 0<=i<{rows}}}",
        insns,
        args,
        name="outer_update",
        target=lp.ExecutableCTarget(),
        lang_version=(2018, 2),
    )
