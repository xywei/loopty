"""The CUDA target on a Hopper GPU: built by nvcc, run, and checked.

Skipped unless this machine has nvcc, CUTLASS (``LOOPTY_CUTLASS_DIR`` or
:func:`examples.cuda.hopper.cutlass.fetch`), ``cuda.core`` (the ``cuda`` extra), CuPy
for the arrays, and a device of compute capability 9.0. CI has none of
them; ``docs/cuda.md`` says where these were last run. The tests:

* the build: ptxas kept the warpgroup MMA asynchronous (no serialization),
  with no spills and no local memory, and the SASS has HGMMA;
* the collective against its reference body, on one block: bit for bit on
  integer tiles, and within the tensor core's block model on random ones;
* the example's matrix product at 2048: exact on integer inputs, within the
  model on random ones; the launched cubin's SHA-256 is printed.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from examples.cuda import gemm_bf16


def _ready() -> str | None:
    """Why the device tests cannot run here, or ``None``."""
    if shutil.which("nvcc") is None:
        return "no nvcc"
    try:
        import cupy  # noqa: F401
        from cuda.core import Device
    except ImportError:
        return "no cuda.core or no CuPy"
    from examples.cuda.hopper import cutlass

    try:
        cutlass.find()
    except FileNotFoundError:
        return "no CUTLASS"
    try:
        capability = tuple(Device(0).compute_capability)
    except Exception as error:  # noqa: BLE001 - no driver, no device
        return f"no CUDA device ({error})"
    if capability != (9, 0):
        return f"device 0 is compute capability {capability}, not 9.0"
    return None


_WHY = _ready()
pytestmark = pytest.mark.skipif(_WHY is not None, reason=f"needs a Hopper GPU: {_WHY}")


def test_the_gemm_keeps_the_warpgroup_mma_asynchronous() -> None:
    from examples.cuda.hopper import cutlass
    from examples.cuda.hopper.diagnostics import ptxas_findings

    from loopty.backends.cuda.build import build_kernel

    built = build_kernel(gemm_bf16.gemm_kernel(), include_dirs=cutlass.include_dirs())
    findings = ptxas_findings(built)
    assert findings.failures() == []
    assert findings.hgmma >= 4
    print(f"\ngemm cubin {built.sha256} ({findings.hgmma} HGMMA; "
          f"{'; '.join(findings.registers)})")


def _one_block():  # noqa: ANN202
    """One block: two warpgroups, each calling the MMA once on tiles from global."""
    import loopy as lp
    from examples.cuda.hopper.mma import mma_bf16_64x128
    from loopy.target.cuda import vec

    from loopty.backends.cuda import CudaTarget

    knl = lp.make_kernel(
        "{ [tid, z, r, r2, k1, m1, k2, m2, v]: 0 <= tid < 256 and 0 <= z, r, r2 < 64 "
        "and 0 <= k1, k2 < 8 and 0 <= m1, m2 < 128 and 0 <= v < 4 }",
        [
            """
            for tid
                for z
                    acc[z] = acc0[tid, z] {id=init}
                end
                for v
                    sA[(tid + 256*v) // 128, (tid + 256*v) % 128] = \
                        a[(tid + 256*v) // 128, (tid + 256*v) % 128] {id=lda}
                    sB[(tid + 256*v) // 128, (tid + 256*v) % 128] = \
                        b[(tid + 256*v) // 128, (tid + 256*v) % 128] {id=ldb}
                end
                ... lbarrier {id=loaded, dep=fence}
                [r2]: acc[r2] = mma_bf16_64x128([r2]: acc[r2], [k1, m1]: sA[k1, m1], \
                    [k2, m2]: sB[k2, m2], tid // 128) {id=mma, dep=loaded:init}
                for r
                    out[tid, r] = acc[r] {dep=mma}
                end
            end
            """,
            lp.CInstruction("", "loopty::sm90::fence_shared_to_async();", id="fence",
                            depends_on=frozenset({"lda", "ldb"}),
                            within_inames=frozenset({"tid"})),
        ],
        [
            lp.GlobalArg("a", vec.uint4, shape=(8, 128)),
            lp.GlobalArg("b", vec.uint4, shape=(8, 128)),
            lp.GlobalArg("acc0", np.float32, shape=(256, 64)),
            lp.GlobalArg("out", np.float32, shape=(256, 64)),
            lp.TemporaryVariable("sA", vec.uint4, shape=(8, 128),
                                 address_space=lp.AddressSpace.LOCAL, alignment=128),
            lp.TemporaryVariable("sB", vec.uint4, shape=(8, 128),
                                 address_space=lp.AddressSpace.LOCAL, alignment=128),
            lp.TemporaryVariable("acc", np.float32, shape=(64,),
                                 address_space=lp.AddressSpace.PRIVATE),
        ],
        target=CudaTarget("sm_90a"),
        name="one_block",
        lang_version=(2018, 2),
    )
    knl = lp.tag_inames(knl, {"tid": "l.0", "z": "unr", "r": "unr", "v": "unr"})
    return mma_bf16_64x128.register(knl)


def _tile(values: np.ndarray) -> np.ndarray:
    from examples.cuda.hopper.mma import bfloat16_bits
    from loopy.target.cuda import vec

    lanes = bfloat16_bits(values).reshape(128, 8, 8).transpose(1, 0, 2)
    return np.ascontiguousarray(lanes).view(np.dtype(vec.uint4)).reshape(8, 128)


@pytest.mark.parametrize("inputs", ["integers", "uniform"])
def test_the_collective_matches_its_reference_body(inputs: str) -> None:
    import cupy
    from examples.cuda.hopper import cutlass
    from examples.cuda.hopper.mma import accumulation_error_bound, mma_bf16_64x128

    from loopty.backends.cuda import compiled

    rng = np.random.default_rng(20261211)
    if inputs == "integers":
        a = rng.integers(-3, 4, (128, 64)).astype(np.float32)
        b = rng.integers(-3, 4, (128, 64)).astype(np.float32)
        acc0 = rng.integers(-8, 9, (256, 64)).astype(np.float32)
    else:
        a = rng.uniform(-1, 1, (128, 64)).astype(np.float32)
        b = rng.uniform(-1, 1, (128, 64)).astype(np.float32)
        acc0 = np.zeros((256, 64), np.float32)
    tile_a, tile_b = _tile(a), _tile(b)
    kernel = compiled(_one_block(), include_dirs=cutlass.include_dirs())
    out = cupy.full((256, 64), np.nan, np.float32)
    # The tiles go to the device as their bytes: (8, 512) uint32 is the
    # (8, 128) uint4 the kernel reads.
    kernel(a=cupy.asarray(tile_a.view(np.uint32)),
           b=cupy.asarray(tile_b.view(np.uint32)),
           acc0=cupy.asarray(acc0), out=out)
    got = cupy.asnumpy(out)
    for wg in (0, 1):
        rows = slice(128 * wg, 128 * wg + 128)
        want = mma_bf16_64x128(acc0[rows], tile_a, tile_b, wg)
        if inputs == "integers":
            assert np.array_equal(got[rows], want)
        else:
            from examples.cuda.hopper.mma import _fragment, bfloat16_values

            av = bfloat16_values(_bits(a)).astype(np.float64)[64 * wg:64 * wg + 64]
            bv = bfloat16_values(_bits(b)).astype(np.float64)
            rr, cc = _fragment()
            bound = accumulation_error_bound(64, (np.abs(av) @ np.abs(bv).T)[rr, cc])
            assert np.all(np.abs(got[rows] - want) <= bound + np.abs(want) * 2.0**-24)


def _bits(values: np.ndarray) -> np.ndarray:
    from examples.cuda.hopper.mma import bfloat16_bits

    return bfloat16_bits(values)


def test_the_gemm_is_right_at_2048() -> None:
    example = gemm_bf16
    record: dict = {}
    assert example.run(2048, record) == 0
    assert record["integers"]["mismatches"] == 0
    assert record["uniform"]["max_error_over_bound"] <= 1.0
    print(f"\nlaunched cubin {record['cubin_sha256']}")
