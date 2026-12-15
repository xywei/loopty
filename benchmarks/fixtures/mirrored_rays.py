"""mirrored rays · Integrate a batch of rays with one vector loop.

Install Loopty, Lanky and NumPy. Use a host with GCC.
python mirrored_rays.py checks odd and even widths without timing.
python mirrored_rays.py --bench 4096 --nodes 128 compares one CPU thread.
Set OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1 in the environment first.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.math import cosh, sinh, sqrt
from loopty.stdlib.symmetry import reflect


# 1. Integrate dx/sqrt(1+(x-offset)^2) from sinh(-1) to sinh(1).
# The substitution x=sinh(t) contributes the factor dx/dt=cosh(t).
# Midpoints t[i] and their spacing h are the same for every ray j.
# The caller multiplies the result by h exactly once after summation.
def reference(t, offset):
    distance = np.sinh(t[:, None]) - offset
    return (np.cosh(t[:, None]) / np.sqrt(1.0 + distance * distance)).sum(axis=0)


# 2. The dense NumPy expression materializes a table of n*r values.
# Instead keep r partial sums. After i rows out[j] contains exactly
# the first i terms of ray j. The next update adds term i, proving
# equality by induction for every j over real numbers.
@kernel
def rays(t: Arr[Fin[n], Real], offset: Arr[Fin[r], Real], out: Arr[Fin[r], Real]):
    # Name storage explicitly so both transcendental calls happen once
    # per node even when the compiler cannot hoist math-library calls.
    points = Arr.zeros_like(t)
    weights = Arr.zeros_like(t)
    for k in t.dom:
        points[k] = sinh(t[k])
        weights[k] = cosh(t[k])
    for z in out.dom:
        out[z] = 0.0
    for i in t.dom:
        for j in out.dom:
            delta = points[i] - offset[j]
            out[j] = out[j] + weights[i] / sqrt(1.0 + delta * delta)


def scheduled():
    # 3. Consecutive j values access consecutive doubles. SIMD asks for
    # the same instruction on several rays at once. Distinct j values
    # update disjoint cells. In contrast all i values update the same
    # row of sums. Keep that loop ordered. The compiler handles tails.
    return Schedule(rays).simd(rays.j).with_host_isa(contract=False)


def hand_c(t, offset, out):
    # 4. An alternative traversal. Move the invariant work first, then
    # finish each ray before moving to the next one. The compiler may
    # vectorize but cannot reassociate the serial reduction in strict FP.
    code = f"""
    #include <math.h>
    void run(const double *restrict t, const double *restrict offset,
             double *restrict out) {{
        enum {{ N={len(t)}, R={len(out)} }};
        double p[N], w[N];
        for(int i=0;i<N;i++) {{p[i]=sinh(t[i]); w[i]=cosh(t[i]);}}
        for(int j=0;j<R;j++) {{
            double acc = 0;
            for(int i=0;i<N;i++) {{
                double d = p[i]-offset[j];
                acc += w[i]/sqrt(1.0+d*d);
            }}
            out[j] = acc;
        }}
    }}
    """
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "ray.so"
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-fno-math-errno",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                "-x",
                "c",
                "-",
                "-lm",
                "-o",
                str(lib),
            ],
            input=code,
            text=True,
            check=True,
        )
        fn = ct.CDLL(str(lib)).run
    fn.argtypes = [ct.POINTER(ct.c_double)] * 3
    fn.restype = None
    args = [a.ctypes.data_as(fn.argtypes[0]) for a in (t, offset, out)]
    return lambda: fn(*args)


def check(nodes, width, timing=False):
    h = 2.0 / nodes
    t = (2 * np.arange(nodes) - (nodes - 1)) / nodes
    offset = (2 * np.arange(width) - (width - 1)) / (2 * max(1, width - 1))
    expected = reference(t, offset)
    out = np.empty_like(offset)
    step = scheduled().compiled().prepare(t=t, offset=offset, out=out)
    calls = {
        "Loopty": step,
        "C ray first": hand_c(t, offset, out),
        "NumPy": lambda: np.copyto(out, reference(t, offset)),
    }
    # 5. A second transformation uses symmetry of this input family.
    # Negating t changes the sign of sinh(t), leaving cosh(t) unchanged.
    # Negating the offset too changes d to -d and leaves d*d unchanged.
    # Pairing i with nodes-1-i therefore proves the two ray sums equal
    # over the reals. Mirroring reverses summation order in FP64. Guard
    # both assumptions and keep the middle ray exactly once for odd widths.
    # realize grants permission to regroup a floating-point sum. reflect
    # checks the actual scheduled expression and iteration domains. An odd
    # input or local has sign -1 below and an even one has sign +1.
    reflected = reflect(scheduled().realize(rays.out, tree=True), rays.out)
    print("Under joint reversal", reflected.parity)
    # prepare copies both inputs, verifies the grid symmetry, compares one
    # complete evaluation and checks a prefix followed by a reverse copy.
    # Repeated calls use those private snapshots and still write EVERY ray.
    calls["Loopty reflected"] = reflected.prepare(
        t=t, offset=offset, out=out, rtol=1e-13, atol=0.0
    )

    # Test the discrete rule separately from its approximation to the
    # continuous integral. Different rounding orders require a tolerance.
    for call in calls.values():
        out.fill(np.nan)
        call()
        np.testing.assert_allclose(out, expected, rtol=1e-13)
    exact = np.arcsinh(np.sinh(1.0) - offset) - np.arcsinh(-np.sinh(1.0) - offset)
    print(nodes, width, "max quadrature error", np.max(abs(out * h - exact)))
    if timing:
        # Same nodes, offsets and unscaled sums. All paths compute weights
        # on every call. Timings exclude compilation, preparation and h.
        records = {name: [] for name in calls}
        rng = np.random.default_rng(17)
        for _ in range(21):
            for name in rng.permutation(list(calls)):
                start = perf_counter()
                calls[name]()
                records[name].append((perf_counter() - start) * 1e6)
        for name, times in records.items():
            print(name, float(np.median(times)), "us")


def walkthrough():
    for j in (1, 5, 3):
        yield scheduled().explain(
            of=rays.out.writes[-1], point={"i": 1, "j": j}, sizes={"n": 4, "r": 7}
        )


def implementation():
    # The general permutation checker can also derive the mirror pairs.
    from loopty.stdlib.symmetry import Permutation, permute

    mirror = Permutation(tuple(reversed(range(7))))
    action = permute(
        scheduled().realize(rays.out, tree=True),
        rays.out,
        reduction=Permutation((3, 2, 1, 0)),
        columns=mirror,
        signs={rays.t: -1, rays.offset: -1},
    )
    return {
        "Compute these rays": ", ".join(map(str, action.representatives)),
        "Reconstruct the others": f"Follow {mirror.cycles()} with sign "
        f"{action.output_sign:+d}. A one-element cycle stays put.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=int)
    parser.add_argument("--nodes", type=int, default=128)
    options = parser.parse_args()
    for width in (7, 8):
        check(16, width)
    if options.bench is not None:
        if not (1 <= options.nodes <= 4096 and options.bench > 0):
            parser.error("use 1 to 4096 nodes and a positive width")
        check(options.nodes, options.bench, True)
