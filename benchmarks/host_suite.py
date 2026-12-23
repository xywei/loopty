# ruff: noqa: F821
"""Seeded CPU comparisons of ordinary and prepared calls, one JSON row per case."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from lanky.check import import_path
from lanky.prelude import Nat, Real

from benchmarks.kernels.tuning import warm_samples
from loopty import Arr, Fin, Rows, Schedule, kernel, reduce_sum
from loopty.backends.executor import emit_code
from loopty.backends.toolchain import versions


@kernel
def sums(a: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def segments(
    cnt: Arr[Fin[n], Nat],
    val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
    y: Arr[Fin[n], Real],
):  # noqa: F821
    for i in y.dom:
        y[i] = reduce_sum(val[i, j] for j in val.dom[i])


@kernel
def batch(
    a: Arr[Fin[t], Fin[n], Fin[n], Real],  # noqa: F821
    b: Arr[Fin[t], Fin[n], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[t], Fin[n], Fin[n], Real],
):  # noqa: F821
    for i, j, k in y.dom:
        y[i, j, k] = reduce_sum(a[i, j, h] * b[i, h, k] for h in a.dom[i, j])


CASES = (
    "transpose",
    "reduction",
    "gemm",
    "linear",
    "stencil",
    "spmv",
    "ragged",
    "batch",
    "tensor",
    "near_field",
    "args19",
    "args50",
)


def case(name, n, seed):
    """Return a kernel, buffers, observed output name and reference."""
    if n < 4 or name not in CASES:
        raise ValueError("use a listed case and size >= 4")
    rng = np.random.default_rng(seed)
    if name.startswith("args"):
        # A fixed collection of independent buffers, all used at every point.
        count = int(name[4:]) - 1
        inputs = {f"x{i}": rng.normal(size=n) for i in range(count)}
        signature = ", ".join(f"{key}: Arr[Fin[n], Real]" for key in inputs)
        expression = " + ".join(f"{key}[i]" for key in inputs)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, name + ".py")
            path.write_text(
                "from __future__ import annotations\n"
                "from loopty import Arr, Fin, kernel\n"
                "from lanky.prelude import Real\n@kernel\n"
                f"def total({signature}, y: Arr[Fin[n], Real]):\n"
                f"    for i in y.dom:\n        y[i] = {expression}\n"
            )
            total = import_path(path).total
        return total, dict(**inputs, y=np.empty(n)), "y", sum(inputs.values())
    if name == "near_field":
        from examples.p2p import direct, p2p, scene

        data = scene(n, seed)
        return p2p, data, "pot", direct(data)
    if name == "tensor":
        from examples.sum_factorization import inputs, kronecker, weak_derivative

        data = inputs(n, seed)
        # Polynomial root solvers may return real roots in complex storage.
        # Convert only when every entry has zero imaginary part, before
        # constructing the reference and the measured inputs.
        for key in ("D", "M"):
            raw = data[key].numpy()
            if np.iscomplexobj(raw):
                if raw.imag.any():
                    raise ValueError("expected a real differentiation rule")
                data[key] = Arr.from_numpy(raw.real.copy())
        return weak_derivative, data, "w", kronecker(data)
    if name in {"spmv", "ragged"}:
        from examples.spmv import random_csr, spmv

        data = random_csr(n, 32, seed)
        data.pop("off")
        values = data["val"].numpy()
        if name == "ragged":
            data = {k: data[k] for k in ("cnt", "val", "y")}
        else:
            values = values * data["x"].numpy()[data["col"].numpy()]
        ref = np.zeros(n)
        np.add.at(ref, np.repeat(np.arange(n), data["cnt"].numpy()), values)
        return spmv if name == "spmv" else segments, data, "y", ref
    if name == "batch":
        a, b = rng.normal(size=(2, n, 4, 4))
        return batch, dict(a=a, b=b, y=np.empty_like(a)), "y", a @ b
    if name == "stencil":
        from examples.stencil_skew import jacobi, reference, spike

        u = spike(8, n)
        return jacobi, dict(u=u), "u", reference(u)
    a = rng.normal(size=(n, n + 1))
    if name == "transpose":
        from examples.reshape_layouts import transpose

        return transpose, dict(a=a, b=np.empty(a.T.shape)), "b", a.T
    if name == "reduction":
        return sums, dict(a=a, y=np.empty(n)), "y", a.sum(axis=1)
    from examples.typed_gemm import linear, matmul

    data = dict(A=a, B=rng.normal(size=(n + 1, n)), C=np.empty((n, n)))
    ref = a @ data["B"]
    if name == "linear":
        data["b"] = rng.normal(size=n)
        return linear, data, "C", np.maximum(ref + data["b"], 0)
    return matmul, data, "C", ref


def bindings(call, data):
    for name, arg in data.items():
        raw = arg.numpy() if isinstance(arg, Arr) else arg
        dtype = call.dtypes[name]
        if np.iscomplexobj(raw) and not np.issubdtype(dtype, np.complexfloating):
            raise ValueError(f"complex input for real argument {name}")
        array = np.ascontiguousarray(raw, dtype=dtype)
        if isinstance(arg, Arr) and arg.is_ragged:
            array = Rows(array, offsets=arg.offsets.astype(call.offsets_dtypes[name]))
        yield name, array


def measure(name, *, n, seed, rounds, batch_size, native=False):
    if min(rounds, batch_size) < 1:
        raise ValueError("positive rounds and batch size required")
    k, data, out, ref = case(name, n, seed)
    start = perf_counter()
    schedule = Schedule(k)
    if native:
        schedule = schedule.with_host_isa(contract=False)
    scheduled = perf_counter()
    call = schedule.compiled()
    args = dict(bindings(call, data))

    def ordinary():
        call(**args)

    ordinary()
    ready = perf_counter()

    def validate():
        np.testing.assert_allclose(args[out], ref, atol=1e-12, rtol=1e-12)
        return float(np.max(np.abs(args[out] - ref)))

    validate()
    prepared = call.prepare(**args)
    validate()
    samples = warm_samples(
        dict(ordinary=ordinary, prepared=prepared),
        lambda: None,
        rounds=rounds,
        batch=batch_size,
        seed=seed,
        clock=perf_counter,
    )
    error = validate()
    return dict(
        case=name,
        native=native,
        n=n,
        seed=seed,
        batch_size=batch_size,
        dtype=str(args[out].dtype),
        history=schedule.history,
        flags=schedule.kernel.default_entrypoint.options.build_options,
        source_sha256=hashlib.sha256(emit_code(schedule).encode()).hexdigest(),
        facts=[(f.kind, f.status.value) for f in schedule.facts()],
        reference="NumPy",
        max_abs_error=error,
        versions=versions(),
        machine=platform.machine(),
        schedule_s=scheduled - start,
        bind_and_first_call_s=ready - scheduled,
        samples_s=samples,
        median_s={key: statistics.median(x) for key, x in samples.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--native", action="store_true")
    args = vars(parser.parse_args())
    for name in args.pop("cases"):
        print(json.dumps(measure(name, **args), allow_nan=False), flush=True)
