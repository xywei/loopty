"""Small reused table scans and indirect reads have different memory costs."""

from __future__ import annotations

import pytest
from benchmarks.experiments.platform import synthetic
from benchmarks.experiments.search import predict
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum


@kernel
def rows(
    a: Arr[Fin[m], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    x: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum((a[j] + b[j]) * x[i, j] for j in x.dom[i])


@kernel
def triangle(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    x: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum((a[j] + b[j]) * x[i, j] for j in x.dom[i] if j >= i)


@kernel
def two_tables(
    a: Arr[Fin[m], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    x: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[m], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = (a[j] + b[j]) * x[i, j] + (a[j] * b[j])


@kernel
def irregular(
    a: Arr[Fin[m], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    idx: Arr[Fin[n], Fin[m]],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = a[idx[i]] + b[idx[i]]


@kernel
def broadcast(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[m], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = (a[i] + b[i]) * x[j]


def machine():
    # Keep the estimate memory bound. Scanning a double costs one ns in
    # cache and two outside. A gather costs eight ns at every size.
    model = synthetic()
    memory = model.measured["memory"]
    memory["stream"] = [{"bytes": 128, "gbps": 8}, {"bytes": 256, "gbps": 4}]
    memory["gather"] = [{"table_bytes": 128, "gbps": 1}]
    memory["caches"] = [{"level": 1, "type": "Data", "bytes": 256}]
    return model


def test_repeated_contiguous_table():
    schedule = Schedule(rows, target="c").precompute(rows.y, over=(rows.j,))
    n, m = 8, 16
    # Fill from a and b, stream x, then count the first and remaining scans.
    ordinary = 2 * (2 * m + n * m)
    assert (
        predict(schedule, machine(), dict(n=n, m=m)) == ordinary + 2 * m + (n - 1) * m
    )


@pytest.mark.parametrize("n,m,cache_bytes", [(1, 16, 256), (8, 17, 256), (8, 16, None)])
def test_one_pass_oversized_or_unknown_cache(n, m, cache_bytes):
    schedule = Schedule(rows, target="c").precompute(rows.y, over=(rows.j,))
    model = machine()
    if cache_bytes is None:
        model.measured["memory"].pop("caches")
    else:
        model.measured["memory"]["caches"][0]["bytes"] = cache_bytes
    ordinary = 2 * (2 * m + n * m)
    assert predict(schedule, model, dict(n=n, m=m)) == ordinary + 8 * n * m


def test_indirect_table_uses_gather_even_if_small():
    schedule = Schedule(irregular, target="c").precompute(
        irregular.y, over=(irregular.idx,)
    )
    n, m = 64, 16
    # Fill from a and b, stream idx and gather the table at idx[i].
    assert predict(schedule, machine(), dict(n=n, m=m)) == 2 * (2 * m + n) + 8 * n


def test_repeated_outer_cell_is_not_a_contiguous_scan():
    schedule = Schedule(broadcast, target="c").precompute(
        broadcast.y, over=(broadcast.i,)
    )
    n, m = 16, 32
    assert (
        predict(schedule, machine(), dict(n=n, m=m)) == 2 * (2 * n + n * m) + 8 * n * m
    )


def test_guarded_reduction_cannot_claim_a_full_scan():
    schedule = Schedule(triangle, target="c").precompute(triangle.y, over=(triangle.j,))
    n = 16
    # predict counts a guarded sum at its bounding box.
    assert predict(schedule, machine(), dict(n=n)) == 2 * (2 * n + n * n) + 8 * n * n


def test_residency_requires_the_combined_tables_to_fit():
    schedule = Schedule(two_tables, target="c").precompute(
        two_tables.y, over=(two_tables.j,), name=("P", "Q")
    )
    n, m = 8, 16
    model = machine()
    expected = 2 * (4 * m + n * m)
    assert predict(schedule, model, dict(n=n, m=m)) == expected + 2 * 8 * n * m
    model.measured["memory"]["caches"][0]["bytes"] = 512
    assert predict(schedule, model, dict(n=n, m=m)) == expected + 2 * (
        2 * m + (n - 1) * m
    )
