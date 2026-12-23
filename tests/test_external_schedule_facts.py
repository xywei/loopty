from textwrap import dedent

from lanky import plugins
from lanky.check import check_path, import_path

from loopty.ir.kernel import kernel_theory


def test_schedules_of_an_imported_kernel_belong_to_the_file_that_makes_them(tmp_path):
    kernel_file = tmp_path / "external_schedule_kernel.py"
    kernel_file.write_text(dedent("""\
        from __future__ import annotations
        from lanky import Real
        from loopty import Arr, Fin, Schedule, kernel

        @kernel
        def k(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
            for i in x.dom:
                y[i] = x[i]

        existing = Schedule(k).split(k.i, 3)
    """))
    path = tmp_path / "build_schedule.py"
    path.write_text(dedent("""\
        from external_schedule_kernel import existing, k
        from loopty import Schedule

        tiled = Schedule(k).split(k.i, 4)
        alias = tiled
        _private = Schedule(k).split(k.i, 2)
    """))
    module = import_path(path)
    expected = {fact.id for fact in module.tiled.facts()}
    assert expected
    offered = kernel_theory.module_facts(module)
    assert len(offered) == len(expected)
    assert {fact.id for fact in offered} == expected
    # Released Lanky still checks kernel-local schedules. Versions with the
    # module hook additionally put each public external cast in their ledger.
    if hasattr(plugins, "ModuleFactProvider"):
        for _ in range(2):
            ledger = check_path(path)
            assert {fact.id for fact in ledger} == expected
            assert all("duplicate_claims" not in fact.provenance for fact in ledger)
