# SPDX-License-Identifier: MIT
"""Wave S1 soundness choke-point & ``Schedule._derive(...)`` ratchet tests.

Covers both architectural invariants introduced in ``v0.21`` Wave S1:
1. Single ``Schedule._derive(...)`` / ``Schedule._rebuild(...)`` invariant:
   - Introspection sweep over **every** public method on :class:`Schedule`
     verifying that calling it on ``Schedule(oob_kernel).optimize_lir()``
     (and on waived/assumed/FTZ schedules) NEVER drops ``_origin_schedule``,
     ``_waivers``, ``_assumptions``, ``_ftz_mode``, ``_ftz_enabled``,
     ``_quirks``, ``_sizes``, or ``_lir_schedule``, and STILL refuses under
     ``compile(strict_soundness=True)``.
   - AST ratchet scanning ``src/loopty/schedule/`` to ensure NO transform or
     modifier method bypasses ``_derive(...)`` / ``_rebuild(...)`` with raw
     ``Schedule(...)``, ``type(self)(...)``, ``object.__new__(...)``, or
     ``_from_lir_schedule(...)`` / ``_from_internal_pipeline(...)`` calls.
2. Single unified :class:`~loopty.backends._checked_call_gate.CheckedCallGate`
   across all 5 C execution wrappers:
   - ``CachedLoopyCKernel`` (``Schedule.compile(backend="loopy")``)
   - ``CachedLIRCKernel`` (``Schedule.compile(backend="lir")``)
   - ``NativeCKernel`` (``Schedule.compile_c()``)
   - ``StageBundle`` (``StageBundle(...).compile()``)
   - ``AOTKernelHandle`` (``Schedule.compile("aot_native")`` / ``AOTLibrary.load``)
   Verifies unified ``.assume(...)`` size-condition enforcement, typed
   ``Fin``/``Nat``/``Distinct`` checks, ``RuntimeBoundsChecker`` fast +
   concrete checks, fail-closed AOT guards, zero ``FastPlan`` regression on
   clean kernels, and zero strong array references (``weakref`` leak tests).
"""

from __future__ import annotations

import ast
import gc
import inspect
import warnings
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import loopty
from loopty import (
    Arr,
    Distinct,
    DType,
    Fin,
    Int,
    Nat,
    Real,
    Schedule,
    StageBundle,
    dims,
    kernel,
)
from loopty.backends._checked_call_gate import CheckedCallGate, ValueCheckSpec
from loopty.backends.aot import AOTLibrary, AOTVerificationError, build_library
from loopty.verify.decided import UndecidedBuild, basis_of

_n, _m = dims("n m")
_T = DType("T", default=Real, kind="floating")


@kernel
def _oob_copy(x: Arr[Fin[_n], Real], y: Arr[Fin[_m], Real]) -> None:
    for i in x.dom:
        y[i] = x[i]


@kernel
def _oob_copy_generic(x: Arr[Fin[_n], _T], y: Arr[Fin[_m], _T]) -> None:
    for i in x.dom:
        y[i] = x[i]


@kernel(non_polyhedral=True)
def _scatter_indirect(
    x: Arr[Fin[_n], Real],
    idx: Arr[Fin[_n], Int],
    y: Arr[Fin[_m], Real],
) -> None:
    for i in x.dom:
        y[idx[i]] += x[i]


@kernel(non_polyhedral=True)
def _guarded_scatter(
    x: Arr[Fin[_n], Real],
    idx: Arr[Fin[_n], Int],
    mask: Arr[Fin[_n], Int],
    y: Arr[Fin[_m], Real],
) -> None:
    for i in x.dom:
        if mask[i] > 0:
            y[idx[i]] += x[i]


@kernel
def _clean_scale(x: Arr[Fin[_n], Real], y: Arr[Fin[_n], Real]) -> None:
    for i in y.dom:
        y[i] = 2.0 * x[i] + 1.0


@kernel
def _clean_2d(
    a: Arr[Fin[_n], Fin[_m], Real],
    b: Arr[Fin[_n], Fin[_m], Real],
) -> None:
    for i, j in b.dom:
        b[i, j] = a[i, j] * 3.0


@kernel
def _fin_gather(
    src: Arr[Fin[_m], Real],
    idx: Arr[Fin[_n], Fin[_m]],
    out: Arr[Fin[_n], Real],
) -> None:
    for i in out.dom:
        out[i] = src[idx[i]]


@kernel
def _distinct_scatter(
    src: Arr[Fin[_n], Real],
    idx: Arr[Fin[_n], Distinct[Fin[_m]]],
    out: Arr[Fin[_m], Real],
) -> None:
    for i in src.dom:
        out[idx[i]] = src[i]


@kernel
def _nat_inc(vals: Arr[Fin[_n], Nat], out: Arr[Fin[_n], Real]) -> None:
    for i in out.dom:
        out[i] = vals[i] + 1.0


# ---------------------------------------------------------------------------
# 1. Schedule._derive(...) & Public-Method Introspection Sweep
# ---------------------------------------------------------------------------


class TestScheduleDeriveInvariant:
    def test_derive_preserves_all_soundness_metadata_and_copies_mutables(
        self,
    ) -> None:
        s_scatter = Schedule(_scatter_indirect, sizes={"n": 16, "m": 8})
        open_fact = basis_of(s_scatter).open[0]
        s_base = (
            s_scatter.waive(open_fact.id, reason="caller bounds idx")
            .assume(_scatter_indirect.n >= 1)
            .with_ftz("on")
            .strict_soundness(True)
        )
        s_base._quirks = ("quirk_a",)

        # 1. Identity _derive() preserves every soundness field and isolates mutables.
        s_copy = s_base._derive()
        assert s_copy._waivers == s_base._waivers
        assert s_copy._waivers is not s_base._waivers
        assert s_copy._sizes == {"n": 16, "m": 8}
        assert s_copy._sizes is not s_base._sizes
        assert s_copy._assumptions == s_base._assumptions
        assert s_copy._assumption_ids == s_base._assumption_ids
        assert s_copy._strict_soundness is True
        assert s_copy._ftz_mode == "on"
        assert s_copy._ftz_enabled is True
        assert s_copy._quirks == ("quirk_a",)
        assert s_copy._origin_schedule is None

        s_copy._waivers["extra"] = "mutated"
        s_copy._sizes["n"] = 999
        assert "extra" not in s_base._waivers
        assert s_base._sizes["n"] == 16

        # 2. Transition polyhedral -> LIR-backed via optimize_lir() (calls _derive).
        s_lir = s_base.optimize_lir()
        assert s_lir._is_lir_backed()
        assert s_lir._origin_schedule is s_base
        assert s_lir._waivers == s_base._waivers
        assert s_lir.assumptions == s_base.assumptions
        assert s_lir._strict_soundness is True
        assert s_lir.ftz_mode == "on"
        assert s_lir.ftz_enabled is True
        assert s_lir._quirks == ("quirk_a",)
        assert s_lir._sizes == {"n": 16, "m": 8}

        # 3. Further LIR-backed modifications preserve all metadata.
        s_lir2 = s_lir.with_ftz("auto").retarget("c").strict_soundness(True)
        assert s_lir2._is_lir_backed()
        assert s_lir2._origin_schedule is s_base
        assert s_lir2._waivers == s_base._waivers
        assert s_lir2.assumptions == s_base.assumptions
        assert s_lir2._quirks == ("quirk_a",)
        assert s_lir2._sizes == {"n": 16, "m": 8}

        # 4. Schedule(s_lir) re-wrapping preserves all metadata via _derive().
        s_rewrap = Schedule(s_lir)
        assert s_rewrap._is_lir_backed()
        assert s_rewrap._origin_schedule is s_base
        assert s_rewrap._waivers == s_base._waivers
        assert s_rewrap.assumptions == s_base.assumptions
        assert s_rewrap._ftz_mode == "on"
        assert s_rewrap._ftz_enabled is True
        assert s_rewrap._quirks == ("quirk_a",)
        assert s_rewrap._sizes == {"n": 16, "m": 8}

    def test_polyhedral_rebuild_modifiers_preserve_soundness_metadata(self) -> None:
        """``retarget``, ``specialize``, ``with_epilogue``, ``batch`` keep metadata."""
        # 1. specialize() on generic OOB kernel preserves ftz/waivers/strictness
        s_gen = (
            Schedule(_oob_copy_generic, sizes={"n": 8, "m": 8})
            .assume(_oob_copy_generic.n >= 1)
            .with_ftz("on")
            .strict_soundness(True)
        )
        s_gen._quirks = ("q_spec",)
        s_spec = s_gen.specialize({_T: np.float32})
        assert s_spec.ftz_mode == "on"
        assert s_spec.ftz_enabled is True
        assert s_spec._strict_soundness is True
        assert s_spec._quirks == ("q_spec",)
        assert len(s_spec.assumptions) >= 1
        with pytest.raises((UndecidedBuild, ValueError)):
            s_spec.compile(strict_soundness=True)

        # 2. retarget() preserves ftz, waivers, assumptions, quirks
        s_sc = Schedule(_scatter_indirect, sizes={"n": 4, "m": 4})
        fact_id = basis_of(s_sc).open[0].id
        s_mod = (
            s_sc.waive(fact_id, reason="bounded")
            .assume(_scatter_indirect.n >= 1)
            .with_ftz("on")
            .strict_soundness(True)
        )
        s_mod._quirks = ("q_ret",)
        s_ret = s_mod.retarget("opencl")
        assert fact_id in s_ret.waivers
        assert s_ret.ftz_mode == "on"
        assert s_ret.ftz_enabled is True
        assert s_ret._strict_soundness is True
        assert s_ret._quirks == ("q_ret",)
        assert len(s_ret.assumptions) >= 1

        # 3. scale_output() / with_epilogue() / batch() preserve soundness metadata
        s_clean = (
            Schedule(_clean_scale, sizes={"n": 8})
            .assume(_clean_scale.n >= 1)
            .with_ftz("on")
            .strict_soundness(True)
        )
        s_clean._quirks = ("q_epi",)
        s_epi = s_clean.with_epilogue(lambda v: v + 1.0)
        assert s_epi.ftz_mode == "on"
        assert s_epi.ftz_enabled is True
        assert s_epi._strict_soundness is True
        assert s_epi._quirks == ("q_epi",)
        assert len(s_epi.assumptions) >= 1

        s_bat = s_clean.batch("b", 4)
        assert s_bat.ftz_mode == "on"
        assert s_bat.ftz_enabled is True
        assert s_bat._strict_soundness is True
        assert s_bat._quirks == ("q_epi",)
        assert len(s_bat.assumptions) >= 1

    def test_every_public_schedule_method_preserves_origin_and_refuses_oob(
        self,
    ) -> None:
        """Walk EVERY public ``Schedule`` method; none may drop origin or metadata."""
        s_oob_base = Schedule(_oob_copy, sizes={"n": 8, "m": 4})
        s_oob_base._quirks = ("q_oob",)
        s_oob_lir = s_oob_base.optimize_lir()

        s_sc = Schedule(_scatter_indirect, sizes={"n": 8, "m": 4})
        open_fact = basis_of(s_sc).open[0]
        s_waived_base = (
            s_sc.waive(open_fact.id, reason="caller ensures idx < m")
            .assume(_scatter_indirect.n >= 1)
            .with_ftz("on")
        )
        s_waived_base._quirks = ("q_waived",)
        s_waived_lir = s_waived_base.optimize_lir()

        # Explicit valid-argument recipes for LIR-backed Schedule modifier methods.
        oob_reg_info = s_oob_lir.regions(include_non_affine=True)[0]
        oob_reg_handle = s_oob_lir.region(oob_reg_info.name)
        # on_region on an OOB region refuses immediately during LIR lowering!
        with pytest.raises(ValueError, match="out-of-bounds|Refused"):
            s_oob_lir.on_region(oob_reg_handle, lambda sch: sch)
        # on_region on a clean LIR schedule preserves origin, ftz, assumptions, sizes.
        s_clean_base = (
            Schedule(_clean_scale, sizes={"n": 8})
            .assume(_clean_scale.n >= 1)
            .with_ftz("on")
        )
        s_clean_base._quirks = ("q_clean",)
        s_clean_lir = s_clean_base.optimize_lir().chunk_ragged(
            "i", 4, region_name="r_body"
        )
        clean_reg = s_clean_lir.region("r_body")
        s_clean_on_reg = s_clean_lir.on_region(clean_reg, lambda sch: sch)
        assert s_clean_on_reg._origin_schedule is s_clean_base
        assert s_clean_on_reg.ftz_enabled is True
        assert s_clean_on_reg.assumptions == s_clean_base.assumptions
        assert s_clean_on_reg._quirks == ("q_clean",)
        assert s_clean_on_reg._sizes == {"n": 8}

        explicit_calls_oob: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {
            "with_ftz": (("on",), {}),
            "retarget": (("opencl",), {}),
            "strict_soundness": ((True,), {}),
            "optimize_lir": ((), {}),
            "apply_preset": (("cpu_fast",), {}),
            "example": ((), {"x": np.ones(4), "y": np.zeros(4)}),
            "assume": ((_oob_copy.n >= 1,), {}),
            "parallelize_disjoint": (("i",), {}),
            "schedule_dynamic": (("i",), {}),
            "chunk_ragged": (("i", 4), {}),
        }
        explicit_calls_waived: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {
            "with_ftz": (("auto",), {}),
            "retarget": (("c",), {}),
            "strict_soundness": ((True,), {}),
            "optimize_lir": ((), {}),
            "apply_preset": (("cpu_fast",), {}),
            "example": (
                (),
                {"x": np.ones(4), "idx": np.zeros(4, dtype=np.int64), "y": np.zeros(4)},
            ),
            "assume": ((_scatter_indirect.m >= 1,), {}),
            "waive": ((open_fact.id,), {"reason": "still waived"}),
            "chunk_ragged": (("i", 4), {}),
        }

        # Methods that are terminal executors / codegen / external I/O rather than
        # Schedule-returning modifiers; skip calling them with arbitrary args.
        non_modifier_terminals = frozenset(
            {
                "build_aot",
                "certify",
                "compile",
                "compile_c",
                "compile_cuda",
                "compile_opencl",
                "compile_wasm",
                "compiled",
                "cross_check",
                "enforce_contracts",
                "profile",
                "prove_value",
                "require_buildable",
                "roofline",
                "store",
                "suggest_optimizations",
                "to_aot_spec",
                "wasm_arena_layout",
            }
        )

        public_methods = sorted(
            name
            for name, member in inspect.getmembers(Schedule)
            if not name.startswith("_") and callable(member)
        )
        assert len(public_methods) >= 50, (
            f"Expected full public Schedule surface, found {len(public_methods)}"
        )

        checked_oob_modifiers: list[str] = []
        checked_waived_modifiers: list[str] = []

        for mname in public_methods:
            if mname in non_modifier_terminals:
                continue

            # 1. Test on Schedule(_oob_copy).optimize_lir():
            if mname in explicit_calls_oob:
                args, kwargs = explicit_calls_oob[mname]
                res = getattr(s_oob_lir, mname)(*args, **kwargs)
                assert isinstance(res, Schedule), (
                    f"{mname} on LIR-backed Schedule returned {type(res).__name__}"
                )
            else:
                # Probe zero-arg callable public methods automatically so any new
                # Schedule method with defaults cannot silently drop _origin_schedule.
                sig = inspect.signature(getattr(Schedule, mname))
                required_params = [
                    p
                    for p in list(sig.parameters.values())[1:]
                    if p.default is inspect.Parameter.empty
                    and p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                ]
                if required_params:
                    continue
                try:
                    res = getattr(s_oob_lir, mname)()
                except (
                    TypeError,
                    ValueError,
                    AttributeError,
                    NotImplementedError,
                    RuntimeError,
                ):
                    continue
                if not isinstance(res, Schedule):
                    continue

            assert res._origin_schedule is not None, (
                f"Schedule.{mname}() dropped _origin_schedule on LIR-backed OOB!"
            )
            assert res._quirks == ("q_oob",), (
                f"Schedule.{mname}() dropped _quirks!"
            )
            assert res._sizes == {"n": 8, "m": 4}, (
                f"Schedule.{mname}() dropped _sizes!"
            )
            assert any(f.status.value == "refuted" for f in basis_of(res).open), (
                f"Schedule.{mname}() lost refuted in-bounds fact!"
            )
            # Compile under strict_soundness=True MUST still refuse (retarget back to
            # 'c' if this method retargeted away from 'c').
            check_sched = res if res.target == "c" else res.retarget("c")
            with pytest.raises((UndecidedBuild, ValueError)):
                check_sched.compile(strict_soundness=True)
            checked_oob_modifiers.append(mname)

        # 2. Test on waived + assumed + FTZ LIR-backed Schedule:
        for mname, (args, kwargs) in explicit_calls_waived.items():
            res_w = getattr(s_waived_lir, mname)(*args, **kwargs)
            assert isinstance(res_w, Schedule)
            assert res_w._origin_schedule is not None, (
                f"Schedule.{mname}() dropped _origin_schedule on waived LIR schedule!"
            )
            assert open_fact.id in res_w.waivers, (
                f"Schedule.{mname}() dropped _waivers!"
            )
            assert len(res_w.assumptions) >= len(s_waived_lir.assumptions), (
                f"Schedule.{mname}() dropped _assumptions!"
            )
            assert res_w._quirks == ("q_waived",), (
                f"Schedule.{mname}() dropped _quirks!"
            )
            assert res_w._sizes == {"n": 8, "m": 4}, (
                f"Schedule.{mname}() dropped _sizes!"
            )
            checked_waived_modifiers.append(mname)

        assert len(checked_oob_modifiers) >= len(explicit_calls_oob)
        assert len(checked_waived_modifiers) == len(explicit_calls_waived)

    def test_ast_ratchet_no_schedule_modifier_bypasses_derive(self) -> None:
        """AST ratchet: NO transform/modifier in ``src/loopty/schedule/`` may
        construct ``Schedule`` directly instead of routing through ``_derive`` /
        ``_rebuild``."""
        root = Path(loopty.__file__).parent / "schedule"

        # Canonical allowlist: ONLY Schedule's own core factories, S2-owned
        # assumptions.py LIR branch, and top-level fresh-kernel factory functions
        # (never modifying an existing Schedule).
        allowed: set[tuple[str, str, str]] = {
            # Canonical constructors in Schedule core & rewrites choke-point
            ("schedule/core.py", "Schedule._from_internal_pipeline", "object.__new__"),
            ("schedule/core.py", "Schedule._from_lir_schedule", "object.__new__"),
            ("schedule/core.py", "Schedule._rebuild", "type(self)"),
            ("schedule/core.py", "Schedule._derive", "cls._from_lir_schedule"),
            ("schedule/core.py", "Schedule._derive", "cls._from_internal_pipeline"),
            ("schedule/core.py", "Schedule._derive", "object.__new__"),
            ("rewrites/constructors.py", "_rebuild_with_term", "type(schedule)"),
            # S2-owned file (delegates to _from_lir_schedule which preserves metadata)
            (
                "schedule/assumptions.py",
                "_ScheduleAssumptionsMixin.assume",
                "type(self)._from_lir_schedule",
            ),
            # Fresh-kernel factory entrypoints (brand-new Schedule from a Kernel)
            ("batch_lift.py", "TermKernel.__call__", "Schedule"),
            ("explain.py", "_prefixes", "Schedule"),
            ("presets/apply.py", "apply_preset", "Schedule"),
            ("quantize.py", "quantize_kernel", "Schedule"),
            ("recipes/distributed.py", "_assignment", "Schedule"),
            ("recipes/partitions.py", "_stage", "Schedule"),
            ("rewrites/check_ops.py", "_CheckOpsMixin.plan", "ScheduleCls"),
            ("waterfall.py", "tile_waterfall", "Schedule"),
        }

        violations: list[str] = []
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            tree = ast.parse(path.read_bytes())

            class _Scanner(ast.NodeVisitor):
                def __init__(self) -> None:
                    self.scope: list[str] = []

                def visit_ClassDef(self, node: ast.ClassDef) -> None:
                    self.scope.append(node.name)
                    self.generic_visit(node)
                    self.scope.pop()

                def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                    self.scope.append(node.name)
                    self.generic_visit(node)
                    self.scope.pop()

                def visit_Call(self, node: ast.Call) -> None:
                    fn = ast.unparse(node.func)
                    is_raw = (
                        fn
                        in (
                            "Schedule",
                            "ScheduleCls",
                            "type(self)",
                            "type(schedule)",
                            "self.__class__",
                            "object.__new__",
                        )
                        or fn.endswith("._from_lir_schedule")
                        or fn.endswith("._from_internal_pipeline")
                    )
                    if is_raw:
                        qual = ".".join(self.scope)
                        key = (rel, qual, fn)
                        if key not in allowed:
                            violations.append(
                                f"{rel}:{node.lineno} [{qual}] calls raw {fn}(...)"
                            )
                    self.generic_visit(node)

            _Scanner().visit(tree)

        assert not violations, (
            "Schedule modifier bypassed Schedule._derive(...) / _rebuild(...):\n  "
            + "\n  ".join(violations)
        )


# ---------------------------------------------------------------------------
# 2. Single Unified CheckedCallGate Across All 5 Execution Wrappers
# ---------------------------------------------------------------------------


class TestUnifiedCheckedCallGate:
    def test_all_five_wrappers_share_checked_call_gate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
        s = Schedule(_clean_scale)
        loopy_fn = s.compile("c", backend="loopy", openmp=False)
        lir_fn = s.compile("c", backend="lir", openmp=False)
        native_fn = s.compile_c(openmp=False)
        bundle = StageBundle({"clean": s}, openmp=False).compile()
        aot_lib = s.compile(
            "aot_native", output_dir=tmp_path / "aot_clean", openmp=False
        ).load()
        aot_fn = aot_lib["_clean_scale"]

        wrappers = [
            ("CachedLoopyCKernel", loopy_fn),
            ("CachedLIRCKernel", lir_fn),
            ("NativeCKernel", native_fn),
            ("StageBundle", bundle["clean"]),
            ("AOTKernelHandle", aot_fn),
        ]
        for label, w in wrappers:
            assert isinstance(w.call_gate, CheckedCallGate), (
                f"{label} does not expose CheckedCallGate"
            )
            assert w.call_gate.fast_dispatch_allowed is True, (
                f"{label} unexpectedly disabled fast dispatch on clean kernel"
            )
            assert not w.call_gate.has_runtime_bounds_check

        # Clean kernels with CallPlan retain C fast-plan dispatch when available.
        for label, w in wrappers[:4]:
            if w.call_plan._fast_plan is not None:
                assert w._fast_try_call is not None, (
                    f"{label} lost _fast_try_call on clean kernel"
                )

    def test_all_five_wrappers_enforce_assume_size_conditions_via_gate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
        s = Schedule(_oob_copy).assume(_oob_copy.n <= _oob_copy.m)

        loopy_fn = s.compile("c", backend="loopy", openmp=False)
        lir_fn = s.compile("c", backend="lir", openmp=False)
        native_fn = s.compile_c(openmp=False)
        bundle = StageBundle({"copy": s}, openmp=False).compile()
        aot_art = s.compile(
            "aot_native", output_dir=tmp_path / "aot_assume", openmp=False
        )
        aot_fn = AOTLibrary.load(aot_art.shared_lib_path)["_oob_copy"]

        for label, fn in (
            ("CachedLoopyCKernel", loopy_fn),
            ("CachedLIRCKernel", lir_fn),
            ("NativeCKernel", native_fn),
            ("StageBundle", bundle["copy"]),
            ("AOTKernelHandle", aot_fn),
        ):
            assert isinstance(fn.call_gate, CheckedCallGate), label
            assert fn.call_gate.size_conditions, f"{label} missing size_conditions"

            y_bad = np.zeros(8)
            with pytest.raises(ValueError):
                fn(x=np.ones(6), y=y_bad[:3])
            assert np.all(y_bad == 0.0), f"{label} wrote memory on failed assume()"

            y_ok = np.zeros(8)
            fn(x=np.ones(3), y=y_ok[:5])
            np.testing.assert_allclose(y_ok[:3], 1.0, err_msg=label)
            assert np.all(y_ok[3:] == 0.0), label

    def test_all_five_wrappers_enforce_indirect_and_guarded_bounds_via_gate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
        s_fast = Schedule(_scatter_indirect)
        s_guard = Schedule(_guarded_scatter)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fast_wrappers = [
                (
                    "CachedLoopyCKernel",
                    s_fast.compile("c", backend="loopy", openmp=False),
                ),
                ("CachedLIRCKernel", s_fast.compile("c", backend="lir", openmp=False)),
                ("NativeCKernel", s_fast.compile_c(openmp=False)),
                (
                    "StageBundle",
                    StageBundle({"sc": s_fast}, openmp=False).compile()["sc"],
                ),
                (
                    "AOTKernelHandle",
                    AOTLibrary.load(
                        s_fast.compile(
                            "aot_native",
                            output_dir=tmp_path / "aot_fast",
                            openmp=False,
                        ).shared_lib_path
                    )["_scatter_indirect"],
                ),
            ]
            guard_wrappers = [
                (
                    "CachedLoopyCKernel",
                    s_guard.compile("c", backend="loopy", openmp=False),
                ),
                ("CachedLIRCKernel", s_guard.compile("c", backend="lir", openmp=False)),
                ("NativeCKernel", s_guard.compile_c(openmp=False)),
                (
                    "StageBundle",
                    StageBundle({"gsc": s_guard}, openmp=False).compile()["gsc"],
                ),
                (
                    "AOTKernelHandle",
                    AOTLibrary.load(
                        s_guard.compile(
                            "aot_native",
                            output_dir=tmp_path / "aot_guard",
                            openmp=False,
                        ).shared_lib_path
                    )["_guarded_scatter"],
                ),
            ]

        for label, fn in fast_wrappers:
            assert isinstance(fn.call_gate, CheckedCallGate), label
            assert fn.call_gate.has_runtime_bounds_check is True, label
            assert fn.call_gate.fast_dispatch_allowed is False, label

            # Warm valid call -> populates layout table.
            y_ok = np.zeros(10)
            fn(x=np.ones(3), idx=np.array([0, 2, 1]), y=y_ok[:4])
            np.testing.assert_allclose(y_ok[:4], [1.0, 1.0, 1.0, 0.0], err_msg=label)
            assert np.all(y_ok[4:] == 0.0), label

            # Repeat same-shape call with OOB positive and negative index -> IndexError.
            for bad_idx in (np.array([0, 5, 1]), np.array([0, -1, 1])):
                y_bad = np.zeros(10)
                with pytest.raises(IndexError):
                    fn(x=np.ones(3), idx=bad_idx, y=y_bad[2:6])
                assert np.all(y_bad == 0.0), f"{label} corrupted memory on OOB"

            # bind() + in-place mutation of idx -> must recheck through gate!
            if hasattr(fn, "bind"):
                x = np.ones(3)
                idx = np.array([0, 1, 2])
                y_b = np.zeros(10)
                bound = fn.bind(x=x, idx=idx, y=y_b[:4])
                bound()
                np.testing.assert_allclose(y_b[:4], [1.0, 1.0, 1.0, 0.0], err_msg=label)
                idx[2] = 7
                with pytest.raises(IndexError):
                    bound()
                assert np.all(y_b[4:] == 0.0), f"{label} bind() corrupted memory"

        for label, fn in guard_wrappers:
            assert isinstance(fn.call_gate, CheckedCallGate), label
            assert fn.call_gate.has_runtime_bounds_check is True, label
            y_ok = np.zeros(10)
            fn(
                x=np.ones(3),
                idx=np.array([0, 99, 2]),
                mask=np.array([1, 0, 1]),
                y=y_ok[:4],
            )
            np.testing.assert_allclose(y_ok[:4], [1.0, 0.0, 1.0, 0.0], err_msg=label)
            assert np.all(y_ok[4:] == 0.0), label

            y_bad = np.zeros(10)
            with pytest.raises(IndexError):
                fn(
                    x=np.ones(3),
                    idx=np.array([0, 7, 2]),
                    mask=np.array([1, 1, 1]),
                    y=y_bad[:4],
                )
            assert np.all(y_bad == 0.0), label

    def test_checked_call_gate_typed_values_and_fail_closed_guard(
        self, tmp_path: Path
    ) -> None:
        # 1. Unit-test CheckedCallGate directly for Fin / Nat / Distinct / size strings
        gate = CheckedCallGate(
            "test_knl",
            size_conditions=("n <= m", "min(n, m) >= 1"),
            value_specs=(
                ValueCheckSpec(name="fin_idx", kind="fin", bound_expr="m"),
                ValueCheckSpec(name="nat_arr", kind="nat"),
                ValueCheckSpec(name="dist_idx", kind="distinct", bound_expr="m"),
            ),
        )
        assert gate.fast_dispatch_allowed is False
        assert gate.has_pre_call_checks is True

        # Valid call passes.
        gate.validate_pre_call(
            {
                "fin_idx": np.array([0, 2, 1], dtype=np.int32),
                "nat_arr": np.array([0, 5, 10], dtype=np.int64),
                "dist_idx": np.array([0, 1, 3], dtype=np.int32),
            },
            {"n": 3, "m": 4},
        )
        # Violated size condition -> ValueError.
        with pytest.raises(ValueError, match="n <= m"):
            gate.validate_pre_call({}, {"n": 5, "m": 4})
        # Negative Nat -> ValueError.
        with pytest.raises(ValueError, match="Nat"):
            gate.validate_pre_call(
                {"nat_arr": np.array([0, -1], dtype=np.int64)}, {"n": 2, "m": 4}
            )
        # Out-of-bounds Fin -> IndexError.
        with pytest.raises(IndexError, match="Fin"):
            gate.validate_pre_call(
                {"fin_idx": np.array([0, 4], dtype=np.int32)}, {"n": 2, "m": 4}
            )
        # Duplicate Distinct -> ValueError.
        with pytest.raises(ValueError, match="Distinct"):
            gate.validate_pre_call(
                {"dist_idx": np.array([1, 1], dtype=np.int32)}, {"n": 2, "m": 4}
            )

        # 2. Fail-closed guard when requires_concrete_bounds_check=True and no checker.
        closed_gate = CheckedCallGate(
            "standalone_knl",
            requires_concrete_bounds_check=True,
        )
        assert closed_gate.has_runtime_bounds_check is True
        assert closed_gate.fast_dispatch_allowed is False
        with pytest.raises(AOTVerificationError, match="concrete call-time"):
            closed_gate.validate_pre_call({}, {"n": 4})

        # 3. End-to-end AOT library checks Fin / Distinct / Nat through CheckedCallGate.
        art = build_library(
            [Schedule(_fin_gather), Schedule(_distinct_scatter), Schedule(_nat_inc)],
            tmp_path / "aot_typed",
            name="typed_gate_lib",
            openmp=False,
        )
        lib = AOTLibrary.load(art.shared_lib_path)
        with pytest.raises(IndexError):
            lib._fin_gather(
                src=np.ones(4), idx=np.array([0, 5], dtype=np.int32), out=np.zeros(2)
            )
        with pytest.raises(ValueError, match="Distinct"):
            lib._distinct_scatter(
                src=np.ones(2), idx=np.array([1, 1], dtype=np.int32), out=np.zeros(4)
            )
        with pytest.raises(ValueError, match="Nat"):
            lib._nat_inc(
                vals=np.array([0, -2], dtype=np.int64),
                out=np.zeros(2, dtype=np.float64),
            )

    def test_checked_call_gate_retains_zero_strong_array_refs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``weakref`` leak check across all 5 wrappers with ``CheckedCallGate``."""
        monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
        s = Schedule(_scatter_indirect)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wrappers = [
                ("CachedLoopyCKernel", s.compile("c", backend="loopy", openmp=False)),
                ("CachedLIRCKernel", s.compile("c", backend="lir", openmp=False)),
                ("NativeCKernel", s.compile_c(openmp=False)),
                ("StageBundle", StageBundle({"sc": s}, openmp=False).compile()["sc"]),
                (
                    "AOTKernelHandle",
                    AOTLibrary.load(
                        s.compile(
                            "aot_native", output_dir=tmp_path / "aot_leak", openmp=False
                        ).shared_lib_path
                    )["_scatter_indirect"],
                ),
            ]

        for label, fn in wrappers:
            # Valid call (cold + warm)
            for _ in range(2):
                x = np.ones(4)
                idx = np.array([0, 1, 2, 3])
                y = np.zeros(5)
                refs = {
                    "x": weakref.ref(x),
                    "idx": weakref.ref(idx),
                    "y": weakref.ref(y),
                }
                res = fn(x=x, idx=idx, y=y)
                del res, x, idx, y
                gc.collect()
                gc.collect()
                leaked = [k for k, r in refs.items() if r() is not None]
                assert not leaked, f"{label} valid call leaked arrays: {leaked}"

            # OOB error path
            xe = np.ones(4)
            idxe = np.array([0, 99, 2, 3])
            ye = np.zeros(5)
            refs_e = {
                "xe": weakref.ref(xe),
                "idxe": weakref.ref(idxe),
                "ye": weakref.ref(ye),
            }
            with pytest.raises(IndexError):
                fn(x=xe, idx=idxe, y=ye)
            del xe, idxe, ye
            gc.collect()
            gc.collect()
            leaked_e = [k for k, r in refs_e.items() if r() is not None]
            assert not leaked_e, f"{label} error path leaked arrays: {leaked_e}"
