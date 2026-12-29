"""End-to-end widening dot detection, obligation checking, and ISA lowering."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .detect import DetectedDot, detect_widening_dots
from .emitters import (
    _AVX2_HSUM_HELPER,
    _default_helper_name,
    emit_isa_dot_helper,
)
from .spec import _normalize_isa, check_dot_obligations


@dataclass(frozen=True)
class WideningDotLowering:
    """Result of IR-level widening dot detection, verification, and ISA codegen."""

    isa: str
    dots: tuple[DetectedDot, ...]
    facts: tuple[Any, ...]
    helper_code: str
    helper_names: tuple[str, ...]
    verified: bool


def _default_isa_for_source(source: Any) -> str:
    target = getattr(source, "target", None)
    if target == "wasm":
        return "wasm_simd128"
    if target == "cuda":
        return "cuda_dp4a"
    return "x86_avx2"


def lower_widening_dot(
    source: Any,
    *,
    isa: str = "auto",
    verify: bool = True,
    include_headers: bool = True,
    relaxed_dot_mode: str = "auto",
) -> WideningDotLowering:
    """Detect widening dot reductions in ``source``, prove obligations, emit ISA c..."""
    from lanky.ledger import Status

    from loopty.verify.tcb_gate import verify_template_domain_contract

    eff_isa = (
        _default_isa_for_source(source) if isa == "auto" else _normalize_isa(isa)
    )
    verify_template_domain_contract(
        source,
        template_name=f"dot_isa:{eff_isa}",
        supported_masks=("dense",),
        allow_guards=False,
    )
    dots = detect_widening_dots(source, isa=eff_isa)
    if relaxed_dot_mode != "auto":
        dots = tuple(
            replace(d, spec=replace(d.spec, relaxed_dot_mode=relaxed_dot_mode))
            for d in dots
        )

    all_facts: list[Any] = []
    helper_blocks: list[str] = []
    helper_names: list[str] = []
    seen_helpers: set[str] = set()
    emitted_avx2_hsum = False

    for dot in dots:
        facts = check_dot_obligations(dot.spec)
        all_facts.extend(facts)
        if verify:
            refuted = [f for f in facts if f.status is Status.REFUTED]
            if refuted:
                details = "; ".join(
                    f"{f.statement} (witness={f.provenance.get('witness')})"
                    for f in refuted
                )
                raise ValueError(f"dot lowering obligation(s) refuted: {details}")

        hname = _default_helper_name(dot.spec)
        if hname not in seen_helpers:
            seen_helpers.add(hname)
            helper_names.append(hname)
            code = emit_isa_dot_helper(
                dot.spec, fn_name=hname, verify=False, include_headers=False
            )
            # Deduplicate shared AVX2 horizontal sum helper across multiple helpers
            if eff_isa in ("x86_avx2", "x86_avx_vnni", "x86_avx512_vnni"):
                if emitted_avx2_hsum and _AVX2_HSUM_HELPER in code:
                    code = code.replace(_AVX2_HSUM_HELPER + "\n", "")
                elif _AVX2_HSUM_HELPER in code:
                    emitted_avx2_hsum = True
            helper_blocks.append(code)

    headers = {
        "wasm_simd128": "#include <stdint.h>\n#include <wasm_simd128.h>\n\n",
        "wasm_relaxed_simd": "#include <stdint.h>\n#include <wasm_simd128.h>\n\n",
        "x86_avx2": "#include <stdint.h>\n#include <immintrin.h>\n\n",
        "x86_avx_vnni": "#include <stdint.h>\n#include <immintrin.h>\n\n",
        "x86_avx512_vnni": "#include <stdint.h>\n#include <immintrin.h>\n\n",
        "arm_neon": "#include <stdint.h>\n#include <arm_neon.h>\n\n",
        "cuda_dp4a": "#include <stdint.h>\n#include <string.h>\n\n",
    }
    prefix = headers[eff_isa] if (include_headers and helper_blocks) else ""
    helper_code = prefix + "\n\n".join(helper_blocks) if helper_blocks else ""
    verified = all(f.status is Status.DECIDED for f in all_facts)

    return WideningDotLowering(
        isa=eff_isa,
        dots=dots,
        facts=tuple(all_facts),
        helper_code=helper_code,
        helper_names=tuple(helper_names),
        verified=verified,
    )
