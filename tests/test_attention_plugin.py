"""Tests for the AttentionLemmaLibrary plugin and Split-K online-softmax claims."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from importlib.metadata import entry_points
from pathlib import Path
from types import SimpleNamespace

import pytest

from loopty.plugin import AttentionLemmaLibrary
from loopty.stdlib import attention_proofs

SPLIT_K_CLAIMS = (
    "merged_state",
    "merge_is_associative",
    "merge_is_commutative",
    "merge_with_nothing",
    "merged_parts",
    "sink_merge",
)

ROOT = Path(__file__).resolve().parent.parent


def _import_attention_stdlib():
    try:
        import loopty.stdlib.attention as attention_stdlib
    except ImportError:
        pytest.skip(
            "this lanky lacks one_more_block needed by loopty.stdlib.attention"
        )
    return attention_stdlib


def test_attention_proofs_has_zero_heavy_imports() -> None:
    """``loopty.stdlib.attention_proofs`` must stay isolated with zero heavy imports."""
    probe = """import sys
import loopty.stdlib.attention_proofs as proofs
assert set(proofs.PROOFS) == {
    'merged_state',
    'merge_is_associative',
    'merge_is_commutative',
    'merge_with_nothing',
    'merged_parts',
    'sink_merge',
}
forbidden = {'lanky', 'loopy', 'islpy', 'numpy', 'pyopencl', 'scipy'}
leaked = forbidden.intersection(sys.modules)
assert not leaked, leaked
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_every_split_k_proof_passes_lanky_audit_screen() -> None:
    """Every Lean proof in ``attention_proofs.PROOFS`` passes ``lanky.audit.screen``."""
    from lanky.audit import screen

    assert set(attention_proofs.PROOFS) == set(SPLIT_K_CLAIMS)
    assert attention_proofs.MODULE == "loopty.stdlib.attention"
    for name in SPLIT_K_CLAIMS:
        script = attention_proofs.PROOFS[name]
        assert isinstance(script, str) and script.strip(), name
        refused = screen(script, library=True)
        assert refused is None, f"{name} refused by screen: {refused}"


@pytest.mark.parametrize("name", SPLIT_K_CLAIMS)
def test_split_k_claim_loads_and_passes_property_testing(name: str) -> None:
    """Each Split-K claim is exported, well-typed, and passes lanky property testing."""
    attention_stdlib = _import_attention_stdlib()
    assert name in attention_stdlib.__all__
    claim = getattr(attention_stdlib, name)
    assert claim.fact_id.startswith(f"claim:loopty.stdlib.attention.{name}@")
    report = claim.report(n=40, seed=2)
    assert report.ok, f"{name} counterexample: {report.counterexample}"


@pytest.mark.parametrize("name", SPLIT_K_CLAIMS)
def test_split_k_claim_prints_for_lean_with_mathlib(name: str) -> None:
    """Each Split-K claim prints cleanly to Lean + Mathlib with no side conditions."""
    from lanky.lean import statement_of

    attention_stdlib = _import_attention_stdlib()
    claim = getattr(attention_stdlib, name)
    statement = statement_of(claim.term, name, mathlib=True)
    assert statement.declared_name == f"Lanky.{name}"
    assert not statement.side_conditions


def test_attention_lemma_library_resolves_split_k_claims_and_rejects_others() -> None:
    """``AttentionLemmaLibrary`` resolves Split-K claims and returns ``None`` else."""
    lib = AttentionLemmaLibrary()
    assert lib.name == "loopty-attention"
    assert lib.module == "loopty.stdlib.attention"

    for name in SPLIT_K_CLAIMS:
        fact = SimpleNamespace(
            kind="claim",
            owner=name,
            id=f"claim:loopty.stdlib.attention.{name}@1",
        )
        assert lib.proof_of(fact) == attention_proofs.PROOFS[name]

    # Non-matching module
    wrong_module = SimpleNamespace(
        kind="claim",
        owner="merged_state",
        id="claim:lanky.known.merged_state@1",
    )
    assert lib.proof_of(wrong_module) is None

    other_module = SimpleNamespace(
        kind="claim",
        owner="merged_state",
        id="claim:other.pkg.merged_state@10",
    )
    assert lib.proof_of(other_module) is None

    # Unknown claim in matching module
    unknown_claim = SimpleNamespace(
        kind="claim",
        owner="nonexistent_lemma",
        id="claim:loopty.stdlib.attention.nonexistent_lemma@1",
    )
    assert lib.proof_of(unknown_claim) is None

    # Non-claim fact kind
    non_claim = SimpleNamespace(
        kind="kernel",
        owner="merged_state",
        id="claim:loopty.stdlib.attention.merged_state@1",
    )
    assert lib.proof_of(non_claim) is None


def test_attention_lemma_library_resolves_real_facts() -> None:
    """``AttentionLemmaLibrary`` resolves the ``Fact`` built by each real ``@claim``."""
    attention_stdlib = _import_attention_stdlib()
    lib = AttentionLemmaLibrary()
    for name in SPLIT_K_CLAIMS:
        fact = getattr(attention_stdlib, name).fact()
        assert lib.proof_of(fact) == attention_proofs.PROOFS[name]


def test_attention_lemma_library_falls_back_without_table_lemma_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Works cleanly on lanky releases that do not expose ``TableLemmaLibrary``."""
    import lanky.oracles.known as lanky_known_oracle

    monkeypatch.delattr(lanky_known_oracle, "TableLemmaLibrary", raising=False)
    lib = AttentionLemmaLibrary()
    fact = SimpleNamespace(
        kind="claim",
        owner="sink_merge",
        id="claim:loopty.stdlib.attention.sink_merge@42",
    )
    assert lib.proof_of(fact) == attention_proofs.PROOFS["sink_merge"]


def test_attention_lemma_library_keeps_stdlib_lazy() -> None:
    """Loading ``loopty.plugin`` and querying unrelated facts does not import stdlib."""
    probe = """import sys
from types import SimpleNamespace
from loopty.plugin import AttentionLemmaLibrary

lib = AttentionLemmaLibrary()
assert 'loopty.stdlib' not in sys.modules
assert 'loopty.stdlib.attention_proofs' not in sys.modules

unrelated = SimpleNamespace(
    kind='claim',
    owner='merged_state',
    id='claim:lanky.known.merged_state@1',
)
assert lib.proof_of(unrelated) is None
assert 'loopty.stdlib' not in sys.modules
assert 'loopty.stdlib.attention_proofs' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_entry_point_registered_in_pyproject_and_metadata() -> None:
    """``lanky.lemma_libraries`` entry point points to ``AttentionLemmaLibrary``."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ep_table = pyproject["project"]["entry-points"]["lanky.lemma_libraries"]
    assert ep_table["attention"] == "loopty.plugin:AttentionLemmaLibrary"

    discovered = [
        ep
        for ep in entry_points(group="lanky.lemma_libraries")
        if ep.name == "attention"
    ]
    assert discovered, (
        "loopty entry point lanky.lemma_libraries:attention not installed"
    )
    assert discovered[0].load() is AttentionLemmaLibrary


def test_registry_lemma_library_integration() -> None:
    """Works end-to-end with ``lanky.plugins.Registry.register_lemma_library``."""
    from lanky.plugins import Registry

    if not hasattr(Registry, "register_lemma_library"):
        pytest.skip("installed lanky lacks Registry.register_lemma_library")

    from lanky.oracles import known as known_oracle
    from lanky.plugins import LemmaLibrary, registry

    lib = AttentionLemmaLibrary()
    assert isinstance(lib, LemmaLibrary)

    fresh = Registry()
    fresh.register_lemma_library(lib)
    assert lib in fresh.lemma_libraries

    # Verify entry-point discovery and screened proof resolution through lanky
    attention_stdlib = _import_attention_stdlib()
    registry.load_entry_points()
    assert any(
        getattr(x, "name", None) == "loopty-attention"
        for x in registry.lemma_libraries
    )
    for name in SPLIT_K_CLAIMS:
        fact = getattr(attention_stdlib, name).fact()
        assert known_oracle.is_library_fact(fact)
        assert known_oracle.proof_of(fact) == attention_proofs.PROOFS[name]
