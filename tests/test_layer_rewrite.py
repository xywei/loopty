"""Math in the QBX claim must be independently readable as a Lanky term."""

from pathlib import Path

from lanky.check import import_path
from lanky.ledger import Status


def test_layer_claim_readings():
    path = Path(__file__).resolve().parents[1] / "examples/layer_potential.py"
    layer = import_path(str(path))
    for claim in (layer.conjugate_form, layer.log_of_the_modulus):
        reading = claim.faithful_fact()
        assert reading.status is Status.TESTED, reading.provenance
