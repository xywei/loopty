import pytest

from loopty.stdlib.physical import peak_storage, route
from loopty.stdlib.resources import Amount, Resource, compare_resources

HOST = Resource("pinned", "bytes", "host")
DISK = Resource("ssd", "bytes", "lab")


def test_route_between_agents():
    p = route(
        "relay",
        ("desk", "device"),
        ("desk", "staged"),
        ("lab", "received"),
        ("lab", "saved"),
    )
    assert p.matches == (("relay/1", "relay/1.receive"),)
    assert p.local == ("relay/0", "relay/2")
    payload = Amount(HOST, 128, "payload")
    sizes = dict.fromkeys(["device", "staged", "received"], payload)
    sizes["saved"] = Amount(DISK, 128, "payload")
    bounds = peak_storage(p, sizes, retain=("saved",))
    assert [b.value for b in bounds] == [384, 128]
    assert [c.fits for c in compare_resources(bounds, [payload])] == [False, None]


def test_reuse_after_completion():
    p = route("load", ("a", "src"), ("a", "mid"))
    p = p.then(route("copy", ("a", "mid"), ("a", "out")))
    sizes = dict.fromkeys(["src", "mid", "out"], Amount(HOST, 1, "sample"))
    assert peak_storage(p, sizes)[0].value == 2
    assert peak_storage(p, sizes, retain=("src",))[0].value == 3
    with pytest.raises(ValueError, match="missing allocation"):
        peak_storage(p, {})
    with pytest.raises(ValueError, match="retain"):
        peak_storage(p, sizes, retain=("typo",))
    with pytest.raises(ValueError, match="disjoint"):
        route("overlap", ("a", "in"), ("b", "in"))
