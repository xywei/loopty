import re
from pathlib import Path

import islpy as isl
import pytest
from examples.fusion import burgers_rhs, fused
from examples.reshape_layouts import transpose as k

from loopty import Schedule
from loopty.stdlib.coordinates import Correspondence, correspondence


def test_coordinates_page():
    page = Path(__file__).parents[1] / "docs/coordinates.md"
    for example in re.findall(r"```python\n(.*?)```", page.read_text(), re.S):
        exec(example, {})


def test_tile_layout_and_inverse_retain_tails():
    s = Schedule(k)
    c = correspondence(s, s.tile(k.i, k.j, 2, 4), of=k.b)
    assert c.bijective
    assert c.image(2, 5, n=3, m=6) == ((1, 1, 0, 1),)
    assert not c.inverse().image(1, 1, 1, 1, n=3, m=6)
    assert c.then(c.inverse()).relation.is_equal(c.source.identity())
    with pytest.raises(ValueError, match="parameters"):
        c.image(2, 5)
    with pytest.raises(ValueError, match="coordinates"):
        c.image(2, n=3, m=6)


def test_select_statement_after_fusion():
    with pytest.raises(ValueError, match="select one"):
        correspondence(fused, fused)
    a = fused.split(burgers_rhs.flux.j, 2)
    by_flux = correspondence(fused, a, of=burgers_rhs.flux)
    assert by_flux.image(1, n=6) == ((0, 1),)
    with pytest.raises(ValueError, match="same source"):
        correspondence(fused, Schedule(k))


def test_reject_incompatible_links():
    points = isl.Set("{[x]:0<=x<3}")
    bad = isl.Map("{[x]->[y]: y=0}")
    with pytest.raises(ValueError, match="source"):
        Correspondence(points, points, bad)
    with pytest.raises(ValueError, match="target"):
        Correspondence(points, points, bad.reverse())
    link = Correspondence(points, points, points.identity())
    for other in (isl.Set("{[j]:0<=j<3}"), isl.Set("{[x]:0<=x<2}")):
        with pytest.raises(ValueError, match="intermediate"):
            link.then(Correspondence(other, other, other.identity()))
    infinite = Correspondence(points, isl.Set("{[x]}"), bad.reverse())
    with pytest.raises(ValueError, match="unbounded"):
        infinite.image(0)


def test_substitution_composes_with_shifted_fusion():
    k = burgers_rhs
    original = Schedule(k)
    after = fused.substitute(k.f)
    uses = correspondence(fused, after, of=k.flux, at=k.divergence)
    route = correspondence(original, fused, of=k.f).then(uses)
    direct = correspondence(original, after, of=k.f, at=k.rhs)
    assert route.relation.is_equal(direct.relation)
    assert route.image(2, n=6) == ((2,), (4,))
    assert route.inverse().image(4, n=6) == ((2,), (4,))
    assert route.image(1, n=6) == ((3,),)
    assert route.image(1, n=3) == ()
    assert not route.bijective
    assert route.branching.is_equal(isl.Set("[n] -> {[j]: 2<=j<=n-3}"))
    assert correspondence(fused, after, of=k.divergence).bijective


def test_substitution_needs_an_explicit_reader():
    k = burgers_rhs
    after = fused.substitute(k.f)
    with pytest.raises(ValueError, match="at="):
        correspondence(fused, after, of=k.f)
    with pytest.raises(ValueError, match="removed by substitution"):
        correspondence(fused, fused, of=k.f, at=k.divergence)
    with pytest.raises(ValueError, match="same source term and domain"):
        correspondence(after, fused, of=k.divergence)
