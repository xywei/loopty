"""Stock Loopy can transpose a panel of B during a C contraction."""

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic as p
import pytest

from loopty.verify.named import as_isl


def _packed(n):
    # U[3,5] @ B[n,5]. Keep B row-major at the call boundary and give the
    # four output columns consecutive addresses inside the scratch panel.
    unit = lp.make_kernel(
        f"{{ [i,j,s] : 0 <= i < 3 and 0 <= j < {n} and 0 <= s < 5 }}",
        "Y[i,j] = sum(s, U[i,s] * B[j,s]) {id=dot}",
        target=lp.ExecutableCTarget(),
        lang_version=(2018, 2),
    )
    unit = lp.add_dtypes(unit, {"B": np.float64, "U": np.float64})
    unit = lp.split_iname(unit, "j", 4)
    unit = lp.extract_subst(unit, "read_B", "B[row,col]", parameters=("row", "col"))
    return lp.precompute(
        unit,
        "read_B",
        ["s", "j_inner"],
        storage_axes=["col", "row"],
        temporary_name="panel",
        temporary_address_space=lp.AddressSpace.PRIVATE,
        precompute_outer_inames=frozenset({"j_outer"}),
        compute_insn_id="fill",
    )


@pytest.mark.parametrize("n", [8, 7])
def test_packed_panel_layout_and_tail(n):
    unit = _packed(n)
    entry = unit.default_entrypoint
    assert {arg.name: arg.shape for arg in entry.args} == {
        "U": (3, 5),
        "B": (n, 5),
        "Y": (3, n),
    }
    panel = entry.temporary_variables["panel"]
    assert panel.address_space == lp.AddressSpace.PRIVATE
    assert panel.shape == (5, 4)
    assert [tag.stride for tag in panel.dim_tags] == [4, 1]
    fill = entry.id_to_insn["fill"]
    assert "fill" in entry.id_to_insn["dot"].depends_on
    assert not fill.predicates
    assert fill.within_inames == {"j_outer", "col", "row"}
    assert fill.assignee.aggregate.name == "panel"
    assert fill.expression.aggregate.name == "B"

    # Project away unrelated loops. Each input cell must be copied once,
    # with no speculative load of the missing row of the final panel.
    domain = as_isl(entry.get_inames_domain(fill.within_inames))
    if isinstance(domain, isl.BasicSet):
        domain = domain.to_set()
    axis = isl.dim_type.set
    for i in reversed(range(domain.dim(axis))):
        if domain.get_dim_name(axis, i) not in fill.within_inames:
            domain = domain.project_out(axis, i, 1)
    names = ",".join(domain.get_dim_name(axis, i) for i in range(domain.dim(axis)))
    expected = isl.Set(
        f"{{ [{names}] : 0 <= col < 5 and 0 <= row < 4 "
        f"and 0 <= 4*j_outer + row < {n} }}"
    )
    assert domain.is_equal(expected)
    for j in range(n):
        for s in range(5):
            point = {"j_outer": j // 4, "row": j % 4, "col": s}
            assert p.evaluate(fill.expression.index_tuple, point) == (j, s)
            assert p.evaluate(fill.assignee.index_tuple, point) == (s, j % 4)

    code = lp.generate_code_v2(unit).device_code()
    assert "double panel[" in code
    rng = np.random.default_rng(17)
    u, b = rng.normal(size=(3, 5)), rng.normal(size=(n, 5))
    _, (result,) = unit.executor()(U=u, B=b)
    np.testing.assert_allclose(result, u @ b.T, atol=1e-14, rtol=1e-14)
