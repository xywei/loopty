"""Run the published Loopy and Loopty examples in a single file."""

import re
from pathlib import Path

from lanky.check import import_path


def test_loopy_page(tmp_path):
    page = Path(__file__).resolve().parents[1] / "docs" / "loopy.md"
    blocks = re.findall(r"^```python\n(.*?)^```$", page.read_text(), re.M | re.S)
    assert len(blocks) == 3
    path = tmp_path / "two_paths.py"
    path.write_text("\n".join(blocks))
    demo = import_path(path)

    direct = demo.direct.default_entrypoint
    mapped = demo.mapped.kernel.default_entrypoint
    assert direct.inames == mapped.inames
    assert {f.kind for f in demo.mapped.facts()} >= {"bijective", "monotone"}
    for source in (demo.direct_code, demo.mapped_code):
        assert "get_group_id(0)" in source or "get_group_id(N)" in source
        assert "get_local_id(0)" in source or "get_local_id(N)" in source
