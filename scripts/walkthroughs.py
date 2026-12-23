"""Regenerate guided schedule traces or export a trusted example as one HTML file.

python -m scripts.walkthroughs
python -m scripts.walkthroughs examples/steps/step_6.py -o lesson.html

Loading a program executes its top-level Python. Use only trusted files.
"""

import argparse
import hashlib
import json
import re
from html import escape
from importlib import import_module
from pathlib import Path

from lanky.check import import_path
from scripts.graph_report import graph_report

from loopty.schedule.explain import Explanation
from loopty.stdlib.placement import Placement

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def generate(path):
    # Each example returns reports, so the same checked map supplies the
    # displayed coordinates, storage slot and evidence for each edit.
    # Reuse bundled modules so their @library entries register only once.
    if path.resolve().parent == ROOT / "examples" / "steps":
        program = import_module(f"examples.steps.{path.stem}")
    else:
        program = import_path(str(path.resolve()))
    reports = list(program.walkthrough())
    if not reports or not all(isinstance(r, Explanation) for r in reports):
        raise ValueError("walkthrough() must yield at least one schedule explanation")
    timelines = []
    for title, item in getattr(program, "timelines", tuple)():
        protocol = item.protocol if isinstance(item, Placement) else item
        trace = protocol.trace()
        trace.progress.require()
        if not trace.steps or not isinstance(title, str):
            raise ValueError("expected a titled, nonempty execution")
        timelines.append(
            {"title": title, "graph": graph_report(item), **trace.to_dict()}
        )
    implementation = getattr(program, "implementation", dict)()
    if not isinstance(implementation, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in implementation.items()
    ):
        raise ValueError("expected a mapping of labels to descriptions")
    return {
        **({"scenarios": program.scenarios()} if hasattr(program, "scenarios") else {}),
        "timelines": json.loads(json.dumps(timelines)),
        "implementation": implementation,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "traces": [r.to_dict() for r in reports],
    }


def _measurements(path):
    """Include a cited historical table only for the matching repository source."""
    if path.resolve().parent != ROOT / "examples" / "steps":
        return ""
    page = DOCS / (path.stem.replace("_", "-") + ".md")
    if not page.exists():
        return ""
    body = page.read_text()
    tables = []
    for caption, rows in re.findall(r"<!-- timing (.+?) -->\n((?:\|.*\n)+)", body):
        table = []
        for i, line in enumerate(rows.splitlines()):
            if i == 1:
                continue
            tag = "th" if i == 0 else "td"
            cells = [
                f"<{tag}>{escape(v.strip().strip('`*'))}</{tag}>"
                for v in line.strip("|").split("|")
            ]
            table.append("<tr>" + "".join(cells) + "</tr>")
        tables.append(
            f"<div style='overflow:auto'><table><caption>{escape(caption)}</caption>"
            + "".join(table)
            + "</table></div>"
        )
    if not tables:
        return ""
    return (
        "<h2>Recorded measurements</h2><p>Historical timings in microseconds. "
        f'<a href="https://xywei.github.io/loopty/{page.stem}.html">'
        "Method and scope</a></p>" + "".join(tables)
    )


def export(path, output):
    if path.resolve() == output.resolve() or output.suffix != ".html":
        raise ValueError("choose a separate .html destination")
    report = generate(path)
    data = json.dumps(report).replace("<", r"\u003c")
    name = escape(path.name)
    source = escape(path.read_text())
    style = (DOCS / "trace.css").read_text()
    js = (DOCS / "trace.js").read_text()
    if report["timelines"]:
        style += (DOCS / "graphs.css").read_text()
        js = (DOCS / "graphs.js").read_text() + "\n" + js
    output.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{name} · Loopty</title><style>
body{{max-width:850px;margin:2em auto;padding:1em;font:17px/1.55 system-ui}}
pre{{overflow:auto}}
th,td{{text-align:left;padding:.5em;border-bottom:1px solid #bbb}}
caption{{text-align:left;font-weight:bold}}{style}</style>
<h1>{name}</h1><div id="trace"></div>
{_measurements(path)}
<p><a id="save" download="{name}">Download {name}</a></p>
<pre id="source">{source}</pre>
<script type="application/json" id="visits">{data}</script>
<script>{js}
document.querySelector('#save').href=URL.createObjectURL(
  new Blob([document.querySelector('#source').textContent],{{type:'text/plain'}}));
</script></html>""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    if args.path and args.output:
        export(args.path, args.output)
    elif args.path or args.output:
        parser.error("supply both the trusted Python source and -o output.html")
    else:
        for path in sorted((ROOT / "examples/steps").glob("step_*.py")):
            if "def walkthrough():" in path.read_text():
                dest = DOCS / (path.stem.replace("_", "-") + ".json")
                dest.write_text(json.dumps(generate(path), indent=2) + "\n")
                print(dest.name)
