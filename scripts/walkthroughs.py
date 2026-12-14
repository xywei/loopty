"""Regenerate guided schedule traces or export a trusted example as one HTML file.

python -m scripts.walkthroughs
python -m scripts.walkthroughs examples/steps/step_02.py -o lesson.html

Loading a program executes its top-level Python. Use only trusted files.
"""

import argparse
import hashlib
import json
from html import escape
from pathlib import Path

from lanky.check import import_path

from loopty.stdlib.explain import Explanation

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def generate(path):
    # Each example returns reports, so the same checked map supplies the
    # displayed coordinates, storage slot and evidence for each edit.
    program = import_path(str(path.resolve()))
    reports = list(program.walkthrough())
    if not reports or not all(isinstance(r, Explanation) for r in reports):
        raise ValueError("walkthrough() must yield at least one schedule explanation")
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "traces": [r.to_dict() for r in reports],
    }


def export(path, output):
    if path.resolve() == output.resolve() or output.suffix != ".html":
        raise ValueError("choose a separate .html destination")
    data = json.dumps(generate(path)).replace("<", r"\u003c")
    name = escape(path.name)
    source = escape(path.read_text())
    style = (DOCS / "trace.css").read_text()
    js = (DOCS / "trace.js").read_text()
    output.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{name} · Loopty</title><style>
body{{max-width:850px;margin:2em auto;padding:1em;font:17px/1.55 system-ui}}
pre{{overflow:auto}}{style}</style>
<h1>{name}</h1><div id="trace"></div>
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
