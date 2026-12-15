# /// script
# requires-python = ">=3.12"
# dependencies = ["Markdown==3.8.2", "Pygments==2.19.2"]
# ///
"""Build the site with uv run --script scripts/build_docs.py."""

import hashlib
import json
import re
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

import markdown
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SITE = ROOT / "_site"
REPO = "https://github.com/xywei/loopty"
GROUPS = {
    "Start": {
        "index": "Pythonic HPC",
        "gpu": "CUDA & OpenCL reference",
        "first": "Your first computation",
        "causality": "Try parallel execution",
        "lab": "Memory & arithmetic lab",
        "glossary": "Illustrated glossary",
        "quickstart": "Quickstart",
        "setup": "Installation",
        "loopy": "Loopty ❤️ Loopy",
        "coming-from": "From Loopy & Triton",
    },
    "Investigations": {
        "research": "Research questions",
        "plate-study": "The first cool tick",
        "spectral-study": "Spectral decisions",
    },
    "Applications": {
        "showcases": "Choose a project",
        "step-50": "Clear the last shipment",
        "step-51": "Inspect a production line",
        "step-52": "Cool a hot plate",
        "step-53": "Simulate a spectrometer",
        "step-54": "Find a sound in a recording",
        "recipes": "Technique reference",
    },
    "Reference files": {
        "step-00": "00 · Turn a table sideways",
        "step-01": "01 · Exchange neighbors",
        "step-02": "02 · Factor a contraction",
        "step-03": "03 · Pack a CPU matrix",
        "step-04": "04 · Fuse GPU outputs",
        "step-05": "05 · Exchange fewer messages",
        "step-06": "06 · Integrate rays",
        "step-07": "07 · Smooth sensor readings",
        "step-08": "08 · Decide when to stop",
        "step-09": "09 · Follow a heat pulse",
        "step-10": "10 · Propagate a signal",
        "step-11": "11 · Reuse camera calibration",
        "step-12": "12 · Decode packets",
        "step-13": "13 · Average measurements",
        "step-14": "14 · Price a batch",
        "step-15": "15 · Calibrate sensors",
        "step-16": "16 · Record a heat pulse",
        "step-17": "17 · Find image edges",
        "step-18": "18 · Divide a satellite image",
        "step-19": "19 · Transpose a detector tile",
        "step-20": "20 · Stream image strips",
        "step-21": "21 · Match signal templates",
        "step-22": "22 · Simulate light absorption",
        "step-23": "23 · Measure a thin pipe wall",
        "step-24": "24 · Replay a filter schedule",
        "step-25": "25 · Run on another machine",
        "step-26": "26 · Estimate when to offload",
        "step-27": "27 · Keep data on workers",
        "step-28": "28 · Stream satellite strips",
        "step-29": "29 · Place work on devices",
        "step-30": "30 · Recover a lost batch",
        "step-31": "31 · Sum opposing forces",
        "step-32": "32 · Optimize a camera response",
        "step-33": "33 · Prepare a worker",
        "step-34": "34 · Process color images",
        "step-35": "35 · Distribute a kernel",
        "step-36": "36 · Keep a simulation resident",
        "step-37": "37 · Exchange boundary temperatures",
        "step-38": "38 · Stream a recording from disk",
        "step-39": "39 · Resume a simulation",
        "step-40": "40 · Tune a lab workload",
        "step-41": "41 · Choose GPUs under a deadline",
        "step-42": "42 · Place data",
        "step-43": "43 · Choose a device",
        "step-44": "44 · Partition a dataset",
        "step-45": "45 · Share a link",
        "step-46": "46 · Estimate deadline risk",
        "step-47": "47 · Price a fleet",
        "step-48": "48 · Rehearse a rental",
        "step-49": "49 · Meter a real workload",
    },
    "Explore": {
        "elements": "Elements ↗",
        "graphs": "Three graph views",
        "interactions": "Compare edits",
        "mesh": "Program a mesh",
        "elements-guide": "How elements fit",
        "locals": "Local values & arrays",
        "recurrences": "Loops and recurrences",
        "rays": "Batch a quadrature rule",
        "coordinates": "Follow a point",
        "host": "CPU builds & SIMD",
        "fragments": "Split sums and share inputs",
        "staging": "Overlap copies and compute",
        "preparation": "Reuse a prepared call",
        "symmetry": "Symmetry and permutations",
        "tiles": "Register tiles and packing",
        "explain": "Explain a schedule",
        "host-vectors": "Explicit CPU vectors",
        "studies": "Optimization studies",
        "resources": "Hardware limits",
        "observations": "Compare results",
        "contracts": "Transform contracts",
        "symbolic-groups": "Symbolic group checks",
        "inspect": "Schedule inspector",
        "layers": "Design",
        "compilation": "Compilation and launches",
        "beside": "Side by side",
        "execution": "Execution plans",
        "effects": "Synchronization",
        "hierarchy": "Local copies and messages",
        "progress": "Can both workers finish?",
        "composing": "Composition",
        "invariants": "What can change?",
        "laws": "Order laws",
    },
    "Transform": {
        "array-expressions": "Array expressions",
        "selection": "Select expressions",
        "movement": "Move data",
        "instructions": "Groups and instructions",
        "physical-effects": "Physical addresses",
        "hardware": "Memory spaces and layouts",
        "footprints": "Tile footprints",
        "cooperative": "Cooperative loads",
        "storage-plans": "Storage plans",
        "implementation": "Target implementations",
        "streaming": "Streaming, derived",
    },
    "Evidence & search": {
        "lean-checks": "Lean checks",
        "reuse": "Reuse proof decisions",
        "egraphs": "E-graphs",
        "precompute-search": "Precompute or recompute",
    },
    "Backends": {
        "exchange": "Measure a GPU swap",
        "cuda": "CUDA",
        "adapter": "Simulated accelerator",
        "device-runs": "Device runs",
        "loopy-extensions": "Benchmarks",
        "loopy-main": "Loopy main",
        "loopy-notes": "Compatibility notes",
    },
}


def resolve_link(match):
    url = match[1]
    parts = urlsplit(url)
    if parts.scheme or not parts.path:
        return match[0]
    path = (DOCS / parts.path).resolve()
    if not path.exists():
        raise ValueError(f"missing source for {url}")
    if path.parent == DOCS and path.suffix in (".md", ".html"):
        target = path.with_suffix(".html").name
    else:
        kind = "tree" if path.is_dir() else "blob"
        target = f"{REPO}/{kind}/main/{path.relative_to(ROOT)}"
    return 'href="' + parts._replace(path=target).geturl() + '"'


def catalogue():
    elements = (DOCS / "elements.html").read_text()
    marker = '<script id="data" type="application/json">'
    groups = json.loads(elements.split(marker)[1].split("</script>")[0])
    return {item["name"]: item for group in groups for item in group["items"]}


def program(slug):
    return ROOT / "examples" / "steps" / (slug.replace("-", "_") + ".py")


def render(slug, title):
    if slug == "elements":
        return (
            (DOCS / "elements.html")
            .read_text()
            .replace("<nav>", '<nav><a href="index.html">Documentation</a>', 1)
        )
    source = (DOCS / f"{slug}.md").read_text()
    if slug.startswith("step-"):
        code = program(slug).read_text()
        source += (
            '\n\n<details class="listing" id="listing"><summary>'
            "Read the complete annotated program</summary>\n\n"
            f"```python\n{code.rstrip()}\n```\n\n</details>\n"
        )
    body = markdown.markdown(
        source,
        extensions=["toc", "fenced_code", "tables", "codehilite", "sane_lists"],
        extension_configs={"codehilite": {"guess_lang": False}},
    )
    languages = iter(
        re.findall(r"^```([\w+-]*)[^\n]*\n.*?^``` *$", source, re.M | re.S)
    )

    def toolbar(match):
        language = next(languages, "")
        label = {"sh": "Shell", "bash": "Shell", "c": "C", "python": "Python"}
        return (
            match[0]
            + '<div class="codebar">'
            + escape(label.get(language, language.capitalize() or "Text"))
            + '<button type="button" hidden>Copy</button></div>'
        )

    body = re.sub('<div class="codehilite">', toolbar, body)
    body = re.sub(r'href="([^"]+)"', resolve_link, body)
    if slug.startswith("step-"):
        name = program(slug).name
        application = slug in GROUPS["Applications"]
        run_tip = "with the built-in data" if application else "for the small check"
        tools = (
            '<div class="step-tools">'
            f'<a href="{name}" download>Download {name}</a>'
            '<a href="#listing">Read the full file ↓</a>'
            f"<span>Run <code>python {name}</code> {run_tip}.</span>"
            "</div>"
        )
        body = body.replace("</h1>", "</h1>" + tools, 1)
    if '<div id="trace"></div>' in body:
        data = (DOCS / f"{slug}.json").read_text()
        digest = hashlib.sha256(program(slug).read_bytes()).hexdigest()
        if digest != json.loads(data)["sha256"]:
            raise ValueError(f"{slug} changed, run python -m scripts.walkthroughs")
        safe = data.replace("<", r"\u003c")
        body += f'<script id="visits" type="application/json">{safe}</script>'
        if json.loads(data)["timelines"]:
            body += '<script src="graphs.js"></script>'
        body += '<script src="trace.js"></script>'
    nav = ""
    for group, pages in GROUPS.items():
        if group == "Reference files":
            continue
        nav += f"<strong>{group}</strong>"
        for key, label in pages.items():
            current = ' aria-current="page"' if key == slug else ""
            nav += f'<a href="{key}.html"{current}>{label}</a>'
    embedded = {
        "causality": "cases",
        "graphs": "graph-data",
        "progress": "protocol",
        "step-49": "meter",
        "spectral-study": "observations",
        "plate-study": "observations",
    }
    if slug in embedded:
        source = "meter" if slug == "step-49" else slug
        data = (DOCS / f"{source}.json").read_text().replace("<", r"\u003c")
        body += f'<script type="application/json" id="{embedded[slug]}">{data}</script>'
    if slug in (
        "recipes",
        "step-50",
        "step-51",
        "step-52",
        "step-53",
        "step-54",
        "step-22",
        "step-41",
        "step-49",
        "first",
        "causality",
        "graphs",
        "lab",
        "coordinates",
        "progress",
    ):
        body += f'<script src="{slug}.js"></script>'
    if slug in ("spectral-study", "plate-study"):
        body += '<script src="investigations.js"></script>'
    if slug == "inspect":
        data = (DOCS / "stencil.json").read_text().replace("<", r"\u003c")
        body += f'<script type="application/json" id="demo">{data}</script>'
        # A target extension may record a step outside the operation table.
        operations = [
            op
            for name, item in catalogue().items()
            if item["path"].startswith("schedule.Schedule.")
            for op in (name, *item.get("aliases", ()))
        ]
        names = escape(" ".join(operations))
        body += f'<script src="inspect.js" data-operations="{names}"></script>'
    style = '<link rel="stylesheet" href="trace.css">' if 'id="visits"' in body else ""
    if 'src="graphs.js"' in body and slug != "graphs":
        style += '<link rel="stylesheet" href="graphs.css">'
    if slug == "step-53":
        style += '<link rel="stylesheet" href="step-53.css">'
    if slug in ("causality", "graphs", "lab"):
        style = f'<link rel="stylesheet" href="{slug}.css">'
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · Loopty</title><link rel="stylesheet" href="site.css">{style}</head>
<body><header><a href="index.html">loopty</a><span>docs / main</span>
<a href="elements.html">Elements</a><a href="{REPO}">GitHub ↗</a></header>
<div class="layout"><nav><details open><summary>Contents</summary>{nav}</details></nav>
<main>{body}<footer>
<a href="{REPO}/blob/main/docs/{slug}.md">View page source ↗</a>
</footer></main></div>
<script src="code.js"></script>
<script>if (matchMedia('(max-width: 800px)').matches)
  document.querySelector('nav details').open = false</script>
</body></html>"""


def main():
    SITE.mkdir(exist_ok=True)
    css = HtmlFormatter(style="dracula").get_style_defs(".codehilite")
    (SITE / "site.css").write_text(css + "\n" + (DOCS / "site.css").read_text())
    for name in (
        "inspect.js",
        "code.js",
        "recipes.js",
        "investigations.js",
        *(p.name for p in DOCS.glob("preview-*.svg")),
        "step-53.css",
        "step-50.js",
        "step-51.js",
        "step-52.js",
        "step-53.js",
        "step-54.js",
        "step-22.js",
        "step-41.js",
        "step-49.js",
        "first.js",
        "coordinates.js",
        "progress.js",
        "trace.js",
        "trace.css",
        "causality.js",
        "causality.css",
        "graphs.js",
        "graphs.css",
        "lab.js",
        "lab.css",
    ):
        (SITE / name).write_bytes((DOCS / name).read_bytes())
    pages = {
        f"{slug}.html": render(slug, label)
        for group in GROUPS.values()
        for slug, label in group.items()
    }
    programs = {}
    for page in pages:
        if page.startswith("step-"):
            path = program(Path(page).stem)
            programs[path.name] = path.read_bytes()
            (SITE / path.name).write_bytes(programs[path.name])
    available = {p.name for p in (ROOT / "examples/steps").glob("step_*.py")}
    if available != programs.keys():
        raise ValueError(f"Missing walkthroughs: {available ^ programs.keys()}")
    cards = catalogue()
    for name, page in pages.items():
        for href in re.findall(r'<a [^>]*?href="([^"]+)"', page):
            link = urlsplit(href)
            if link.scheme or link.path in programs:
                continue
            target = pages[link.path or name]
            if link.path == "elements.html" and link.fragment in cards:
                continue
            if link.fragment and f'id="{link.fragment}"' not in target:
                raise ValueError(f"{name}: missing anchor {href}")
        (SITE / name).write_text(page)
    print(f"Built {len(pages)} pages in {SITE}")


if __name__ == "__main__":
    main()
