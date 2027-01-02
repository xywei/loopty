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

if __package__:
    from . import step_source
else:
    import step_source

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SITE = ROOT / "_site"
REPO = "https://github.com/xywei/loopty"
GROUPS = {
    "Start": {
        "index": "Pythonic HPC",
        "quickstart": "Quickstart",
        "setup": "Installation",
        "first": "Your first computation",
        "causality": "Try parallel execution",
        "lab": "Memory & arithmetic lab",
        "for-gpu-experts": "For GPU experts",
        "gpu": "CUDA & OpenCL reference",
        "coming-from": "From Loopy & Triton",
        "loopy": "Loopty ❤️ Loopy",
        "migrate": "Verified migration",
        "idioms": "Canonical recipes",
        "cheatsheet": "Cheat sheet",
        "zen": "The Zen of Loopty",
        "glossary": "Illustrated glossary",
    },
    "Steps": {
        "steps": "All steps",
        "step-1": "1. Warehouse staffing",
        "step-2": "2. Scratch detection",
        "step-3": "3. Plate cooling",
        "step-4": "4. Optical transmission",
        "step-5": "5. Audio matching",
        "step-6": "6. Separable GPU transforms",
        "step-7": "7. Transformer classifier in Wasm",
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
        "pipelines-and-quantization": "Pipelines & quantization",
        "split-complex": "Complex kernels in real arithmetic",
        "quantize-storage": "Inputs in 16 or 8 bits",
    },
    "Backends": {
        "aot": "AOT libraries & peer backends",
        "exchange": "Measure a GPU swap",
        "cuda": "CUDA",
        "wasm": "WebAssembly & SIMD128",
        "adapter": "Simulated accelerator",
        "device-runs": "Device runs",
        "loopy-extensions": "Benchmarks",
        "loopy-main": "Loopy main",
        "loopy-notes": "Compatibility notes",
        "lir-and-loopy-outlining": "LIR & Loopy outlining",
    },
    "Methods": {
        "methods": "Numerical methods catalogue",
        "derive": "Mathematical derivations",
        "streaming": "Streaming, derived",
    },
    "Explore": {
        "elements": "Elements ↗",
        "graphs": "Three graph views",
        "interactions": "Compare edits",
        "mesh": "Program a mesh",
        "elements-guide": "How elements fit",
        "locals": "Local values & arrays",
        "typing": "Local arrays & static typing",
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
        "compiler-faults": "Faulty compilers",
        "studies": "Optimization studies",
        "resources": "Hardware limits",
        "observations": "Compare results",
        "roofline": "Roofline, profiler & contracts",
        "compiler-hints": "Compiler hints & quirks",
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
    "Evidence & search": {
        "trust": "What you can rely on",
        "verification-and-numerics": "Soundness, precision & numerics",
        "verdict": "The verdict of a build",
        "teeth": "Can your claim fail?",
        "lean-checks": "Lean checks",
        "lean-meaning": "The Lean checker",
        "right-values": "The right value",
        "tolerance": "How close is close enough",
        "plan-models": "Models of shared memory",
        "reuse": "Reuse proof decisions",
        "egraphs": "E-graphs",
        "precompute-search": "Precompute or recompute",
    },
}


STEP_SCRIPTS = {p.stem for p in DOCS.glob("step-*.js")}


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
    block = lesson_blocks = 0
    if slug.startswith("step-"):
        lesson_blocks = len(step_source.blocks(source))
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
        nonlocal block
        language = next(languages, "")
        label = {"sh": "Shell", "bash": "Shell", "c": "C", "python": "Python"}
        caption = escape(label.get(language, language.capitalize() or "Text"))
        extra = ""
        if language == "python" and block < lesson_blocks:
            block += 1
            caption = f"Python · {block}/{lesson_blocks}"
            extra = (
                '<button type="button" class="through" hidden>'
                'Copy through here</button>'
            )
        return (
            match[0]
            + '<div class="codebar">'
            + caption
            + extra
            + '<button type="button" hidden>Copy</button></div>'
        )

    body = re.sub('<div class="codehilite">', toolbar, body)
    if block != lesson_blocks:
        raise ValueError(f"{slug} rendered {block} of {lesson_blocks} Python blocks")
    body = re.sub(r'href="([^"]+)"', resolve_link, body)
    if slug.startswith("step-"):
        name = program(slug).name
        solver = name.replace("step_", "solver_")
        sections = "".join(
            f'<a href="#{anchor}">{heading}</a>'
            for anchor, heading in re.findall(r'<h2 id="([^"]+)">(.+?)</h2>', body)
        )
        tools = (
            '<div class="step-tools">'
            f'<a href="{solver}" download>Download {solver}</a>'
            f'<a href="{name}" download>Full example · {name}</a>'
            '<a href="#listing">View source</a>'
            f"<span>Build <code>{solver}</code> by appending the numbered Python "
            "blocks in order. The full example adds command-line options.</span>"
            f"<details><summary>In this step</summary>{sections}</details>"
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
        nav += f"<strong>{group}</strong>"
        for key, label in pages.items():
            current = ' aria-current="page"' if key == slug else ""
            nav += f'<a href="{key}.html"{current}>{label}</a>'
    embedded = {
        "causality": "cases",
        "graphs": "graph-data",
        "progress": "protocol",
        "spectral-study": "observations",
        "plate-study": "observations",
    }
    if slug in embedded:
        data = (DOCS / f"{slug}.json").read_text().replace("<", r"\u003c")
        body += f'<script type="application/json" id="{embedded[slug]}">{data}</script>'
    if slug in (
        *STEP_SCRIPTS,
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
    if slug == "step-4":
        style += '<link rel="stylesheet" href="step-4.css">'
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
        "investigations.js",
        *(p.name for p in DOCS.glob("preview-*.svg")),
        "step-4.css",
        *(f"{slug}.js" for slug in STEP_SCRIPTS),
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
    # These derivations are linked from their respective steps.
    for slug, title in (
        ("plate-study", "Finding the first threshold crossing"),
        ("spectral-study", "Transmission and threshold decisions"),
    ):
        pages[f"{slug}.html"] = render(slug, title)
    programs = {}
    for page in pages:
        if page.startswith("step-"):
            path = program(Path(page).stem)
            programs[path.name] = path.read_bytes()
            (SITE / path.name).write_bytes(programs[path.name])
    available = {p.name for p in (ROOT / "examples/steps").glob("step_*.py")}
    if available != programs.keys():
        raise ValueError(f"Missing walkthroughs: {available ^ programs.keys()}")
    for name in available:
        page = DOCS / name.replace("_", "-").replace(".py", ".md")
        solver = name.replace("step_", "solver_")
        code = step_source.solver(page)
        compile(code, solver, "exec")
        programs[solver] = code.encode()
        (SITE / solver).write_bytes(programs[solver])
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
    # Keep old bookmarks usable without reusing a number for unrelated material.
    redirects = dict.fromkeys(("showcases", "recipes", "research"), "steps")
    for n in range(55):
        target = {0: "first", 1: "step-6", 2: "step-6", 4: "step-6"}.get(n, "steps")
        redirects[f"step-{n:02}"] = f"step-{n - 49}" if n >= 50 else target
    for old, new in redirects.items():
        if f"{old}.html" in pages:
            continue
        (SITE / f"{old}.html").write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            f'<meta http-equiv="refresh" content="0;url={new}.html">'
            f'<title>Loopty</title><a href="{new}.html">Continue to Loopty</a></html>'
        )
    print(f"Built {len(pages)} pages in {SITE}")


if __name__ == "__main__":
    main()
