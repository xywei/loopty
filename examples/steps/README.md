# Writing an application walkthrough

Start with a reader who has data and a decision to make. Define the artifact
they will take away, such as a label track, an inspection mask or a list of
shifts that need help. Give the reader something to change before showing
the implementation. Explain a surprising result or a failure they might
encounter on real data.

Prefer extending an existing project when adding an operation. Give a new
project its own page when it solves a distinct problem. Keep narrow syntax
examples in reference pages or tests. File numbers are permanent download
identifiers. Navigation uses the problem name.

- Include a single annotated Python file. Default to a small reproducible
  dataset. Provide an input format, output example and a command using
  the reader's files. Keep optional hardware explicit.
- Start with the equation. Explain why the naive approach breaks down,
  what each schedule changes, and which dependencies and numerical
  properties survive. Check a reference and an awkward boundary.
- Provide a browser experiment tied to the example. Make its default
  answer verifiable. Give readers a path from browser to Python.
- For performance results include raw measurements, setup, data location,
  timing boundaries, hardware class and losing cases. Separate modeled
  prices from actual times. Never include private infrastructure details.
- Add the project to `docs/showcases.md` and the Applications group in
  `scripts/build_docs.py`. Include a runnable Python snippet and trace.
  Regenerate with `python -m scripts.walkthroughs` and test the standalone
  download, the docs snippets, and the exported data.

## Research standard

Reserve a new Step for a question that could support a serious paper in
the relevant field. Explain the potential contribution independently of
the Loopty API. Follow the [research case criteria](../../docs/research.md).
Keep teaching fixtures in the reference and useful workflows in application
labs until their claims and evidence justify a research treatment. Never
promote by feature count, a single speedup, or an attractive demo alone.
