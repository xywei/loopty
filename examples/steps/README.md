# Steps

See the [index](../../docs/steps.md) for the programs and their inputs.
Run a file from the checkout with `python examples/steps/step_1.py` or
download it from its page. Each program includes a small input for the
default run. Hardware-specific measurements require the options and
dependencies described in that step.

## Writing the walkthrough

Begin with a blank file. Every fenced Python block in the article is
appended to `solver_N.py` in order. Give the reader a small input, show
the expected result, explain each edit to the schedule and check the
result after it changes. The solver must run outside the checkout with
the installed packages and a CPU. Keep timing and device-specific runs
in the full `step_N.py` file.

To show a function from the full example, add a line such as
`<!-- include: multiply -->` followed by a blank line. Run
`python -m scripts.step_source` to fill in or refresh the fenced code.
Keep the generated block in Markdown so the GitHub view includes it.
The tests compare it to the function and run the assembled solver.

## Contributing

Extend an existing step when a change helps solve the same problem.
Use tests or reference documentation for isolated operations. A new step
should address a distinct question with a meaningful comparison and a
result a practitioner can use.

- Provide one annotated file with a working default, a way to supply
  other inputs, and an example of how to interpret the output.
- State the equation, dependencies and numerical assumptions. Describe
  each schedule change in terms of the work, storage or communication
  it changes. Check a reference result and a difficult boundary case.
- Compare against a competitive implementation under the same conditions.
  Explain how the method was selected, include counterexamples, and test
  on separate data. Preserve raw measurements, hardware details, timing
  boundaries, setup costs and losses. Label simulated costs explicitly.
- Add a browser example and a runnable Python excerpt to the page.
  Register the step in `docs/steps.md` and `scripts/build_docs.py`.
  Regenerate traces with `python -m scripts.walkthroughs` and run
  `pytest tests/test_showcases.py`.
