# Steps

See the [index](../../docs/steps.md) for the programs and their inputs.
Run a file from the checkout with `python examples/steps/step_1.py` or
download it from its page. Each program includes a small input for the
default run. Hardware-specific measurements require the options and
dependencies described in that step.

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
