# Research cases

A useful starting point is a claim that could fail. Which optimization
still helps when the inputs change, a stronger competitor enters the
comparison, or the required output changes?

## Two investigations

<div class="projects">
<a href="plate-study.md"><img src="preview-52.svg" alt=""><small>Numerical methods · stopping criteria</small><b>Can we skip checks and still recover the exact crossing?</b><span>Compare checkpoint replay with local histories. See how a single rounding error can break an argument about heat flow.</span><strong>Investigate the first cool tick →</strong></a>
<a href="spectral-study.md"><img src="preview-53.svg" alt=""><small>Scientific computing · output requirements</small><b>How much of a spectrum do we need?</b><span>Change the calibration from an ideal grid to published water measurements. Compare full maps and threshold decisions separately.</span><strong>Investigate the spectral scan →</strong></a>
</div>

These are reproducible computing experiments. Their results concern
the stated mathematical models and devices. A claim about a physical
production line, material or instrument requires independent validation
in that setting.

## When does a project warrant a research case?

A new feature can join an existing [application](showcases.md) with
a small example and a regression test. A research case needs a question
whose answer would matter to practitioners even if they use another
compiler. Before proposing one, identify the field, the strongest relevant
published work, and what the experiment might establish beyond it.

1. **State the decision and the contract.** Specify the input population,
   required output, acceptable error, budget and smallest useful effect.
   Decide in advance what counts as a loss.
2. **Challenge the method.** Use competitive domain implementations and a
   simple alternative that changes the algorithm. Compare identical work.
   Keep setup, transfers, synchronization, failures and verification visible.
3. **Try to break the result.** Include independent checks, adversarial
   cases, one change at a time, and data held back from tuning. Distinguish
   repeated calls from independent experimental units. Report uncertainty.
4. **Explain the mechanism.** Show why a result holds, which invariants
   the implementation relies on and where the reasoning stops. Publish
   counterexamples and losing cases.
5. **Make the evidence reusable.** Provide the full program, data provenance,
   reference, raw samples, analysis, environment and reproduction commands.
   The [SC reproducibility guidance](https://sc26.supercomputing.org/program/papers/ad-ae-appendices/)
   is a useful checklist for a computing artifact.

Novelty, external validity and peer review require separate judgments.
A successful reproduction on another machine is useful evidence about
portability. It cannot establish priority over prior work.
