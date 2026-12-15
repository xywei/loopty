---
name: loopty-cluster
description: Plan and validate a Loopty workload across local, SSH or proposed rented workers. Use when choosing hardware, dividing data, tuning placement under time or memory limits, or comparing offline GPU rental estimates.
---

# Plan a workload

Run the examples from a development checkout. Follow workspace compute
instructions before contacting workers or measuring performance.

1. Record shapes, layouts, legal numerical changes, input location,
   eligible machines, deadlines, measurement and spend limits. Start with
   a verified local reference and a held-out input. Separate warm and cold
   timings. Keep the reference eligible even if every worker is available.
2. Identify independent outputs. For dense row-wise kernels try
   [evaluate](../../../examples/steps/step_35.py). Check the uneven last
   partition. For repeated neighbor reads, derive the
   [boundary exchange](../../../examples/steps/step_37.py) and check every
   iteration against a small reference. Respect rejected transformations.
3. Reduce traffic with [resident operations](../../../examples/steps/step_36.py).
   Count input, output, scratch, concurrent slots and protocol copies when
   choosing [chunks](../../../examples/steps/step_38.py). Reserve headroom.
   Test [recovery](../../../examples/steps/step_39.py) for restartable jobs.
4. Use authorized SSH aliases only. Preview `python examples/steps/step_33.py
   --host lab --include examples/steps/step_40.py` offline. Review trusted
   scripts and destination. Use `--apply` only for authorized installations,
   then `--check`. Match revisions and compile on each target.
5. Adapt [Step 40](../../../examples/steps/step_40.py) to the kernel.
   Compare schedules and slice sizes per machine. Include idle choices,
   startup, copies and synchronization. Validate the combined assignment
   with alternating wall-clock trials on fresh data. Save the raw samples,
   proof assumptions and choice. Redact infrastructure identifiers.
   Recalibrate when the hardware, load, network or shapes change.
6. For rentals use [Step 41](../../../examples/steps/step_41.py) offline.
   Export offers and replace assumptions with dated quotes and measured
   concurrent rates. Check quota, per-device memory, storage, bandwidth,
   billing increments, retry cost and deadline reserve. Compare against the
   original machine at the same deadline. Report infeasibility explicitly.
   A plan grants no permission to rent or upload. Require explicit approval
   of provider, data movement, spend cap and teardown policy before execution.

Report measured results separately from estimates. Keep search policy
in the experiment. Feed promising schedules back to the
[evolution workflow](../loopty-evolution/SKILL.md).

## Rehearse a paid job on authorized hardware

- Use [Step 43](../../../examples/steps/step_43.py) for explicit device
  selection. Verify backend, precision, memory and driver on the destination.
  [Step 44](../../../examples/steps/step_44.py) can split a trailing sum
  only when the numerical contract allows a change in grouping.
- Account for [moving existing data](../../../examples/steps/step_42.py)
  and [competing transfers](../../../examples/steps/step_45.py). Use
  [whole-run samples](../../../examples/steps/step_46.py) for deadline risk.
  Keep cold setup and warm execution separate.
- Normalize independent alternatives with [Step 48](../../../examples/steps/step_48.py).
  Check shared quota, capacity, validity and budget for simultaneous
  reservations with [Step 47](../../../examples/steps/step_47.py).
- Follow [Step 49](../../../examples/steps/step_49.py) to measure a baseline,
  rewrite, device change and joint candidate. Use comparable dated hourly
  quotes. Count host costs once. Meter each reservation including idle
  periods and any billing minimum. Report the cost of exploration separately
  from replay. Record uncertainty when borrowing another machine’s rate.

## Measure and replay a placement decision

Use the [dispatch project](../../../examples/steps/step_50.py) as a
standalone template. Supply a private offer per reservation with the
observed rate, usable memory, units, quota and expiry. With
`Market.reserve`, bracket setup, use and cleanup. Charge failed attempts.
Simulate an interruption at a completed block boundary and verify the
replayed result against the uninterrupted computation. Reprice the
receipts at the same minimum and deadline, including idle time.
Check both [resident and host-to-host](../../../examples/steps/step_53.py)
paths before attributing savings to the kernel.
