# Step 21 · Match signal templates

[All walkthroughs](showcases.md) · [Previous · Stream image strips](step-20.md) · [Next · Simulate light absorption](step-22.md)

A detector records several signals. Compare each one with a collection
of reference patterns. Multiply corresponding samples and add the
products. A large positive score means strong agreement in sign and
amplitude. For example `[2, 1, -1, 0]` and `[1, 3, -2, 1]` score
`2 + 3 + 2 + 0 = 7`.

Run `python step_21.py` to check the Python formula and a CPU simulation
of the distribution of work. Use `python step_21.py --source 32` to see
the generated CUDA. Neither command needs a GPU.

## Share the arithmetic

A score is a dot product. A rectangle of scores is a matrix product
using the signal rows and the transposed template rows. A GPU tensor
instruction can update an entire rectangle at once.

```text
           8 templates
        ┌───────────────┐
      8 │ 64 scores     │  Add four sample products to
signals │ per tile      │  each score in one instruction.
        └───────────────┘
```

A warp is a team of 32 threads. Each thread, or lane, contributes
one signal sample and one template sample. It holds two accumulated
scores. The instruction exchanges the inputs within the warp.

```python
from examples.steps.step_21 import layout

warp, left, right = layout(n=16, parts=2)
print(left.at(6, 0, 0, 0))       # signal 1, sample 2
print(right.at(6, 0, 0, 0))      # template 1, sample 2
print(warp.output.at(6, 0, 0, 0))  # score (1, 4)
print(warp.output.at(6, 1, 0, 0))  # score (1, 5)
```

Four lanes supply a row. Dividing lane 6 by four gives row 1
and remainder 2. The same remainder gives output columns 4 and 5.
`fragment` checks that every cell has exactly one owner. This check
cannot tell whether a user-supplied instruction expects that mapping.

## Split a long recording

For 16 samples, two warps can each process eight. Warp zero computes
samples 0 through 7 in two chunks of four. Warp one computes 8 through
15. `split_sum` checks that the two parts cover every term once.
Grouping the sum this way can change rounding, so the schedule records
permission to regroup.

<div id="trace"></div>

Choose **Two partial sums**. Both warps publish their contributions
before warp zero reads and adds them. The handoff check covers the
shared slots and barrier. With `parts=1` the kernel omits both.

## Supply the target instruction

`WarpSum.emit_registers` derives per-lane indices from the fragment
maps. Two callbacks turn relative coordinates into load expressions.
The example's `mma` function receives the accumulator and input register
names, then emits the FP64 `m8n8k4` instruction. Its arithmetic and
its operand conventions remain the target author's responsibility.

With CuPy and a GPU supporting the FP64 tensor instruction, compare
resident arrays with CuPy's matrix multiply.

```sh
python step_21.py --gpu 8 16 32 64 128 256 --parts 1
python step_21.py --gpu 8 16 32 64 128 256 --parts 2
```

The file checks both paths against NumPy on bounded inputs before
timing. Each result is the median of 31 CUDA event measurements of
20 calls, divided by 20. The order alternates between rounds.
Compilation and initial data transfer are excluded. The ratio divides
the CuPy time by the generated kernel time. A value above one favors
the generated kernel. Try [Step 02](step-02.md) to see how larger
instruction tiles reuse inputs across multiple dot products.
