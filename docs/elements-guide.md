# How the elements fit together

Start with a table of numbers. A **space** tells us which positions exist.
A **value** associates a number with each position. A **computation**
specifies how to obtain new values. A **transformation** can change how
we calculate them.

In [Elements](elements.html), choose a view to narrow the question,
a role to find a kind of tool, or a layer to find where it is implemented.
A card gets one primary role. The same object can participate in several
views. For instance a storage plan changes execution and also creates
obligations for a derivation.

| Role | Question | Try it |
| --- | --- | --- |
| Space | Which positions are allowed? | [Fin](elements.html#Fin) |
| Value | What do I store there? | [Arr](elements.html#Arr) |
| Computation | How do I combine these numbers? | [reduce_sum](elements.html#reduce_sum) |
| Relation | Which points belong together? | [correspondence](elements.html#correspondence) |
| Effect | Who reads, writes or waits? | [Event](elements.html#Event) |
| Resource | What is available? | [Resource](elements.html#Resource) |
| Transformation | Which change do I want? | [split](elements.html#split) |
| Implementation | How will the target do it? | [Instruction](elements.html#Instruction) |
| Observation | Which difference matters? | [compare_order](elements.html#compare_order) |
| Evidence | What supports the claim? | [dependencies](elements.html#dependencies) |

## Read a composition

Consider [register_tile](elements.html#register_tile). Follow **Building blocks**
to inspect its ingredients. The arrows here mean “uses the idea of.”
The actual schedule history records which checks ran.

```text
register_tile ─┬── tile ─┬── split rows
               │         ├── split columns
               │         └── interchange loops
               └── tag both inner loops
```

`tile` checks the combined change in one cast. An explicit sequence of
two splits and an interchange also has intermediate states to validate.
Two routes can reach the same coordinates and have different evidence.
Try [comparing edits](interactions.md) and [following one cell](coordinates.md).

## Choose a tool

- **Selecting work.** A handle refers to an existing loop or expression.
  `at` binds an edit to the handle. `part` selects a value that a storage
  plan can use. Neither selection allocates storage.
- **Changing order.** `interchange` and its Loopy spelling `prioritize`
  share one operation. `compare_order` observes serial order.
  `compare_orders` tries two execution plan edits in both directions.
  `compare_transforms` does that for schedules under chosen observations.
- **Allocating storage.** A [kernel-local array](locals.md) describes
  a value's lifetime. A [storage plan](storage-plans.md) chooses how to
  realize it. A [physical view](physical-effects.md) maps its cells to
  an allocation.
- **Writing an extension.** Keep a reusable recipe in ordinary Python.
  Use [topology and lowering](mesh.md) for target-specific choices and
  [observation contracts](interactions.md) to check a recipe's endpoints.

## Learn by changing one thing

[Move six numbers](first.md) → [change their coordinates](coordinates.md)
→ [check a dependency](causality.md) → [test rounding](lab.md)
→ [inspect a refused schedule](inspect.md) → [read CPU compiler remarks](host.md)
→ [build a mesh simulator](mesh.md).
