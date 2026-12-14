# Where did this iteration go?

A cell in row 4, column 2 of a table has two coordinates. Divide each column into blocks of four. The same cell is in block 1, position 0, column 2. A **correspondence** records the links between the old and new addresses of each iteration.

## Try a split

Choose any cell in either table. Each label gives its original row and column, counting from zero. Colours alternate between blocks. Read the right table across each row, then downward. Switch the two inner loops to see how a different visit order reaches the same cells.

<div id="points" hidden>
<label>Rows per block <select><option>2</option><option>3</option><option selected>4</option><option>5</option></select></label>
<label><input type="checkbox" checked> Visit columns before positions</label>
<div class="arrays">
<div><b>Original</b><div class="coordinates" id="original"></div></div>
<div><b>After splitting</b><div class="coordinates" id="blocked"></div></div>
</div>
<output aria-live="polite"></output>
</div>

A dash marks a position beyond the original table. The traversal skips it. Try five rows per block and watch what happens to the gaps.

## Follow one point through two changes

Read coordinates in loop order, from the outermost loop inward. The second change moves the column loop between the block and position loops.

| Schedule | Coordinates | Point |
| --- | --- | --- |
| Original | row, column | (4, 2) |
| Split rows | block, position, column | (1, 0, 2) |
| Interchange | block, column, position | (1, 2, 0) |

Run this from a [development checkout](setup.md).

```python
from examples.reshape_layouts import transpose as k
from loopty import Schedule
from loopty.stdlib.coordinates import correspondence

a = Schedule(k)
b = a.split(k.i, 4)
c = b.interchange(k.i.outer, k.j, k.i.inner)
route = correspondence(a, b).then(correspondence(b, c))

assert route.image(4, 2, n=5, m=3) == ((1, 2, 0),)
assert route.inverse().image(1, 2, 0, n=5, m=3) == ((4, 2),)
assert route.inverse().image(1, 2, 1, n=5, m=3) == ()
assert route.bijective
assert route.relation.is_equal(correspondence(a, c).relation)
```

The last block has only one row. Asking about position 1 returns an empty tuple because there is no row 5. The point queries use concrete sizes. The bijection and equality checks use isl over the full symbolic domain.

Use two schedules derived from the same source term with the same original domain. For several statements, pass a writer such as `of=k.b` or one of its writes, `of=k.b.writes[0]`. The same query works for [affine coordinate maps](invariants.md) and includes parallel loop coordinates.

## What if one point becomes two?

Imagine computing a temporary twice at index 0, keeping one copy at index 1 and omitting index 2. You can describe this candidate directly with integer sets. Declare both full sets so a missing point stays visible.

```python
import islpy as isl
from loopty.stdlib.coordinates import Correspondence

copies = Correspondence(
    isl.Set("{[i]: 0 <= i < 3}"),
    isl.Set("{[i, c]: 0 <= i < 2 and 0 <= c < 2}"),
    isl.Map("{[0] -> [0, 0]; [0] -> [0, 1]; [1] -> [1, 0]}"),
)
assert copies.image(0) == ((0, 0), (0, 1))
assert copies.branching.is_equal(isl.Set("{[0]}"))
assert copies.unmatched.is_equal(isl.Set("{[2]}"))
assert copies.inverse().unmatched.is_equal(isl.Set("{[1, 1]}"))
assert not copies.bijective
```

`then` joins links at matching intermediate points and requires equal sets and axis names. For hand-written relations, the caller supplies the meaning of those coordinates. Reversing a relation retains every preimage.

## What does this establish?

The schedule query matches points through original statement identity in Loopty’s represented domain. A data-dependent guard can still skip a point at runtime. A one-to-one correspondence can also change execution order. Check [serial order](laws.md), [numerical results](observations.md) and [physical storage](physical-effects.md) separately. A hand-written correspondence alone gives no evidence that recomputation is safe.
