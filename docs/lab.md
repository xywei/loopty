# What changes when loops move?

A different visit order can change how often a program fetches data. When a loop adds numbers together, it can even change the answer. Try both experiments in your browser.

## Keep a tile in cache

In [Move six numbers](first.md), every copy went from row `i`, column `j` to row `j`, column `i`. Repeat the transpose on a larger square. A **cache** holds recently used data. Each trip to memory brings in a **line** of eight neighboring numbers. Can the next copy use any of them?

<div class="lab" id="locality" hidden>
<div class="controls">
<label>Matrix side<select id="side"><option>32</option><option>64</option><option selected>128</option></select></label>
<label>Tile side<select id="tile"></select></label>
<label>Cache size<select id="capacity"><option>1 KiB</option><option>2 KiB</option><option selected>4 KiB</option><option>8 KiB</option><option>16 KiB</option><option>32 KiB</option><option>64 KiB</option></select></label>
<button id="reset-cache">Reset</button>
</div>
<div class="totals" aria-live="polite">
<strong>Memory traffic for the full transpose</strong>
<div class="bar"><span>Whole rows</span><span class="track"><span id="whole-bar"></span></span><output id="whole"></output></div>
<div class="bar"><span id="tile-label"></span><span class="track"><span id="tiled-bar"></span></span><output id="tiled"></output></div>
<p id="savings"></p>
</div>
<div class="trace">
<div><strong>Read A</strong><canvas id="read-grid" width="480" height="480" aria-hidden="true"></canvas><span id="read-info"></span></div>
<div><strong>Write B</strong><canvas id="write-grid" width="480" height="480" aria-hidden="true"></canvas><span id="write-info"></span></div>
</div>
<div class="key"><span>In cache</span><span>Line just used</span><span>Current cell</span><span>Tile boundary</span></div>
<label for="copy-number">Copy <output id="copy-label"></output></label>
<input id="copy-number" type="range" min="1" value="13">
<div class="controls"><button id="prev-copy">Previous</button><button id="next-copy">Next copy</button><button id="next-tile">Next tile</button></div>
<p id="access" class="note" aria-live="polite"></p>
<details><summary>Count the line transfers</summary><div id="counts"></div></details>
</div>

The diagrams follow the current copy through a 16 × 16 window of each matrix. In both matrices, neighbors in a row sit next to each other in memory. Step forward once. The read moves one cell right while the write moves one row down. A **hit** means the line was already in cache when that access began.

Try a tile as wide as the matrix. The program now copies complete input rows. It touches a long column of output lines before returning to any of them. Switch to 8 × 8 tiles. After eight copies, the program comes back to a nearby output cell. Increase the cache until both orders transfer the same number of bytes.

### What the simulator counts

The loop order is tile row, tile column, row within the tile, then column within the tile. Each tile side divides the matrix side exactly. Each copy reads one binary64 value from A and writes one to B. The arrays are disjoint, row-major and aligned to 64 bytes.

Both arrays share one initially empty cache. Any line can go in any slot. A miss fetches 64 bytes even for a write. A full cache evicts the line used least recently. Modified lines cost another 64 bytes when evicted or flushed at the end. The bars include that final flush. The diagrams show the cache just after each copy, before flushing.

This model ignores prefetching, other cache levels, parallelism and instruction cost. A smaller byte count suggests a schedule worth measuring. It does not predict elapsed time.

### Run the same order in Loopty

At the starting settings the tiled order transfers 384 KiB. Each 128 × 128 matrix occupies 128 KiB. Reading A once, loading each line of B once and writing B back once accounts for all three transfers of 128 KiB.

Append this to the [transpose definition](first.md#read-the-python) to check both orders on the same input.

```python
a = np.arange(128 * 128, dtype=np.float64).reshape(128, 128)
rows = Schedule(transpose)
tiles = rows.tile(transpose.i, transpose.j, 8, 8)

for schedule in (rows, tiles):
    b = np.full_like(a, np.nan)
    schedule.compiled()(a=a, b=b)
    np.testing.assert_array_equal(b, a.T)
```

## Change the order of a sum

Now add four numbers, `L, s, s, −L`. In exact arithmetic the large terms cancel, leaving `2s`. Each floating-point addition rounds its own result before the next operation can use it. Try increasing the exponent one step at a time.

<div class="lab" id="rounding" hidden>
<div class="controls">
<label>Exponent of L<input id="power" type="range" min="48" max="60" value="53"></label>
<label>Small term s<select id="small"><option>1</option><option>2</option><option>3</option><option>5</option></select></label>
<button id="reset-sum">Reset</button>
</div>
<p id="terms" aria-live="polite"></p>
<div id="orders" role="group" aria-label="Summation order"></div>
<p id="formula"></p>
<ol id="additions"></ol>
<p id="residual" class="note" aria-live="polite"></p>
</div>

Select each order to inspect its three additions. At the starting values, **left to right** gives 0, **adjacent pairs** gives 1, and **cancel first** gives 2. The first two keep the inputs in the same sequence and change the parentheses. The third also rearranges the inputs.

### Why does one disappear?

At `L = 2⁵³`, the next larger representable binary64 number is `L + 2`. The exact value `L + 1` lies halfway between them. Rounding to nearest with ties to even picks `L`. Immediately below `L`, the spacing is still one, so `1 − L` is exactly representable. This difference explains the result for adjacent pairs.

The lab uses JavaScript binary64 addition and compares each step with an exact integer addition using `BigInt`. The local error is the rounded result minus the exact sum of that step’s two incoming values. All chosen inputs are exactly representable. Other inputs can favor a different order.

A reduction combines many values into one. Splitting that work among workers often changes the addition tree. Decide what numerical changes your application permits before comparing execution times. [Inspect a transformation](inspect.md) or [explore the compilation steps](compilation.md).
