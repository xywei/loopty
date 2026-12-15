# Step 5. Locating repeated sounds in a recording

A bottle capper emits a short chirp on each cycle. To check the machine's
cycle log, use a clean recording of one chirp as a *template*. Search
the longer recording for similar waveforms and export their times as
labels for review.

The three-second recording below contains three chirps at different
volumes. The graph shows the match score at each possible start time.
Raising the cutoff removes the quietest chirp first. Lowering it too
far admits matches to background noise.

<div class="application" id="listen"></div>

## Generate a label track

With [Loopty and a C compiler](setup.md) installed, generate a test
recording and its template in a new directory named `trial`. The second
command repeats the search with a higher cutoff.

```bash
python step_5.py --demo trial --labels cycles.txt
python step_5.py --recording trial/line.wav --template trial/click.wav --threshold .9
```

The default cutoff of 0.8 detects all three chirps. At 0.9 the middle
chirp falls below the cutoff because noise accounts for a larger share
of its waveform. The browser and Python examples generate different
noise sequences. The table gives the Python results.

| Start | Match score | What to check |
| --- | ---: | --- |
| 0.300 s | 0.983 | Strong first chirp |
| 1.02125 s | 0.826 | Quiet chirp across a block boundary |
| 2.320 s | 0.960 | Third chirp after a longer pause |

Open the recording in Audacity and import `cycles.txt` as a label track.
Each line gives start time, end time, template number and score. Listen
to the intervals and compare them with the cycle log.

To process the exact recording from the browser, download both WAV
files and use the command below. The same command accepts your own
**mono 16-bit PCM WAV** files at matching sample rates.

```bash
python step_5.py --recording line.wav --template click.wav --labels matches.txt
```

For multiple sounds, repeat `--template` with clips of the same length.
Template numbers follow command order. Set `--gap-ms` below the shortest
expected interval between real events. The program processes candidates
in descending score order. Each accepted match suppresses nearby matches
within that gap, including matches to other templates.

## Normalize the match score

At each start position, take a window the length of the template.
Subtract the mean of each waveform and divide it by its Euclidean
length. The sum of products of corresponding samples is the **normalized
cross-correlation**. Identical shapes score 1 and inverted shapes score
−1. Multiplying a waveform by a positive constant preserves the score.
Adding background noise can change it. The program assigns zero to a
flat window and rejects flat templates.

The following call from a checkout checks the scores against an
independent calculation and returns the times of the accepted matches.

```python
from examples.steps.step_5 import demo, scan, peaks

rate, recording, templates = demo()
scores = scan(recording, templates, block=8192, verify=True)
print([(start / rate, score) for start, _, score in peaks(scores, .8, rate // 10)])
```

## Preserve matches across block boundaries

The quiet event begins at sample 8,170 and ends just before 8,410.
If we cut the recording at 8,192 and search each half in isolation,
neither half has the full sound.

```text
                        8192
first block of starts   ─┤
needed samples       ├───┼─────────────┤
                   8170              8410
second block of starts   ├─────────────────
```

Instead, partition the **start positions**. For starts in `[a,b)` and
a clip of length `k`, read the audio in `[a,b+k−1)`. The last start reads
through `b+k−2`. Every candidate belongs to exactly one block, though
neighboring blocks share input samples.

Within each block, `tile(correlate.i, correlate.j, 32, 4)` groups up to
32 start positions and four templates. Nearby starts reuse much of
the same audio. In the trace, start index 32 and template index 4 occupy
the first position of the last tile on each axis. Each dot product
still accumulates samples in their original order.

<div id="trace"></div>

## Avoid centering every window

A centered template `c` sums to zero in real arithmetic. Subtracting
the window mean therefore contributes zero to the numerator. For a
window `x` of length `k` and a centered template of unit length, the
score can be written as

```text
               sum(x × c)
score = ─────────────────────────
        √(sum(x²) − sum(x)² / k)
```

The kernel computes the numerator. Two cumulative sums, one for the
samples and one for their squares, supply the denominator for every
window. Subtracting nearly equal numbers can lose precision for quiet
signals with a large offset. The `verify=True` path explicitly centers
every window and compares the scores with relative tolerance 10⁻⁹ and
absolute tolerance 10⁻¹⁰.

## Adapt the search to longer recordings

Choose a cutoff and minimum separation on hand-labeled clips. Check
missed cycles and false detections separately, especially after changes
in machine speed, microphone placement or room acoustics.

The direct search takes work proportional to the number of starts
times the template length times the number of templates. For long
templates, compare it with FFT correlation. The current implementation
holds the recording and score matrix in memory. A streaming version
would need to preserve both the input overlap and the competition
between candidate peaks across block boundaries.
