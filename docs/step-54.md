# Find a sound in a recording

The counter says the machine cycled twice. A technician remembers hearing
three chirps. There are hours of recordings to review. Where should she
start listening?

Play the three-second excerpt. The graph measures resemblance to one
known chirp, even when the volume changes. Raise the cutoff until the
quiet cycle disappears. Then try lowering it far enough to flag the noise.

<div class="application" id="listen"></div>

The browser synthesizes a noisy example locally. Use the two WAV links
to run the same search in Python. The file also generates its own test
with a different noise sequence.

## Turn a sound into a label track

With [Loopty installed](setup.md) and a C compiler, try the built-in recording.
Choose a fresh directory for the two WAV files.

```bash
python step_54.py --demo trial --labels cycles.txt
python step_54.py --recording trial/line.wav --template trial/click.wav --threshold .9
```

The first run finds the three inserted sounds. At a cutoff of 0.9 the second
one drops out. It was quieter, so background noise made up a larger fraction
of the clip.

| Start | Match score | What to check |
| --- | ---: | --- |
| 0.300 s | 0.983 | Strong first chirp |
| 1.02125 s | 0.826 | Quiet chirp across a block boundary |
| 2.320 s | 0.960 | Third chirp after a longer pause |

Open the recording in Audacity and import `cycles.txt` as a label track.
Each line gives start time, end time, template number and score. Listen
to the intervals before declaring a cycle missing.

For your own run, export **mono 16-bit PCM WAV** and cut out one clean
event. Match the recording’s sample rate. Add more `--template` arguments
for other sounds with the same length. Template numbers follow command
order. Set `--gap-ms` shorter than the closest two real events. Neighboring
detections within this gap compete, even across templates.

## How a match survives a volume change

Imagine sliding a short strip of waveform along a recording. At each
position, subtract the average from both strips and scale each to unit
length. Sum products of corresponding samples. Identical shapes score 1.
Inverted shapes score −1. A flat window has no shape, so the program assigns
it zero. A score of 0.8 is a similarity measure, not a probability.

```python
from examples.steps.step_54 import demo, scan, peaks

rate, recording, templates = demo()
scores = scan(recording, templates, block=8192, verify=True)
print([(start / rate, score) for start, _, score in peaks(scores, .8, rate // 10)])
```

## Search across the cut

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

The kernel groups 32 starts with four templates. The second index selects
a template. In the diagram, follow start 32 and template 4 into the short
last group. Each dot product still adds samples in order.

<div id="trace"></div>

Centering the template makes its entries sum to zero in real arithmetic,
so subtracting the window mean in the numerator has no effect. Two running
sums give the window length after centering from `sum(x²) − sum(x)²/k`.
The fixture checks this shortcut against explicitly centered windows.
Very quiet signals with a large offset can lose precision here.

## When to change the approach

Start with a short representative clip and tune against hand-labeled events.
Strong echoes, changes in speed or a different microphone can move the
score. This direct search does work proportional to recording length times
clip length times template count. The program retains the recording and
score matrix in RAM. For long templates, compare with FFT correlation.
For recordings too large for RAM, keep the same overlap rule and carry
pending peaks across blocks. The [matrix implementation](step-21.md)
explores hardware mapping for a bank of templates.
