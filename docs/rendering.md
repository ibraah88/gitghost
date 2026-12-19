# Static particle rendering

![Grace Hopper, original, Matrix and Points](examples/hopper-render.jpg)

[Grace Hopper, US Navy](https://commons.wikimedia.org/wiki/File:Grace_Hopper.jpg),
public domain. The [README example](../README.md) uses NASA's public-domain
Jessica Watkins photograph resized to 960 × 1200. Both comparisons use
the same input per row, seed 42, density 1 and long edge 1600. Points uses
`#49cfff`. Previews are reduced JPEGs. The eye detail is a native crop.
Original images are shown for comparison only.

## Usage

After [explicit model acquisition](matting.md), run locally with new PNG paths.

```bash
uv run --offline gitghost render portrait.jpg --style matrix --output matrix.png
uv run --offline gitghost render portrait.jpg --style points --seed 42 --foreground "#49cfff" -o points.png
```

| Option | Default | Meaning |
|---|---|---|
| `--style` | matrix | Aligned 0/1 glyphs or jittered `points` |
| `--seed` | 42 | Unsigned 32-bit seed for a local NumPy generator |
| `--size` | 1600 | Long edge, 256–2048 pixels. The other edge follows the oriented aspect ratio. |
| `--density` | 1 | Relative grid density, 0.25–2. Integer pitches produce plateaus. |
| `--foreground` | #22ff94 | Six-digit RGB light color. Highlights approach white. |
| `--background` | #020811 | Six-digit RGB canvas color. Use a dark background for contrast. |

For multiple styles, use one inference and keep its continuous output in memory.

```python
from pathlib import Path

from gitghost.matting import PortraitMatte
from gitghost.rendering import RenderOptions, Style, render

portrait, alpha = PortraitMatte().matte(Path("portrait.jpg"))
matrix = render(portrait, alpha)
points = render(portrait, alpha, RenderOptions(style=Style.POINTS, seed=7))
```

## From pixels to particles

1. **Extract features.** Reduce coverage and premultiplied luminance separately,
   then divide to remove the influence of invisible colors. A power curve and
   local difference from a three-cell Gaussian blur separate features such as
   eyebrows and smiles. Positive coverage differences add a soft inner rim.
2. **Sample.** Use at most one particle per cell. The square root of coverage
   scales both sampling probability and opacity to avoid squaring away soft
   edges. Tone gently modulates occupancy and drives brightness. The minimum
   pitch is 3 × 3 for points and 5 × 7 for digits. The 2048 px limit bounds
   the largest square to 465,124 points or 119,428 digits.
3. **Rasterize.** Points vary in radius and position within cells. Matrix
   aligns columns with a small brightness variation per column. Both use
   NumPy arrays of x/y coordinates, opacity and sprite index. Two original
   Pillow strokes define the binary alphabet without font dependencies.
   Overlap takes maximum intensity. Two blurred light fields add glow before
   a palette maps the result to RGB. No source pixels are composited underneath.

For independent rasterization, call `features = extract_features(portrait,
alpha, options)`, then `particles = sample(features)` and
`artwork = rasterize(particles)` from `gitghost.rendering`. Keep the arrays
and options together. A fixed seed controls visual variation, not numerical
differences across runtime versions and CPU architectures.

## Visual review

We inspected native crops and previews roughly 180–240 pixels tall for
[Watkins, Hadfield, Fudge, Hopper, Collins, Obama and a backlit profile](research/modern-model-challengers.md#image-credits).
The profile is a separate stress test. These judgments are qualitative.

- A regular grid with linear brightness and hard coverage made facial planes
  look flat. A variant dropping up to 26% of opaque cells introduced holes
  in cheeks. The final sampler drops at most 4% in opaque areas.
- At densities 0.45, 1 and 2, the middle setting kept digits legible in
  full-size crops while preserving the glasses and moustache at preview size.
  Large sparse glyphs obscured small faces. Dots benefited from slight jitter.
- Smooth coverage and local contrast kept the crown and jaw readable.
  Adding gradient magnitude brightened both sides of glasses and suit seams
  without a clear identity gain, so the final path omits it.
- Points retained more detail around eyes at small sizes. Matrix digits
  merge into tone when reduced. Render large, then downsample for display.
  A 256-pixel render of a distant face may have too few cells for recognition.
- Backlighting erased much of the facial structure. No renderer can recover
  missing features from the matte. Prefer a well-lit, close single portrait.
  Background leakage and clipped accessories can become stray particles.
  Glow extends beyond the sampled silhouette. Fully transparent input yields
  only the canvas. No face localization, text layout or animation is included.

## Measurements

Apple M4 Pro, 24 GiB, macOS 26.5.2 arm64, CPython 3.12.16, NumPy 2.5.5,
Pillow 13.0.0, ONNX Runtime 1.32.0 CPU with four intra-op threads. Each
configuration used the same Watkins PNG, seed 42 and default palette. One
fresh process, one excluded first pass and 20 measured passes per row.
Each pass decodes and mattes once. Stage medians and total p95 are in ms.
Totals cover decode through PNG close, excluding imports and model setup.
RSS is peak process memory including the first pass, in MiB.

| Style | Output | Density | Count | Matte | Features | Sample | Raster | PNG | Total | p95 | RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| matrix | 640 × 800 | 1.0 | 5742 | 105.91 | 2.26 | 0.22 | 6.99 | 14.28 | 129.71 | 142.69 | 443.3 |
| matrix | 1280 × 1600 | 0.5 | 12570 | 103.3 | 2.57 | 0.38 | 27.3 | 57.65 | 191.73 | 206.04 | 463.9 |
| matrix | 1280 × 1600 | 1.0 | 23090 | 103.18 | 3.2 | 0.58 | 27.02 | 56.73 | 190.39 | 204.32 | 468.1 |
| matrix | 1280 × 1600 | 2.0 | 31633 | 107.08 | 3.55 | 0.78 | 27.15 | 54.24 | 193.65 | 203.38 | 466.2 |
| matrix | 1638 × 2048 | 1.0 | 37787 | 104.6 | 3.86 | 0.91 | 44.74 | 93.06 | 245.74 | 262.47 | 476.7 |
| points | 640 × 800 | 1.0 | 17295 | 104.61 | 2.72 | 0.6 | 6.96 | 14.55 | 129.99 | 141.64 | 448.4 |
| points | 1280 × 1600 | 0.5 | 30684 | 99.51 | 3.49 | 0.97 | 27.26 | 56.61 | 188.1 | 207.08 | 463.9 |
| points | 1280 × 1600 | 1.0 | 69117 | 105.36 | 4.83 | 2.11 | 27.6 | 54.97 | 195.76 | 215.78 | 472.1 |
| points | 1280 × 1600 | 2.0 | 122728 | 103.88 | 6.53 | 3.64 | 27.06 | 52.78 | 194.13 | 208.69 | 480.1 |
| points | 1638 × 2048 | 1.0 | 113044 | 107.43 | 6.35 | 3.39 | 45.06 | 88.06 | 249.85 | 265.96 | 487.5 |

At fixed dimensions, changing density affected sampling more than raster
time. The canvas-wide blur and PNG write scale with output dimensions.
At 1600, matting and PNG writing together account for about four fifths of
the warm median. These are static measurements on one machine.

To reproduce, use the [challenger fixture preparation](research/modern-model-challengers.md#reproduction)
for the Watkins input. After installing the model and activating the project
environment, run from the project root on macOS or Linux.

```bash
scripts="$PWD/benchmarks"
cd "$(mktemp -d)"
PYTHONPATH="$scripts" python -c 'from challengers import fixtures; fixtures(True)'
python "$scripts/render.py" watkins.png matrix 1600 1
python "$scripts/render.py" watkins.png points 1600 1
```

The fixture helper downloads all test photographs, without challenger
weights. Each benchmark prints JSON including first-pass times and stage
percentiles. Change the last two arguments to match the other rows.
