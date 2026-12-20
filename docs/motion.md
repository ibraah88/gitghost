# Procedural motion

| Ghost · Matrix | Flow · Matrix | Pulse · Points |
|---|---|---|
| ![Dispersal and reconstruction](examples/ghost.gif) | ![Cascading digits](examples/flow.gif) | ![A wave of light](examples/pulse.gif) |

[Jessica Watkins, NASA / Bill Stafford](https://commons.wikimedia.org/wiki/File:Jessica_Watkins_official_portrait.jpg),
public domain. GitGhost rendered the 960 × 1200 input at 800 px with seed 42,
four seconds and 15 fps. Points uses `#49cfff`. The previews use the same
60 frames resized to 240 px with Lanczos and mapped to 32 colors from the original palette.

## Controls

After [setup](../README.md#quick-start), run a portrait animation locally.

```bash
uv run --offline gitghost animate portrait.jpg --style matrix --motion ghost -o ghost.gif
uv run --offline gitghost animate portrait.jpg --style points --motion pulse -o pulse.gif
```

The default style is
`matrix` with `--motion flow`. Use a new .gif path in an existing directory.
After explicit model acquisition the entire command works offline.

| Option | Default | Limits |
|---|---:|---|
| `--size` | 800 | Long edge 256–1600 px, preserving aspect ratio |
| `--duration` | 4 | 1–6 whole seconds |
| `--fps` | 15 | 5–24, at most 120 frames per loop |
| `--intensity` | 1 | Greater than 0 through 1. Try 0.5 for gentler movement. |
| `--seed` | 42 | Unsigned 32-bit integer |
| `--foreground` | #22ff94 | Six-digit RGB light color |

A smaller canvas also samples fewer particles. For small displays, rendering
at 800 px and scaling at display time retains more facial detail.

## One portrait, one sample

```python
from pathlib import Path
from gitghost.matting import PortraitMatte
from gitghost.motion import AnimationOptions, Effect, Motion, save_gif
from gitghost.rendering import RenderOptions, extract_features, sample

image, alpha = PortraitMatte().matte(Path("portrait.jpg"))
particles = sample(extract_features(image, alpha, RenderOptions(size=800)))
motion = Motion(particles, AnimationOptions(Effect.GHOST))
save_gif(motion, Path("portrait.gif"))
```

Treat particle arrays as read-only. Each call to `motion.at(t)` evaluates
the original sample at phase `t % 1`. Unchanged arrays are shared.
Random coefficients are drawn once from the render seed. Identical pixels
across platforms or library versions are not guaranteed.

- **Pulse** combines a radial cosine wave with weaker seeded scintillation.
  Geometry stays fixed.
- **Flow** uses narrow cosine peaks traveling down each column at one,
  two or three cycles per loop. Seeded thresholds flip Matrix bits as a
  peak passes. Points only change brightness.
- **Ghost** uses a raised cosine envelope and a smooth release threshold.
  A curved front moves in from the right. Particles drift along bounded
  paths and fade, then retrace their steps. Higher thresholds near the
  upper center retain facial structure without landmark inference.

For N frames the writer samples 0 through (N−1)/N. Rounding successive
time boundaries to centiseconds keeps total playback duration exact.
Pillow's GIF block helpers encode one indexed frame at a time with the
same global palette and infinite looping. No intermediate PNGs are needed.
The writer creates files exclusively and removes partial exports on errors.
It uses Pillow’s legacy `GifImagePlugin.getheader` and `getdata` helpers.
These are named functions without a private prefix, but their low-level
block behavior may change. The lockfile uses Pillow 13.0.0. When upgrading,
rerun the decoded pixel, frame timing, loop and interruption tests.

## Measurements

Apple M4 Pro, macOS ARM64, Python 3.12.16, NumPy 2.5.5, Pillow 13.0.0,
ONNX Runtime 1.32.0 CPU. One fresh process per four-second Watkins loop.
Motion and raster are means per frame. GIF includes encoding, writing
and loop overhead. Total includes model initialization, matting, sampling,
motion preparation and export. RSS is the process high-water mark.
Playback fps describes the GIF timeline. Generation speed varies by machine.

| Effect | Edge | fps | Frames | Particles | Matte ms | Features ms | Sample ms | Motion ms/frame | Raster ms/frame | GIF s | Total s | Peak MiB | File MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ghost | 800 | 15 | 60 | 5742 | 136.28 | 2.42 | 10.14 | 0.06 | 6.81 | 0.26 | 0.86 | 371.88 | 18.33 |
| ghost | 1200 | 20 | 80 | 12983 | 130.09 | 2.73 | 10.35 | 0.09 | 14.86 | 0.74 | 2.12 | 399.44 | 53.64 |
| ghost | 1600 | 24 | 96 | 23090 | 127.85 | 3.23 | 9.98 | 0.15 | 26.5 | 1.53 | 4.27 | 496.62 | 112.74 |
| flow | 800 | 15 | 60 | 5742 | 128.66 | 2.45 | 10.74 | 0.05 | 6.79 | 0.24 | 0.83 | 374.42 | 18.6 |
| flow | 1200 | 20 | 80 | 12983 | 130.08 | 2.7 | 9.8 | 0.1 | 14.83 | 0.71 | 2.09 | 415.61 | 54.36 |
| flow | 1600 | 24 | 96 | 23090 | 129.73 | 3.35 | 10.15 | 0.17 | 26.39 | 1.53 | 4.25 | 463.61 | 114.14 |
| pulse | 800 | 15 | 60 | 17295 | 136.4 | 2.74 | 10.04 | 0.08 | 6.7 | 0.25 | 0.84 | 369.73 | 16.39 |
| pulse | 1200 | 20 | 80 | 38952 | 143.94 | 4.68 | 11.53 | 0.17 | 14.78 | 0.7 | 2.09 | 405.69 | 47.68 |
| pulse | 1600 | 24 | 96 | 69117 | 130.13 | 4.86 | 11.8 | 0.29 | 26.27 | 1.57 | 4.3 | 464.42 | 100.21 |

To reproduce on macOS or Linux, use the [Watkins fixture](rendering.md)
and an activated project environment with the verified model cached.
The benchmark uses Matrix for Ghost and Flow and Points for Pulse, all
with the default green palette. Choose new output paths for each run.

```bash
python benchmarks/motion.py watkins.png ghost.gif ghost 800 15
python benchmarks/motion.py watkins.png flow.gif flow 1200 20
python benchmarks/motion.py watkins.png pulse.gif pulse 1600 24
```

Rasterization and GIF encoding dominate. Full frames make large files,
especially at 1600 px. No output byte budget is enforced. Players may
vary actual timing. Ghost can obscure small or off-center faces at peak
dispersion. Strong backlighting can leave only a silhouette. Lower
intensity helps preserve existing features. For smaller profile graphics, use the
[banner generator](banners.md). The standalone animator keeps full frames.

## Export size investigation

At 800 px, one global 256-color table costs 768 bytes. Each subsequent
frame is a complete LZW-compressed image. The compressor cannot reuse
the previous frame. Fine glyphs, particles and glow introduce many distinct
index patterns, even when the visible motion is subtle.

For the same 60-frame runs, we decoded the palette indices and measured
Pillow frame blocks in three ways. The crop experiment uses the bounding
rectangle of all changed indices after the first frame. The 32-level
experiment maps each index to its integer quotient by eight, keeping full
frames. These are isolated payload estimates in decimal MB, excluding the
global header and trailer. They are not additional export modes.

| Effect | Changed pixels, mean | Changed rectangle, mean | Full MB | Crop MB | 32 levels MB |
|---|---:|---:|---:|---:|---:|
| Ghost | 24.4% | 60.0% | 18.33 | 12.61 | 7.83 |
| Flow | 36.7% | 95.6% | 18.60 | 18.24 | 8.07 |
| Pulse | 31.9% | 93.8% | 16.39 | 16.08 | 7.06 |

The original M3 recommendations were to measure at banner dimensions, test a smaller
fixed light ramp against facial contrast and glow banding and compare
changed rectangles for Ghost and transparent unchanged pixels for the
other styles, checking reconstruction and disposal across the loop.
Set a file budget before trading away more detail or playback frames.

### Limit check

A separate 4000 × 4000 crop of Watkins produced 1600 × 1600 output.
Each file decoded to 120 frames. Ghost and Flow used six seconds at
20 fps (50 ms per frame). Pulse used five seconds at 24 fps (40 or 50 ms).
These are observed process peaks on this input, not absolute memory limits.

| Effect | Particles | Total s | Peak MiB | File MB |
|---|---:|---:|---:|---:|
| Ghost | 27424 | 6.84 | 771.3 | 167.06 |
| Flow | 27424 | 6.50 | 812.7 | 169.11 |
| Pulse | 82280 | 6.62 | 773.6 | 150.86 |
