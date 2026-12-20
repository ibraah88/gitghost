# Profile banners

![Developer layout and Ghost motion](examples/banner.gif)

[Jessica Watkins, NASA / Bill Stafford](https://commons.wikimedia.org/wiki/File:Jessica_Watkins_official_portrait.jpg),
public domain. The [Minimal PNG](examples/minimal.png) uses
[Grace Hopper, US Navy](https://commons.wikimedia.org/wiki/File:Grace_Hopper.jpg),
public domain. Both files came directly from GitGhost.

## Cinematic

Use the [credited portrait](assets/CREDITS.md) saved as `34747810.jpg` to reproduce the project hero. Use the same input bytes, including metadata. Recompression changes the payload.

```bash
uv run --offline gitghost generate 34747810.jpg --style cinematic --name GitGhost \
  --subtitle "Bring your GitHub banner to life with computer vision and local AI." \
  --tagline "COMPUTER VISION · BASE64 · PROCEDURAL GRAPHICS" --output hero.gif
```

The developer layout requires a name. Subtitle and tagline are optional. The seed defaults to 42. The palette and motion are part of the treatment, so omit `--motion`, `--foreground` and `--background`. A GIF uses 120 frames at 15 fps. A PNG captures digital frame 26 before palette reduction. This eight-second sequence is independent of the one-to-six-second controls for standalone animation.

Defaults are 1080 × 360. Use the width, height and aspect limits below. The renderer scales a bounded 552 × 360 portrait tile uniformly to the requested height and trims the left margin on narrow banners. Enlarging the banner cannot recover finer detail. Framing estimates the upper silhouette and can miss unusual poses or crop hair. Prefer a single, well-lit subject. Cinematic rejects files over 64 MiB in addition to the [standard limits](matting.md), empty mattes and foregrounds too small for sampling.

## Cinematic measurements

Use the command above with fresh output paths. The four visual regression inputs are the [project JPEG](assets/CREDITS.md), [studio portrait by Daniel & Hannah Snipes](https://www.pexels.com/photo/professional-headshot-of-smiling-businessman-30004315/), [daylight portrait by Ana Dala](https://www.pexels.com/photo/outdoor-portrait-of-a-curly-hair-woman-6927047/) and [raised arms by Adera Abdoulaye Dolo](https://www.pexels.com/photo/a-woman-posing-at-the-camera-6479512/), under the [Pexels license](https://www.pexels.com/license/). The original JPEGs are not bundled.

[End-to-end results](performance.md) use five fresh processes for the project portrait GIF. Measure from process start through exit with a monotonic clock and macOS child peak RSS in bytes divided by 1,048,576. The hero is 4,279,993 bytes. Timings exclude model acquisition and subsequent GIF verification. The older tables below cover Matrix and Points only.

## Matrix and Points

After the [one-time setup](../README.md#quick-start), use a JPEG or PNG
within the [input limits](matting.md) and a new filename. These commands
recreate the examples with the [Watkins and Hopper fixtures](rendering.md).

```bash
gitghost generate watkins.png --name GitGhost --subtitle "Procedural portrait banners" \
  --tagline "Local AI  ·  Open source  ·  Python" -o banner.gif
gitghost generate Grace_Hopper.jpg --name "Grace Hopper" --layout minimal \
  --style points --foreground "#55cfff" --subtitle "Computer scientist" \
  --width 960 --height 320 -o minimal.png
```

- `--layout developer` places text on the left. `minimal` reverses the order.
  Both require `--name`. Subtitle and tagline are optional. `artwork` centers
  the subject and rejects text.
- `--style matrix` defaults to Ghost reconstruction. `points` defaults to
  Pulse. Use `--motion flow` for vertical cascades. PNG is static and
  rejects motion. GIF loops every four seconds at 15 fps.
- `--foreground` and `--background` accept distinct #RRGGBB colors. Choose
  a bright foreground and dark background for contrast. Seed defaults to 42.
- Default dimensions are 1200 × 400. Choose widths 720–1600, heights
  240–540 and ratios from 2.5:1 through 4:1. Try 960 × 320 for smaller
  files or 1280 × 400 for longer text.

These are product choices. GitHub [resolves relative README images](https://docs.github.com/en/get-started/writing-on-github/getting-started-with-writing-and-formatting-on-github/basic-writing-and-formatting-syntax#relative-links)
and applies a maximum width of 100% in the rendered HTML we inspected.
A 1044 px image displayed at 838 CSS pixels in one desktop view.
The [attachment limits](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/attaching-files)
apply to uploads through that interface. They do not define a profile banner
size. Our aim is under 5 MB when practical, with 10 MB a design ceiling.
No byte limit is enforced. Check the actual file before publishing.

## Python

```python
from pathlib import Path
from gitghost.banner import BannerOptions, generate
from gitghost.motion import AnimationOptions, Effect
from gitghost.rendering import RenderOptions, Style

generate(
    Path("portrait.jpg"),
    Path("banner.gif"),
    BannerOptions("Ada", "Software engineer"),
    RenderOptions(style=Style.POINTS, seed=7, foreground="#55cfff"),
    AnimationOptions(Effect.PULSE, duration=4, fps=15),
)
```

The layout determines the sampling resolution, overriding RenderOptions.size.
The Python API also accepts [motion limits](motion.md) and render density.
Reuse the same inputs, versions and seed for reproducibility. Exact pixels
may vary across font and inference runtimes.

## Composition

One matte and one sample feed the entire sequence. A uniform scale fits
the oriented image into a fixed column. Ghost reserves 23% extra width and
11% extra height relative to the scaled portrait. The text never enters the
animated region. The sampled long edge is about 2.8 times the displayed
portrait edge, capped at 1280 px before padding. Reducing the light field
before color mapping preserves the texture of small faces. A very wide
crop, tiny subject or deep shadow still limits recognizability.

Space Grotesk is bundled with the wheel. The unmodified variable font and
[license](../src/gitghost/fonts/OFL.txt) come from [Google Fonts at revision
00a38a5](https://github.com/google/fonts/tree/00a38a53f92aef923b9353f40128e8f4552ddae4/ofl/spacegrotesk)
under SIL OFL 1.1, copyright 2020 The Space Grotesk Project Authors.
Each line is normalized to NFC and measured at descending sizes. Unsupported
glyphs and lines that cannot fit produce an error. Use short single lines
(up to 200 characters each). The basic FreeType layout does not provide
complex script shaping or emoji fallback.

## Encoding

PNG uses 256 portrait light levels. GIF uses 48 levels without dithering,
two static text ramps and a reserved transparent index. The first frame
contains the complete banner. Later frames use the bounding rectangle of
changed light indices. Disposal 1 retains the previous image. Unchanged
pixels are transparent and vacated pixels explicitly restore the background.
Frames stream through Pillow's GIF helpers. Delays follow cumulative
centisecond boundaries. No frame was identical to its predecessor in the
default trials, so we kept every sample. These optimizations are specific
to `generate`. The [standalone animator](motion.md) remains available.

## Measurements

Apple M4 Pro, macOS ARM64, Python 3.12.16, NumPy 2.5.5, Pillow 13.0.0,
ONNX Runtime 1.32.0 CPU. One new process per run. Watkins 960 × 1200,
seed 42, density and intensity 1. Each 1200 × 400 GIF decoded to 60
frames in 4000 ms. Raster includes reduction. Encoding includes motion
setup, palette mapping, differencing and writing. Total includes model
initialization. RSS was sampled before the independent decode check.

| Effect | Particles | Matte ms | Features ms | Sample ms | Layout ms | Motion ms/frame | Raster ms/frame | Encode ms | Total s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Matrix Ghost | 8101 | 150.0 | 4.26 | 17.83 | 7.36 | 0.07 | 13.42 | 33.1 | 1.10 | 363.4 |
| Matrix Flow | 9940 | 141.5 | 2.75 | 10.17 | 2.81 | 0.08 | 13.06 | 54.2 | 1.04 | 368.2 |
| Points Pulse | 29901 | 132.5 | 3.70 | 11.44 | 2.78 | 0.13 | 12.97 | 50.2 | 1.02 | 365.3 |

The baseline encodes the same full banner at the same 48 levels and timing.
Every decoded optimized frame matched its independently composed indexed
reference. Reducing the palette itself is lossy.

| Effect | Full frames MB | Differential MB | Ratio |
|---|---:|---:|---:|
| Ghost | 2.759 | 0.700 | 3.94× |
| Flow | 3.102 | 1.536 | 2.02× |
| Pulse | 3.067 | 1.191 | 2.58× |

Across the three effects, encoding just the complete portrait tiles before
differencing took 1.67–1.93 MB at 32 levels, 2.04–2.36 at 48, 2.32–2.69
at 64 and 3.79–4.39 at 256. Mean absolute light-index error against 256
levels was 0.64–0.81 on a 0–255 scale at 48 versus 0.96–1.23 at 32.
We chose 48 to retain subtle glow without extra output profiles.

Changing one Ghost setting at a time produced 0.700 MB at 1280 × 400,
0.452 MB at 960 × 320, 0.662 MB at intensity 0.6 and 0.733 MB at density
1.5. Three seconds at 12 fps used 0.465 MB for 36 frames. These changes
alter the rendered content. They are excluded from the compression ratios.

A 16 MP square input at 1600 × 540, density 2, Points Pulse and 24 fps
produced 120 frames in five playback seconds, 93,360 particles, 3.29 MB,
3.56 s generation time and 702.5 MiB peak RSS. File size and memory vary
with the image. No real-time performance guarantee is implied.

With the project environment active, run on macOS or Linux using new paths.

```bash
python benchmarks/banner.py watkins.png ghost.gif ghost
python benchmarks/banner.py watkins.png flow.gif flow
python benchmarks/banner.py watkins.png pulse.gif pulse
python benchmarks/banner.py square.jpg max.gif pulse --width 1600 --height 540 --density 2 --duration 5 --fps 24
```

## WebP experiment

Pillow with libwebp 1.6.0 re-encoded the decoded GIFs locally. Lossless
WebP preserved those RGB frames and timing at 0.655, 1.358 and 1.108 MB
(Ghost, Flow, Pulse) in 0.64–1.03 s of encoding. Lossy quality 85 took
0.55–0.78 s and produced 0.802, 1.335 and 1.605 MB, with mean absolute
RGB error of 1.21–1.37 per channel. This test used already quantized GIF
frames. It does not measure direct WebP output from the full light field.

The [Memray README](https://github.com/bloomberg/memray#live-mode) played
animated WebP in Chrome in our check. This does not guarantee playback
in every client. [Pillow wheels](https://pillow.readthedocs.io/en/stable/installation/basic-installation.html)
cover macOS, Linux and Windows. Only macOS was exercised locally.
The modest size advantage and higher encoding time favor keeping GIF.
