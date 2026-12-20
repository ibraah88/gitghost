<p align="center"><img src="docs/assets/hero.gif" width="100%" alt="GitGhost — a portrait dissolves into its own Base64 characters, falls as digital rain and reforms."></p>

<h1 align="center">Your image. Your code. Your ghost.</h1>

<p align="center"><strong>GitGhost</strong> turns photographs into moving portraits on your CPU.<br>
Explore the image as light, motion and the characters of its own digital data.</p>

<p align="center">
<a href="https://github.com/ibraah88/gitghost/actions/workflows/ci.yml"><img alt="GitHub Actions on main" src="https://img.shields.io/badge/GitHub_Actions-CI-2088FF?logo=githubactions&amp;logoColor=white"></a>
<img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white">
<img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?logo=numpy&amp;logoColor=white">
<img alt="ONNX" src="https://img.shields.io/badge/ONNX-005CED?logo=onnx&amp;logoColor=white">
<img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX_Runtime-CPU-075985">
<img alt="Pillow" src="https://img.shields.io/badge/Pillow-334155">
<a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-475569"></a>
</p>

<p align="center"><a href="#showcase">Showcase</a> · <a href="#quick-start">Quick start</a> · <a href="#how-it-works">How it works</a> · <a href="#performance">Performance</a> · <a href="#python-api">Python API</a> · <a href="#documentation">Documentation</a></p>

## Overview

Look closely at the glasses. The bright reflection is made of letters, numbers and symbols sampled from the JPEG itself. As the face dissolves, those characters move into streams of light. They return to the same positions to rebuild the portrait.

**Cinematic Base64 is a design preview.** The current GitGhost CLI supports Matrix and Points. Both run locally without a dedicated GPU, cloud inference or an image-generation service.

## Showcase

<p align="center"><img src="docs/assets/showcase/pair.jpg" alt="Source crop and digital portrait"></p>

[Source photograph](https://www.pexels.com/photo/stylish-man-in-tehran-city-street-portrait-34747810/) by amin naderloei, cropped at left. At right, 6,000 glyphs form the portrait with the photographic layer switched off. [Inspect the native glyphs](docs/assets/showcase/glyphs.png).

![Decoded frames in reading order showing the opening photograph, glyph portrait, dispersal, rain, return and restored glyphs](docs/assets/showcase/phases.webp)

Six frames from the eight-second loop. Follow the reflection from the first row to the last frame. For other treatments, explore [Matrix and Points](docs/rendering.md) and [motion studies](docs/motion.md).

## Quick start

From a checkout with [uv](https://docs.astral.sh/uv/) and Python 3.12, place a JPEG named `portrait.jpg` in the project directory. This example produces a **Points** banner with the current banner CLI.

```bash
uv sync --locked
uv run gitghost models download
uv run --offline gitghost generate portrait.jpg --name GitGhost --style points --motion pulse -o banner.gif
```

Choose a new output path. See [layouts and input limits](docs/banners.md) for customization.

## How it works

The Cinematic prototype reads one file in two ways.

- **Vision** determines where each character belongs. One MODNet pass estimates foreground coverage. Luminance, local contrast and color guide the size, placement and brightness of glyphs.
- **Data** determines what each character says. GitGhost encodes the original bytes as Base64, samples positions with a seed and keeps the source index attached to each glyph.

These paths meet in a particle system. Larger letters carry the contours. Microglyphs pick out fine details. The renderer changes their relative depth, light and position as the portrait disperses. Only a subset stays visible in the rain.

## Technology stack

![Computer Vision](https://img.shields.io/badge/Computer_Vision-155E75) ![Base64](https://img.shields.io/badge/Base64-92400E) ![Local AI](https://img.shields.io/badge/Local_AI-334155)

| Component | Role |
|---|---|
| MODNet | A MobileNetV2-based network extracts visual features. Neural matting estimates continuous alpha around hair and edges. |
| ONNX and ONNX Runtime | The exported graph runs locally on CPU without loading a training framework. |
| Python and NumPy | Seeded sampling and vectorized numerical operations move thousands of particles from one shared representation. |
| Base64 and procedural graphics | In the preview, actual file characters become drawing primitives. Soft glow comes from the glyph strokes. |
| Pillow and GIF encoding | A shared indexed palette limits colors. Differential encoding stores changes between frames while the type stays fixed. |
| GitHub Actions | Linux, macOS and Windows jobs exercise the packaged project, including real-model tests. The external preview has only been tested locally. |

## Architecture

![Cinematic preview pipeline. One neural pass and one payload sampling pass feed the particle system. Each frame evaluates motion, rasterizes glyphs and adds typography before differential export.](docs/assets/architecture/pipeline.svg)

[Current package architecture](docs/architecture.md) · [Inference decision](docs/decisions/0001-local-inference-strategy.md)

## AI model research

MODNet preserves fractional coverage around hair. PP-MattingV2 ran faster but sometimes kept background fragments. BiRefNet-V2 Lite improved difficult silhouettes, though its segmentation scores do not directly measure opacity.

| Model | Warm CPU median | p95 |
|---|---:|---:|
| MODNet FP32 | 91.0 ms | 110.7 ms |
| PP-MattingV2 | 43.1 ms | 62.6 ms |
| BiRefNet Lite | 1,061.7 ms | 1,182.0 ms |
| BiRefNet-V2 Lite | 2,197.8 ms | 2,514.4 ms |

Ten inputs and 30 warm calls per graph on Apple M4 Pro, macOS ARM64, ONNX Runtime 1.32.0 with four CPU threads. Times cover inference only.

[Visual findings](docs/research/modern-model-challengers.md) · [Raw timings](benchmarks/challengers.csv) · [Reproduce the study](benchmarks/challengers.py)

## Performance

The [verified model](docs/matting.md) is 25,888,640 bytes. The [existing banner benchmark](docs/banners.md#measurements) measured 1.02 s and 365.3 MiB peak RSS for a 1200 × 400 Points Pulse loop of 60 frames on Apple M4 Pro. Cinematic timings remain experimental.

## Privacy

Model acquisition is explicit. GitGhost checks the size and SHA-256 before caching the weights. Portrait processing stays on your machine.

Base64 provides neither encryption nor anonymity. Sampled artwork cannot restore the complete file, but the person may still be recognizable. Keep private payloads out of public logs and repositories.

## Python API

Reuse a matte across multiple renders without writing an intermediate image.

```python
from pathlib import Path
from gitghost.matting import PortraitMatte
from gitghost.rendering import RenderOptions, Style, render

photo, alpha = PortraitMatte().matte(Path("portrait.jpg"))
art = render(photo, alpha, RenderOptions(style=Style.POINTS, seed=42))
art.save("points.png")
```

## Documentation

[Matting](docs/matting.md) · [Rendering](docs/rendering.md) · [Motion](docs/motion.md) · [Banners](docs/banners.md) · [Model research](docs/research/portrait-segmentation.md) · [Benchmarks](benchmarks/)

## Roadmap

Validate Cinematic across more portraits and platforms, then profile export time and memory before release. [Detailed roadmap](docs/roadmap.md)

## Contributing and license

Read the [contribution guide](CONTRIBUTING.md) and [security policy](SECURITY.md). For visual changes, include a reusable input, seed and comparison.

GitGhost code uses the [Apache License 2.0](LICENSE). Thanks to the MODNet authors and the [Space Grotesk project](src/gitghost/fonts/OFL.txt). The [stock photograph and derived artwork](docs/assets/CREDITS.md) have separate terms. The model pictured has no stated affiliation with GitGhost.
