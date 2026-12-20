<h1 align="center">GitGhost</h1>
<p align="center"><strong>Your image. Your code. Your ghost.</strong></p>

<p align="center">
  <img src="docs/examples/banner.gif" width="100%" alt="GitGhost banner. A portrait of Jessica Watkins dissolves into green binary digits and reforms beside fixed typography.">
</p>

<p align="center">
  Turn a photograph into a portrait drawn with binary digits or luminous points.<br>
  One neural pass separates the subject. Seeded particles draw every frame locally on your CPU.
</p>

<p align="center">
  <a href="https://github.com/ibraah88/gitghost/actions/workflows/ci.yml"><img src="https://github.com/ibraah88/gitghost/actions/workflows/ci.yml/badge.svg?branch=main" alt="GitHub Actions CI on main"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white" alt="Python 3.12"></a>
  <a href="https://numpy.org/"><img src="https://img.shields.io/badge/NumPy-013243?logo=numpy&amp;logoColor=white" alt="NumPy"></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX_Runtime-CPU-005CED?logo=onnx&amp;logoColor=white" alt="ONNX Runtime CPU"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-475569" alt="Apache License 2.0"></a>
</p>

<p align="center">
  <a href="#showcase">Showcase</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#python-api">Python API</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

## Showcase

**One photograph, two drawing techniques.** From left to right, the source portrait, Matrix and Points. Both renders use seed 42. The photograph supplies shape and light. Only the sampled particles appear on the final canvas.

![Jessica Watkins in the original photograph, green Matrix digits and blue Points](docs/examples/watkins-render.jpg)

[Open the native eye detail](docs/examples/render-detail.png) to see how individual zeros, ones and points describe the same highlight.

![Native pixel crops showing binary glyphs on the left and luminous points on the right](docs/examples/render-detail.png)

| Ghost · disperse and return | Flow · cascade down columns | Pulse · sweep light across points |
|:---:|:---:|:---:|
| ![Ghost animation](docs/examples/ghost.gif) | ![Flow animation](docs/examples/flow.gif) | ![Pulse animation](docs/examples/pulse.gif) |

These compact previews retain all 60 frames. See the [motion study](docs/motion.md) and [Grace Hopper comparison](docs/rendering.md) for another subject and reproduction settings.

## Quick start

Use **Python 3.12** and [uv](https://docs.astral.sh/uv/). Start from source and download the pinned MODNet weights once. GitGhost checks the file size and SHA-256 before caching the model.

```bash
git clone https://github.com/ibraah88/gitghost.git
cd gitghost
uv sync --locked
uv run gitghost models download
```

Place a JPEG named `portrait.jpg` in the project directory or substitute a single-frame JPEG or PNG path. Inputs must stay within 16 megapixels, 8192 pixels per side and a 4:1 aspect ratio in either direction. Choose new output filenames. Inference and rendering work offline.

```bash
uv run --offline gitghost render portrait.jpg --style matrix -o matrix.png
uv run --offline gitghost render portrait.jpg --style points --foreground "#49cfff" -o points.png
uv run --offline gitghost matte portrait.jpg --output cutout.png --alpha-output alpha.png
```

### Animate a portrait

```bash
uv run --offline gitghost animate portrait.jpg --style matrix --motion ghost --seed 42 -o ghost.gif
uv run --offline gitghost animate portrait.jpg --style points --motion pulse -o pulse.gif
```

The default loop lasts four seconds at 15 fps. Start with a small `--size` when sharing GIFs. A full portrait can take considerably more space than a banner.

### Banner preview

The hero above came from GitGhost's **M4 development branch**. To try the layout and differential GIF encoder from a fresh clone, switch branches before running the command.

```bash
git switch feat/banner-composition-and-export
uv run --offline gitghost generate portrait.jpg --name "GitGhost" \
  --subtitle "Your image. Your code. Your ghost." \
  --layout developer --style matrix --motion ghost -o banner.gif
```

The [banner guide](docs/banners.md) covers the exact hero command, [Minimal layout](docs/examples/minimal.png), text-free artwork and file-size tradeoffs.

## Python API

Reuse the continuous alpha matte for multiple styles. The second render needs neither another inference pass nor an intermediate PNG.

```python
from pathlib import Path

from gitghost.matting import PortraitMatte
from gitghost.rendering import RenderOptions, Style, render

portrait, alpha = PortraitMatte().matte(Path("portrait.jpg"))
matrix = render(portrait, alpha)
points = render(portrait, alpha, RenderOptions(style=Style.POINTS, seed=42))
matrix.save("matrix-api.png")
points.save("points-api.png")
```

## Architecture

```mermaid
flowchart TD
    subgraph once["Once per portrait"]
        A["Decode and orient JPEG or PNG"] --> B["MODNet · ONNX Runtime CPU"]
        B --> C["Restore continuous alpha at source resolution"]
    end
    subgraph style["Once per render configuration"]
        A --> D["Extract luminance, contrast and coverage"]
        C --> D
        D --> E["Sample seeded digits or points"]
    end
    E --> F["Rasterize a still"]
    F --> G["PNG"]
    E --> H
    subgraph loop["For each animation frame"]
        H["Evaluate motion at loop phase"] --> I["Rasterize particles and glow"]
    end
    I --> J["Encode looping GIF"]
```

The [M4 compositor](docs/banners.md#composition) adds fixed typography and positions the portrait. Its GIF encoder stores changed regions so static text does not need to be redrawn in every frame.

### Technology stack

| Engineering domain | What happens in GitGhost |
|---|---|
| Computer vision and neural portrait matting | MODNet uses deep learning to estimate fractional foreground coverage, including fine hair and soft edges. |
| Local AI inference and ONNX interoperability | ONNX Runtime executes the exported graph on CPU. The renderer consumes an alpha array and has no dependency on the training framework. |
| Numerical computing and vectorized particle systems | NumPy processes coverage and luminance in arrays. Seeded sampling determines particle positions and brightness. |
| Procedural graphics and data-driven generative art | The renderer draws digits or points from those measurements. Local contrast preserves features such as eyes and eyebrows. |
| Deterministic motion engineering | Ghost, Flow and Pulse evaluate the same particle set at each loop phase. Fixed inputs, settings and seed reproduce the motion in the same environment. |
| Media encoding and compression | Pillow handles image I/O and PNG output. GIF export uses indexed colors. The banner preview also uses frame differencing. |
| Cross-platform software engineering | Python and Typer expose the API and CLI. GitHub Actions tests the wheel and real model on Linux, macOS and Windows. |

**Research boundary.** Matrix uses seeded binary digits. A separate Base64 data visualization prototype samples characters from the original file's encoded bytes and tracks their indices through motion. Neither Base64 nor Cinematic is available as a CLI style. The [architecture notes](docs/architecture.md) describe the implemented pipeline.

## Benchmarks

### Why MODNet?

On ten portrait inputs, PP-MattingV2 was faster but sometimes retained pieces of the background. BiRefNet-V2 Lite separated difficult silhouettes well, though its segmentation scores have a different meaning from continuous alpha. GitGhost uses MODNet FP32 for the soft edges that control particle opacity.

| CPU model evaluation | Warm median | Warm p95 |
|---|---:|---:|
| MODNet | 91.0 ms | 110.7 ms |
| PP-MattingV2 | 43.1 ms | 62.6 ms |
| BiRefNet Lite | 1,061.7 ms | 1,182.0 ms |
| BiRefNet-V2 Lite | 2,197.8 ms | 2,514.4 ms |

These timings cover inference in the [challenger study](docs/research/modern-model-challengers.md). They do not measure visual accuracy. See the [raw samples](benchmarks/challengers.csv), [benchmark script](benchmarks/challengers.py), [initial evaluation](docs/research/portrait-segmentation.md) and [proposed inference decision](docs/decisions/0001-local-inference-strategy.md).

### From photograph to file

| Watkins portrait · 960 × 1200 input | Output | Elapsed | Reproduce |
|---|---|---:|---|
| Matrix PNG | 1280 × 1600 | 190.39 ms | [Static rendering](benchmarks/render.py) |
| Points PNG | 1280 × 1600 | 195.76 ms | [Static rendering](benchmarks/render.py) |
| Ghost · Matrix GIF | 640 × 800 · 60 frames | 0.86 s | [Motion](benchmarks/motion.py) |
| M4 Ghost banner GIF | 1200 × 400 · 60 frames | 1.10 s | [Banner](benchmarks/banner.py) |

Measured on an Apple M4 Pro running macOS ARM64, Python 3.12 and ONNX Runtime 1.32.0 on CPU. PNG figures are warm medians. Each GIF used a fresh process. For the Ghost banner, differential encoding reduced 2.759 MB to 0.700 MB. Results depend on the portrait, hardware and settings.

[Model provenance and privacy](docs/matting.md) · [Rendering breakdown](docs/rendering.md#measurements) · [Motion measurements](docs/motion.md#measurements) · [Compression study](docs/banners.md#measurements)

## Roadmap

| Milestone | Status |
|---|---|
| M0–M1 · Foundation and local portrait matting | Implemented |
| M2–M3 · Particle rendering and motion | Implemented and tested on Linux, macOS and Windows |
| M4 · Banner composition and differential export | Branch preview, validated locally |
| M5 · Performance engineering | Planned |
| M6 · Public release | Planned |

Follow the [roadmap](docs/roadmap.md) for validation history. The CI badge tracks `main`.

## Contributing

Start with the [contribution guide](CONTRIBUTING.md). For rendering changes, include the seed, settings and a comparison using a shareable portrait. Run the [CI checks](.github/workflows/ci.yml), including the real-model integration tests. Report vulnerabilities through the [security policy](SECURITY.md).

## License and acknowledgments

GitGhost is available under the [Apache License 2.0](LICENSE). Thanks to the MODNet authors for the [separately acquired model](docs/matting.md) and the Space Grotesk authors for the [bundled font under SIL OFL 1.1](src/gitghost/fonts/OFL.txt).

The public-domain portraits show [Jessica Watkins, photographed by Bill Stafford for NASA](https://commons.wikimedia.org/wiki/File:Jessica_Watkins_official_portrait.jpg), and [Grace Hopper, US Navy](https://commons.wikimedia.org/wiki/File:Grace_Hopper.jpg). GitGhost generated the artwork and animations.
