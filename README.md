# GitGhost

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
[![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

![GitGhost banner with animated Matrix particles](docs/examples/banner.gif)

Turn one portrait into a personalized GitHub profile banner. GitGhost
separates the subject locally, draws binary digits or luminous points and
exports a looping GIF or static PNG. It runs on CPU and keeps your portrait
on your machine.

## Quick start

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Download the verified
Apache-2.0 MODNet checkpoint once. Generation never fetches missing weights.

```bash
git clone https://github.com/ibraah88/gitghost.git
cd gitghost
uv sync --locked
uv run gitghost models download
uv run --offline gitghost generate portrait.jpg \
  --name "Hi, I'm Ibra." --subtitle "Senior Software Engineer" \
  --tagline "Architecture · AI Systems · Open Source" \
  --style matrix --motion ghost --layout developer -o banner.gif
```

Add `![My profile banner](banner.gif)` to your README next to the file.
Use a new output filename for each run.

## Choose a layout

- **Developer** places the portrait on the right and text on the left.
- **Minimal** puts the portrait on the left with clean, right-side text.
- **Artwork** centers the portrait without text.

```bash
uv run --offline gitghost generate portrait.jpg --name "Ibra Diop" \
  --layout minimal --style points --foreground "#55cfff" -o minimal.png
uv run --offline gitghost generate portrait.jpg --layout artwork \
  --style matrix --motion flow -o artwork.gif
```

![Minimal banner with Grace Hopper in blue points](docs/examples/minimal.png)

The project banner above is a 1200 × 400, four-second GIF (700 kB).
The Minimal example is a 960 × 320 PNG (105 kB). On the Watkins
portrait, Ghost, Flow and Pulse GIFs measured 0.70–1.54 MB at default
dimensions. Results depend on the portrait and settings. There is no
enforced file-size budget. See [banner controls, examples, image credits
and benchmarks](docs/banners.md).

## Portrait tools

### Render a portrait

Use the same model for standalone artwork.

```bash
uv run --offline gitghost render portrait.jpg --style matrix -o matrix.png
uv run --offline gitghost render portrait.jpg --style points --seed 42 --foreground "#49cfff" -o points.png
```

The default long edge is 1600 px. Use `--size` to change it, `--density`
to vary particle spacing and `--background` to set the canvas color. The
same seed and inputs reproduce the same layout in the same environment.
On an Apple M4 Pro, a 960 × 1200 portrait took a median **190 ms** for
Matrix and **196 ms** for Points from decode to PNG with a warm session.
See [rendering, benchmarks and limitations](docs/rendering.md).

### Animate a portrait

After downloading the model, choose a new GIF filename.

```bash
uv run --offline gitghost animate portrait.jpg --style matrix --motion flow -o flow.gif
uv run --offline gitghost animate portrait.jpg --style points --motion pulse --foreground "#49cfff" -o pulse.gif
uv run --offline gitghost animate portrait.jpg --motion ghost --duration 6 --fps 20 --seed 42 -o ghost.gif
```

[Ghost](docs/examples/ghost.gif) disperses and reassembles the portrait.
[Flow](docs/examples/flow.gif) sends light down columns of digits.
[Pulse](docs/examples/pulse.gif) moves light across fixed particles.
The defaults produce a four-second loop at 15 fps with an 800 px long edge.
On an Apple M4 Pro, the Watkins example took 0.83–0.86 s to generate
and used 16–19 MB per GIF. File sizes grow quickly with resolution.
See [motion, examples and measurements](docs/motion.md).

### Extract a portrait

```bash
uv run --offline gitghost matte portrait.jpg --output portrait.png --alpha-output alpha.png
```

Omit `--alpha-output` if you only need the cutout. Choose new PNG filenames.
Use a single-frame JPEG or PNG up to 16 megapixels, 8192 pixels per side
and 4:1 in either direction. The CLI never fetches missing weights during
matting. See [model provenance, cache and privacy](docs/matting.md).

## Model evaluation

We retained MODNet FP32 for continuous portrait alpha. In the
[comparison and reproducible benchmark](docs/research/modern-model-challengers.md),
BiRefNet-V2 Lite improved difficult silhouettes but returned segmentation
scores. PP-MattingV2 was faster and sometimes leaked background fragments.
Revisit the choice when rendered portraits reveal a concrete need.

The original research prototype used MODNet (25,888,640-byte ONNX checkpoint) with
ONNX Runtime 1.32.0 on an Apple M4 Pro, macOS ARM64, CPUExecutionProvider
and four intra-op threads. Across 300 warm calls, median inference was
**81.78 ms** and p95 was **91.67 ms**. Peak process RSS reached **485.6 MiB**.

These [research measurements](docs/research/portrait-segmentation.md) cover
model execution separately from image preparation and export. See the
[full pipeline measurements](docs/matting.md#performance) for PNG export costs.

## Design principles

- Keep portraits on the user's machine, with no required accounts, telemetry or remote inference.
- Evaluate lightweight models separately from the procedural renderer.
- Make artwork reproducible with explicit settings and random seeds.
- Measure runtime and memory use on real hardware.
- Share processing logic between a straightforward CLI and a reusable Python API.

## Architecture

```mermaid
flowchart LR
    A[Portrait] --> B[Preprocessing]
    B --> C[Local segmentation]
    C --> D[Visual representation]
    D --> E[Procedural rendering]
    E --> F[Static PNG]
    E --> G[Particle motion]
    G --> H[Looping GIF]
    D --> I[Banner layout and typography]
    I --> J[PNG or optimized GIF]
```

See the [architecture](docs/architecture.md) for the boundaries between stages.

## Roadmap

| Milestone | Scope |
|---|---|
| M0 | Project foundation |
| M1 | Vision engine |
| M2 | Rendering engine |
| M3 | Motion engine |
| M4 | Composition and export |
| M5 | Performance engineering |
| M6 | Public release |

The [roadmap](docs/roadmap.md) tracks implementation and validation status.

## Development

```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
uv run gitghost models download
uv run pytest tests/integration_modnet.py
uv build
```

## Contributing

Technical discussions, bug reports and contributions are welcome.
See the [contribution guide](CONTRIBUTING.md) before opening a pull request.

## License

GitGhost is licensed under the [Apache License 2.0](LICENSE).

The bundled Space Grotesk font is distributed under the [SIL Open Font License 1.1](src/gitghost/fonts/OFL.txt).
