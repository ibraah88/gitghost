# GitGhost

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
[![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

**Local AI meets generative art.**

GitGhost is an open-source, local-first generative art engine in early development.
Its first goal is to turn a portrait into a looping GitHub profile banner using
computer vision, lightweight AI models and procedural graphics.

*Your face. Your machine. Your art.*

## Project status

GitGhost can extract a portrait into a transparent PNG on the CPU. The Python
API also returns a continuous alpha matte. Banner rendering, animation and
video export remain planned.

![Jessica Watkins before and after local matting](docs/examples/watkins.jpg)

[Jessica Watkins, NASA](https://commons.wikimedia.org/wiki/File:Jessica_Watkins_official_portrait.jpg).
Original on the left, GitGhost extraction over navy on the right.
[More examples and limitations](docs/matting.md).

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

## Getting started

Use Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ibraah88/gitghost.git
cd gitghost
uv sync
uv run gitghost --help
uv run gitghost --version
```

Running `uv run gitghost` without arguments also shows help.
The module entry point is `uv run python -m gitghost --help`.

### Extract a portrait

Download the verified Apache-2.0 MODNet checkpoint once, then run locally.

```bash
uv run gitghost models download
uv run --offline gitghost matte portrait.jpg --output portrait.png --alpha-output alpha.png
```

Omit `--alpha-output` if you only need the cutout. Choose new PNG filenames.
Use a single-frame JPEG or PNG up to 16 megapixels, 8192 pixels per side
and 4:1 in either direction. The CLI never fetches missing weights during
matting. See [model provenance, cache and privacy](docs/matting.md).

## Design principles

- Keep portraits on the user's machine, with no required accounts, telemetry or remote inference.
- Evaluate lightweight models separately from the procedural renderer.
- Make artwork reproducible with explicit settings and random seeds.
- Measure runtime and memory use on real hardware.
- Share processing logic between a straightforward CLI and a reusable Python API.

## Planned architecture

```mermaid
flowchart LR
    A[Portrait] --> B[Preprocessing]
    B --> C[Local segmentation]
    C --> D[Visual representation]
    D --> E[Procedural rendering]
    E --> F[Motion]
    F --> G[Composition]
    G --> H[Media export]
```

See the [architecture](docs/architecture.md) for the proposed boundaries between stages.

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
