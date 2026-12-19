# GitGhost

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
[![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

**Local AI meets generative art.**

GitGhost is an open-source, local-first generative art engine in early development.
Its first goal is to turn a portrait into a looping GitHub profile banner using
computer vision, lightweight AI models and procedural graphics.

*Your face. Your machine. Your art.*

## Project status

The Python package and CLI are available from source. The CLI displays help
and version information. Portrait segmentation, rendering, animation and
media export are planned.

## Model evaluation

The research prototype uses MODNet (25,888,640-byte ONNX checkpoint) with
ONNX Runtime 1.32.0 on an Apple M4 Pro, macOS ARM64, CPUExecutionProvider
and four intra-op threads. Across 300 warm calls, median inference was
**81.78 ms** and p95 was **91.67 ms**. Peak process RSS reached **485.6 MiB**.

These [research measurements](docs/research/portrait-segmentation.md) cover
model execution separately from image preparation and export. End-to-end
production performance remains unmeasured.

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
uv build
```

## Contributing

Technical discussions, bug reports and contributions are welcome.
See the [contribution guide](CONTRIBUTING.md) before opening a pull request.

## License

GitGhost is licensed under the [Apache License 2.0](LICENSE).
