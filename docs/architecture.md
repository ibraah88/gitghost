# Architecture

Both CLI entry points use the same Typer application. The explicit
`models download` command checks and populates the per-user cache.
`matte` creates a CPU session from verified bytes and decodes the image
locally. A single forward pass produces a soft matte. The Python API returns
oriented RGBA and full-resolution float32 alpha so downstream stages can reuse
the result. The matting CLI writes the cutout. See [local matting](matting.md).

The `render` command calls `PortraitMatte.matte` once. The same RGBA and
float alpha arrays flow directly into [static rendering](rendering.md).
Feature extraction averages light and coverage over a grid. Sampling
produces compact arrays of pixel positions, opacity and sprite indices.
Rasterization only needs the resulting particles, their canvas dimensions
and render settings. It never imports the model or reads a cutout file.

The `animate` command samples once and reuses those same arrays for every
phase of a [loop](motion.md). Motion changes positions, opacity or glyphs
before each raster pass. The GIF writer streams indexed frames with one
global palette. Static output converts the same indexed raster to RGB.
For [Cinematic](banners.md#cinematic), the loader snapshots the original file once. The matting and Base64 paths use those same bytes. Disjoint intervals supply one seeded index each, including the final character. Short payloads cycle a shuffled set of valid indices. Indices and characters remain read-only during motion. Byte offsets do not imply spatial coordinates. Alpha, local contrast and luminance guide placement independently.

The rasterizer uses spaced large characters and importance-sampled microglyphs. Each stroke keeps its parent glyph ID. Source warmth, depth and ink coverage control light. The rain activates a subset of those identities. Frames 23 through 93 use only the glyph strokes and their glow on the background. Static typography and a shared indexed palette let the differential writer stream the changing tile.

For Matrix and Points, the [banner command](banners.md) fits a portrait within its column and
prepares typography once. It samples at higher resolution to retain small
features, with extra room for Ghost. Each frame resizes the indexed light
field before color mapping. PNG uses the full ramp. GIF stores text once,
then writes only the changing area of the portrait with a fixed palette.

## Data flow

```text
Input portrait
    ↓
Image preprocessing
    ↓
Local portrait segmentation
    ↓
Visual representation
    ↓
Particle sampling ──→ Static rasterization → PNG
    ↓
Periodic motion → Indexed rasterization → GIF
```

## Responsibilities

- **Vision engine** — Normalize orientation, dimensions and color, then map
  the segmentation mask back to portrait coordinates.
- **Local inference runtime** — Load model weights, prepare model-specific
  inputs and execute segmentation locally. M1.2 uses MODNet and ONNX Runtime CPU.
  The [decision](decisions/0001-local-inference-strategy.md) remains proposed.
- **Rendering engine** — Reconstruct local luminance and facial contrast with
  seeded points or binary digits. Apply a two-scale glow and a color palette.
- **Motion engine** — Compute particle positions from time and seeded parameters.
  Sample a loop over one period, excluding the duplicate endpoint.
- **Composition engine** — Place each frame within the banner layout and
  apply typography, margins and motion clearance.
- **Export pipeline** — Encode each frame with explicit timing and
  bound dimensions, duration and frame count.
- **CLI and Python API** — Keep argument parsing, terminal output and exit
  codes in the CLI. Expose processing through Python functions as each stage
  becomes usable.

## Maintaining the model

MODNet upstream activity is limited. GitGhost loads a pinned ONNX graph
without executing upstream Python. Keep the [verified second source](matting.md#model-provenance)
and digest available, and run the numerical regression test before changing
the runtime. A replacement must address an observed rendering problem.
The [challenger comparison](research/modern-model-challengers.md) records
the quality and performance trade-offs.

## Design constraints

Keep inputs and intermediate data local. Avoid telemetry, mandatory accounts
and external inference. Make model acquisition explicit so users can distinguish
a download from processing their portrait.

Run segmentation once per portrait and reuse its output across frames.
Compare lightweight candidates on the same inputs and hardware. Measure
latency and peak memory before choosing acceleration paths or claiming support.

Record the seed, settings, model and software versions for repeatable runs.
Test rendering with fixed masks so visual changes can be isolated from
inference changes. Check reproducibility across devices before promising
identical pixels.

Start with direct function calls and explicit data. Introduce shared interfaces
only when multiple implementations demonstrate a need.
