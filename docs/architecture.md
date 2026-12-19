# Architecture

M0 provides two entry points to the same Typer application. Both read the
installed package version from distribution metadata. The CLI accepts no
portrait input and performs no inference. The design below describes future work.

## Planned data flow

```text
Input portrait
    ↓
Image preprocessing
    ↓
Local portrait segmentation
    ↓
Visual representation
    ↓
Procedural rendering
    ↓
Motion generation
    ↓
Banner composition
    ↓
Media export
```

## Responsibilities

- **Vision engine** — Normalize orientation, dimensions and color, then map
  the segmentation mask back to portrait coordinates.
- **Local inference runtime** — Load model weights, prepare model-specific
  inputs and execute segmentation locally. Model and runtime selection
  remain open pending quality, licensing and resource measurements.
- **Rendering engine** — Use portrait colors and the mask to build a visual
  representation, initially a set of particles. Render a static reconstruction
  independently of the model that produced the mask.
- **Motion engine** — Compute particle positions from time and seeded parameters.
  Sample a loop over one period, excluding the duplicate endpoint.
- **Composition engine** — Place each frame within the banner layout and
  apply typography, margins and visual presets.
- **Export pipeline** — Encode composed frames with explicit timing and
  validate dimensions, duration and output size.
- **CLI and Python API** — Keep argument parsing, terminal output and exit
  codes in the CLI. Expose processing through Python functions as each stage
  becomes usable.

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
