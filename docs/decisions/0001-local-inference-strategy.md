# 0001 — Local portrait inference

**Proposed** · 19 December 2026 · [Evidence and reproduction](../research/portrait-segmentation.md)

## Context

GitGhost needs a single portrait matte before procedural rendering. A missing
strand or background patch can become a visible cluster of particles. Reusing
one matte makes warm throughput less important than useful boundaries, first
call cost and memory. The M1.2 branch implements a local trial.

## M1.2 evidence

The [upstream ONNX file and the pinned mirror](../matting.md#model-provenance)
are byte-identical. Local tests exercise acquisition, continuous alpha, PNG
output and CPU inference with network access denied. CI requires real inference on three platforms.
Independent privacy checks on Linux and Windows and reference-quality
evaluation remain open.
The experimental CLI is available from source pending those gates.

## Decision under evaluation

Trial the pinned Xenova MODNet ONNX graph with ONNX Runtime CPU and four
intra-op threads as a starting measurement configuration. Keep continuous
alpha at source resolution. Do not require acceleration, geometry or depth.
Make downloads explicit, show size and license, verify the digest before
session creation and allow a local file for offline use. Avoid implicit
network fallback. Never upload portraits or log their paths.

In the original M1.1 trial, MODNet had the lowest measured peak RSS and first-call median. It retained
fine hair and the uniform cap better than P, which won on warm latency and
download size. Human offered a clean group silhouette but removed a prop and
cost more memory. Standard U²-Net duplicates the saliency question at greater
size. The [follow-up comparison](../research/modern-model-challengers.md)
supports retaining MODNet FP32 for v0.1.0. Reconsider BiRefNet-V2 Lite for
silhouette quality or PP-MattingV2 for performance only when rendering
demonstrates a need. Limited upstream activity makes verified source
availability and numerical regression checks important for runtime upgrades.

## M1.2 scope and acceptance gates

1. Verify checkpoint provenance, retain notices and test hash mismatch,
   missing-file and offline behavior. No bundled checkpoint by default.
2. Build one internal RGB-to-alpha path. Bound decoded pixels and long-edge
   growth, handle EXIF and unusual aspect ratios, and check finite output,
   original dimensions and [0,1] range. Compare float output to the pinned
   reference before preview quantization.
3. Test CPU installation and inference on Linux, Windows and Apple Silicon.
   Verify telemetry is disabled before runtime initialization and check for
   outbound traffic in a clean process on each platform.
4. Review licensed edge cases including tight curls, true profiles, backlight,
   empty scenes and overlapping people. Obtain reference mattes for boundary
   and alpha error measurements. Specify behavior for unsupported scenes.
5. Reassess before releasing the experimental command. Keep rendering,
   animation, alternate runtimes and automatic model selection out of scope.

The visual review supports a prototype. It cannot establish population
accuracy, actual particle quality, platform parity or a memory guarantee.
