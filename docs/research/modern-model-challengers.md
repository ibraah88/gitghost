# GitGhost · Modern model challengers, 19 December 2026

**Retain MODNet for M1.2.** BiRefNet-V2 Lite is the strongest candidate for
clean object silhouettes here. It improves some difficult inputs but cannot
establish better physical alpha. PP-MattingV2 is the only direct alpha
challenger tested and repeatedly leaves unwanted foreground fragments.
See [raw samples](../../benchmarks/challengers.csv) and [reproduction](#reproduction).
This research uses Meta DINOv3 through BiRefNet-V2.

| Graph | ONNX bytes | Init ms | First ms | Warm p50 / p95 ms | Peak RSS MiB | Median intermediate area |
|---|---:|---:|---:|---:|---:|---:|
| mod · MODNet | 25,888,640 | 44.8 | 104.7 | 91.0 / 110.7 | 792.1 | 2.20% |
| pp · PP-MattingV2 | 35,947,281 | 35.4 | 48.2 | 43.1 / 62.6 | 630.3 | 1.32% |
| v1 · BiRefNet Lite | 180,666,557 | 363.6 | 1188.5 | 1061.7 / 1182.0 | 5850.5 | 0.87% |
| v2 · BiRefNet-V2 Lite | 143,916,968 | 120.7 | 3316.4 | 2197.8 / 2514.4 | 4799.9 | 0.69% |

The models ran sequentially in order mod, v2, v1, pp. Session initialization
includes loading each graph from disk. All ten MODNet maps matched the
existing M1.2 8-bit references pixel for pixel. Review intermediate area only
as a description of map softness. No segmentation or matting accuracy inferred.

## What changes visually

- Watkins and Fudge show sharper curl outlines
  with V2 but abrupt gaps between strands. MODNet gives softer crown
  transitions, with a possible halo. Hopper retains
  eyeglasses across methods. PP leaves a detached flag fragment on the left.
- Jemison favors both BiRefNets for clean separation from
  the flag. PP disconnects fingers. Hadfield also shows flag
  leakage with PP. On Collins Lite removes the helmet,
  PP cuts out the reflection and V2 retains the helmet with a cleaner suit.
- Backlighting favors the BiRefNets for torso continuity and
  profile. MODNet fades below the chest. PP spreads along the lower edge.
- Obama is broadly similar. The
  wide crop exposes PP leakage. Lange remains
  unsuitable for selecting one person across all graphs.

For particles, stray components would seed unrelated clusters, while hard
confidence boundaries can remove density gradients. These are engineering
expectations, not measured rendering results. Require matched alpha references
and a downstream visual comparison before switching.

## Maintenance and migration

- [MODNet](https://arxiv.org/abs/2011.11961), November 2020 preprint,
  AAAI 2022. MobileNetV2 semantic/detail/fusion. Default branch last commit
  July 2022, repository push May 2024, no GitHub releases observed. The
  main risks are artifact availability and future ORT compatibility. Retain
  the digest, test known inputs before runtime updates and keep a verified
  fallback source with notices. Production does not execute upstream Python.
- [PP-MattingV2](https://github.com/PaddlePaddle/PaddleSeg/releases/tag/v2.7.0),
  November 2022. STDC1, double pyramid pooling and spatial attention. Last
  implementation change found April 2024. The December 2026 ONNX conversion
  is recent. Low tensor migration cost, but verify conversion and rights.
- [BiRefNet](https://arxiv.org/abs/2401.03407), January 2024. Lite released
  August 2024, Swin-Tiny and bilateral refinement. Active December 2026.
  MIT notices required. Native DeformConv support needs target platform tests.
- [BiRefNet-V2](https://arxiv.org/abs/2611.11272), November 2026. DINOv3-S+
  and revised bilateral refinement. Weights release December 2026, active
  repository. Both Lite variants require reworking tensor preparation,
  logit interpretation, regression fixtures and memory budgets. V2 additionally
  requires DINOv3 compliance. All graphs ran on macOS ARM64 CPU only.
- Screened [withoutBG](https://huggingface.co/withoutbg/withoutbg-openweights-onnx).
  Its 104,110,432-byte matte component requires a 350,403,090-byte backbone
  under custom terms. Excluded before acquisition. No model exceeded 200 MB
  among the tested downloads. No migration recommended.

## Reproduction

Use macOS or Linux with curl and the locked GitGhost environment. The
[script](../../benchmarks/challengers.py) shares the original benchmark's
[asset manifest](../../benchmarks/assets.json) and verifies the
[additional pinned files](../../benchmarks/challengers.json). Review the
licenses below before running. Start at the repository root. All outputs
go to a fresh directory outside Git.

```bash
set -e
uv sync --locked
source .venv/bin/activate
script="$PWD/benchmarks/challengers.py"
cd "$(mktemp -d)"
for graph in mod v2 v1 pp; do
  python "$script" "$graph" --fetch
done
```

Omit `--fetch` to reuse verified local assets. One CSV per graph records
timings and peak RSS. The original measurements predate packaging the
script for replay. The packaged script also verifies and prepares fixtures
inside the process, so its RSS can include that work. Compare restored PNG
maps at original dimensions. For a composite, use the map as the alpha
channel over RGB (20, 223, 186). No fixture or model is bundled here.

## Question

Would a replacement improve the single-portrait cutout used for later particle
sampling? Inspect acquisition of the subject, continuity at fine hair, facial
contours and holes or background clusters before considering runtime. No
particle rendering or model training was performed.

## Protocol

Apple M4 Pro, 24 GiB, macOS 26.5.2 arm64, CPython 3.12.16, ONNX Runtime
1.32.0 CPUExecutionProvider, four intra-op threads, NumPy 2.5.5 and Pillow
13.0.0. ONNX telemetry disabled before import and via API. One fresh process
per graph, same ordered inputs, batch one. One excluded call and three warm
calls per image. The CSV records all four durations. Pool the 30 warm times
per graph and compute linear p50 and p95. The first excluded call is the
first session invocation. Times cover session.run only. File loading, conversions,
resizing, saving, import and session construction are outside this interval.
The maximum macOS ru_maxrss includes the whole process, preprocessing,
retained arrays and 8-bit PNG writing. It is not the memory footprint of weights.
One process per model provides a screening estimate, not confidence intervals.
No GPU claims or extrapolation to other machines.

All ten fixtures are the existing local M1.2 inputs. Compare MODNet and
PP-MattingV2 using GitGhost's aspect-preserving 512 short edge, 1024 long
edge cap, stride-32 padding, RGB [-1,1]. For both BiRefNet graphs use the
documented fixed RGB 1024 square, bilinear, ImageNet mean and SD, sigmoid
after logits. The fixed square can distort a wide crop. Undo padding, restore
float maps bilinearly and apply source opacity. Match model recipes, not
pixel counts. Only MODNet and PP-MattingV2 aim to infer opacity. A soft
segmentation score may reflect uncertainty. It does not specify foreground
coverage. We inspected turquoise composites, grayscale maps and native crops. The intermediate area column measures the fraction of restored 8-bit
pixels from 26 through 229 inclusive, affected by resizing, silhouette size,
leakage and blur. It is neither accuracy nor a proxy for better matting.
No ground-truth alpha for these photographs.

## Artifacts

- [MODNet](https://huggingface.co/Xenova/modnet/blob/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx)
  matches the [upstream ONNX file](https://github.com/ZHKKKe/MODNet/tree/28165a451e4610c9d77cfdf925a94610bb2810fb/onnx)
  verified in M1.2. Apache-2.0 code and weights.
- [PP-MattingV2 Human](https://huggingface.co/t04glovern/ppmattingv2-human-onnx/tree/4bf7a0e78b8bd81d1c3e6560a1471d91251374c1)
  community export of PaddleSeg's STDC1 human graph. Apache-2.0 project and
  export card. Source archive digest and paddle2onnx recipe in the card.
  No independent conversion parity or separate source archive rights review.
- [BiRefNet Lite](https://huggingface.co/AssetFurnace/birefnet-lite-onnx/tree/7d8f1d2b2bb8ece3c6feeefc1a10682fd5de53b0)
  community FP32 opset 19 native DeformConv export, MIT per exporter and
  [upstream](https://github.com/ZhengPeng7/BiRefNet), based on
  ZhengPeng7/BiRefNet_lite at aa62cd87eafb9cc43056d08ef3615a14628b831d.
- [BiRefNet-V2 Lite DIS5K](https://huggingface.co/ZhengPeng7/BiRefNet-V2_lite-DIS5K/tree/d7cd1a5619e74af544957590039dcc3268f68eab/onnx)
  official model.onnx. This evaluation uses Meta DINOv3 materials through
  the DINOv3-S+ backbone. MIT for the BiRefNet-V2 work, additional
  [DINOv3 agreement](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
  including use restrictions, agreement on redistribution and acknowledgment
  when publishing results. No weights are included here.

## Image credits

NASA photographs of [Jessica Watkins](https://commons.wikimedia.org/wiki/File:Jessica_Watkins_official_portrait.jpg),
[Chris Hadfield](https://commons.wikimedia.org/wiki/File:Individual_Portrait_of_Astronaut_Chris_Hadfield.jpg),
[Mae Jemison](https://commons.wikimedia.org/wiki/File:Mae_Jemison_-_Official_portrait_of_1987_astronaut_candidate.jpg)
and [Eileen Collins](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut).
[Grace Hopper](https://commons.wikimedia.org/wiki/File:Grace_Hopper.jpg), US Navy.
[Marcia Fudge](https://commons.wikimedia.org/wiki/File:Marciafudge.jpg), US Congress.
[Barack Obama](https://commons.wikimedia.org/wiki/File:President_Barack_Obama.jpg),
Pete Souza, White House. US public domain.
[Migrant Mother](https://www.loc.gov/pictures/collection/fsa/requests.html),
Dorothea Lange, Library of Congress LC-DIG-fsa-8b29516, no known restrictions.
[Backlighting portrait](https://commons.wikimedia.org/wiki/File:Backlighting_portrait.jpg)
by Guillermo Carlos Gómez, resized, cropped, masked and composited.
Backlighting adaptations used in the review are covered by [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The first three NASA photos and backlit portrait used the M1.2 1200 px
maximum-edge copies. Wide is a 960 × 240 crop of Watkins.
