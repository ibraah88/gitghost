# Portrait segmentation for GitGhost

Research snapshot · 19 December 2026 · [ADR 0001](../decisions/0001-local-inference-strategy.md)

**Start with MODNet on ONNX Runtime CPU for a single portrait.** It preserved
fine hair and attached accessories on examples where the smaller saliency
network lost detail. Its continuous opacity is useful for weighting future
particle samples. A soft segmentation score has a different meaning from
opacity. Neither establishes the correct foreground color at a translucent edge.

## Screening

Priorities in order were permission to ship, useful portrait detail, local CPU
execution and resource cost. We selected one purpose-built matte, a compact
saliency baseline and a person-specific segmentation baseline to isolate
different failure modes within three trials. No checkpoint above 200 MB was
downloaded. Sizes refer to one exact file each, excluding runtime and cache.
For untested files we used Hugging Face file metadata or release asset sizes.
An artifact's size can change across revisions and precisions.

| Checkpoint and source | Bytes | Architecture, purpose and output | Input and distribution |
|---|---:|---|---|
| [MODNet](https://arxiv.org/abs/2011.11961), [Xenova export](https://huggingface.co/Xenova/modnet/tree/fa2fa546052fba4c08921230a26cc69a333fca12/onnx) | 25,888,640 | MobileNetV2 with semantic, detail and fusion branches. Trimap-free portrait alpha. | Dynamic NCHW, spatial multiples of 32. PyTorch, ONNX. |
| [U²-Net](https://arxiv.org/abs/2005.09007), [u2net.onnx](https://github.com/danielgatis/rembg/releases/tag/v0.0.0) | 175,997,641 | Nested residual U-blocks, general salient-object map. Can include props. | U preprocessing below. PyTorch, ONNX. |
| [U²-NetP](https://github.com/xuebinqin/U-2-Net), same release, u2netp.onnx | 4,574,861 | Narrow nested U-blocks, small general saliency model. | U preprocessing. PyTorch, ONNX. |
| U²-Net Human, same release, u2net_human_seg.onnx | 175,997,641 | Full U²-Net trained for human segmentation. Foreground score for people. | U preprocessing. PyTorch, ONNX. |
| [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet/tree/ee8863f3d5a45cee9a24359528309b5b8b8ced06) | 444,473,596 | Hierarchical encoder, bilateral reference refinement. High-resolution dichotomous mask. | B preprocessing below. PyTorch/safetensors. |
| [BiRefNet portrait](https://huggingface.co/ZhengPeng7/BiRefNet-portrait/tree/e91ff64c3d4c3b10e661db76f05ee45c18e938a8) | 884,878,856 | Portrait specialization of the refinement network. Foreground score. | B preprocessing. PyTorch/safetensors. |
| [BiRefNet Lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite/tree/2ae66b9b0d60c56f52edeb37328a1fa5e425bfcc) | 177,634,392 | Swin-Tiny backbone with bilateral refinement. General foreground mask. | B preprocessing. PyTorch/safetensors. |
| [BRIA RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0/tree/6a88d6a65119856a743be87ec1e6bee6f08e1f93) | 884,878,856 | BiRefNet derivative trained for general background removal. Soft mask. | B preprocessing. PyTorch/safetensors, ONNX also listed. |
| [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting/releases/tag/v1.0.0), rvm_mobilenetv3_fp32.onnx | 14,975,696 | MobileNetV3 and recurrent decoder predict foreground RGB, alpha and state. | Dynamic RGB [0,1], zero initial state, tune [internal scale](https://github.com/PeterL1n/RobustVideoMatting/blob/master/documentation/inference.md) to 256–512. PyTorch, ONNX, fixed-size Core ML. |

All safetensors entries refer to `model.safetensors`. Reference resolutions are
recipes, not guarantees that arbitrary dimensions work.

- **MODNet** follows the [processor settings](https://huggingface.co/Xenova/modnet/blob/fa2fa546052fba4c08921230a26cc69a333fca12/preprocessor_config.json).
  Resize RGB bilinearly to short side 512, floor both axes to multiples
  of 32, map bytes to [-1,1]. Preserve the predicted range.
- **U** uses 320 × 320 RGB Lanczos, divides by image maximum, then applies
  ImageNet mean (0.485, 0.456, 0.406) and SD (0.229, 0.224, 0.225).
  Stretch the first fused prediction to [0,1] per image following
  [rembg](https://github.com/danielgatis/rembg/blob/main/rembg/sessions/u2net_human_seg.py).
  This can amplify weak detections. Both tested exports require fixed dimensions.
- **B** uses the [reference recipe](https://huggingface.co/ZhengPeng7/BiRefNet):
  RGB 1024 × 1024, divide by 255, ImageNet normalization, sigmoid on
  final logits and resize. Check individual export semantics before conversion.

## Rights and maintenance

This is an engineering screen. Verify the exact distribution and its notices
before packaging. The project's Apache license cannot grant third-party rights.

| Family | Code | Checkpoint and distribution decision | Activity signal |
|---|---|---|---|
| [MODNet](https://github.com/ZHKKKe/MODNet#license) | Apache-2.0 | Authors explicitly include models. [Xenova](https://huggingface.co/Xenova/modnet) labels its conversion Apache-2.0. Commercial reuse and redistribution permitted subject to license, retained notices, applicable NOTICE and change marking. Exclude demo GIFs. Confirm export lineage before mirroring. | Upstream last push May 2024, export updated October 2025. |
| [U²-Net, P and Human](https://github.com/xuebinqin/U-2-Net) | Apache-2.0 | External weights and third-party ONNX exports lack a separate unambiguous grant in the reviewed material. Do not clear commercial use or redistribution from the code license alone. | Last repository push June 2024. |
| [BiRefNet family](https://github.com/ZhengPeng7/BiRefNet) | MIT | Author explicitly permits commercial use of released weights under MIT. Keep copyright and permission notice on redistribution. Training-data assessment is the author's position. Review each conversion separately. | Active December 2026. |
| [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) | MIT for base BiRefNet. Separate wrapper grant unresolved. | Gated noncommercial access. Commercial use needs BRIA terms. No general right to rehost assumed. Exclude. | Card repository updated November 2026. |
| [RVM](https://github.com/PeterL1n/RobustVideoMatting) | GPL-3.0, commercial use possible with copyleft obligations on distribution | Separate checkpoint grant unclear. Avoid bundling code or weights pending review. Temporal state adds little for one photo. | Last repository push April 2024. |

Repository push and model-card dates are maintenance signals only.
Download URLs and SHA-256 pins for tested files are in the
[manifest](../../benchmarks/assets.json). Hashes identify bytes, not authorship.

The [pinned Xenova card](https://huggingface.co/Xenova/modnet/blob/fa2fa546052fba4c08921230a26cc69a333fca12/README.md)
links to ZHKKKe/MODNet and declares Apache-2.0. We tested the third-party
FP32 file `onnx/model.onnx`. The card does not establish the original training
checkpoint digest or a reproducible conversion command. Resolve that gap
before production acquisition or redistribution. For rembg release v0.0.0,
the P and Human export asset IDs were 85857953 and 85857916 respectively.
Their exact upstream training revisions remain unverified. The manifest
pins the measured exports by digest.

## Runtime and platform decision

| Runtime | Fit and limits |
|---|---|
| [ONNX Runtime](https://onnxruntime.ai/docs/get-started/with-python.html) | Standard CPU wheels, explicit execution provider, shared session API for all tested graphs. Selected. Check opset and output parity per export. |
| [PyTorch](https://pytorch.org/get-started/locally/) | Reference implementations and export verification on CPU, optional MPS on supported Apple hardware. More framework dependencies and model-specific Python. Audit custom HF code before loading. |
| [Core ML](https://github.com/apple/coremltools) | Possible Apple CPU/GPU/Neural Engine acceleration after conversion or via an execution provider. Operator coverage, dynamic dimensions and numerical parity need tests. No Linux or Windows baseline. |
| [MLX](https://github.com/ml-explore/mlx) | Apple unified-memory execution is attractive for repeated work. Would require an implementation and weight mapping for these graphs. No demonstrated advantage here. |
| [Magnitude](https://github.com/magnitudedev/magnitude) | Runs supported GGUF families with token generation and expert streaming between GPU, RAM and SSD. Its [catalog](https://magnitude.dev/models) includes DeepSeek V4.1 Flash and Qwen3.8 variants. Multimodal language support does not supply a dense alpha output. No documented arbitrary ONNX, safetensors or MODNet/U²-Net graph loader. Reject. |

**Compatibility by checkpoint.** MODNet, P and Human ran on macOS ARM64 CPU.
These three, standard U²-Net and RVM have plausible ONNX CPU paths on
Linux and Windows x64 and Apple Silicon. Only the three measured combinations
are verified. For each BiRefNet variant and BRIA, PyTorch CPU on all three
platforms is a candidate subject to dependency, device and precision changes
(use FP32 for unsupported half operations). No Metal, CUDA or Windows inference
was tested. M0 CI validates packaging only. No alternative runtime was timed.

[ORT privacy controls](https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md)
matter even for offline inference. Set `ORT_DISABLE_TELEMETRY=1` before import
and disable events via the API. A preliminary session emitted an identifier
warning before the opt-out was added. No inference service was used. This is
not a network audit. Check Windows legacy tracing separately and consider a
telemetry-free build if platform tests cannot establish the required behavior.

## Reproduction

Use macOS or Linux with curl and uv. Python's resource module measures peak
RSS on these platforms. Windows needs a separate memory sampler. Start in
the repository root. Download only after reviewing the asset sources. The
first loop verifies hashes and writes visual outputs in a fresh directory.
Subsequent loops need no network. Run sequentially with other workloads idle.

```bash
set -e
scripts="$PWD/benchmarks"
cd "$(mktemp -d)"
uv venv --python 3.12.16
uv pip install onnxruntime==1.32.0 numpy==2.5.5 pillow==13.0.0 \
  flatbuffers==26.12.11 packaging==26.4 protobuf==7.37.1
export ORT_DISABLE_TELEMETRY=1
for model in modnet u2netp u2net_human_seg; do
  .venv/bin/python "$scripts/portrait.py" "$model" --fetch --render
done
for i in 1 2 3; do
  for model in modnet u2netp u2net_human_seg; do
    .venv/bin/python "$scripts/portrait.py" "$model" > "$model-$i.jsonl"
  done
done
.venv/bin/python "$scripts/summary.py"
```

All three used the same six installed wheels, no compiler, training framework,
GPU toolkit or custom model code. Each adds one ONNX file. The Human file
costs substantially more to cache. Rerunning the render step overwrites
outputs. Remove a failed partial download before retrying.

## Fixtures and visual review

No ground truth. These are qualitative observations from matched grids and
native crops. Each row shows original, grayscale prediction, extraction on
white and a turquoise composite. Inspect the separate original-resolution
RGBA and alpha PNGs for edges. Color under transparent pixels is still source
RGB. A cutout is not a redacted photo.

| Source, size and rights | Evidence |
|---|---|
| NASA, [Eileen Collins via scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut), 512 × 512, public domain | Tilted head, short light hair, bright suit, busy scene. MODNet keeps the helmet but perforates parts near the lower suit. P leaks the flag at left. Human removes the helmet and clips the adjacent sleeve. |
| US Navy, [Grace Hopper](https://commons.wikimedia.org/wiki/File:Grace_Hopper.jpg), 517 × 606, public domain | Glasses and face remain recognizable in all three. P fades the white cap and leaves a faint star. MODNet and Human keep a more solid cap. |
| US Congress, [Marcia Fudge](https://commons.wikimedia.org/wiki/File:Marciafudge.jpg), 675 × 825, public domain | Even studio background, glasses, long dark hair. MODNet retains wisps at the crown with some translucency. Both U variants smooth them into a continuous contour. Interior eyeglasses survive, lens transparency is unverified. |
| Pete Souza, White House, [Barack Obama](https://commons.wikimedia.org/wiki/File:President_Barack_Obama.jpg), 2687 × 3356, US public domain | Short textured hair, flags, crossed arms. All isolate the face and torso. P softens the ears. MODNet leaves a less regular sleeve edge than Human. |
| Dorothea Lange, [Migrant Mother, LC-DIG-fsa-8b29516](https://www.loc.gov/pictures/collection/fsa/requests.html), 821 × 1024, Library of Congress, no known restrictions | Side gaze, turned heads, shadows, grayscale and occlusion. MODNet leaves holes through clothing. P loses much of the torso. Human includes the group and fades the bottom. None reliably isolates the central sitter. |

The last image is an out-of-scope stress test. Coverage of profiles, curls,
backlighting and glasses crossing the silhouette remains weak. Public-domain
status does not imply endorsement. No fixtures or derived images ship here.

## Measurements

Apple M4 Pro, 24 GiB, arm64, macOS 26.5.2, CPython 3.12.16, ONNX Runtime
1.32.0 CPUExecutionProvider, four intra-op threads, batch one. Fresh process
for each checkpoint per round. Three rounds in fixed order after a pilot.
File hashes were checked before session creation, so the OS file cache may
be warm. Initialization includes graph load and optimization. First run is
the first session call on Collins. Report medians for three starts and the
largest process high-water mark including Python, decoding and buffers.
No rendering or file output in timed loops.

For each input discard one initial call then time 20 iterations per process.
Each stage has 300 warm samples per model, equally weighted across five
images. Report median / linear p95 in milliseconds. Decode and EXIF correction
precede timing. Preprocessing includes tensor layout. Inference returns all
outputs. Postprocessing includes 8-bit conversion and bilinear restoration to
source size. Percentiles describe repeated calls on this host, not new subjects.

| Model | Init | First | Pre | Warm inference | Post | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| MODNet | 14.53 | 75.45 | 2.50 / 12.98 | 81.78 / 91.67 | 1.17 / 9.55 | 485.6 |
| U²-NetP | 23.09 | 91.74 | 3.96 / 29.96 | 56.05 / 63.53 | 0.88 / 8.73 | 853.5 |
| U²-Net Human | 46.50 | 698.82 | 3.99 / 29.74 | 171.56 / 199.47 | 0.88 / 8.88 | 1747.8 |

| Portrait | MODNet W × H | MODNet warm | P warm | Human warm |
|---|---|---:|---:|---:|
| Collins | 512 × 512 | 67.82 / 82.38 | 55.96 / 82.11 | 171.40 / 193.58 |
| Hopper | 512 × 576 | 82.37 / 87.99 | 55.37 / 59.98 | 171.77 / 204.97 |
| Fudge | 512 × 608 | 85.73 / 98.19 | 55.40 / 58.90 | 171.24 / 183.41 |
| Obama | 512 × 608 | 82.53 / 92.77 | 57.31 / 63.55 | 171.76 / 189.90 |
| Lange | 512 × 608 | 83.39 / 89.03 | 56.03 / 62.71 | 171.47 / 204.46 |

Both U variants used 320 × 320 throughout. The comparison measures practical
recipes at different pixel budgets. It cannot isolate architectural efficiency.
First-call and warm results differ in input mix. P has the smallest file and
fastest warm median, yet its peak process memory exceeds MODNet's here.
Peak RSS includes the interpreter, runtime, activations and image buffers.
It cannot measure weight memory in isolation. Timings and memory apply only
to the tested hardware and configuration. Five photographs cannot establish
general segmentation accuracy. Linux and Windows inference remain unverified.

## Optional geometry and depth

- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
  combines detection and face mesh regression. Its 478 landmarks, optional
  blendshapes and transforms could anchor facial motion. Supply an oriented
  RGB image to the task. The [float16 v1 bundle](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
  is 3,758,596 bytes by HTTP metadata. [Code](https://github.com/google-ai-edge/mediapipe)
  is Apache-2.0. Verify bundle rights and desktop wheel availability separately.
  Face geometry cannot recover the hair or clothing silhouette.
- [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2)
  combines a ViT-S encoder and DPT decoder. Its relative depth could drive
  parallax. Use the reference image transform with size 518 and patch-aligned
  dimensions. [Small weights](https://huggingface.co/depth-anything/Depth-Anything-V2-Small/tree/03876f8651c73a60fe4c2c48294e09fcb6838fcf)
  are 99,218,434 bytes in PyTorch. Code and Small are Apache-2.0, while
  Base/Large/Giant weights are CC BY-NC 4.0. Depth alone cannot assign opacity.

Neither was executed or selected as a dependency.
