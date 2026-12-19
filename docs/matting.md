# Local portrait matting

Install from source with Python 3.12 and `uv sync --locked`. The two commands
below separate network acquisition from image processing.

```bash
uv run gitghost models download
uv run --offline gitghost matte portrait.jpg -o cutout.png --alpha-output alpha.png
```

Use new paths in existing directories. Omit the alpha option for a single
RGBA PNG. The grayscale file matches its 8-bit alpha channel. Transparent
pixels retain source RGB, so never use this output to redact sensitive content.

## Model provenance

The [MODNet authors' ONNX instructions](https://github.com/ZHKKKe/MODNet/blob/28165a451e4610c9d77cfdf925a94610bb2810fb/onnx/README.md)
credit @manthan3C273 and link an
[ONNX export of the photographic portrait checkpoint](https://drive.google.com/file/d/1cgycTQlYXpTh26gB9FTnthE7AvruV8hd/view).
We downloaded it independently and compared it byte for byte with the
[pinned Xenova file](https://huggingface.co/Xenova/modnet/blob/fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx).
Both are 25,888,640 bytes with SHA-256
`07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9`.
This resolves artifact identity without assuming an independent conversion
by Xenova. We did not reproduce training or re-export the PyTorch checkpoint.

The [authors explicitly license the models](https://github.com/ZHKKKe/MODNet/blob/28165a451e4610c9d77cfdf925a94610bb2810fb/README.md#license)
under [Apache-2.0](https://github.com/ZHKKKe/MODNet/blob/28165a451e4610c9d77cfdf925a94610bb2810fb/LICENSE).
The [mirror card](https://huggingface.co/Xenova/modnet/blob/fa2fa546052fba4c08921230a26cc69a333fca12/README.md)
agrees. No separate NOTICE was found at that upstream commit. Preserve the
license, attribution, applicable notices and change disclosures if redistributing.
GitGhost ships no weights. Its download command fetches the unchanged ONNX file
from Hugging Face and follows its storage redirects.

## Cache and Python API

The download command prints the verified file path. The default directory is
`~/Library/Caches/gitghost` on macOS, `%LOCALAPPDATA%/gitghost` on Windows
and `$XDG_CACHE_HOME/gitghost` (default `~/.cache/gitghost`) on Linux.
Downloads use a temporary directory on the same filesystem and replace the
cache entry only after size and SHA-256 verification. Run the same command
to repair a damaged entry. Delete the file to reclaim disk space.

```python
from pathlib import Path
from gitghost.matting import PortraitMatte

engine = PortraitMatte()  # Or supply a Path to the identical ONNX file.
rgba, alpha = engine.matte(Path("portrait.jpg"))
```

Reuse the engine across inputs. It passes verified bytes to one CPU session.
The returned Pillow image and float32 NumPy array share oriented dimensions.
Alpha has shape (height, width) and range [0, 1].

## Image contract

- Single-frame JPEG or PNG, up to 16,000,000 pixels, 8192 per side and
  4:1 aspect ratio in either direction. EXIF orientation precedes conversion
  to RGBA. Grayscale is expanded to RGB. Source metadata, including ICC profiles, is discarded. Convert color-managed inputs to sRGB first.
- Composite over neutral gray for inference to suppress hidden color. Follow
  the [upstream input convention](https://github.com/ZHKKKe/MODNet/blob/28165a451e4610c9d77cfdf925a94610bb2810fb/onnx/inference_onnx.py)
  for RGB, NCHW float32, [-1,1] and stride 32. Our bounded Pillow variant
  scales uniformly toward a 512-pixel short edge with a 1024-pixel long-edge
  cap. Bilinear resizing and bottom/right edge padding avoid independently
  rounding both axes down as in the research prototype.
- Remove padding, resize float alpha bilinearly and clamp. Multiply by source
  opacity so transparent regions stay transparent. Only PNG and RGBA previews
  round to 8 bits. No threshold or subject selection is applied.

## Visual review

![Chris Hadfield before and after matting](examples/hadfield.jpg)

[Chris Hadfield](https://commons.wikimedia.org/wiki/File:Individual_Portrait_of_Astronaut_Chris_Hadfield.jpg)
and [Jessica Watkins](https://commons.wikimedia.org/wiki/File:Jessica_Watkins_official_portrait.jpg)
in the README are NASA public-domain photographs. Both pairs show a resized
source and the actual GitGhost extraction over navy. No endorsement is implied.

Local inspection covered the [five research fixtures](research/portrait-segmentation.md#fixtures-and-visual-review)
and four additional photographs resized to a 1200-pixel maximum edge before
processing. We also cropped Watkins to 960 × 240. The API preserved that
aspect ratio and output dimensions. Larger originals exceeded the pixel cap.

- Watkins retained the textured hair silhouette, Hadfield the moustache and
  most of the helmet. The boundary below the helmet was uneven. Glasses
  remained visible on Fudge and Hopper.
- [Mae Jemison, NASA](https://commons.wikimedia.org/wiki/File:Mae_Jemison_-_Official_portrait_of_1987_astronaut_candidate.jpg)
  retained an unwanted patch of flag next to the shuttle.
- [Backlighting portrait, Guillermo Carlos Gómez](https://commons.wikimedia.org/wiki/File:Backlighting_portrait.jpg)
  exposed holes around the bun and a fading lower contour. Resized, matted
  and composited adaptations retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- The Lange group image included multiple people with gaps in clothing.
  Use a single, well-lit subject. No primary-person selection is implemented.

On the 512 × 512 Collins fixture, we also compared the returned float alpha
to a direct run of the authors’ ONNX file using RGB divided by 127.5 minus
one. Maximum absolute difference was zero on this host. This checks one
unscaled input and says nothing about semantic accuracy.

These are qualitative findings for the visual examples. No verified ground-truth alpha was available
for these photographs. Shape, range and repeated-output tests measure software
behavior, not boundary accuracy.

## Privacy and validation

The package import does not initialize ONNX Runtime. Session creation sets
`ORT_DISABLE_TELEMETRY=1` before importing ORT and disables telemetry events
through its API. In a shared process that imports ORT first, set the variable
before process startup. See [runtime controls](https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md).
Use a fresh process for isolation. Windows legacy tracing needs separate review.

After explicit acquisition on macOS, we ran import, the real integration test
and CLI export under `sandbox-exec -p '(version 1)(allow default)(deny network*)'`.
A control TCP connection to loopback failed with EPERM. The CLI produced identical
RGBA and grayscale PNG bytes to the unrestricted local Collins run. This
demonstrates operation without network access under that policy. It cannot
establish absence of attempted connections or behavior on every host.

Run `uv run pytest` for fast tests and, after acquisition,
`uv run pytest tests/integration_modnet.py` for real inference on a synthetic
RGBA fixture and the NASA Watkins source half of the README example.
Missing weights fail the suite. The synthetic test blocks Python socket
connects only. CI runs both tests on Linux, macOS and Windows.

The numerical test compares 16 spatial mean opacities to the ONNX Runtime
1.32.0 Apple Silicon baseline. A one percentage point absolute tolerance
per cell allows small CPU and JPEG decoding differences while catching
large shifts in foreground position or opacity. It cannot detect all
edge changes. Inspect unexpected drift before updating the reference.

## Performance

Apple M4 Pro, 24 GiB, macOS 26.5.2 arm64, Python 3.12.16, ONNX Runtime 1.32.0
CPUExecutionProvider, four intra-op threads, NumPy 2.5.5 and Pillow 13.0.0.
Three fresh processes each measured one session and 20 warm runs per research
image following one excluded call per image. The median session setup including
verification and runtime import was 39.91 ms. Median first inference on Collins
was 67.42 ms. Median first decode-through-export was 91.13 ms excluding setup.

| Warm stage, 300 samples | Median ms | p95 ms |
|---|---:|---:|
| Decode, orient and convert | 2.32 | 22.62 |
| Preprocess | 2.73 | 20.09 |
| Inference | 83.86 | 99.20 |
| Restore alpha and assemble RGBA | 1.78 | 27.08 |
| Write RGBA PNG | 35.99 | 565.80 |
| Decode through PNG close | 133.73 | 725.81 |

Totals are measured per call, excluding CLI startup and optional grayscale
export. The benchmark calls the same processing stages separately for timing.
M1.1 inference alone measured 81.78 / 91.67 ms with different input rounding.
The largest portrait (2687 × 3356) took a median 560.24 ms to encode out of
712.96 ms total. PNG size and encoding dominate its tail latency.

Peak process RSS was 759.4 MiB versus 485.6 MiB in M1.1. The new loop keeps
full-resolution RGBA and float alpha buffers and writes PNGs. Fresh single-image
API processes without export peaked at 264.1 MiB for Collins and 549.5 MiB for
the largest image. These checks show sensitivity to source resolution. They
do not isolate every allocation or establish a memory ceiling.

To reproduce on macOS or Linux, first install the model. In the verified
[M1.1 asset directory](research/portrait-segmentation.md#reproduction), run
the following with the GitGhost project environment activated and `scripts`
pointing to the checkout's benchmarks directory.

```bash
for i in 1 2 3; do
  python "$scripts/pipeline.py" > "run$i.jsonl"
done
```

Each JSONL file records setup and the first call, then warm arrays in table
order and peak RSS. Pool warm rows and apply NumPy linear percentiles along
axis zero. Use the maximum RSS and medians across the three starts.
