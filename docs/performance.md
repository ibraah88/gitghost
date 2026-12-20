# Performance and resource limits

The reference is commit `a27aff47453ff4d0c671ab74094df0d2ecc589e7`. Tests used the [credited project JPEG](assets/CREDITS.md), 1000 × 1500 pixels, seed 42, Apple M4 Pro, 24 GiB, macOS 26.5.2 arm64, CPython 3.12.16, NumPy 2.5.5, Pillow 13.0.0 and ONNX Runtime 1.32.0 with CPUExecutionProvider and four intra-op threads. Model weights were cached before each run. These figures apply to this setup.

## Process measurements

Medians from separate CLI processes, measured from launch to exit. Cold means a new process and session, with no attempt to flush the OS file cache. Each row has three samples except the Cinematic GIF with five. RSS is the median of per-process high water marks. The samples are too few for useful tail estimates.

| Operation | Pixels | Particles | Baseline ms | Updated ms | Baseline / updated RSS MiB | Bytes |
|---|---|---:|---:|---:|---:|---:|
| CLI version | — | — | 121.4 | 125.6 | 46.6 / 46.9 | — |
| Matte PNG | 1000 × 1500 | — | 401.3 | 405.0 | 404.9 / 403.8 | 1,862,571 |
| Matrix PNG | 1067 × 1600 | 10,824 | 361.5 | 360.0 | 407.8 / 409.3 | 756,470 |
| Points PNG | 1067 × 1600 | 32,301 | 374.1 | 359.7 | 407.2 / 406.2 | 804,305 |
| Matrix Ghost | 533 × 800 | 2,712 | 760.7 | 786.0 | 409.2 / 408.9 | 8,431,127 |
| Matrix Flow | 533 × 800 | 2,712 | 754.6 | 771.5 | 407.3 / 406.5 | 8,371,065 |
| Points Pulse | 533 × 800 | 8,120 | 746.5 | 764.3 | 407.9 / 409.3 | 7,119,592 |
| Cinematic PNG | 1080 × 360 | 6,000 | 475.3 | 395.0 | 426.0 / 426.4 | 183,256 |
| Cinematic GIF | 1080 × 360 | 6,000 | 1,275.5 | 894.3 | 444.4 / 442.1 | 4,279,993 |

Only Cinematic changed. Results for unchanged commands illustrate run-to-run variation. A separate five-process run measured 871.0 ms for Cinematic GIF. The 120-frame hero matched the baseline byte for byte, as did the static PNG. Four additional comparisons using the earlier fixture typography matched every decoded RGB pixel and frame delay across 480 frames. This is a local regression check. Font rasterization and floating point results may vary across environments.

## Stage measurements

Before optimization, three fresh processes per motion effect gave these medians for the 60-frame loops. The encoding column includes file writes and excludes motion and raster work.

| Effect | Motion ms/frame | Raster ms/frame | GIF and I/O ms/loop |
|---|---:|---:|---:|
| Ghost | 0.050 | 5.154 | 169 |
| Flow | 0.045 | 5.096 | 164 |
| Pulse | 0.058 | 5.391 | 173 |

Model initialization including verification took 37.4 and 39.7 ms in the Matrix and Points benchmark processes. A separate warm test excluded one first call and used 20 samples per stage. The p95 is descriptive and sensitive to individual slow calls.

| Warm stage | Median ms | p95 ms |
|---|---:|---:|
| Decode and orient | 2.84 | 4.86 |
| Tensor preparation | 5.08 | 5.38 |
| MODNet inference | 109.99 | 123.80 |
| Base64 encoding alone | 0.107 | 0.278 |
| Matrix through PNG | 178.7 | 272.3 |
| Points through PNG | 178.9 | 194.0 |

The warm static runs measured 0.43 / 1.30 ms for sampling, 19.92 / 20.28 ms for rasterization and 30.60 / 29.90 ms for PNG encoding and writes (Matrix / Points). Each reused one session. The renderer already performs one inference per animation. No model or thread changes were needed.

## Cinematic profile

One cProfile run per version in milliseconds. Cumulative rows overlap. The profile includes instrumentation overhead and excludes CLI startup.

| Operation | Before | After |
|---|---:|---:|
| Canvas and typography | 6 | 5 |
| Framing and grading | 21 | 17 |
| Particle preparation | 148 | 73 |
| Spatial sampling | 45 | 43 |
| Glyph stamps | 90 | 19 |
| Motion | 28 | 16 |
| Digital raster including motion | 707 | 337 |
| Subpixel accumulation | 205 | 111 |
| Palette quantization | 48 | 45 |
| GIF frame encoding | 94 | 90 |

Payload index sampling took less than 1 ms and stream writes took about 4 ms before optimization. The export now rasterizes the stationary digital portrait once and reuses it through both blends. Motion still evaluates the intervening frames individually. This removes 43 of 101 digital raster calls. A single font per size replaces repeated font loads. All three color channels share the same highlight calculation.

The original bounded read requested 64 MiB even for the 179,741-byte JPEG. Checking the opened file size first reduced the traced peak on a separate second export from 67,118,056 to 48,794,617 bytes. A one-byte overread detects size changes. Same-length concurrent writes are not detected. The Python allocation tracer misses native allocations in libraries including ONNX Runtime, NumPy and Pillow. Process RSS showed little change. The 25.9 MB model file alone cannot predict runtime memory.

## Reproduction

Use an activated locked environment on macOS or Linux with the verified model already acquired. Run from the repository root with the same JPEG. For baseline measurements, use the same benchmark drivers against an environment installed from the reference commit.

```bash
python benchmarks/cold_start.py 34747810.jpg
python benchmarks/cinematic.py 34747810.jpg
python benchmarks/render.py 34747810.jpg matrix 1600 1
python benchmarks/render.py 34747810.jpg points 1600 1
python benchmarks/motion.py 34747810.jpg ghost.gif ghost 800 15
python benchmarks/motion.py 34747810.jpg flow.gif flow 800 15
python benchmarks/motion.py 34747810.jpg pulse.gif pulse 800 15
```

Use new GIF paths for each repetition. The cold driver checks repeatability inside a temporary directory. The profile prints function names and aggregate timings. Neither driver prints the payload. Prefer public fixtures. Base64 provides neither encryption nor anonymity.

## Failure boundaries

[Image validation](matting.md) bounds dimensions before decoding. Cinematic additionally caps source bytes at 64 MiB, uses a fixed working tile and streams frame differences. The encoder retains a canvas and neighboring tiles instead of all frames. Transparent or insufficient foregrounds produce a controlled error in Cinematic.

Exclusive creation prevents overwrites. Caught write failures and interruptions remove partial outputs. Readers may see a partial file during encoding, and abrupt process termination or power loss can leave one behind. Use a new destination in a writable directory. No automatic upload, remote fallback or implicit model acquisition is performed.

## Validation scope

The optimized wheel was tested outside the checkout on macOS ARM64. A fresh cache acquired and verified MODNet explicitly. The installed CLI reproduced the tracked banner. The unit and real-model suites also ran on the installed wheel in an offline Linux x86_64 container under emulation on ARM64. Linux timings are excluded. The [baseline CI](https://github.com/ibraah88/gitghost/actions/runs/50646179657) passed on all three platforms. The [CI workflow](../.github/workflows/ci.yml) checks the installed wheel and real-model rendering on Linux, macOS and Windows.

The wheel contains the Python modules, font, OFL notice, package metadata and Apache license. The source archive includes tests and two credited public fixtures. Neither archive needs a bundled model. The distribution still uses a development version. Review the package index rendering of relative README links and images before publishing.
