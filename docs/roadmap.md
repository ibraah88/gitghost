# Roadmap

M0 passed [hosted CI](https://github.com/ibraah88/gitghost/actions/runs/50515078556) on Linux, macOS and Windows.
M1.1 [research](research/portrait-segmentation.md) is complete.
M1.2 [local portrait matting](matting.md) uses MODNet after the
[challenger review](research/modern-model-challengers.md). CI exercises the
real model on Linux, Windows and macOS. The
[inference decision](decisions/0001-local-inference-strategy.md) remains
proposed. M2 [static rendering](rendering.md) passed [hosted CI](https://github.com/ibraah88/gitghost/actions/runs/50550781620).
M3 [motion and GIF export](motion.md) passed [hosted CI](https://github.com/ibraah88/gitghost/actions/runs/50554230662).
M4 [banner composition and optimized export](banners.md) passed [hosted CI](https://github.com/ibraah88/gitghost/actions/runs/50644522520). The [Cinematic baseline](https://github.com/ibraah88/gitghost/actions/runs/50646179657) passed on all three platforms.
M5 [performance engineering and production robustness](performance.md) is complete. M6 is planned. Model weights are acquired separately.

| Milestone | Scope |
|---|---|
| M0 — Project Foundation | Python packaging, CLI help and version, development tools, automated tests and CI. |
| M1 — Vision Engine | Preprocess portraits, evaluate models and run segmentation locally. |
| M2 — Rendering Engine | Reconstruct portraits as seeded luminous points and binary digits. |
| M3 — Motion Engine | Animate particles with Pulse, Flow and Ghost and export looping GIFs. |
| M4 — Composition and Export | Add banner layouts, typography, static PNG and differential GIF export. |
| M5 — Performance Engineering | Build reproducible benchmarks, profile memory, optimize runtime and validate hardware compatibility. |
| M6 — Public Release | Validate end to end, finish public documentation and distribute v0.1.0 on PyPI. |
