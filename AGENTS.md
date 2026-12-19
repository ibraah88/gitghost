# GitGhost engineering rules

- Keep code simple and maintainable. Prefer concrete implementations.
  Introduce interfaces only when multiple implementations justify them.
- Use explicit types and strict static checking. Justify every dependency.
- Keep processing local and private. Never add telemetry or implicit network
  access. Model downloads require explicit action, separate from inference.
- Verify model provenance, licenses and integrity. Never commit model weights
  or private user images.
- Segment each portrait once. Keep inference independent from rendering and
  preserve deterministic rendering through explicit settings and seeds.
- Benchmark before optimizing. Report only measurements and checks actually
  run. Keep English documentation aligned with available functionality.
- Run all engineering checks listed in the README and CI, including isolated
  wheel validation, before declaring completion.
- Commit, push or merge only with explicit authorization for the current task.
