# Contributing to GitGhost

Use Python 3.12 and uv. Clone your fork, enter the checkout and run
`uv sync --locked`. Create a focused branch from the latest main.

```bash
uv run ruff format .
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest
uv build
```

Use `uv add` for runtime dependencies and `uv add --dev` for development
tools. Explain new dependencies and include the updated lockfile.

Write in English and use Conventional Commits with a short imperative summary,
for example `fix(cli): handle invalid arguments consistently` or
`docs: clarify the installation steps`.

Keep each pull request focused. Describe the problem, explain the change,
link related issues and list the checks you ran. Include tests for changed
behavior and update affected documentation. Exclude private portraits,
credentials, environments and build outputs.

Follow the [security policy](SECURITY.md) for vulnerabilities.
