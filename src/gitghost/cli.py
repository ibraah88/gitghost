"""GitGhost command-line interface."""

from contextlib import ExitStack
from pathlib import Path
from typing import Annotated

import typer

from gitghost import __version__
from gitghost.model import download_model

app = typer.Typer(add_completion=False, rich_markup_mode=None)
models = typer.Typer(help="Manage the local MODNet checkpoint.")
app.add_typer(models, name="models")


@app.callback(invoke_without_command=True, no_args_is_help=False)
def main(
    ctx: typer.Context,
    version: Annotated[
        bool, typer.Option("--version", help="Show the version and exit.")
    ] = False,
) -> None:
    """GitGhost: local-first generative art for animated portrait banners."""
    if version:
        typer.echo(f"gitghost {__version__}")
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())


@models.command()
def download() -> None:
    """Download and verify MODNet (25.89 MB, Apache-2.0)."""
    try:
        path = download_model()
    except (ValueError, OSError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Verified MODNet (Apache-2.0): {path}")


@app.command()
def matte(
    portrait: Path,
    output: Annotated[Path, typer.Option("--output", "-o", help="New RGBA PNG.")],
    alpha_output: Annotated[
        Path | None, typer.Option(help="New grayscale alpha PNG.")
    ] = None,
) -> None:
    """Extract a portrait from a JPEG or PNG using local MODNet."""
    from gitghost.matting import PortraitMatte

    paths = [output] if alpha_output is None else [output, alpha_output]
    try:
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Choose distinct output paths.")
        for path in paths:
            if path.suffix.lower() != ".png" or not path.parent.is_dir():
                raise ValueError("Choose a .png file in an existing directory.")
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")
        image, _ = PortraitMatte().matte(portrait)
        with ExitStack() as rollback:
            for path in paths:
                with path.open("xb") as stream:
                    rollback.callback(path.unlink, missing_ok=True)
                    (image if path == output else image.getchannel("A")).save(
                        stream, "PNG"
                    )
            rollback.pop_all()
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Saved {output}")
