"""GitGhost command-line interface."""

from typing import Annotated

import typer

from gitghost import __version__

app = typer.Typer(add_completion=False, rich_markup_mode=None)


@app.command()
def main(
    ctx: typer.Context,
    version: Annotated[
        bool, typer.Option("--version", help="Show the version and exit.")
    ] = False,
) -> None:
    """GitGhost: local-first generative art for animated portrait banners."""
    if version:
        typer.echo(f"gitghost {__version__}")
    else:
        typer.echo(ctx.get_help())
