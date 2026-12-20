"""GitGhost command-line interface."""

from contextlib import ExitStack
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from PIL import Image

from gitghost import __version__
from gitghost.banner import BannerOptions, Layout
from gitghost.banner import generate as generate_banner
from gitghost.model import download_model
from gitghost.motion import AnimationOptions, Effect, Motion, save_gif
from gitghost.rendering import RenderOptions, Style, extract_features, render, sample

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
    """Bring your GitHub banner to life with computer vision and local AI."""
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


def _check_outputs(paths: list[Path], suffix: str = ".png") -> None:
    if len({p.resolve() for p in paths}) != len(paths):
        raise ValueError("Choose distinct output paths.")
    for path in paths:
        if path.suffix.lower() != suffix or not path.parent.is_dir():
            raise ValueError(f"Choose a {suffix} file in an existing directory.")
        if path.exists() or path.is_symlink():
            raise ValueError(f"Output already exists: {path}")


def _save_outputs(outputs: list[tuple[Path, Image.Image]]) -> None:
    with ExitStack() as rollback:
        for path, image in outputs:
            with path.open("xb") as stream:
                rollback.callback(path.unlink, missing_ok=True)
                image.save(stream, "PNG")
        rollback.pop_all()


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
        _check_outputs(paths)
        image, _ = PortraitMatte().matte(portrait)
        outputs = [(output, image)]
        if alpha_output is not None:
            outputs.append((alpha_output, image.getchannel("A")))
        _save_outputs(outputs)
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Saved {output}")


@app.command("render")
def render_portrait(
    portrait: Path,
    output: Annotated[Path, typer.Option("--output", "-o", help="New static PNG.")],
    style: Style = RenderOptions.style,
    seed: int = RenderOptions.seed,
    size: Annotated[
        int, typer.Option(help="Long edge in pixels (256–2048).")
    ] = RenderOptions.size,
    density: Annotated[
        float, typer.Option(help="Relative grid density (0.25–2).")
    ] = RenderOptions.density,
    foreground: Annotated[
        str, typer.Option(help="Light color (#RRGGBB).")
    ] = RenderOptions.foreground,
    background: Annotated[
        str, typer.Option(help="Canvas color (#RRGGBB).")
    ] = RenderOptions.background,
) -> None:
    """Reconstruct a portrait from luminous points or binary digits."""
    from gitghost.matting import PortraitMatte

    try:
        options = RenderOptions(style, seed, size, density, foreground, background)
        _check_outputs([output])
        image, alpha = PortraitMatte().matte(portrait)
        artwork = render(image, alpha, options)
        _save_outputs([(output, artwork)])
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Saved {output}")


@app.command()
def animate(
    portrait: Path,
    output: Annotated[Path, typer.Option("--output", "-o", help="New looping GIF.")],
    style: Style = Style.MATRIX,
    motion: Effect = Effect.FLOW,
    duration: Annotated[int, typer.Option(help="Whole seconds (1–6).")] = 4,
    fps: Annotated[int, typer.Option(help="Playback frames/s (5–24).")] = 15,
    intensity: float = 1.0,
    seed: int = RenderOptions.seed,
    size: Annotated[int, typer.Option(min=256, max=1600)] = 800,
    foreground: str = RenderOptions.foreground,
) -> None:
    """Animate a local portrait once per loop, up to 120 frames."""
    from gitghost.matting import PortraitMatte

    try:
        options = RenderOptions(style, seed, size, foreground=foreground)
        timing = AnimationOptions(motion, duration, fps, intensity)
        _check_outputs([output], ".gif")
        image, alpha = PortraitMatte().matte(portrait)
        particles = sample(extract_features(image, alpha, options))
        save_gif(Motion(particles, timing), output)
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Saved {output}")


class BannerStyle(StrEnum):
    MATRIX = "matrix"
    POINTS = "points"
    CINEMATIC = "cinematic"


@app.command()
def generate(
    portrait: Path,
    output: Annotated[
        Path, typer.Option("--output", "-o", help="New .png or .gif file.")
    ],
    name: Annotated[str, typer.Option(help="Required except for artwork.")] = "",
    subtitle: str = "",
    tagline: str = "",
    layout: Layout = Layout.DEVELOPER,
    style: BannerStyle = BannerStyle.MATRIX,
    motion: Annotated[
        Effect | None,
        typer.Option(
            help="GIF only. Defaults to Ghost for Matrix and Pulse for Points."
        ),
    ] = None,
    width: Annotated[
        int | None, typer.Option(help="720–1600 px, aspect ratio 2.5:1 to 4:1.")
    ] = None,
    height: Annotated[int | None, typer.Option(help="240–540 px.")] = None,
    seed: int = 42,
    foreground: str | None = None,
    background: str | None = None,
) -> None:
    """Create a personalized static PNG or looping GIF banner.

    Cinematic uses the developer layout, its own palette and motion, and
    defaults to 1080 × 360. Matrix and Points default to 1200 × 400.
    """
    try:
        cinematic = style == BannerStyle.CINEMATIC
        options = BannerOptions(
            name,
            subtitle,
            tagline,
            layout,
            width if width is not None else (1080 if cinematic else 1200),
            height if height is not None else (360 if cinematic else 400),
        )
        if cinematic:
            from gitghost.cinematic import generate_cinematic

            if motion is not None or foreground is not None or background is not None:
                raise ValueError("Cinematic has its own motion and palette.")
            generate_cinematic(portrait, output, options, seed=seed)
        else:
            generate_banner(
                portrait,
                output,
                options,
                RenderOptions(
                    Style(style.value),
                    seed,
                    foreground=RenderOptions.foreground
                    if foreground is None
                    else foreground,
                    background=RenderOptions.background
                    if background is None
                    else background,
                ),
                AnimationOptions(motion) if motion else None,
            )
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    typer.echo(f"Saved {output}")
