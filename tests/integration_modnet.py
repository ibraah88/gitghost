"""Explicit real-model suite. A missing or corrupt checkpoint fails the run."""

import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import GifImagePlugin, Image, ImageDraw
from typer.testing import CliRunner

from gitghost.cli import app
from gitghost.matting import PortraitMatte


def test_offline_modnet(tmp_path: Path) -> None:
    path = tmp_path / "portrait.png"
    original = Image.new("RGBA", (161, 205), "navy")
    draw = ImageDraw.Draw(original)
    draw.ellipse((35, 15, 125, 140), fill="tan")
    draw.ellipse((0, 135, 160, 260), fill="orange")
    original.putpixel((80, 80), (0, 0, 0, 0))
    original.save(path)
    output = tmp_path / "cut.png"
    mask = tmp_path / "alpha.png"
    with patch("socket.socket.connect", side_effect=AssertionError("network access")):
        engine = PortraitMatte()
        image, alpha = engine.matte(path)
        assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
        assert alpha.shape == (205, 161) and alpha.dtype == np.float32
        assert alpha[80, 80] == 0 and 0 <= alpha.min() <= alpha.max() <= 1
        assert np.any((alpha > 0) & (alpha < 1))
        np.testing.assert_allclose(engine.matte(path)[1], alpha, atol=1e-5)
        result = CliRunner().invoke(
            app, ["matte", str(path), "-o", str(output), "--alpha-output", str(mask)]
        )
        assert result.exit_code == 0, result.output
    with Image.open(output) as rgba, Image.open(mask) as gray:
        assert rgba.mode == "RGBA" and gray.mode == "L"
        assert rgba.size == gray.size == original.size
        assert rgba.getchannel("A").tobytes() == gray.tobytes()
        np.testing.assert_allclose(
            np.asarray(gray, dtype=np.float32),
            np.asarray(image.getchannel("A"), dtype=np.float32),
            atol=1,
            rtol=0,
        )


def test_reference_matte(tmp_path: Path) -> None:
    """NASA Watkins photo, left half of the credited README comparison."""
    example = Path(__file__).resolve().parents[1] / "docs/examples/watkins.jpg"
    path = tmp_path / "watkins.png"
    with Image.open(example) as pair:
        pair.crop((0, 0, 320, 400)).save(path)
    _, alpha = PortraitMatte().matte(path)
    # ORT 1.32.0, macOS ARM64. Compare mean opacity per spatial cell.
    expected = [
        [0.0000, 0.3696, 0.6022, 0.0000],
        [0.0021, 0.5389, 0.8384, 0.0723],
        [0.4414, 0.9999, 0.9999, 0.6689],
        [0.6179, 0.9021, 0.9671, 0.7604],
    ]
    np.testing.assert_allclose(
        alpha.reshape(4, 100, 4, 80).mean(axis=(1, 3)), expected, atol=0.01, rtol=0
    )


@pytest.mark.parametrize("style", ["matrix", "points"])
def test_real_static_render(tmp_path: Path, style: str) -> None:
    example = Path(__file__).resolve().parents[1] / "docs/examples/watkins.jpg"
    path = tmp_path / "watkins.png"
    with Image.open(example) as pair:
        pair.crop((0, 0, 320, 400)).save(path)
    output = tmp_path / "art.png"
    with patch("socket.socket.connect", side_effect=AssertionError("network access")):
        result = CliRunner().invoke(
            app,
            ["render", str(path), "-o", str(output), "--size", "800", "--style", style],
        )
    assert result.exit_code == 0, result.output
    with Image.open(output) as artwork:
        assert artwork.mode == "RGB" and artwork.size == (640, 800)
        green = np.asarray(artwork.getchannel("G"), dtype=np.float32)
        assert green[120:300, 240:400].mean() > green[:100, :100].mean() + 25
        assert green.std() > 20


def test_real_animation(tmp_path: Path) -> None:
    example = Path(__file__).resolve().parents[1] / "docs/examples/watkins.jpg"
    path = tmp_path / "watkins.png"
    with Image.open(example) as pair:
        pair.crop((0, 0, 320, 400)).save(path)
    output = tmp_path / "ghost.gif"
    args = [
        "animate",
        str(path),
        "-o",
        str(output),
        "--motion",
        "ghost",
        "--size",
        "320",
        "--duration",
        "1",
        "--fps",
        "5",
    ]
    with patch("socket.socket.connect", side_effect=AssertionError("network access")):
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output
        before = output.read_bytes()
        assert CliRunner().invoke(app, args).exit_code == 1
        assert output.read_bytes() == before
    with Image.open(output) as gif:
        assert isinstance(gif, GifImagePlugin.GifImageFile)
        assert gif.size == (256, 320) and gif.n_frames == 5 and gif.info["loop"] == 0
        start = gif.convert("RGB").tobytes()
        gif.seek(2)
        assert gif.convert("RGB").tobytes() != start


def test_real_banner(tmp_path: Path) -> None:
    example = Path(__file__).resolve().parents[1] / "docs/examples/watkins.jpg"
    path = tmp_path / "photo.png"
    with Image.open(example) as pair:
        pair.crop((0, 0, 320, 400)).save(path)
    output = tmp_path / "banner.gif"
    from gitghost.banner import BannerOptions, generate
    from gitghost.motion import AnimationOptions, Effect

    with patch("socket.socket.connect", side_effect=AssertionError("network access")):
        generate(
            path,
            output,
            BannerOptions("GitGhost", width=720, height=240),
            animation=AnimationOptions(Effect.GHOST, 1, 5),
        )
    with Image.open(output) as gif:
        assert isinstance(gif, GifImagePlugin.GifImageFile)
        assert gif.size == (720, 240) and gif.n_frames == 5
        first = gif.convert("RGB")
        gif.seek(2)
        second = gif.convert("RGB")
        box = (0, 0, 385, 240)
        assert first.crop(box).tobytes() == second.crop(box).tobytes()
        assert first.tobytes() != second.tobytes()


def test_cinematic_offline(tmp_path: Path) -> None:
    path = tmp_path / "portrait été 画像.png"
    with Image.open(
        Path(__file__).resolve().parents[1] / "docs/assets/showcase/pair.jpg"
    ) as pair:
        pair.crop((0, 0, 400, 360)).save(path)
    output = tmp_path / "bannière 画像.gif"
    args = [
        "generate",
        str(path),
        "--style",
        "cinematic",
        "--name",
        "GitGhost",
        "--subtitle",
        "Bring your GitHub banner to life with computer vision and local AI.",
        "--tagline",
        "COMPUTER VISION · BASE64 · PROCEDURAL GRAPHICS",
        "-o",
        str(output),
    ]
    with patch("socket.socket.connect", side_effect=AssertionError("network access")):
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output
    with Image.open(output) as gif:
        assert isinstance(gif, GifImagePlugin.GifImageFile)
        assert gif.size == (1080, 360) and gif.n_frames == 120 and gif.info["loop"] == 0
        first = gif.convert("RGB")
        duration = 0
        frames: dict[int, bytes] = {}
        for t in range(120):
            gif.seek(t)
            duration += gif.info["duration"]
            frame = gif.convert("RGB")
            assert (
                frame.crop((0, 0, 528, 360)).tobytes()
                == first.crop((0, 0, 528, 360)).tobytes()
            )
            if t in (0, 26, 60, 91, 119):
                frames[t] = frame.tobytes()
        assert duration == 8000 and frames[0] == frames[119]
        assert frames[26] == frames[91] and len(set(frames.values())) == 3
