from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from gitghost.cli import app
from gitghost.rendering import RenderOptions, Style, extract_features, render, sample


@pytest.mark.parametrize("style", list(Style))
def test_seeded_particles(style: Style) -> None:
    image = Image.new("RGB", (80, 40), "white")
    alpha = np.ones((40, 80), dtype=np.float32)
    alpha[:, :40] = 0
    options = RenderOptions(style=style, size=512)
    features = extract_features(image, alpha, options)
    p = sample(features)
    q = sample(features)
    assert len(p.x) > 100
    assert 245 < p.x.min() <= p.x.max() < 512
    assert 0 <= p.y.min() <= p.y.max() < 256
    assert 0 <= p.opacity.min() <= p.opacity.max() <= 1
    assert p.sprite.max() < (2 if style == Style.MATRIX else 4)
    for a, b in zip(
        (p.x, p.y, p.opacity, p.sprite), (q.x, q.y, q.opacity, q.sprite), strict=True
    ):
        np.testing.assert_array_equal(a, b)
    result = render(image, alpha, options)
    assert result.size == (512, 256)
    assert result.tobytes() == render(image, alpha, options).tobytes()
    assert result.tobytes() != render(image, alpha, replace(options, seed=8)).tobytes()
    image.paste("black", (0, 0, 40, 40))
    assert result.tobytes() == render(image, alpha, options).tobytes()


@pytest.mark.parametrize("style", list(Style))
def test_transparent_and_luminance(style: Style) -> None:
    opts = RenderOptions(
        style=style, size=320, background="#123456", foreground="#ee8822"
    )
    image = Image.new("RGB", (32, 32), "white")
    alpha = np.zeros((32, 32), dtype=np.float32)
    assert len(sample(extract_features(image, alpha, opts)).x) == 0
    assert render(image, alpha, opts).getcolors() == [(320 * 320, (18, 52, 86))]
    alpha.fill(1)
    bright = sample(extract_features(image, alpha, opts))
    dim = sample(extract_features(Image.new("RGB", image.size, "black"), alpha, opts))
    assert bright.opacity.mean() > dim.opacity.mean()
    alpha.fill(0.25)
    partial = sample(extract_features(image, alpha, opts))
    assert 0 < len(partial.x) < len(bright.x)
    assert partial.opacity.mean() < bright.opacity.mean()


def test_maximum_density_and_bounds() -> None:
    image = Image.new("RGB", (48, 48), "white")
    a = np.ones((48, 48), dtype=np.float32)
    opts = RenderOptions(style=Style.POINTS, size=2048, density=2)
    p = sample(extract_features(image, a, opts))
    assert 0 < len(p.x) <= 682**2
    assert len(p.x) > len(
        sample(extract_features(image, a, replace(opts, density=0.25))).x
    )
    assert min(p.x.min(), p.y.min()) >= 0
    assert max(p.x.max(), p.y.max()) < 2048


@pytest.mark.parametrize("value", [np.nan, -0.01, 1.01])
def test_bad_alpha(value: float) -> None:
    with pytest.raises(ValueError, match="alpha"):
        render(Image.new("RGB", (8, 8)), np.full((8, 8), value, np.float32))


@pytest.mark.parametrize(
    "option,value",
    [
        ("--seed", "-1"),
        ("--seed", "4294967296"),
        ("--style", "video"),
        ("--density", "nan"),
        ("--density", "2.1"),
        ("--size", "2049"),
        ("--size", "0"),
        ("--foreground", "pink"),
        ("--background", "#22ff94"),
    ],
)
def test_invalid_options(tmp_path: Path, option: str, value: str) -> None:
    path = tmp_path / "test.png"
    with patch("gitghost.matting.PortraitMatte") as engine:
        result = CliRunner().invoke(
            app, ["render", "in.jpg", "-o", str(path), option, value]
        )
    assert result.exit_code in (1, 2)
    engine.assert_not_called()
    assert not path.exists()


def test_render_cli(tmp_path: Path) -> None:
    dest = tmp_path / "portrait.png"
    runner = CliRunner()
    args = [
        "render",
        "test.jpg",
        "--style",
        "points",
        "--size",
        "320",
        "--output",
        str(dest),
    ]
    with patch("gitghost.matting.PortraitMatte") as engine:
        engine.return_value.matte.return_value = (
            Image.new("RGBA", (30, 40), "white"),
            np.ones((40, 30), np.float32),
        )
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
        with Image.open(dest) as out:
            assert out.size == (240, 320) and out.mode == "RGB"
        before = dest.read_bytes()
        assert runner.invoke(app, args).exit_code == 1
        assert dest.read_bytes() == before
        engine.return_value.matte.assert_called_once_with(Path("test.jpg"))
        dest.unlink()
        with patch.object(Image.Image, "save", side_effect=OSError("disk full")):
            assert runner.invoke(app, args).exit_code == 1
        assert not dest.exists()


def test_color_and_silhouette() -> None:
    image = Image.new("RGB", (48, 48), "gray")
    alpha = np.ones((48, 48), np.float32)
    opts = RenderOptions(size=256, foreground="#ee4400")
    pixels = np.array(render(image, alpha, opts))
    assert pixels.dtype == np.uint8
    assert pixels[:, :, 0].mean() > pixels[:, :, 2].mean()
    with pytest.raises(ValueError, match="alpha"):
        render(image, alpha[:10], opts)
    with pytest.raises(ValueError, match="aspect"):
        render(Image.new("RGB", (250, 20)), alpha, opts)
