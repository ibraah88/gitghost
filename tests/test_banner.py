from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import GifImagePlugin, Image, ImageChops
from typer.testing import CliRunner

from gitghost.banner import Banner, BannerOptions, Layout, compose, generate
from gitghost.banner_export import LEVELS, write_banner
from gitghost.cli import app
from gitghost.motion import AnimationOptions, Effect, Motion
from gitghost.rendering import RenderOptions, Style, light_palette


def scene(
    layout: Layout = Layout.DEVELOPER,
    style: Style = Style.MATRIX,
    ghost: bool = False,
    empty: bool = False,
) -> Banner:
    text = (
        ()
        if layout == Layout.ARTWORK
        else ("Élodie Noël", "Développeuse", "AI · Open Source")
    )
    return compose(
        Image.new("RGB", (48, 64), "gray"),
        np.full((64, 48), not empty, np.float32),
        BannerOptions(*text, layout=layout, width=720, height=240),
        RenderOptions(style=style),
        ghost=ghost,
    )


@pytest.mark.parametrize("layout", Layout)
def test_layout(layout: Layout, tmp_path: Path) -> None:
    b = scene(layout)
    x, y = b.position
    w, h = b.tile
    assert b.canvas.size == (720, 240)
    assert 0 < x < x + w < 720 and 0 < y < y + h < 240
    assert abs(w - h * 0.75) <= 1
    assert b.canvas.crop((x, y, x + w, y + h)).getbbox() is None
    if layout == Layout.ARTWORK:
        assert abs(x + w / 2 - 360) <= 1 and b.canvas.getbbox() is None
    else:
        bounds = b.canvas.getbbox()
        assert bounds and bounds[0] >= 45 and bounds[2] <= 675
        assert bounds[2] < x if layout == Layout.DEVELOPER else bounds[0] > x + w
    out = tmp_path / "banner.png"
    write_banner(b, out, None)
    with Image.open(out) as png:
        assert png.mode == "RGB" and png.size == b.canvas.size
        assert png.getpixel((0, 0)) == (2, 8, 17)


@pytest.mark.parametrize("effect", Effect)
def test_decoded_frames(effect: Effect, tmp_path: Path) -> None:
    b = scene(
        style=Style.POINTS if effect == Effect.PULSE else Style.MATRIX,
        ghost=effect == Effect.GHOST,
    )
    opts = AnimationOptions(effect, 1, 7)
    motion = Motion(b.particles, opts)
    before = b.canvas.tobytes()
    output = tmp_path / "loop.gif"
    write_banner(b, output, opts)
    assert b.canvas.tobytes() == before
    palette = b.canvas.getpalette()
    assert palette is not None
    palette[: 3 * LEVELS] = list(light_palette(b.particles.options, LEVELS))
    elapsed = 0
    with Image.open(output) as gif:
        assert isinstance(gif, GifImagePlugin.GifImageFile)
        assert gif.n_frames == 7 and gif.info["loop"] == 0
        for i in range(7):
            gif.seek(i)
            assert gif.disposal_method == 1
            elapsed += gif.info["duration"]
            p = motion.at(i / 7)
            expected = b.canvas.copy()
            expected.putpalette(palette)
            tile = b.picture(p).point([round(v * 47 / 255) for v in range(256)])
            expected.paste(tile, b.position)
            assert (
                ImageChops.difference(
                    gif.convert("RGB"), expected.convert("RGB")
                ).getbbox()
                is None
            )
            if i:
                assert gif.dispose_extent is not None
                x, y, r, d = gif.dispose_extent
                assert x >= b.position[0] and r <= b.position[0] + b.tile[0]
                assert y >= b.position[1] and d <= b.position[1] + b.tile[1]
    assert elapsed == 1000
    assert b.picture(motion.at(1)).tobytes() == b.picture(motion.at(0)).tobytes()
    other = tmp_path / "other.gif"
    write_banner(b, other, opts)
    assert output.read_bytes() == other.read_bytes()


def test_blank_frames(tmp_path: Path) -> None:
    out = tmp_path / "blank.gif"
    b = scene(empty=True)
    write_banner(b, out, AnimationOptions(duration=1, fps=5))
    with Image.open(out) as gif:
        gif.seek(4)
        assert gif.convert("RGB").tobytes() == b.canvas.convert("RGB").tobytes()


@pytest.mark.parametrize("name", ["A" * 180, "a\nb", "Ghost 👻"])
def test_bad_text(name: str) -> None:
    with pytest.raises(ValueError, match="name"):
        compose(
            Image.new("RGB", (16, 16)),
            np.ones((16, 16), np.float32),
            BannerOptions(name),
            RenderOptions(),
        )


@pytest.mark.parametrize(
    "args",
    [
        ["--layout", "artwork", "--name", "x"],
        ["--width", "1700"],
        ["--height", "100"],
        ["--name", "x", "--motion", "flow"],
        ["--layout", "invalid"],
        [],
    ],
)
def test_bad_options(args: list[str], tmp_path: Path) -> None:
    with patch("gitghost.banner.PortraitMatte") as engine:
        result = CliRunner().invoke(
            app, ["generate", "in.png", "-o", str(tmp_path / "out.png"), *args]
        )
        assert result.exit_code in (1, 2)
        engine.assert_not_called()


def test_safety(tmp_path: Path) -> None:
    b = scene()
    dest = tmp_path / "banner.gif"
    opts = AnimationOptions(duration=1, fps=5)
    with (
        patch.object(GifImagePlugin, "getdata", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        write_banner(b, dest, opts)
    assert not dest.exists()
    dest.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        write_banner(b, dest, opts)
    with pytest.raises(ValueError, match="already exists"):
        generate(Path("x"), dest, BannerOptions("x"))
    assert dest.read_bytes() == b"existing"


def test_single_pass_cli(tmp_path: Path) -> None:
    from gitghost import banner

    args = [
        "generate",
        "in.jpg",
        "--name",
        "Renée",
        "--layout",
        "minimal",
        "--style",
        "points",
        "--width",
        "720",
        "--height",
        "240",
        "-o",
        str(tmp_path / "out.gif"),
    ]
    with (
        patch("gitghost.banner.PortraitMatte") as engine,
        patch.object(banner, "compose", wraps=banner.compose) as layout,
        patch.object(
            banner, "extract_features", wraps=banner.extract_features
        ) as features,
        patch.object(banner, "sample", wraps=banner.sample) as sampling,
    ):
        engine.return_value.matte.return_value = (
            Image.new("RGB", (48, 64), "gray"),
            np.ones((64, 48), np.float32),
        )
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 0, result.output
        engine.return_value.matte.assert_called_once_with(Path("in.jpg"))
        layout.assert_called_once()
        features.assert_called_once()
        sampling.assert_called_once()


@pytest.mark.parametrize("size", [(40, 10), (10, 40), (40, 40)])
def test_ghost_space(size: tuple[int, int]) -> None:
    b = compose(
        Image.new("RGB", size, "white"),
        np.ones(size[::-1], np.float32),
        BannerOptions("GitGhost", layout=Layout.MINIMAL),
        RenderOptions(),
        ghost=True,
    )
    p = b.particles
    assert b.position[0] + b.tile[0] < 1200 * 0.47
    assert b.position[1] > 0 and b.position[1] + b.tile[1] < 400
    assert p.x.max() < p.size[0] * 0.83 and p.y.min() > p.size[1] * 0.09
    m = Motion(p, AnimationOptions(Effect.GHOST))
    peak = m.at(0.5)
    assert peak.x.max() < p.size[0] and peak.y.min() >= 0
