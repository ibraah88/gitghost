from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from gitghost import __version__
from gitghost.cli import app

runner = CliRunner()


@pytest.mark.parametrize("args", [[], ["--help"]])
def test_help(args: list[str]) -> None:
    result = runner.invoke(app, args)
    assert result.exit_code == 0
    assert "Usage:" in result.output
    assert (
        "Bring your GitHub banner to life with computer vision and local AI."
        in " ".join(result.output.split())
    )
    assert "--version" in result.output
    assert "--help" in result.output


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ == version("gitghost")
    assert result.output == f"gitghost {__version__}\n"


def test_invalid_command() -> None:
    result = runner.invoke(app, ["generate"])
    assert result.exit_code == 2
    assert "generate" in result.output


def test_output_safety(tmp_path: Path) -> None:
    out = tmp_path / "result.png"
    args = ["matte", "photo.jpg", "-o", str(out)]
    assert "distinct" in runner.invoke(app, [*args, "--alpha-output", str(out)]).output
    out.write_bytes(b"existing")
    result = runner.invoke(app, args)
    assert result.exit_code == 1
    assert "already exists" in result.output
    assert out.read_bytes() == b"existing"
    assert ".png" in runner.invoke(app, ["matte", "x", "-o", "out.jpg"]).output


def test_model_errors(tmp_path: Path) -> None:
    path = tmp_path / "model"
    with patch("gitghost.matting.model_path", return_value=path):
        args = ["matte", "x", "-o", str(tmp_path / "out.png")]
        assert "models download" in runner.invoke(app, args).output
        path.write_bytes(b"bad")
        assert "integrity" in runner.invoke(app, args).output


def test_download_command(tmp_path: Path) -> None:
    with patch("gitghost.cli.download_model", return_value=tmp_path / "verified"):
        result = runner.invoke(app, ["models", "download"])
    assert result.exit_code == 0
    assert "Verified MODNet" in result.output


def test_inference_error(tmp_path: Path) -> None:
    with patch("gitghost.matting.PortraitMatte") as engine:
        engine.return_value.matte.side_effect = RuntimeError(
            "MODNet CPU inference failed."
        )
        out = tmp_path / "cut.png"
        result = runner.invoke(app, ["matte", "input.jpg", "-o", str(out)])
        assert result.exit_code == 1
        assert "inference failed" in result.output
        assert not out.exists()


def test_second_export_failure_rolls_back(tmp_path: Path) -> None:
    from PIL import Image

    output = tmp_path / "portrait.png"
    mask = tmp_path / "mask.png"
    with (
        patch("gitghost.matting.PortraitMatte") as engine,
        patch.object(Image.Image, "save", side_effect=[None, OSError("disk full")]),
    ):
        engine.return_value.matte.return_value = (Image.new("RGBA", (1, 1)), None)
        result = runner.invoke(
            app, ["matte", "input.jpg", "-o", str(output), "--alpha-output", str(mask)]
        )
    assert result.exit_code == 1
    assert "disk full" in result.output
    assert not output.exists() and not mask.exists()
