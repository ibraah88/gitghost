from importlib.metadata import version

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
    assert "portrait banners" in result.output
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
