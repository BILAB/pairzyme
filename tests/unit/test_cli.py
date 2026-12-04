"""Smoke tests for the CLI entrypoint."""

from click.testing import CliRunner

from enzyrxpair.cli import cli


def test_cli_help() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "EnzyRxPair" in result.output


def test_cli_version() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["--version"])
    assert result.exit_code == 0


def test_subcommands_listed() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["--help"])
    for sub in ("map", "predict", "build", "curate"):
        assert sub in result.output
