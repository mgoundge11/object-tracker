"""Smoke tests for Phase 1 package installation."""

from object_tracker import __version__
from object_tracker.cli import main


def test_version() -> None:
    assert __version__ == "0.1.0"


def test_cli_main(capsys) -> None:
    main()
    captured = capsys.readouterr()
    assert "object-tracker v0.1.0" in captured.out
