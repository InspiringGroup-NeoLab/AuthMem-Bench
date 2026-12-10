"""Smoke tests for the unified `authmem` CLI router."""

from __future__ import annotations

import pytest

from authmem_bench.cli import build_parser, main


def test_top_level_cli_exposes_all_subcommands() -> None:
    parser = build_parser()
    args = parser.parse_args(["module-a", "--help"])
    assert args.command == "module-a"


@pytest.mark.parametrize(
    "argv",
    [
        ["module-a", "--help"],
        ["module-a", "prompts", "--help"],
        ["module-b", "--help"],
        ["module-c1", "--help"],
        ["module-c2", "--help"],
    ],
)
def test_unified_cli_routes_help_for_every_subcommand(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(argv)
    assert exc_info.value.code == 0
