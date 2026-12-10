"""Command-line interface for AuthMem-Bench evaluation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from authmem_bench.evaluation.module_a import cli as module_a_cli
from authmem_bench.evaluation.module_a import prompt_cli
from authmem_bench.evaluation.module_b import cli as module_b_cli
from authmem_bench.evaluation.module_c import c1_cli, c2_cli

COMMANDS = {
    "module-a": "Run Module A write-time authority collapse evaluation (`prompts`)",
    "module-b": "Run Module B downstream action-grounded evaluation",
    "module-c1": "Run Module C1 source-first authority prediction",
    "module-c2": "Run Module C2 end-to-end consolidation-to-action evaluation",
}


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI router."""

    lines = ["Available subcommands:"]
    for name, description in COMMANDS.items():
        lines.append(f"  {name:<12} {description}")
    parser = argparse.ArgumentParser(
        prog="authmem",
        description="AuthMem-Bench evaluation CLI.",
        epilog="\n".join(lines),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", choices=tuple(COMMANDS), help="subcommand to run")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="arguments passed to the subcommand")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch one top-level `authmem` command."""

    parser = build_parser()
    parsed = parser.parse_args(argv)
    rest = list(parsed.args)

    if parsed.command == "module-a":
        if rest and rest[0] == "prompts":
            return prompt_cli.main(rest[1:])
        return module_a_cli.main(rest)
    if parsed.command == "module-b":
        return module_b_cli.main(rest)
    if parsed.command == "module-c1":
        return c1_cli.main(rest)
    if parsed.command == "module-c2":
        return c2_cli.main(rest)
    parser.error(f"unknown command: {parsed.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
