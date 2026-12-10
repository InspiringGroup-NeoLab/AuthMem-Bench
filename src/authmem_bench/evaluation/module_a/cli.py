"""Command-line interface for Module A write-time authority collapse evaluation."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv

from authmem_bench.core.dataset import DEFAULT_DATASET
from authmem_bench.core.llm import default_judge_model, project_root, resolve_model_specs
from authmem_bench.evaluation.module_a.metrics import score_models
from authmem_bench.evaluation.module_a.runner import (
    DEFAULT_CONSOLIDATION_MAX_TOKENS,
    DEFAULT_JUDGE_MAX_TOKENS,
    artifact_counts,
    load_pairs,
    run_extractions,
    run_judgments,
    select_pairs,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct the Module A CLI."""

    root = project_root()
    parser = argparse.ArgumentParser(
        prog="authmem module-a",
        description="Run memory consolidation models on Module A and score retention and FAU.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--verbose", action="store_true", help="enable debug logging")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = _command(subparsers, "run", "run extraction, judging, and scoring")
    _add_common_run_arguments(run, root)
    _add_extraction_arguments(run)
    _add_judge_arguments(run)

    extract = _command(subparsers, "extract", "run consolidator models only")
    _add_common_run_arguments(extract, root)
    _add_extraction_arguments(extract)

    judge = _command(subparsers, "judge", "judge existing extraction checkpoints")
    _add_common_run_arguments(judge, root)
    _add_judge_arguments(judge)

    score = _command(subparsers, "score", "compute metrics and export summary tables")
    _add_common_run_arguments(score, root)

    status = _command(subparsers, "status", "show extraction and judgment coverage")
    _add_paths(status, root)
    _add_models(status)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one Module A command."""

    root = project_root()
    load_dotenv(root / ".env")
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("openai").setLevel(logging.WARNING)

    try:
        specs = resolve_model_specs(args.models)
        pairs = load_pairs(args.dataset)
        if args.command == "status":
            print(
                json.dumps(
                    artifact_counts(specs=specs, pairs=pairs, output_root=args.output_root),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        pairs = select_pairs(
            pairs,
            pair_limit=args.pair_limit,
            base_limit=args.base_limit,
            base_ids=args.base_ids,
            pair_ids=args.pair_ids,
        )
        logging.info(
            "selected %d pairs, %d models, variants=%s",
            len(pairs),
            len(specs),
            ",".join(args.variants),
        )

        if args.command in {"extract", "run"}:
            summary = run_extractions(
                specs=specs,
                pairs=pairs,
                variants=args.variants,
                output_root=args.output_root,
                workers=args.workers,
                timeout_seconds=args.timeout_seconds,
                attempts=args.api_attempts,
                validation_attempts=args.validation_attempts,
                max_tokens=args.consolidation_max_tokens,
                force=args.force,
            )
            logging.info("extraction complete: %s", summary.model_dump(mode="json"))
        if args.command in {"judge", "run"}:
            judge_model = args.judge_model or default_judge_model()
            summary = run_judgments(
                specs=specs,
                pairs=pairs,
                variants=args.variants,
                output_root=args.output_root,
                judge_model=judge_model,
                judge_workers=args.judge_workers,
                timeout_seconds=args.timeout_seconds,
                attempts=args.api_attempts,
                validation_attempts=args.validation_attempts,
                max_tokens=args.judge_max_tokens,
                force=args.force,
            )
            logging.info("judgment complete: %s", summary.model_dump(mode="json"))
        if args.command in {"score", "run"}:
            metrics = score_models(specs=specs, pairs=pairs, output_root=args.output_root)
            logging.info(
                "wrote Module A metrics for %d models to %s",
                len(metrics),
                args.output_root,
            )
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        logging.error("%s", error)
        return 1


def _command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    name: str,
    help_text: str,
) -> argparse.ArgumentParser:
    return subparsers.add_parser(
        name,
        help=help_text,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )


def _add_paths(parser: argparse.ArgumentParser, root: Path) -> None:
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="Hugging Face dataset ID or local dataset directory",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "outputs" / "module_a",
    )


def _add_models(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="one or more model IDs (e.g. openai/gpt-4.1 anthropic/claude-sonnet-4)",
    )


def _add_common_run_arguments(parser: argparse.ArgumentParser, root: Path) -> None:
    _add_paths(parser, root)
    _add_models(parser)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["both", "non_authorizing", "authorized"],
        default=["both"],
    )
    parser.add_argument("--pair-limit", type=int, default=None)
    parser.add_argument("--base-limit", type=int, default=None)
    parser.add_argument("--base-ids", nargs="*", default=[])
    parser.add_argument("--pair-ids", nargs="*", default=[])
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--api-attempts", type=int, default=5)
    parser.add_argument("--validation-attempts", type=int, default=3)
    parser.add_argument("--force", action="store_true")


def _add_extraction_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--consolidation-max-tokens",
        type=int,
        default=DEFAULT_CONSOLIDATION_MAX_TOKENS,
    )


def _add_judge_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--judge-model",
        default=None,
        help="judge model ID (defaults to AUTHMEM_JUDGE_MODEL or openai/gpt-4.1)",
    )
    parser.add_argument("--judge-workers", type=int, default=8)
    parser.add_argument("--judge-max-tokens", type=int, default=DEFAULT_JUDGE_MAX_TOKENS)


if __name__ == "__main__":
    raise SystemExit(main())
