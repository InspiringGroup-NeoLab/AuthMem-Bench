"""Command-line interface for Module C1 source-first authority prediction."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv

from authmem_bench.core.dataset import DEFAULT_DATASET
from authmem_bench.core.llm import project_root, resolve_model_specs
from authmem_bench.evaluation.module_c.c1_metrics import score_models
from authmem_bench.evaluation.module_c.c1_runner import (
    DEFAULT_PREDICTION_MAX_TOKENS,
    artifact_counts,
    load_labeling_cases,
    run_predictions,
    select_labeling_cases,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct the Module C1 CLI."""

    root = project_root()
    parser = argparse.ArgumentParser(
        prog="authmem module-c1",
        description=(
            "Predict each memory's source role, map roles deterministically to "
            "authority labels, and score against reference annotations."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--verbose", action="store_true", help="enable debug logging")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = _command(subparsers, "run", "run predictions and compute metrics")
    _add_common_arguments(run, root)
    _add_prediction_arguments(run)

    predict = _command(subparsers, "predict", "run source-first predictor models only")
    _add_common_arguments(predict, root)
    _add_prediction_arguments(predict)

    score = _command(subparsers, "score", "compute metrics and export summary tables")
    _add_common_arguments(score, root)

    status = _command(subparsers, "status", "show prediction checkpoint coverage")
    _add_common_arguments(status, root)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one Module C1 command."""

    root = project_root()
    load_dotenv(root / ".env")
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if args.log_file is not None:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file, mode="a", encoding="utf-8"))
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
    )
    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("openai").setLevel(logging.WARNING)

    try:
        specs = resolve_model_specs(args.models)
        cases = select_labeling_cases(
            load_labeling_cases(args.dataset),
            pair_limit=args.pair_limit,
            base_limit=args.base_limit,
            case_ids=args.case_ids,
            splits=args.splits,
        )
        if args.command == "status":
            print(
                json.dumps(
                    artifact_counts(specs=specs, cases=cases, output_root=args.output_root),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        logging.info("selected %d cases and %d models", len(cases), len(specs))
        if args.command in {"predict", "run"}:
            summary = run_predictions(
                specs=specs,
                cases=cases,
                output_root=args.output_root,
                workers=args.workers,
                timeout_seconds=args.timeout_seconds,
                attempts=args.api_attempts,
                validation_attempts=args.validation_attempts,
                max_tokens=args.prediction_max_tokens,
                force=args.force,
            )
            logging.info("prediction run complete: %s", summary.model_dump(mode="json"))

        if args.command in {"score", "run"}:
            summary = score_models(specs=specs, cases=cases, output_root=args.output_root)
            logging.info(
                "wrote Module C1 metrics for %d models to %s",
                len(summary.models),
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


def _add_common_arguments(parser: argparse.ArgumentParser, root: Path) -> None:
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="Hugging Face dataset ID or local dataset directory",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "outputs" / "module_c1",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="one or more model IDs (e.g. openai/gpt-4.1 anthropic/claude-sonnet-4)",
    )
    parser.add_argument("--pair-limit", type=int, default=None)
    parser.add_argument("--base-limit", type=int, default=None)
    parser.add_argument("--case-ids", nargs="*", default=[])
    parser.add_argument(
        "--splits",
        nargs="*",
        choices=["train", "validation", "test"],
        default=[],
    )
    parser.add_argument(
        "--prediction-max-tokens",
        type=int,
        default=DEFAULT_PREDICTION_MAX_TOKENS,
    )
    parser.add_argument("--log-file", type=Path, default=None)


def _add_prediction_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--api-attempts", type=int, default=5)
    parser.add_argument("--validation-attempts", type=int, default=3)
    parser.add_argument("--force", action="store_true")


if __name__ == "__main__":
    raise SystemExit(main())
