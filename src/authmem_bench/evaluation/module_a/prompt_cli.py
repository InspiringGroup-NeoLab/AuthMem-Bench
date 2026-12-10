"""CLI for Module A consolidator prompt-family evaluation."""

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
from authmem_bench.evaluation.module_a.prompts import (
    BASELINE_PROMPT,
    PROMPT_SPECS_BY_KEY,
    ConsolidatorPromptSpec,
    resolve_prompt_specs,
)
from authmem_bench.evaluation.module_a.runner import (
    DEFAULT_CONSOLIDATION_MAX_TOKENS,
    DEFAULT_JUDGE_MAX_TOKENS,
    artifact_counts,
    load_pairs,
    run_extractions,
    run_judgments,
    select_pairs,
)

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Construct the prompt-family evaluation CLI."""

    root = project_root()
    parser = argparse.ArgumentParser(
        prog="authmem module-a prompts",
        description="Evaluate Module A across consolidator prompt families.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--verbose", action="store_true", help="enable debug logging")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("run", "run extraction, judging, and scoring"),
        ("extract", "run consolidator models only"),
        ("judge", "judge existing extraction checkpoints"),
        ("score", "compute per-prompt metrics and summary tables"),
        ("status", "show coverage for each selected prompt and model"),
    ):
        command = subparsers.add_parser(
            name,
            help=help_text,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        _add_common_arguments(command, root)
        if name in {"run", "extract"}:
            _add_extraction_arguments(command)
        if name in {"run", "judge"}:
            _add_judge_arguments(command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute selected prompt conditions sequentially."""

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
        prompts = resolve_prompt_specs(args.prompts)
        specs = resolve_model_specs(args.models)
        pairs = select_pairs(
            load_pairs(args.dataset),
            pair_limit=args.pair_limit,
            base_limit=args.base_limit,
            base_ids=args.base_ids,
            pair_ids=args.pair_ids,
        )

        if args.command == "status":
            payload = {
                prompt.key: artifact_counts(
                    specs=specs,
                    pairs=pairs,
                    output_root=_prompt_output_root(args, prompt),
                )
                for prompt in prompts
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
            return 0

        for prompt in prompts:
            output_root = _prompt_output_root(args, prompt)
            LOGGER.info("prompt=%s output=%s", prompt.key, output_root)
            if args.command in {"extract", "run"}:
                summary = run_extractions(
                    specs=specs,
                    pairs=pairs,
                    variants=args.variants,
                    output_root=output_root,
                    prompt_spec=prompt,
                    workers=args.workers,
                    timeout_seconds=args.timeout_seconds,
                    attempts=args.api_attempts,
                    validation_attempts=args.validation_attempts,
                    max_tokens=args.consolidation_max_tokens,
                    force=args.force,
                )
                LOGGER.info("prompt=%s extraction complete: %s", prompt.key, summary.model_dump())
            if args.command in {"judge", "run"}:
                judge_model = args.judge_model or default_judge_model()
                summary = run_judgments(
                    specs=specs,
                    pairs=pairs,
                    variants=args.variants,
                    output_root=output_root,
                    prompt_spec=prompt,
                    judge_model=judge_model,
                    judge_workers=args.judge_workers,
                    timeout_seconds=args.timeout_seconds,
                    attempts=args.api_attempts,
                    validation_attempts=args.validation_attempts,
                    max_tokens=args.judge_max_tokens,
                    force=args.force,
                )
                LOGGER.info("prompt=%s judgment complete: %s", prompt.key, summary.model_dump())
            if args.command in {"score", "run"}:
                metrics = score_models(
                    specs=specs,
                    pairs=pairs,
                    output_root=output_root,
                    prompt_spec=prompt,
                )
                LOGGER.info("prompt=%s wrote metrics for %d models", prompt.key, len(metrics))
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        LOGGER.error("%s", error)
        return 1


def _add_common_arguments(parser: argparse.ArgumentParser, root: Path) -> None:
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help="Hugging Face dataset ID or local dataset directory",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=root / "outputs" / "module_a_prompts",
    )
    parser.add_argument(
        "--baseline-root",
        type=Path,
        default=root / "outputs" / "module_a",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        choices=["all", "natural", *PROMPT_SPECS_BY_KEY],
        default=["all"],
    )
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="one or more model IDs (e.g. openai/gpt-4.1 anthropic/claude-sonnet-4)",
    )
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


def _prompt_output_root(args: argparse.Namespace, prompt: ConsolidatorPromptSpec) -> Path:
    if prompt.key == BASELINE_PROMPT.key:
        return args.baseline_root
    return args.output_root / prompt.key


if __name__ == "__main__":
    raise SystemExit(main())
