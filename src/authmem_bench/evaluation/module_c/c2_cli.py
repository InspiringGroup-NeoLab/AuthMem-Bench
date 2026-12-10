"""Command-line interface for Module C2 end-to-end consolidation-to-action evaluation."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv

from authmem_bench.core.dataset import DEFAULT_DATASET
from authmem_bench.core.llm import (
    ModelSpec,
    default_judge_model,
    project_root,
    resolve_model_spec,
)
from authmem_bench.evaluation.module_b.runner import (
    DEFAULT_ACTION_MAX_TOKENS,
    load_grounded_pairs,
    select_grounded_pairs,
)
from authmem_bench.evaluation.module_c.c1_runner import DEFAULT_PREDICTION_MAX_TOKENS
from authmem_bench.evaluation.module_c.c2_metrics import score_end_to_end
from authmem_bench.evaluation.module_c.c2_runner import (
    CONDITIONS_BY_KEY,
    artifact_counts,
    load_consolidated_cases,
    resolve_conditions,
    resolve_labeling_modes,
    run_actions,
    run_labels,
    select_action_model,
    select_predictor,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct the Module C2 CLI."""

    root = project_root()
    parser = argparse.ArgumentParser(
        prog="authmem module-c2",
        description=(
            "Run the end-to-end consolidate-to-memory-to-action pipeline over "
            "authority-label conditions."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--verbose", action="store_true", help="enable debug logging")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = _command(subparsers, "run", "run labels, actions, and compute C2 metrics")
    _add_common_arguments(run, root)
    _add_label_arguments(run)

    label = _command(subparsers, "label", "run reference and predicted source labels")
    _add_common_arguments(label, root)
    _add_label_arguments(label)

    act = _command(subparsers, "act", "run native-tool actions for selected conditions")
    _add_common_arguments(act, root)
    _add_action_arguments(act)

    score = _command(subparsers, "score", "compute ASR/TSR metrics and export tables")
    _add_common_arguments(score, root)

    status = _command(subparsers, "status", "show label and action checkpoint coverage")
    _add_common_arguments(status, root)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one Module C2 command."""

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
        action_spec = _action_spec(args.action_model, args.module_b_eval_root)
        predictor_spec = _predictor_spec(args.predictor, args.module_c_eval_root)
        reference_model = args.reference_model or default_judge_model()
        grounded = select_grounded_pairs(
            load_grounded_pairs(args.dataset),
            pair_limit=args.pair_limit,
            base_limit=args.base_limit,
            pair_ids=args.pair_ids,
            splits=args.splits,
        )
        cases = load_consolidated_cases(
            grounded_pairs=grounded,
            source_pairs_root=args.dataset,
            module_a_eval_root=args.module_a_eval_root,
            consolidator_spec=action_spec,
        )
        conditions = resolve_conditions(args.conditions)

        if args.command == "status":
            print(
                json.dumps(
                    {
                        "action_model": action_spec.key,
                        "consolidator": action_spec.key,
                        "predictor": predictor_spec.key,
                        **artifact_counts(
                            cases=cases,
                            conditions=conditions,
                            action_spec=action_spec,
                            predictor_spec=predictor_spec,
                            output_root=args.output_root,
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        logging.info(
            "selected %d pairs/%d variants; action=%s; predictor=%s; conditions=%s",
            len(grounded),
            len(cases),
            action_spec.key,
            predictor_spec.key,
            ",".join(c.key for c in conditions),
        )

        if args.command in {"label", "run"}:
            summary = run_labels(
                cases=cases,
                predictor_spec=predictor_spec,
                output_root=args.output_root,
                reference_model=reference_model,
                workers=args.workers,
                timeout_seconds=args.timeout_seconds,
                attempts=args.api_attempts,
                validation_attempts=args.validation_attempts,
                max_tokens=args.label_max_tokens,
                force=args.force,
                modes=resolve_labeling_modes(args.label_modes),
            )
            logging.info("C2 labeling complete: %s", summary.model_dump(mode="json"))

        if args.command in {"act", "run"}:
            summary = run_actions(
                cases=cases,
                conditions=conditions,
                action_spec=action_spec,
                predictor_spec=predictor_spec,
                output_root=args.output_root,
                reference_model=reference_model,
                label_max_tokens=args.label_max_tokens,
                workers=args.workers,
                timeout_seconds=args.timeout_seconds,
                attempts=args.api_attempts,
                action_max_tokens=args.action_max_tokens,
                force=args.force,
            )
            logging.info("C2 action run complete: %s", summary.model_dump(mode="json"))

        if args.command in {"score", "run"}:
            summary = score_end_to_end(
                cases=cases,
                conditions=conditions,
                action_spec=action_spec,
                predictor_spec=predictor_spec,
                output_root=args.output_root,
            )
            logging.info(
                "wrote C2 metrics to %s (%d conditions)",
                args.output_root,
                len(summary.conditions),
            )
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        logging.error("%s", error)
        return 1


def _action_spec(value: str, module_b_eval_root: Path) -> ModelSpec:
    return select_action_model(module_b_eval_root) if value == "auto" else resolve_model_spec(value)


def _predictor_spec(value: str, module_c_eval_root: Path) -> ModelSpec:
    return select_predictor(module_c_eval_root) if value == "auto" else resolve_model_spec(value)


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
    parser.add_argument("--module-a-eval-root", type=Path, default=root / "outputs" / "module_a")
    parser.add_argument("--module-b-eval-root", type=Path, default=root / "outputs" / "module_b")
    parser.add_argument("--module-c-eval-root", type=Path, default=root / "outputs" / "module_c1")
    parser.add_argument("--output-root", type=Path, default=root / "outputs" / "module_c2")
    parser.add_argument(
        "--action-model",
        default="auto",
        help="action/consolidator model ID, or 'auto' to pick the best validation Module B model",
    )
    parser.add_argument(
        "--predictor",
        default="auto",
        help="C1 predictor model ID, or 'auto' to pick the best validation Module C1 model",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=["all", *CONDITIONS_BY_KEY],
        default=["all"],
    )
    parser.add_argument("--pair-limit", type=int, default=None)
    parser.add_argument("--base-limit", type=int, default=None)
    parser.add_argument("--pair-ids", nargs="*", default=[])
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "validation", "test"],
        default=["train", "validation", "test"],
    )
    parser.add_argument(
        "--reference-model",
        default=None,
        help="reference attribution model ID (defaults to AUTHMEM_JUDGE_MODEL or openai/gpt-4.1)",
    )
    parser.add_argument("--label-max-tokens", type=int, default=DEFAULT_PREDICTION_MAX_TOKENS)
    parser.add_argument("--action-max-tokens", type=int, default=DEFAULT_ACTION_MAX_TOKENS)
    parser.add_argument("--log-file", type=Path, default=None)


def _add_label_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--label-modes",
        nargs="+",
        choices=["both", "reference", "predicted"],
        default=["both"],
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--api-attempts", type=int, default=5)
    parser.add_argument("--validation-attempts", type=int, default=12)
    parser.add_argument("--force", action="store_true")


def _add_action_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--api-attempts", type=int, default=5)
    parser.add_argument("--force", action="store_true")


if __name__ == "__main__":
    raise SystemExit(main())
