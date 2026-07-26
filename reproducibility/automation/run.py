#!/usr/bin/env python3
import argparse
import json
import re
import sys
from pathlib import Path

from adapter_darpa import run_darpa
from adapter_streamspot import run_streamspot
from adapter_wget_all import run_wget_all
from adapter_wget_five import run_wget_five
from adapter_wget_type2 import run_wget_type2
from runner_common import (
    BlockedRun,
    RunContext,
    catalog_payload,
    copy_path,
    execute_workflow,
    link_or_copy,
    load_experiment,
    read_json,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
AUTOMATION_DIR = Path(__file__).resolve().parent
CATALOG_PATH = AUTOMATION_DIR / "experiments.json"
EXPECTED_PATH = AUTOMATION_DIR / "expected_results.json"
NUMBER_PATTERN = r"([-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?)"


class RunnerArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(4, "{}: error: {}\n".format(self.prog, message))


def build_parser():
    parser = RunnerArgumentParser(description="MAGIC reproducibility runner")
    subparsers = parser.add_subparsers(dest="command")

    list_parser = subparsers.add_parser("list", help="List supported experiments")
    list_parser.add_argument("--json", action="store_true", dest="as_json")

    run_parser = subparsers.add_parser("run", help="Run one experiment")
    run_parser.add_argument("--dataset", required=True)
    run_parser.add_argument("--mode", choices=["pretrained", "scratch"], required=True)
    run_parser.add_argument("--experiment", required=True)
    run_parser.add_argument("--data-dir")
    run_parser.add_argument("--download", action="store_true")
    run_parser.add_argument("--rebuild-data", action="store_true")
    run_parser.add_argument("--output-dir")
    return parser


def snapshot_source(context):
    automation_snapshot = context.source_dir / "automation"
    automation_snapshot.mkdir(parents=True, exist_ok=True)
    for name in (
        "run.py",
        "adapter_darpa.py",
        "adapter_streamspot.py",
        "adapter_wget.py",
        "adapter_wget_all.py",
        "adapter_wget_five.py",
        "adapter_wget_type2.py",
        "runner_common.py",
        "experiments.json",
        "expected_results.json",
        "README.md",
    ):
        copy_path(AUTOMATION_DIR / name, automation_snapshot / name)
    for name in ("README.md", "LICENSE", "train.py", "eval.py"):
        copy_path(REPO_ROOT / name, context.source_dir / name)
    copy_path(REPO_ROOT / "model", context.source_dir / "model")
    copy_path(
        REPO_ROOT / "utils",
        context.source_dir / "utils",
        ignore_patterns=["__pycache__", "*.pyc"],
    )

    data_root = context.intermediate_dir / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    link_or_copy(data_root, context.source_dir / "data")
    link_or_copy(context.models_dir, context.source_dir / "checkpoints")
    eval_result = context.intermediate_dir / "eval_result"
    eval_result.mkdir(parents=True, exist_ok=True)
    link_or_copy(eval_result, context.source_dir / "eval_result")


def workflow_factory(args):
    def workflow(context):
        snapshot_source(context)
        adapter = context.spec.get("adapter")
        if adapter == "streamspot":
            run_streamspot(context, args)
        elif adapter == "wget_type2":
            run_wget_type2(context, args)
        elif adapter == "wget_five":
            run_wget_five(context, args)
        elif adapter == "wget_all":
            run_wget_all(context, args)
        elif adapter == "darpa_entity":
            run_darpa(context, args)
        else:
            raise BlockedRun(
                "No MAGIC automation adapter is registered for {!r}.".format(
                    adapter
                )
            )

    return workflow


def last_float(text, patterns):
    value = None
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE | re.MULTILINE):
            try:
                value = float(match.group(1))
            except ValueError:
                value = match.group(1)
    return value


def metric_pair(text, labels):
    mean = None
    std = None
    for label in labels:
        pattern = (
            r"^{}\s*:\s*{}".format(re.escape(label), NUMBER_PATTERN)
            + r"(?:\s*(?:\+|±)\s*"
            + NUMBER_PATTERN
            + r")?"
        )
        for match in re.finditer(pattern, text, flags=re.IGNORECASE | re.MULTILINE):
            mean = float(match.group(1))
            std = float(match.group(2)) if match.group(2) is not None else None
    return mean, std


def parse_metrics(log_path):
    text = Path(log_path).read_text(errors="replace") if Path(log_path).exists() else ""
    metrics = {"accuracy": None}
    for key, labels in (
        ("tp", ["TP"]),
        ("tn", ["TN"]),
        ("fp", ["FP"]),
        ("fn", ["FN"]),
        ("precision", ["PRECISION"]),
        ("recall", ["RECALL"]),
        ("f1", ["F1"]),
        # Read the rounded summary first and prefer the full AUC line.
        ("auc", ["#Test_AUC", "AUC"]),
    ):
        mean, std = metric_pair(text, labels)
        metrics[key] = mean
        if std is not None:
            metrics[key + "_std"] = std
    return metrics


def attach_reference(spec):
    expected = read_json(EXPECTED_PATH)
    reference = next(
        (
            item
            for item in expected.get("references", [])
            if item.get("dataset") == spec["dataset"]
            and item.get("mode") == spec["mode"]
            and item.get("experiment") == spec["experiment"]
        ),
        None,
    )
    spec["reference_result"] = reference or {
        "status": "informational",
        "note": "No documented reference result is available for this combination.",
    }


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "list":
        catalog = read_json(CATALOG_PATH)
        payload = catalog_payload(catalog)
        if args.as_json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            for item in payload["experiments"]:
                print(
                    "{dataset} {mode} {experiment} supported={supported}".format(
                        **item
                    )
                )
        return 0
    if args.command != "run":
        parser.print_help()
        return 4
    try:
        catalog, spec = load_experiment(
            CATALOG_PATH, args.dataset, args.mode, args.experiment
        )
    except ValueError as error:
        parser.error(str(error))
    if not spec.get("supported", False):
        print(spec.get("unsupported_reason", "This combination is unsupported."))
        return 3
    attach_reference(spec)
    context = RunContext(
        REPO_ROOT,
        catalog["system"],
        spec,
        output_root=args.output_dir,
    )
    return execute_workflow(context, workflow_factory(args), parse_metrics)


if __name__ == "__main__":
    sys.exit(main())
