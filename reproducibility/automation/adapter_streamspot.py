"""StreamSpot workflow adapter for the MAGIC reproducibility runner."""

import shutil
import sys
from pathlib import Path

from runner_common import (
    BlockedRun,
    CommandFailure,
    download_http,
    extract_tar,
    extract_zip,
    link_or_copy,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET = "streamspot"


def _candidate_path(data_path, filename):
    if data_path.is_file() and data_path.name == filename:
        return data_path
    if data_path.is_dir():
        direct = data_path / filename
        if direct.exists():
            return direct
        matches = sorted(data_path.rglob(filename), key=lambda item: str(item))
        if matches:
            return matches[0]
    return None


def _nonempty_file(path):
    return path is not None and path.is_file() and path.stat().st_size > 0


def _acquire_raw(context, args, data_path):
    raw = _candidate_path(data_path, "all.tsv")
    if _nonempty_file(raw):
        context.record_input(raw, "streamspot raw data")
        return raw

    archive = _candidate_path(data_path, "all.tar.gz")
    if archive is None and args.download:
        archive = context.inputs_dir / "all.tar.gz"
        context.log("Downloading the public StreamSpot archive")
        download_http(context.spec["data_url"], archive)

    if _nonempty_file(archive):
        context.record_input(archive, "streamspot raw archive")
        extracted = context.inputs_dir / "streamspot_raw"
        extract_tar(archive, extracted)
        raw = _candidate_path(extracted, "all.tsv")
        if raw:
            context.record_input(raw, "streamspot extracted raw data")
            return raw

    raise BlockedRun(
        "StreamSpot raw data is missing. Supply a directory containing all.tsv "
        "or all.tar.gz with --data-dir, or use --download."
    )


def _prepare_data(context, args):
    configured = Path(args.data_dir).expanduser() if args.data_dir else None
    data_path = configured if configured else REPO_ROOT / "data" / DATASET
    if not data_path.exists() and not args.download:
        raise BlockedRun(
            "Data path does not exist: {}. Supply --data-dir or --download.".format(
                data_path
            )
        )

    target = context.intermediate_dir / "data" / DATASET
    target.mkdir(parents=True, exist_ok=True)

    if not args.rebuild_data and data_path.exists():
        graphs = _candidate_path(data_path, "graphs.pkl")
        if _nonempty_file(graphs):
            context.record_input(graphs, "preprocessed StreamSpot graphs")
            link_or_copy(graphs, target / "graphs.pkl")
            return

        archive = _candidate_path(data_path, "graphs.zip")
        if _nonempty_file(archive):
            context.record_input(archive, "preprocessed StreamSpot graph archive")
            extract_zip(archive, target)
            graphs = target / "graphs.pkl"
            if _nonempty_file(graphs):
                return
            raise BlockedRun(
                "graphs.zip did not contain a nonempty graphs.pkl file."
            )

    raw = _acquire_raw(context, args, data_path)
    link_or_copy(raw, target / "all.tsv")
    command = [sys.executable, "streamspot_parser.py"]
    context.run_command(command, context.source_dir / "utils", "preprocess")
    graphs = target / "graphs.pkl"
    if not _nonempty_file(graphs):
        raise CommandFailure(
            "preprocess",
            command,
            1,
            "StreamSpot preprocessing did not produce a nonempty graphs.pkl.",
        )


def _prepare_pretrained_model(context, args):
    filename = context.spec["model_filename"]
    local = REPO_ROOT / "checkpoints" / filename
    destination = context.models_dir / filename
    if _nonempty_file(local):
        context.record_input(local, "pretrained MAGIC model")
        shutil.copy2(str(local), str(destination))
        return

    if args.download:
        context.log("Downloading the pretrained MAGIC StreamSpot model")
        download_http(context.spec["model_url"], destination)
        context.record_input(destination, "downloaded pretrained MAGIC model")
        return

    raise BlockedRun(
        "Pretrained model {} is missing. Restore it in checkpoints/ or rerun "
        "with --download.".format(filename)
    )


def run_streamspot(context, args):
    _prepare_data(context, args)
    if context.spec["mode"] == "pretrained":
        _prepare_pretrained_model(context, args)
    else:
        context.run_command(
            [sys.executable, "train.py", "--dataset", DATASET],
            context.source_dir,
            "train",
        )
    context.run_command(
        [sys.executable, "eval.py", "--dataset", DATASET],
        context.source_dir,
        "evaluate",
    )
