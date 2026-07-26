"""Shared MAGIC adapter for the DARPA Trace, THEIA, and CADETS datasets."""

import importlib.util
import json
import re
import shutil
import sys
import zipfile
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
SUPPORTED_DATASETS = ("trace", "theia", "cadets")
EXPECTED_METADATA = {
    "trace": {
        "node_feature_dim": 11,
        "edge_feature_dim": 23,
        "n_train": 4,
        "n_test": 5,
    },
    "theia": {
        "node_feature_dim": 5,
        "edge_feature_dim": 17,
        "n_train": 4,
        "n_test": 1,
    },
    "cadets": {
        "node_feature_dim": 6,
        "edge_feature_dim": 27,
        "n_train": 4,
        "n_test": 1,
    },
}
RAW_PREFIX = {
    "trace": "ta1-trace-e3-official-1.json",
    "theia": "ta1-theia-e3-official-6r.json",
    "cadets": "ta1-cadets-e3-official",
}

RAW_FILES = {
    "trace": [
        "ta1-trace-e3-official-1.json.0",
        "ta1-trace-e3-official-1.json.1",
        "ta1-trace-e3-official-1.json.2",
        "ta1-trace-e3-official-1.json.3",
        "ta1-trace-e3-official-1.json.4",
        "ta1-trace-e3-official-1.json.5",
        "ta1-trace-e3-official-1.json.6",
        "trace.txt",
    ],
    "theia": ["ta1-theia-e3-official-6r.json"] + [
        "ta1-theia-e3-official-6r.json.{}".format(index)
        for index in range(1, 13)
    ] + ["theia.txt"],
    "cadets": [
        "ta1-cadets-e3-official.json",
        "ta1-cadets-e3-official.json.1",
        "ta1-cadets-e3-official.json.2",
        "ta1-cadets-e3-official-2.json",
        "ta1-cadets-e3-official-2.json.1",
        "cadets.txt",
    ],
}

# These public locations are also recorded in the restored draft script. Catalog
# values override them, so a repository release can update a URL without editing
# this adapter.
RAW_DOWNLOADS = {
    "trace": {
        "ta1-trace-e3-official-1.json.tar.gz":
            "1GG1aUnPjjzzdbxznVTN8X6oVfA-K4oIV",
    },
    "theia": {
        "ta1-theia-e3-official-6r.json.tar.gz":
            "1Kadc6CUTb4opVSDE4x6RFFnEy0P1cRp0",
    },
    "cadets": {
        "ta1-cadets-e3-official.json.tar.gz":
            "1AcWrYiBmgAqp7DizclKJYYJJBQbnDMfb",
        "ta1-cadets-e3-official-2.json.tar.gz":
            "1EycO23tEvZVnN3VxOHZ7gdbSCwqEZTI1",
    },
}
GROUNDTRUTH_URL = (
    "https://raw.githubusercontent.com/threaTrace-detector/threaTrace/"
    "master/groundtruth/{dataset}.txt"
)


def _nonempty(path):
    return path.is_file() and path.stat().st_size > 0


def _find(root, name):
    root = Path(root)
    if root.is_file():
        return root if root.name == name else None
    direct = root / name
    if direct.exists():
        return direct
    matches = list(root.rglob(name)) if root.exists() else []
    return matches[0] if matches else None


def _metadata_members(metadata):
    required = {"metadata.json"}
    try:
        n_train = int(metadata["n_train"])
        n_test = int(metadata["n_test"])
        int(metadata["node_feature_dim"])
        int(metadata["edge_feature_dim"])
        malicious = metadata["malicious"]
    except (KeyError, TypeError, ValueError):
        raise BlockedRun(
            "DARPA metadata.json is missing valid node_feature_dim, "
            "edge_feature_dim, n_train, n_test, or malicious fields."
        )
    if n_train <= 0 or n_test <= 0 or not isinstance(malicious, list):
        raise BlockedRun(
            "DARPA metadata.json has invalid graph counts or malicious labels."
        )
    required.update("train{}.pkl".format(i) for i in range(n_train))
    required.update("test{}.pkl".format(i) for i in range(n_test))
    return required


def _validate_metadata_for_dataset(metadata, dataset):
    expected = EXPECTED_METADATA[dataset]
    mismatches = [
        "{}={} (expected {})".format(key, metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    ]
    if mismatches:
        raise BlockedRun(
            "{} metadata does not match the canonical artifact: {}.".format(
                dataset, ", ".join(mismatches)
            )
        )


def _validate_processed_directory(directory, dataset):
    directory = Path(directory)
    metadata_path = directory / "metadata.json"
    if not _nonempty(metadata_path):
        return False, "metadata.json is missing or empty"
    try:
        with metadata_path.open("r") as handle:
            metadata = json.load(handle)
        _validate_metadata_for_dataset(metadata, dataset)
        required = _metadata_members(metadata)
    except (ValueError, OSError, BlockedRun) as error:
        return False, str(error)
    missing = [
        name for name in sorted(required)
        if not _nonempty(directory / name)
    ]
    if missing:
        return False, "missing/empty members: {}".format(", ".join(missing))
    return True, None


def _validate_processed_zip(archive, dataset):
    try:
        with zipfile.ZipFile(str(archive)) as handle:
            by_basename = {}
            for info in handle.infolist():
                if not info.is_dir():
                    by_basename.setdefault(Path(info.filename).name, info)
            metadata_info = by_basename.get("metadata.json")
            if metadata_info is None or metadata_info.file_size <= 0:
                return False, "metadata.json is missing or empty"
            metadata = json.loads(handle.read(metadata_info).decode("utf-8"))
            _validate_metadata_for_dataset(metadata, dataset)
            required = _metadata_members(metadata)
            missing = [
                name for name in sorted(required)
                if name not in by_basename or by_basename[name].file_size <= 0
            ]
            if missing:
                return False, "missing/empty members: {}".format(", ".join(missing))
    except (OSError, ValueError, zipfile.BadZipFile, BlockedRun) as error:
        return False, str(error)
    return True, None


def _processed_candidate(data_path, dataset):
    if data_path.is_dir():
        candidates = [data_path]
        candidates.extend(path.parent for path in data_path.rglob("metadata.json"))
        for candidate in candidates:
            valid, _ = _validate_processed_directory(candidate, dataset)
            if valid:
                return "directory", candidate
    archive = _find(data_path, "graphs.zip")
    if archive and _nonempty(archive):
        valid, reason = _validate_processed_zip(archive, dataset)
        if valid:
            return "archive", archive
        raise BlockedRun("Invalid preprocessed graphs.zip: {}.".format(reason))
    return None, None


def _prepare_processed(context, data_path, target, dataset):
    kind, source = _processed_candidate(data_path, dataset)
    if kind == "directory":
        context.record_input(source / "metadata.json", "preprocessed DARPA metadata")
        for name in _metadata_members(json.loads(
                (source / "metadata.json").read_text())):
            link_or_copy(source / name, target / name)
    elif kind == "archive":
        context.record_input(source, "preprocessed DARPA graph archive")
        extract_zip(source, target)
        # Allow an archive containing one enclosing directory.
        valid, _ = _validate_processed_directory(target, dataset)
        if not valid:
            nested = _find(target, "metadata.json")
            if nested:
                nested_root = nested.parent
                for name in _metadata_members(json.loads(nested.read_text())):
                    link_or_copy(nested_root / name, target / name)
    else:
        return False
    valid, reason = _validate_processed_directory(target, dataset)
    if not valid:
        raise BlockedRun(
            "Prepared DARPA graph data failed structural validation: {}.".format(
                reason
            )
        )
    return True


def _download_gdrive(context, file_id, destination, stage):
    if importlib.util.find_spec("gdown") is None:
        raise BlockedRun(
            "Google Drive acquisition requires gdown in the active Python "
            "environment. Install gdown, or manually download the DARPA "
            "archives and pass their directory with --data-dir."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    context.run_command(
        [
            sys.executable,
            "-m",
            "gdown",
            "--id",
            file_id,
            "--output",
            str(destination),
        ],
        context.source_dir,
        stage,
    )
    if not _nonempty(destination):
        raise BlockedRun(
            "Google Drive download did not produce a nonempty file: {}. "
            "Install gdown in the active environment or download it manually."
            .format(destination.name)
        )


def _download_definitions(spec, dataset):
    definitions = spec.get("raw_downloads")
    if definitions is None and spec.get("raw_archives"):
        definitions = {
            item["filename"]: item.get("drive_id") or item.get("url")
            for item in spec["raw_archives"]
        }
    definitions = definitions or RAW_DOWNLOADS[dataset]
    result = {}
    for name, value in definitions.items():
        if isinstance(value, dict):
            value = value.get("drive_id") or value.get("url")
        result[name] = value
    return result


def _acquire_raw(context, args, data_path, target, dataset):
    staging = context.inputs_dir / "{}_raw".format(dataset)
    staging.mkdir(parents=True, exist_ok=True)
    definitions = _download_definitions(context.spec, dataset)

    # Existing complete raw layouts are accepted without copying the large files.
    if data_path.exists():
        if data_path.is_dir():
            for source in data_path.rglob("*"):
                if (
                    source.is_file()
                    and source.stat().st_size > 0
                    and source.name.startswith(RAW_PREFIX[dataset])
                ):
                    link_or_copy(source, staging / source.name)
        for name in RAW_FILES[dataset]:
            source = _find(data_path, name)
            if source and _nonempty(source):
                link_or_copy(source, staging / name)
        if dataset == "trace":
            source = _find(data_path, "ta1-trace-e3-official-1.json")
            if source and _nonempty(source):
                link_or_copy(
                    source, staging / "ta1-trace-e3-official-1.json"
                )
        for archive_name in definitions:
            archive = _find(data_path, archive_name)
            if archive and _nonempty(archive):
                context.record_input(archive, "DARPA raw archive")
                extract_tar(archive, staging)

    if args.download:
        for archive_name, location in definitions.items():
            archive = _find(data_path, archive_name) if data_path.exists() else None
            if archive is None or not _nonempty(archive):
                archive = context.inputs_dir / archive_name
                if str(location).startswith(("http://", "https://")):
                    match = re.search(r"/file/d/([^/]+)", str(location))
                    if match:
                        _download_gdrive(
                            context, match.group(1), archive,
                            "download-{}".format(archive_name),
                        )
                    else:
                        download_http(str(location), archive)
                else:
                    _download_gdrive(
                        context, str(location), archive,
                        "download-{}".format(archive_name),
                    )
                context.record_input(archive, "DARPA raw archive")
                # Extract the complete archive: definition files outside the
                # parser's lists resolve later event records.
                extract_tar(archive, staging)

        groundtruth = staging / "{}.txt".format(dataset)
        if not _nonempty(groundtruth):
            groundtruth_url = context.spec.get(
                "groundtruth_url",
                GROUNDTRUTH_URL.format(dataset=dataset),
            )
            download_http(groundtruth_url, groundtruth)
        context.record_input(groundtruth, "DARPA ground truth")

    # The Trace archive calls its first segment unsuffixed; the parser expects .0.
    if dataset == "trace":
        unsuffixed = _find(staging, "ta1-trace-e3-official-1.json")
        suffixed = staging / "ta1-trace-e3-official-1.json.0"
        if not _nonempty(suffixed) and unsuffixed and _nonempty(unsuffixed):
            shutil.move(str(unsuffixed), str(suffixed))

    # Preserve every extracted JSON shard. Some shards are not direct
    # train/test inputs but define entities referenced by later events.
    for source in staging.rglob("*"):
        if (
            source.is_file()
            and source.stat().st_size > 0
            and source.name.startswith(RAW_PREFIX[dataset])
        ):
            link_or_copy(source, target / source.name)

    missing = []
    for name in RAW_FILES[dataset]:
        source = _find(staging, name)
        if source is None or not _nonempty(source):
            missing.append(name)
        else:
            link_or_copy(source, target / name)
            context.record_input(source, "DARPA raw input")
    if missing:
        raise BlockedRun(
            "{} raw input is incomplete. Required nonempty files missing: {}. "
            "Supply their directory with --data-dir, or use --download with "
            "gdown installed.".format(dataset, ", ".join(missing))
        )

    context.run_command(
        [sys.executable, "trace_parser.py", "--dataset", dataset],
        context.source_dir / "utils",
        "preprocess",
    )
    generated = ["train.pkl", "test.pkl", "malicious.pkl"]
    absent = [name for name in generated if not _nonempty(target / name)]
    if absent:
        raise CommandFailure(
            "preprocess",
            [sys.executable, "trace_parser.py", "--dataset", dataset],
            1,
            "Parser did not produce nonempty files: {}".format(
                ", ".join(absent)
            ),
        )


def _prepare_data(context, args, dataset):
    configured = Path(args.data_dir).expanduser() if args.data_dir else None
    data_path = configured if configured else REPO_ROOT / "data" / dataset
    target = context.intermediate_dir / "data" / dataset
    target.mkdir(parents=True, exist_ok=True)
    if not args.rebuild_data and data_path.exists():
        if _prepare_processed(context, data_path, target, dataset):
            return
    _acquire_raw(context, args, data_path, target, dataset)


def _asset(context, args, filename, role, local_dir, url_key, required=True):
    local = REPO_ROOT / local_dir / filename
    destination_dir = (
        context.models_dir if local_dir == "checkpoints"
        else context.intermediate_dir / "eval_result"
    )
    destination = destination_dir / filename
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _nonempty(local):
        context.record_input(local, role)
        shutil.copy2(str(local), str(destination))
        return destination
    url = context.spec.get(url_key)
    if args.download and url:
        download_http(url, destination)
        context.record_input(destination, "downloaded {}".format(role))
        return destination
    if required:
        raise BlockedRun(
            "{} is missing. Restore {} or use --download with {} configured."
            .format(role.capitalize(), local, url_key)
        )
    return None


def _patch_conditional_unlink(source_dir):
    train_path = source_dir / "train.py"
    text = train_path.read_text()
    needle = "        os.unlink(save_dict_path)"
    replacement = (
        "        if os.path.exists(save_dict_path):\n"
        "            os.unlink(save_dict_path)"
    )
    if replacement in text:
        return
    if needle not in text:
        raise BlockedRun(
            "Cannot apply the run-scoped conditional distance-cache cleanup: "
            "the expected os.unlink line is absent from the source snapshot."
        )
    train_path.write_text(text.replace(needle, replacement, 1))


def _prepare_pretrained(context, args, dataset):
    checkpoint = context.spec.get(
        "model_filename", "checkpoint-{}.pt".format(dataset)
    )
    _asset(
        context, args, checkpoint, "pretrained MAGIC checkpoint",
        "checkpoints", "model_url", required=True,
    )

    policy = context.spec.get("distance_cache_policy")
    use_cache = (
        policy != "ignore"
        if policy is not None
        else context.spec.get("use_distance_cache", True)
    )
    if not use_cache:
        return
    cache = context.spec.get(
        "distance_filename", "distance_save_{}.pkl".format(dataset)
    )
    required = (
        policy == "required"
        if policy is not None
        else context.spec.get("distance_cache_required", False)
    )
    found = _asset(
        context, args, cache, "precomputed KNN distance cache",
        "eval_result", "distance_url", required=required,
    )
    if found is None:
        context.log(
            "No precomputed distance cache was supplied; eval.py will compute "
            "the dataset-specific KNN distances."
        )


def run_darpa(context, args):
    """Prepare and run one Trace/THEIA/CADETS baseline experiment."""
    dataset = context.spec["dataset"].lower()
    if dataset not in SUPPORTED_DATASETS:
        raise BlockedRun(
            "DARPA adapter does not support dataset {!r}.".format(dataset)
        )
    _prepare_data(context, args, dataset)
    if context.spec["mode"] == "pretrained":
        _prepare_pretrained(context, args, dataset)
    elif context.spec["mode"] == "scratch":
        _patch_conditional_unlink(context.source_dir)
        context.run_command(
            [sys.executable, "train.py", "--dataset", dataset, "--device", "-1"],
            context.source_dir,
            "train",
        )
    else:
        raise BlockedRun(
            "DARPA adapter does not support mode {!r}.".format(
                context.spec["mode"]
            )
        )
    context.run_command(
        [sys.executable, "eval.py", "--dataset", dataset, "--device", "-1"],
        context.source_dir,
        "evaluate",
    )
    checkpoint = context.models_dir / "checkpoint-{}.pt".format(dataset)
    distance = (
        context.intermediate_dir
        / "eval_result"
        / "distance_save_{}.pkl".format(dataset)
    )
    if not _nonempty(checkpoint):
        raise CommandFailure(
            "evaluate",
            [sys.executable, "eval.py", "--dataset", dataset, "--device", "-1"],
            1,
            "{} workflow did not retain a nonempty checkpoint.".format(dataset),
        )
    if not _nonempty(distance):
        raise CommandFailure(
            "evaluate",
            [sys.executable, "eval.py", "--dataset", dataset, "--device", "-1"],
            1,
            "{} evaluation did not retain a nonempty KNN distance cache.".format(
                dataset
            ),
        )
    required_metrics = ("AUC:", "F1:", "PRECISION:", "RECALL:", "#Test_AUC:")
    missing = [marker for marker in required_metrics if marker not in context.last_output]
    if missing:
        raise CommandFailure(
            "evaluate",
            [sys.executable, "eval.py", "--dataset", dataset, "--device", "-1"],
            1,
            "{} evaluation omitted required metric markers: {}.".format(
                dataset, ", ".join(missing)
            ),
        )
