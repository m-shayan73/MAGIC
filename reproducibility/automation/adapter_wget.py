"""Wget workflow adapter for the MAGIC reproducibility runner.

The central runner owns RunContext creation and the source snapshot.  This
module prepares Wget inputs inside that snapshot, applies the documented Wget
corrections there, and runs preprocessing/training/evaluation.
"""

import json
import os
import re
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from runner_common import (
    BlockedRun,
    CommandFailure,
    download_http,
    extract_zip,
    link_or_copy,
    write_json,
)


DATASET = "wget"
GRAPH_COUNT = 150
ATTACK_COUNT = 25
BENIGN_COUNT = 125
DEFAULT_DATAVERSE_DOI = "doi:10.7910/DVN/IA8UOS"
RAW_ARCHIVES = (
    ("attack", "attack_baseline.tar.gz"),
    ("benign", "benign.tar.gz"),
)
DEFAULT_MODEL_URL = (
    "https://raw.githubusercontent.com/m-shayan73/MAGIC/main/"
    "checkpoints/checkpoint-wget.pt"
)


def _nonempty_file(path):
    return path is not None and path.is_file() and path.stat().st_size > 0


def _candidate(data_path, filename):
    """Return a deterministic match for filename below data_path."""
    data_path = Path(data_path)
    if data_path.is_file() and data_path.name == filename:
        return data_path
    if not data_path.is_dir():
        return None
    direct = data_path / filename
    if direct.exists():
        return direct
    matches = sorted(data_path.rglob(filename), key=lambda item: str(item))
    return matches[0] if matches else None


def _validate_graph_archive(archive):
    try:
        with zipfile.ZipFile(str(archive)) as handle:
            members = [
                info
                for info in handle.infolist()
                if not info.is_dir() and Path(info.filename).name == "graphs.pkl"
            ]
            if len(members) != 1 or members[0].file_size <= 0:
                raise BlockedRun(
                    "Wget graphs.zip must contain exactly one nonempty graphs.pkl."
                )
    except (OSError, zipfile.BadZipFile) as error:
        raise BlockedRun("Invalid Wget graph archive {}: {}".format(archive, error))


def _record_ordering_evidence(context, evidence):
    path = context.inputs_dir / "wget_ordering.json"
    write_json(path, evidence)
    context.result["ordering_evidence"] = {
        "path": "../files/inputs/wget_ordering.json",
        "verification": evidence["verification"],
    }
    context._write_result()


def _prepare_reusable_graphs(context, data_path):
    target = context.intermediate_dir / "data" / DATASET
    target.mkdir(parents=True, exist_ok=True)
    graphs = _candidate(data_path, "graphs.pkl")
    if _nonempty_file(graphs):
        context.record_input(graphs, "preprocessed Wget graphs")
        link_or_copy(graphs, target / "graphs.pkl")
        _record_ordering_evidence(
            context,
            {
                "verification": "inherited-preprocessed-artifact",
                "source": str(graphs.resolve()),
                "note": (
                    "The pickle does not preserve raw log filenames; canonical "
                    "raw ordering cannot be independently verified."
                ),
            },
        )
        return True

    archive = _candidate(data_path, "graphs.zip")
    if _nonempty_file(archive):
        _validate_graph_archive(archive)
        context.record_input(archive, "preprocessed Wget graph archive")
        extract_zip(archive, target)
        extracted = target / "graphs.pkl"
        if not _nonempty_file(extracted):
            raise BlockedRun("Wget graphs.zip did not yield a nonempty graphs.pkl.")
        _record_ordering_evidence(
            context,
            {
                "verification": "inherited-preprocessed-artifact",
                "source": str(archive.resolve()),
                "note": (
                    "The pickle does not preserve raw log filenames; canonical "
                    "raw ordering cannot be independently verified."
                ),
            },
        )
        return True
    return False


def _dataverse_urls(doi):
    metadata_url = (
        "https://dataverse.harvard.edu/api/datasets/:persistentId/"
        "?persistentId={}".format(doi)
    )
    request = urllib.request.Request(
        metadata_url, headers={"User-Agent": "artifact-runner/1"}
    )
    try:
        with urllib.request.urlopen(request) as response:
            payload = json.load(response)
    except Exception as error:
        raise BlockedRun(
            "Could not query Harvard Dataverse for Wget: {}".format(error)
        )

    wanted = {filename for _, filename in RAW_ARCHIVES}
    result = {}
    try:
        entries = payload["data"]["latestVersion"]["files"]
        for entry in entries:
            data_file = entry["dataFile"]
            filename = data_file["filename"]
            if filename in wanted:
                result[filename] = (
                    "https://dataverse.harvard.edu/api/access/datafile/{}"
                ).format(data_file["id"])
    except (KeyError, TypeError) as error:
        raise BlockedRun("Unexpected Harvard Dataverse response: {}".format(error))
    missing = sorted(wanted.difference(result))
    if missing:
        raise BlockedRun(
            "Harvard Dataverse did not list required Wget archives: {}".format(
                ", ".join(missing)
            )
        )
    return result


def _acquire_archives(context, args, data_path):
    archives = {}
    for role, filename in RAW_ARCHIVES:
        candidate = _candidate(data_path, filename)
        if _nonempty_file(candidate):
            archives[role] = candidate

    if len(archives) != len(RAW_ARCHIVES) and getattr(args, "download", False):
        urls = context.spec.get("raw_files") or _dataverse_urls(
            context.spec.get("data_doi", DEFAULT_DATAVERSE_DOI)
        )
        for role, filename in RAW_ARCHIVES:
            if role not in archives:
                destination = context.inputs_dir / filename
                context.log("Downloading Wget raw archive {}".format(filename))
                download_http(urls[filename], destination)
                archives[role] = destination

    if len(archives) != len(RAW_ARCHIVES):
        missing = [
            filename for role, filename in RAW_ARCHIVES if role not in archives
        ]
        raise BlockedRun(
            "Raw Wget preprocessing requires {}. Supply both archives with "
            "--data-dir or use --download.".format(", ".join(missing))
        )
    return archives


def _canonical_log_index(role, member):
    if not member.isfile():
        return None
    basename = Path(member.name).name
    pattern = (
        r"^wget-baseline-attack-([0-9]+)\.log$"
        if role == "attack"
        else r"^wget-normal-([0-9]+)\.log$"
    )
    match = re.match(pattern, basename)
    return int(match.group(1)) if match else None


def _extract_canonical_logs(context, archives, raw_dir):
    """Extract only experiment logs and give them a stable attack-first order."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    expected = {"attack": ATTACK_COUNT, "benign": BENIGN_COUNT}
    for role, filename in RAW_ARCHIVES:
        archive = archives[role]
        context.record_input(archive, "Wget {} raw archive".format(role))
        try:
            with tarfile.open(str(archive), "r:*") as handle:
                indexed_members = [
                    (_canonical_log_index(role, member), member)
                    for member in handle.getmembers()
                ]
                indexed_members = [
                    item for item in indexed_members if item[0] is not None
                ]
                indexed_members.sort(key=lambda item: item[0])
                observed_indices = [item[0] for item in indexed_members]
                if observed_indices != list(range(expected[role])):
                    raise BlockedRun(
                        "{} does not contain the complete canonical {} log "
                        "sequence 0 through {}.".format(
                            filename, role, expected[role] - 1
                        )
                    )
                members = [item[1] for item in indexed_members]
                if len(members) != expected[role]:
                    raise BlockedRun(
                        "{} contains {} canonical .log files; expected {} after "
                        "excluding base/ and stream/.".format(
                            filename, len(members), expected[role]
                        )
                    )
                for index, member in enumerate(members):
                    extracted = handle.extractfile(member)
                    if extracted is None:
                        raise BlockedRun(
                            "Could not read archive member {}".format(member.name)
                        )
                    destination = raw_dir / (
                        "wget-baseline-attack-{}.log".format(index)
                        if role == "attack"
                        else "wget-normal-{}.log".format(index)
                    )
                    with destination.open("wb") as output:
                        shutil.copyfileobj(extracted, output)
                    if destination.stat().st_size == 0:
                        raise BlockedRun(
                            "Extracted Wget log is empty: {}".format(member.name)
                        )
        except (OSError, tarfile.TarError) as error:
            raise BlockedRun("Invalid Wget archive {}: {}".format(archive, error))

    names = [path.name for path in raw_dir.glob("*.log")]
    if len(names) != GRAPH_COUNT:
        raise BlockedRun(
            "Canonical Wget raw directory has {} logs; expected {}.".format(
                len(names), GRAPH_COUNT
            )
        )
    expected_names = {
        "wget-baseline-attack-{}.log".format(index)
        for index in range(ATTACK_COUNT)
    }
    expected_names.update(
        "wget-normal-{}.log".format(index) for index in range(BENIGN_COUNT)
    )
    if set(names) != expected_names:
        raise BlockedRun("Canonical Wget raw filenames failed validation.")


def _replace_once(path, old, new, description):
    text = path.read_text()
    count = text.count(old)
    if count != 1:
        raise BlockedRun(
            "Cannot apply {} patch to {}: expected one match, found {}.".format(
                description, path, count
            )
        )
    path.write_text(text.replace(old, new))


def _patch_snapshot(context, profile):
    """Recreate the selected upstream Wget source stage in the run snapshot."""
    parser_path = context.source_dir / "utils" / "wget_parser.py"
    evaluation_path = context.source_dir / "model" / "eval.py"
    pooler_path = context.source_dir / "utils" / "poolers.py"
    for path in (parser_path, evaluation_path, pooler_path):
        if not path.is_file():
            raise BlockedRun("Source snapshot is missing {}".format(path))

    _replace_once(
        parser_path,
        "for fname in os.listdir(args.input):",
        """fname_list = [
        "wget-baseline-attack-{}.log".format(index)
        for index in range(25)
    ] + [
        "wget-normal-{}.log".format(index)
        for index in range(125)
    ]
    for fname in fname_list:""",
        "deterministic Wget input ordering",
    )

    profile_id = profile["profile_id"]
    if profile_id == "type2-corrected-order":
        evaluation_text = evaluation_path.read_text()
        if "pooler(g, out, [2])" not in evaluation_text:
            raise BlockedRun("Wget Type-2 pooling is missing from the snapshot.")
        if "set_random_seed(2022)" not in evaluation_text:
            raise BlockedRun("Wget Type-2 seed 2022 is missing from the snapshot.")
        return

    if profile_id == "five-node-types":
        # Preserve the author's d37a311 pooler exactly for mean pooling,
        # including its range(1, len(t)) behavior.
        pooler_path.write_text(
            """import torch.nn as nn
import torch


class Pooling(nn.Module):
    def __init__(self, pooler):
        super(Pooling, self).__init__()
        self.pooler = pooler

    def forward(self, graph, feat, t=None):
        feat = feat
        with graph.local_scope():
            if t is None:
                if self.pooler == 'mean':
                    return feat.mean(0, keepdim=True)
                elif self.pooler == 'sum':
                    return feat.sum(0, keepdim=True)
                elif self.pooler == 'max':
                    return feat.max(0, keepdim=True)
                else:
                    raise NotImplementedError
            elif isinstance(t, int):
                mask = (graph.ndata['type'] == t)
                if self.pooler == 'mean':
                    return feat[mask].mean(0, keepdim=True)
                elif self.pooler == 'sum':
                    return feat[mask].sum(0, keepdim=True)
                elif self.pooler == 'max':
                    return feat[mask].max(0, keepdim=True)
                else:
                    raise NotImplementedError
            else:
                mask = (graph.ndata['type'] == t[0])
                result = []
                for i in range(1, len(t)):
                    mask = (graph.ndata['type'] == t[i])
                    if self.pooler == 'mean':
                        result.append(feat[mask].mean(0, keepdim=True))
                    elif self.pooler == 'sum':
                        result.append(feat[mask].sum(0, keepdim=True))
                    elif self.pooler == 'max':
                        result.append(eat[mask].max(0, keepdim=True))
                    else:
                        raise NotImplementedError
                result = torch.cat(result, dim=-1)
                return result
"""
        )
        _replace_once(
            evaluation_path,
            "pooler(g, out, [2])",
            "pooler(g, out, [0, 1, 2, 3, 5])",
            "author five-type Wget pooling",
        )
        _replace_once(
            evaluation_path,
            "set_random_seed(2022)",
            "set_random_seed(0)",
            "author five-type evaluation seed",
        )
        evaluation_text = evaluation_path.read_text()
        if "pooler(g, out, [0, 1, 2, 3, 5])" not in evaluation_text:
            raise BlockedRun("Wget five-type source profile validation failed.")
        if "for i in range(1, len(t))" not in pooler_path.read_text():
            raise BlockedRun("Wget five-type pooler validation failed.")
        return

    if profile_id != "all-node-types":
        raise BlockedRun("Unknown Wget source profile: {}".format(profile_id))

    pooler_path.write_text(
        """import torch
import torch.nn as nn


class Pooling(nn.Module):
    def __init__(self, pooler):
        super(Pooling, self).__init__()
        self.pooler = pooler

    def forward(self, graph, feat, n_types=None):
        with graph.local_scope():
            if not n_types:
                if self.pooler == "mean":
                    return feat.mean(0, keepdim=True)
                if self.pooler == "sum":
                    return feat.sum(0, keepdim=True)
                if self.pooler == "max":
                    return feat.max(0, keepdim=True)
                raise NotImplementedError

            result = []
            for node_type in range(n_types):
                mask = graph.ndata["type"] == node_type
                if not mask.any():
                    result.append(
                        torch.zeros((1, feat.shape[-1]), device=feat.device)
                    )
                elif self.pooler == "mean":
                    result.append(feat[mask].mean(0, keepdim=True))
                elif self.pooler == "sum":
                    result.append(feat[mask].sum(0, keepdim=True))
                elif self.pooler == "max":
                    result.append(feat[mask].max(0, keepdim=True))
                else:
                    raise NotImplementedError
            return torch.cat(result, dim=-1)
"""
    )
    _replace_once(
        evaluation_path,
        """            if dataset != 'wget':
                out = pooler(g, out).cpu().numpy()
            else:
                out = pooler(g, out, [2]).cpu().numpy()""",
        """            if dataset != 'wget':
                out = pooler(g, out).cpu().numpy()
            else:
                out = pooler(
                    g, out, n_types=data['n_feat']
                ).cpu().numpy()""",
        "all-node-type Wget pooling",
    )
    _replace_once(
        evaluation_path,
        "evaluate_batch_level_using_knn(-1, dataset, x, y)",
        "evaluate_batch_level_using_knn(100, dataset, x, y)",
        "repeated Wget KNN evaluation",
    )
    _replace_once(
        evaluation_path,
        "x_train = (x_train - x_train_mean) / x_train_std\n"
        "            x_test = (x_test - x_train_mean) / x_train_std",
        "x_train = (x_train - x_train_mean) / (x_train_std + 1e-6)\n"
        "            x_test = (x_test - x_train_mean) / (x_train_std + 1e-6)",
        "epsilon-protected repeated KNN normalization",
    )

    parser_text = parser_path.read_text()
    evaluation_text = evaluation_path.read_text()
    if "wget-baseline-attack-{}.log" not in parser_text:
        raise BlockedRun("Wget deterministic-order patch validation failed.")
    if "evaluate_batch_level_using_knn(100, dataset, x, y)" not in evaluation_text:
        raise BlockedRun("Wget repeated-evaluation patch validation failed.")
    if "pooler(g, out, [2])" in evaluation_text:
        raise BlockedRun("Wget type-2-only pooling remains after source patch.")
    if "for node_type in range(n_types)" not in pooler_path.read_text():
        raise BlockedRun("Wget all-node-type pooling patch validation failed.")


def _prepare_rebuilt_graphs(context, args, data_path):
    target = context.intermediate_dir / "data" / DATASET
    raw_dir = target / "raw"
    processed_dir = target / "processed"
    final_dir = target / "final"
    for path in (raw_dir, processed_dir, final_dir):
        path.mkdir(parents=True, exist_ok=True)

    archives = _acquire_archives(context, args, data_path)
    _extract_canonical_logs(context, archives, raw_dir)
    sequence = [
        "wget-baseline-attack-{}.log".format(index)
        for index in range(ATTACK_COUNT)
    ] + [
        "wget-normal-{}.log".format(index)
        for index in range(BENIGN_COUNT)
    ]
    _record_ordering_evidence(
        context,
        {
            "verification": "verified-from-raw-filenames",
            "source": str(raw_dir.resolve()),
            "graph_count": len(sequence),
            "attack_count": ATTACK_COUNT,
            "benign_count": BENIGN_COUNT,
            "parser_sequence": sequence,
        },
    )
    context.run_command(
        [sys.executable, "wget_parser.py"],
        context.source_dir / "utils",
        "preprocess",
    )
    graphs = sorted(final_dir.glob("*.json"), key=lambda path: path.name)
    expected_names = {"{}.json".format(index) for index in range(GRAPH_COUNT)}
    observed_names = {path.name for path in graphs}
    if observed_names != expected_names:
        raise CommandFailure(
            "preprocess",
            [sys.executable, "wget_parser.py"],
            1,
            "Wget preprocessing produced {} JSON graphs instead of the "
            "canonical files 0.json through 149.json.".format(len(graphs)),
        )


def _prepare_data(context, args):
    configured = (
        Path(args.data_dir).expanduser().resolve()
        if getattr(args, "data_dir", None)
        else context.repo_root / "data" / DATASET
    )
    target = context.intermediate_dir / "data" / DATASET
    target.mkdir(parents=True, exist_ok=True)

    if not getattr(args, "rebuild_data", False):
        if configured.exists() and _prepare_reusable_graphs(context, configured):
            return
        raise BlockedRun(
            "No reusable Wget graphs.pkl or graphs.zip was found at {}. "
            "Use --rebuild-data with both raw archives (and optionally "
            "--download) to preprocess from raw logs.".format(configured)
        )

    if not configured.exists() and not getattr(args, "download", False):
        raise BlockedRun(
            "Wget data path does not exist: {}. Supply --data-dir or use "
            "--download.".format(configured)
        )
    _prepare_rebuilt_graphs(context, args, configured)


def _prepare_pretrained_model(context, args):
    filename = context.spec.get("model_filename", "checkpoint-wget.pt")
    destination = context.models_dir / filename
    local = context.repo_root / "checkpoints" / filename
    if _nonempty_file(local):
        context.record_input(local, "pretrained MAGIC Wget model")
        shutil.copy2(str(local), str(destination))
        return
    if getattr(args, "download", False):
        url = context.spec.get("model_url", DEFAULT_MODEL_URL)
        context.log("Downloading the pretrained MAGIC Wget model")
        download_http(url, destination)
        context.record_input(destination, "downloaded pretrained MAGIC Wget model")
        return
    raise BlockedRun(
        "Pretrained Wget model {} is missing. Restore it in checkpoints/ or "
        "rerun with --download.".format(filename)
    )


def run_wget_profile(context, args, profile):
    """Run one catalog-selected Wget stage inside the source snapshot."""
    if context.spec["experiment"] != profile["profile_id"]:
        raise BlockedRun(
            "Wget adapter/profile mismatch: catalog selected {!r}, adapter "
            "provides {!r}.".format(
                context.spec["experiment"], profile["profile_id"]
            )
        )
    context.result["experiment_profile"] = profile
    context._write_result()
    _patch_snapshot(context, profile)
    _prepare_data(context, args)
    if context.spec["mode"] == "pretrained":
        _prepare_pretrained_model(context, args)
    elif context.spec["mode"] == "scratch":
        context.run_command(
            [sys.executable, "train.py", "--dataset", DATASET],
            context.source_dir,
            "train",
        )
        model = context.models_dir / "checkpoint-wget.pt"
        if not _nonempty_file(model):
            raise CommandFailure(
                "train",
                [sys.executable, "train.py", "--dataset", DATASET],
                1,
                "Wget training did not produce checkpoint-wget.pt.",
            )
    else:
        raise BlockedRun(
            "Unsupported Wget execution mode: {}".format(context.spec["mode"])
        )

    context.run_command(
        [sys.executable, "eval.py", "--dataset", DATASET],
        context.source_dir,
        "evaluate",
    )
    if "AUC:" not in context.last_output or "F1:" not in context.last_output:
        raise CommandFailure(
            "evaluate",
            [sys.executable, "eval.py", "--dataset", DATASET],
            1,
            "Wget evaluation completed without the required AUC and F1 metrics.",
        )
