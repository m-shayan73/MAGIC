# MAGIC Reproducibility Automation

This directory contains the supported automation for reproducing and
inspecting the MAGIC experiments documented under `reproducibility/`. The
runner provides one non-interactive interface for the complete experiment
catalog and creates an isolated evidence directory for every invocation.

One invocation runs exactly one `dataset + mode + experiment` combination.
This keeps commands, inputs, source, models, logs, and metrics attributable to
one exact configuration. Automated callers can query the JSON catalog and
invoke selected combinations in sequence.

Run all commands in this document from the root of the MAGIC repository.

## 1. Quick start

List the complete experiment catalog:

```bash
conda run -n magic_env python \
  reproducibility/automation/run.py list
```

Use the JSON form for programmatic discovery:

```bash
conda run -n magic_env python \
  reproducibility/automation/run.py list --json
```

Run the supplied StreamSpot model using the prepared data and checkpoint
included in the repository:

```bash
conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset streamspot \
  --mode pretrained \
  --experiment baseline
```

At completion, the runner prints the path to:

```text
reproducibility/runs/<run-id>/results/results.json
```

Read `results/report.md` for the human-readable outcome. Use
`results/results.json` for scripts or an orchestrator.

## 2. Environment

### Conda

Follow `reproducibility/reproduce.md` to create the `magic_env` environment.
The automation uses Python 3.8, PyTorch 1.12.0, DGL 1.0.0+cu116,
scikit-learn 1.2.2, and the dependency versions recorded there.

Verify the environment without starting an experiment:

```bash
conda run -n magic_env python \
  reproducibility/automation/run.py list --json
```

Automatic DARPA downloads require `gdown` in the same environment:

```bash
conda run -n magic_env python -m pip install "gdown==5.2.0"
```

### Docker

Build the supplied image from the repository root:

```bash
docker build -f reproducibility/Dockerfile -t magic .
```

Start a container with the repository mounted at `/workspace`:

```bash
docker run --rm -it \
  -v "$(pwd)":/workspace \
  -w /workspace \
  magic bash
```

Inside the container:

```bash
python reproducibility/automation/run.py list --json
```

The image activates `magic_env` through `PATH` and includes the required
Python packages and `gdown==5.2.0`.

### CPU and CUDA behavior

Every catalog entry has `device_policy: cpu`. The runner therefore preserves
the CPU execution used for these artifact workflows. The CUDA-capable PyTorch
and DGL packages in the environment do not make a GPU necessary, and the
automation does not expose a CUDA-selection argument.

## 3. Command-line interface

The command shape is:

```bash
python reproducibility/automation/run.py run \
  --dataset DATASET \
  --mode pretrained|scratch \
  --experiment EXPERIMENT \
  [--data-dir PATH] \
  [--download] \
  [--rebuild-data] \
  [--output-dir PATH]
```

When using Conda outside Docker, replace `python` with:

```text
conda run -n magic_env python
```

### Required selectors

- `--dataset` selects the dataset exactly as named in the catalog.
- `--mode pretrained` evaluates a supplied MAGIC checkpoint.
- `--mode scratch` trains a new checkpoint before evaluation.
- `--experiment` selects a catalogued workflow such as `baseline` or one of
  the Wget historical profiles.

`experiments.json` is the source of truth. Unknown combinations are rejected
instead of being interpreted approximately.

### Input options

`--data-dir PATH`

: Searches a user-supplied path for prepared or raw dataset inputs. Accepted
  layouts are dataset-specific and are described below. Checkpoints and
  pretrained distance caches are taken from their repository locations or
  downloaded with `--download`; `--data-dir` is for dataset inputs.

`--download`

: Downloads public inputs that are missing. Depending on the selected
  experiment, these may include raw datasets, pretrained checkpoints,
  ground-truth files, or pretrained KNN distance caches. Existing complete
  repository assets are used first.

`--rebuild-data`

: Requires preprocessing from raw data rather than reusing prepared graphs.
  For Wget, this flag is mandatory when starting from the two raw archives.

`--output-dir PATH`

: Places the new run directory under another root. Use this when the
  repository filesystem has insufficient space for raw DARPA data, parsed
  graphs, source snapshots, or trained models.

## 4. Experiment catalog

All 14 supported combinations are listed below.

| Dataset | Mode | Experiment | Behavior |
|---|---|---|---|
| `streamspot` | pretrained | `baseline` | Evaluate the supplied StreamSpot checkpoint |
| `streamspot` | scratch | `baseline` | Train and evaluate a new StreamSpot checkpoint |
| `wget` | pretrained | `type2-corrected-order` | Evaluate the generic Wget checkpoint with corrected ordering and Type-2 pooling |
| `wget` | scratch | `type2-corrected-order` | Train and evaluate the corrected-order Type-2 workflow |
| `wget` | pretrained | `five-node-types` | Evaluate the generic checkpoint with the author's five-type revision |
| `wget` | scratch | `five-node-types` | Train and evaluate the author's five-type revision |
| `wget` | pretrained | `all-node-types` | Evaluate the generic checkpoint with the final eight-type workflow |
| `wget` | scratch | `all-node-types` | Train and evaluate the final eight-type workflow |
| `trace` | pretrained | `baseline` | Evaluate supplied Trace model and distance cache |
| `trace` | scratch | `baseline` | Train and evaluate Trace |
| `theia` | pretrained | `baseline` | Evaluate supplied THEIA model and distance cache |
| `theia` | scratch | `baseline` | Train and evaluate THEIA |
| `cadets` | pretrained | `baseline` | Evaluate supplied CADETS model and distance cache |
| `cadets` | scratch | `baseline` | Train and evaluate CADETS |

The catalog has no intentionally unsupported or expected-failure MAGIC
entries. Missing inputs produce `blocked`; command failures produce
`unexpected_failure`.

## 5. Dataset workflows

### StreamSpot

Evaluate the supplied checkpoint:

```bash
conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset streamspot --mode pretrained --experiment baseline
```

Train and evaluate:

```bash
conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset streamspot --mode scratch --experiment baseline
```

Accepted dataset input forms are:

- a nonempty `graphs.pkl`;
- a `graphs.zip` containing `graphs.pkl`;
- extracted raw `all.tsv`; or
- raw `all.tar.gz`.

Without `--rebuild-data`, the runner prefers prepared graphs. With
`--rebuild-data`, it runs `utils/streamspot_parser.py` from the isolated source
snapshot and verifies that preprocessing produced a nonempty `graphs.pkl`.

For pretrained mode, the runner uses
`checkpoints/checkpoint-streamspot.pt` when available. With `--download`, it
can obtain the checkpoint URL recorded in `experiments.json`.

Examples using supplied data:

```bash
# Prepared data
conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset streamspot --mode pretrained --experiment baseline \
  --data-dir /path/to/streamspot/graphs.zip

# Rebuild from raw data
conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset streamspot --mode scratch --experiment baseline \
  --data-dir /path/to/streamspot/raw --rebuild-data
```

### Wget

MAGIC's Wget history contains three distinct experiment profiles. They are
retained separately because they represent different stages of the
reproducibility investigation.

| Experiment | Historical source | Representation and evaluation |
|---|---|---|
| `type2-corrected-order` | `47e49bb` | Corrected attack-first order; node type `[2]`; seed 2022; one evaluation |
| `five-node-types` | `d37a311`, `4abe33f` | Configures `[0,1,2,3,5]`; the historical pooler effectively uses `[1,2,3,5]`; seed 0; one evaluation |
| `all-node-types` | `4a1559e`, `1a156c6` | All eight node types; zero vectors for absent types; seeds 0–99; reports mean and standard deviation |

The canonical Wget order is 25 attack graphs followed by 125 benign graphs.
Every profile uses that corrected order.

Evaluate any profile:

```bash
conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset wget --mode pretrained \
  --experiment type2-corrected-order

conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset wget --mode pretrained \
  --experiment five-node-types

conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset wget --mode pretrained \
  --experiment all-node-types
```

Replace `pretrained` with `scratch` to train a checkpoint for the selected
profile.

Accepted prepared input forms are:

- a nonempty `graphs.pkl`; or
- a `graphs.zip` containing exactly one nonempty `graphs.pkl`.

Prepared graphs are structurally validated, but a pickle does not retain the
original raw filename sequence. The run records that ordering could not be
reconstructed from prepared data.

To verify ordering from source filenames, rebuild from both raw archives:

```bash
conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset wget --mode pretrained \
  --experiment all-node-types \
  --data-dir /path/to/wget/archives \
  --rebuild-data
```

The raw directory must contain:

- `attack_baseline.tar.gz`; and
- `benign.tar.gz`.

The runner can download missing raw archives when both flags are supplied:

```bash
conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset wget --mode pretrained \
  --experiment all-node-types \
  --rebuild-data --download
```

`--download` alone does not request Wget raw preprocessing. If no reusable
`graphs.pkl` or `graphs.zip` exists, include `--rebuild-data`.

The adapter validates the raw filename sequence, produces canonical graph
files `0.json` through `149.json`, and saves ordering evidence in
`files/inputs/wget_ordering.json`.

All pretrained Wget profiles share the published generic
`checkpoint-wget.pt`; profile-specific pooling is applied during evaluation.
Scratch mode trains a new checkpoint after applying the selected historical
profile only inside the source snapshot.

### DARPA entity-level datasets

The supported datasets are `trace`, `theia`, and `cadets`.

Evaluate supplied models:

```bash
conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset trace --mode pretrained --experiment baseline

conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset theia --mode pretrained --experiment baseline

conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset cadets --mode pretrained --experiment baseline
```

Replace `pretrained` with `scratch` to train before evaluation.

Accepted prepared input forms are:

- a directory containing a valid `metadata.json` and all `trainN.pkl` and
  `testN.pkl` members declared by that metadata; or
- a `graphs.zip` containing those files.

Prepared data is checked against the canonical feature dimensions and graph
counts for the selected dataset.

Raw input may be provided as the scene-specific archives named in
`experiments.json` or as their extracted JSON shards. Raw processing also
requires the corresponding `trace.txt`, `theia.txt`, or `cadets.txt`
ground-truth file. With `--download`, the runner obtains the archives through
their recorded Google Drive IDs and downloads the public ground truth.

Example rebuilding Trace from manually downloaded input:

```bash
conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset trace --mode pretrained --experiment baseline \
  --data-dir /path/to/trace/files \
  --rebuild-data
```

Example acquiring missing raw input automatically:

```bash
conda run -n magic_env python \
  reproducibility/automation/run.py run \
  --dataset trace --mode pretrained --experiment baseline \
  --rebuild-data --download
```

The raw parser preserves all extracted JSON shards. A shard outside the direct
train/test selection may define entities referenced by later events. For
Trace, the first unsuffixed archive member is normalized to the `.json.0` name
expected by the parser, only inside the run's isolated input staging area.

Pretrained DARPA evaluation requires three artifact classes:

1. prepared or raw dataset input;
2. `checkpoint-<dataset>.pt`; and
3. `distance_save_<dataset>.pkl`.

The repository includes these checkpoints and distance caches. If they are
absent, `--download` uses the URLs recorded in `experiments.json`. Scratch
mode trains a new checkpoint and allows evaluation to compute the
dataset-specific KNN distance cache.

## 6. Downloads and manual fallback

The repository includes prepared graph archives, pretrained checkpoints, and
pretrained DARPA distance caches. A normal run reuses those assets.

Use `--download` when a required public asset is absent or when rebuilding
from raw inputs. Downloads are placed inside the run's `files/inputs/`,
`files/models/`, or evaluation-intermediate directory according to their
role, and are recorded in the input manifest.

Google Drive may reject a valid DARPA download with:

```text
Too many users have viewed or downloaded this file recently
```

This is an external download failure, not a MAGIC training or evaluation
result. Wait for the quota to reset, or manually obtain every archive named
for the selected dataset in `experiments.json` and use `--data-dir`.

Credentials are not embedded in the runner. When a data source requires
authentication, provide credentials through the downloader's normal mechanism
or manually provide the files.

## 7. Run directory and evidence

Every supported invocation creates a unique UTC-stamped directory:

```text
reproducibility/runs/<dataset>-<mode>-<experiment>-<UTC timestamp>/
├── files/
│   ├── source/
│   │   ├── automation/       runner, adapters, catalog, and README snapshot
│   │   ├── model/            run-scoped model implementation
│   │   ├── utils/            run-scoped parsers and utilities
│   │   ├── train.py
│   │   └── eval.py
│   ├── inputs/
│   │   ├── manifest.json     resolved input paths, roles, and file sizes
│   │   └── wget_ordering.json  Wget ordering evidence when applicable
│   ├── intermediate/
│   │   ├── data/             prepared graphs used by the run
│   │   └── eval_result/      KNN distance and evaluation intermediates
│   ├── models/               supplied, downloaded, or trained checkpoints
│   ├── notebooks/            reserved artifact directory
│   └── database/             reserved artifact directory
└── results/
    ├── report.md             human-readable outcome and metrics
    ├── results.json          machine-readable complete run record
    └── run.log               commands and combined command output
```

The source snapshot preserves the exact automation and run-scoped historical
changes used for the experiment. The main repository source is not patched.
The runner also records the repository commit and whether the checkout was
dirty when the run was created.

Large supplied files may be linked into the isolated layout rather than
duplicated. `files/inputs/manifest.json` records their resolved source paths.
Retain externally supplied data for as long as the associated run must remain
manually inspectable.

## 8. Result interpretation

The `execution_status` field in `results.json` is authoritative:

| Status | Meaning |
|---|---|
| `completed` | Every required stage completed |
| `blocked` | Required input, checkpoint, cache, downloader, or preparation material was unavailable |
| `unexpected_failure` | A command or runner failed outside a documented expected outcome |
| `unexpected_success` | An experiment catalogued to fail completed instead |
| `expected_failure` | A catalogued failure occurred at the expected stage with an expected signature |
| `running` | The run started but has not finalized |

The final two research-outcome statuses are supported by the common runner,
although no MAGIC catalog entry presently declares an expected failure.

Runner exit codes are:

| Exit code | Meaning |
|---:|---|
| 0 | Completed normally, or a documented expected failure was reproduced |
| 1 | Unexpected command failure or interruption |
| 2 | A documented expected failure unexpectedly did not occur |
| 3 | Unsupported catalog entry or blocked run |
| 4 | Invalid CLI usage or internal runner error |

The shell exit code is useful for orchestration, but `results.json` provides
the full distinction. Read these fields together:

- `execution_status`;
- `message`;
- `expected_outcome`;
- `observed_outcome`;
- `commands`; and
- `metrics`.

The runner parses AUC, F1, precision, recall, and confusion-matrix values from
the evaluation log. The Wget `all-node-types` workflow also records numeric
standard-deviation fields for its 100 evaluations.

`expected_results.json` contains reference observations transcribed from the
manual reproducibility documentation. It is marked `not_vetted`, so observed
metrics are displayed without an automatic numerical pass/fail gate. A
completed run may expose a numerical discrepancy with the reference without
being classified as an execution failure.

## 9. Long-running execution

Training and raw DARPA preprocessing can take a long time. Use detached
`tmux` when a run must survive SSH disconnection:

```bash
tmux new-session -d -s magic_run \
  'cd /absolute/path/to/MAGIC && conda run -n magic_env python reproducibility/automation/run.py run --dataset trace --mode scratch --experiment baseline'
```

Inspect it later:

```bash
tmux attach-session -t magic_run
```

For sequential automation, query `run.py list --json`, invoke `run.py run`
once for each selected catalog entry, and inspect the printed `results.json`
after every invocation. Sequential drivers should preserve each exit code and
distinguish blocked input acquisition from training or evaluation failures.

## 10. Troubleshooting

### Google Drive quota or permission failure

Confirm that `gdown` is installed in the active environment. If Google Drive
reports that too many users have downloaded the file, wait for the quota to
reset or manually download the exact archive names from `experiments.json` and
use `--data-dir`.

### Wget reports that no reusable graphs were found

`--download` does not implicitly request raw Wget preprocessing. Either supply
`graphs.pkl`/`graphs.zip`, or rerun with:

```bash
--rebuild-data --download
```

### Prepared DARPA data fails structural validation

A DARPA `graphs.zip` is not a single `graphs.pkl`. It must contain
`metadata.json` and every `trainN.pkl`/`testN.pkl` file declared by that
metadata, with dimensions and graph counts matching the selected dataset.

### Missing pretrained checkpoint or distance cache

Restore the tracked file under `checkpoints/` or `eval_result/`, or use
`--download`. The report names the missing artifact.

### Disk pressure

Raw archives, extracted DARPA shards, prepared graphs, source snapshots, and
scratch-trained models can require substantial storage. Check the target
filesystem before running:

```bash
df -h .
```

Use `--output-dir` to select another filesystem. Do not remove completed
evidence unless it has been deliberately archived elsewhere.

### Interrupted run

The runner handles SIGTERM and records an unexpected interruption when
possible. A forced kill, machine failure, or full filesystem may prevent final
report generation. Inspect `results/results.json`, `results/run.log`, and the
stage artifacts before deciding whether the experiment must restart.

## 11. Implementation map

- `run.py`: stable CLI, catalog lookup, source snapshot creation, adapter
  dispatch, reference attachment, and metric parsing.
- `experiments.json`: authoritative experiment matrix, historical Wget
  profiles, expected execution behavior, and public asset locations.
- `expected_results.json`: manually transcribed reference observations,
  currently reported without an automatic agreement gate.
- `runner_common.py`: run lifecycle, safe archive extraction, downloading,
  command logging, input manifests, status classification, reports, and exit
  codes.
- `adapter_streamspot.py`: StreamSpot prepared/raw data handling, model
  staging/training, and evaluation.
- `adapter_wget.py`: shared Wget acquisition, canonical ordering validation,
  historical source patching, model handling, and evaluation.
- `adapter_wget_type2.py`: Type-2 corrected-order profile.
- `adapter_wget_five.py`: historical five-node-type profile.
- `adapter_wget_all.py`: final all-node-type, 100-evaluation profile.
- `adapter_darpa.py`: Trace, THEIA, and CADETS prepared/raw data handling,
  model and distance-cache staging, training, and entity-level evaluation.

Historical Wget changes are applied only inside `files/source/` for the
selected run. The retained snapshot allows every source modification and
experiment input to be inspected without changing the main checkout.
