# RawSci-Bench

RawSci-Bench tests general-purpose language models on the raw records that specialist scientific models are trained
on: sequences, chemical strings, spectra and peak lists, tables, waveforms and images. Each of its 61 benchmarks keeps
the test split, question, answer key and metric of a published benchmark, so that a language model can be placed among
the specialist models evaluated on the same test data.

[Harbor Hub](https://hub.harborframework.com/datasets/rawsci-bench/rawsci-bench) · [Explorer](https://kejunying-lab.github.io/RawSci-Bench/) · [Data and model answers](https://github.com/kejunying-lab/RawSci-Bench/releases/tag/v2026.12)

All 61 tasks are in one Harbor dataset, [`rawsci-bench/rawsci-bench@2.2.0`](https://hub.harborframework.com/datasets/rawsci-bench/rawsci-bench), with 2,390 units in total. Fifty tasks include their inputs and run as downloaded. The other 11 run after you [prepare their source data](#rebuild-the-other-11-tasks-privately) on your computer.

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and a running Docker with Compose v2
(`docker compose version`). No model or API key is needed for the first two runs.

```sh
uv tool install --python 3.12 harbor==0.29.0

harbor run -d rawsci-bench/rawsci-bench@2.2.0 -i '*genomic-benchmarks-mouse-enhancers' --agent oracle   # expected reward: 1
harbor run -d rawsci-bench/rawsci-bench@2.2.0 -i '*genomic-benchmarks-mouse-enhancers' --agent nop      # expected reward: 0
```

The oracle agent submits the reference answers and the nop agent submits nothing. Both runs test the installation and
the scorer. Neither measures a model.

[RawSci-Bench 2.2.0](hub/dataset.toml) includes 61 [Harbor](https://github.com/harbor-framework/harbor) tasks.

| Tasks | Number | Units | Before the first run |
|---|---:|---:|---|
| Inputs included | 50 | 1,972 | Nothing to prepare |
| Bring your own data | 11 | 418 | [Prepare each task](#rebuild-the-other-11-tasks-privately) from its source files |
| Total | 61 | 2,390 | |

The two groups differ only in preparation. To check the 50 tasks that include their inputs, run version 2.1.0, which
contains only those tasks. This command checks them one at a time. It builds a set of Docker images for each task, which
can take substantial disk space and time.

```sh
harbor run -d rawsci-bench/rawsci-bench@2.1.0 --agent oracle -n 1
```

The 11 other tasks have [their own oracle command](#rebuild-the-other-11-tasks-privately), because their reference
answers exist only on your computer after preparation.

Building the images needs internet access. The agent and the verifier then run offline. Earlier versions remain
available. Version 2.1.0 has 50 tasks ([`hub/2.1.0/dataset.toml`](hub/2.1.0/dataset.toml)) and version 2.0.0 has the
original 19 ([`hub/2.0.0/dataset.toml`](hub/2.0.0/dataset.toml)).

To run a model, set its identifier and your API key on the host. This makes paid API calls, billed to your account.

```sh
export OPENAI_API_KEY="your-api-key"
MODEL="your-model-id"
harbor run -d rawsci-bench/rawsci-bench@2.2.0 -i '*genomic-benchmarks-mouse-enhancers' --agent terminus-2 --model "openai/$MODEL"
```

After you have prepared the 11 bring-your-own-data tasks, this command runs the model on all 61 tasks. The model run
does not need the reference answers.

```sh
harbor run -d rawsci-bench/rawsci-bench@2.2.0 --agent terminus-2 --model "openai/$MODEL" -n 1
```

### Run or rebuild tasks from the repository

The 50 Harbor tasks that include their inputs are also in `tasks/`. Each task folder is independent and needs no separate data download.
The tasks run from local folders with `-p`, as those of
[Terminal-Bench-Science](https://github.com/harbor-framework/terminal-bench-science) do.
They use the `record` view, which includes the raw record. Forty-eight tasks have 40 units, Stargazer
(`w3-stargazer-easy`) has 20 and MoleculeACE (`w6-moleculeace-ar`) has 32. The source data of Stargazer are simulated.
Eight tasks include images, and their containers provide Pillow for reading them.

```sh
git clone https://github.com/kejunying-lab/RawSci-Bench.git
cd RawSci-Bench
harbor run -p tasks/genomic-benchmarks-mouse-enhancers --agent oracle
```

To check all 50 from the checkout, run the whole folder.

```sh
harbor run -p tasks --agent oracle -n 1
```

The builder regenerates tasks from the converted benchmarks, in the `record` view or in `record_removed`, in which the
record is left out of the prompt. It needs Python 3.10 or later. `list` shows the status of all 61 benchmarks, and
`build` without `--task` builds those marked `ready`.

```sh
python3 rawbench/harbor_tasks.py list
python3 rawbench/harbor_tasks.py build --out build/rawsci
```

The statuses below apply only to regenerating tasks. All 50 tasks in `tasks/` can be run as provided.

| Status | Clone only | With data archive | Meaning |
|---|---:|---:|---|
| `ready` | 20 | 29 | All inputs are present and the scorer uses only the Python standard library |
| `opt-in (--task, pip)` | 7 | 21 | Built only when named with `--task` or with `--public`. The separate Docker verifier installs extra pip packages at build time |
| `needs archive` | 23 | 0 | Files are missing from the clone |
| `rebuild locally (REBUILD.tsv)` | 11 | 11 | Must be rebuilt from the source under its upstream terms |

The FluSight task scores answers with a Python port of the weighted interval score, computed on the complete frozen
panel of peer models. On 42 test cases, its scores differed from those of the R scorer by at most 5.33e-15. Direct
evaluation with `rawbench/evaluate.py` uses the original R scorer.

To use the archive, download it, check its SHA-256 and set `RAWSCI_DATA` to the unzipped folder. This example builds a
task that needs the archive, in the view without the record.

```sh
curl -fLO https://github.com/kejunying-lab/RawSci-Bench/releases/download/v2026.12/rawsci-bench-data-2026-12-14.zip
echo "70c31c0ebaa608114c58627b11278f2774bab14845b15d7c5bc1517582225f12  rawsci-bench-data-2026-12-14.zip" | shasum -a 256 -c
unzip rawsci-bench-data-2026-12-14.zip
export RAWSCI_DATA="$PWD/rawsci-bench-2026-12"

python3 rawbench/harbor_tasks.py build --task w8-geobench-eurosat-rgb --view record_removed \
  --out build/eurosat-record-removed
harbor run -p build/eurosat-record-removed --agent oracle
```

Use `--view record` for the view with the record, and a new `--out` folder for each build.

With `RAWSCI_DATA` set, `--public` regenerates all 50 public tasks. The command fails if any of them cannot be built.

```sh
python3 rawbench/harbor_tasks.py build --public --out build/public
```

Harbor writes each trial under `jobs/`. In the trial folder, `verifier/score.json` holds the score and
`verifier/reward.txt` the reward, which is `(score - baseline) / (best - baseline)` clipped to between 0 and 1.
Invalid or incomplete submissions receive 0.

### Rebuild the other 11 tasks privately

The source data of the other 11 benchmarks are not redistributed here. The source terms of five do not allow it, and
those of six are unclear. [`LICENCES.tsv`](benchmarks/LICENCES.tsv) gives the reason for each. Their 11 tasks, with 418
units in total, are part of `rawsci-bench/rawsci-bench@2.2.0`. Their Hub packages contain no input records or answer
keys. You supply the source files and prepare each task once on your computer.

| Task | Benchmark | Units |
|---|---|---:|
| `g3-w2-hint-phase-i` | Phase I trial outcome | 40 |
| `w5-neuro-bci2b` | 3-channel EEG | 40 |
| `w6-gue` | Core promoters | 40 |
| `w6-rxnmapper-v2` | Reaction atom mapping | 40 |
| `w6-scgpt-hpancreas-allgenes` | Pancreas cell types | 40 |
| `w6-tape` | Protein secondary structure | 40 |
| `w8-bci-iv-2a` | 22-channel EEG | 40 |
| `w8-casmi-2016-cat1-resumed` | Metabolite from MS/MS | 18 |
| `w8-isic2018-task3` | Dermoscopy | 40 |
| `w8-scgpt-ms` | Brain cell types | 40 |
| `w8-scgpt-myeloid` | Myeloid cell types | 40 |

You need a local Docker engine with Compose v2, `harbor==0.29.0`, a clone of this repository and `RAWSCI_DATA` set as
above. This example prepares TAPE. The last command prints the file paths, source URLs, SHA-256 values and dependency
versions.

```sh
PRIVATE="$HOME/rawsci-private"
SOURCES="$HOME/rawsci-sources"
task=w6-tape
out="$PRIVATE/$task"

python3 rawbench/byod.py sources --task "$task"
```

Check the upstream terms, install the listed dependencies in the active Python environment and place each file at
`$SOURCES/$task/<path>`. The Python and package versions differ between benchmarks, so install the versions listed for
each task before preparing it. After checking the terms, you can also fetch the files from their original sources with
`download`. It does not accept any agreement for you, and some sources, such as Google Drive files and archives, may
need manual steps.

```sh
python3 rawbench/byod.py download --task "$task" --sources "$SOURCES"   # optional
python3 rawbench/byod.py prepare --task "$task" --sources "$SOURCES" --out "$out"
python3 rawbench/byod.py oracle --task "$task" --local "$out"           # expected reward: 1
```

`prepare` verifies the source files, rebuilds the task in a new private folder and checks its records, prompts and
answer key against the frozen hashes. It then builds two images on the local Docker engine and does not push them.
`oracle` runs the Hub task and gives the reference answers to the oracle agent alone.

After `prepare`, other agents run the task from the Hub. The second run makes paid API calls and needs your API key and
`MODEL` set as in the [quick start](#quick-start).

```sh
harbor run -d rawsci-bench/rawsci-bench@2.2.0 -i '*w6-tape' --agent nop   # expected reward: 0
harbor run -d rawsci-bench/rawsci-bench@2.2.0 -i '*w6-tape' --agent terminus-2 --model "openai/$MODEL"
```

To prepare another task, change `task`, set `out="$PRIVATE/$task"` again and repeat the steps. You need to prepare only
the tasks you want to run. Once all 11 are prepared under `$PRIVATE`, this command checks them in one job, with up to
three tasks at a time. It reads the answer keys from `$PRIVATE` and passes them locally to the oracle agent alone.

```sh
python3 rawbench/byod.py oracle --all --local "$PRIVATE" -n 3
```

The [quick start](#quick-start) gives the command that runs a model on all 61 tasks. The earlier
`rawsci-bench/rawsci-bench-byod` dataset is kept so that existing commands continue to work. New runs do not need it.

[`BYOD.tsv`](benchmarks/BYOD.tsv) lists the files needed to rebuild and grade each task. For CASMI, the MassIVE index
page changes over time, so the check covers the names and sizes of the relevant MGF files.
[`REBUILD.tsv`](benchmarks/REBUILD.tsv) lists all original source files, including those that document the origin of the
data. To check the full set and rebuild from it, use `rawbench/rebuild_local.py`.

```sh
python3 rawbench/rebuild_local.py --sources "$SOURCES" --task w6-tape --out "$HOME/private-tape-full"
```

Keep the source files, prepared folders, Docker images, caches and logs private and outside the repository.

### Run without tools

A Harbor agent works in a container, can use its tools and answers all units of a task in one session. The published
results come from a different protocol, with a single prompt per unit and no tools, so the two sets of scores should
not be compared directly. To follow the original protocol, export the prompts and send each one in its own call.

```sh
python3 rawbench/evaluate.py prompts benchmarks/tasks/genomic-benchmarks-mouse-enhancers --out prompts.jsonl
```

[Evaluate a new model](#evaluate-a-new-model) explains how to import and score the answers.

## R2 results

R2 repeats the tool-free evaluation where prompts or scoring were corrected. Of 5,700 requested responses, 5,690 were
obtained and 10 remain unresolved. A further 300 requests to a retired model are excluded from these counts. That
model's earlier results are kept only for tasks that did not change. The new responses complete 147 combinations of
model, benchmark and view. Together with the unchanged results, they give 458 available model-benchmark rows. The
common subset compares the seven active models on the benchmarks that all seven completed. R2 includes Stargazer,
whose source data are simulated.

| File | Contents |
|---|---|
| [`summary.json`](data/revisions/R2/summary.json) | Summary of all available results |
| [`standing.csv`](data/revisions/R2/standing.csv) | The 458 model-benchmark rows, with each model's position among the specialist models |
| [`common_summary.json`](data/revisions/R2/common_summary.json) | Summary of the common subset of seven models |
| [`missing_responses.csv`](data/revisions/R2/missing_responses.csv) | The 10 unresolved responses |
| [`new_scores.csv`](data/revisions/R2/new_scores.csv) | Scores of the 147 new combinations |

The tables of the frozen study in `data/` are unchanged.

## Protocol

Each benchmark has five parts, listed for every benchmark in `benchmarks/protocol.csv`.

| Part | Definition |
|---|---|
| Input | The raw record of one test unit, as text (52 benchmarks) or as an image (9), with the context stated by the source |
| Question | The question of the benchmark |
| Output | One label, number, probability or text, or one structured block such as a list of base pairs |
| Ground truth | The answer that the source provides for the test unit, used by the scorer alone |
| Success criterion | The metric used to rank the specialist models of the field, applied also to a baseline (input-dependent for EternaBench and RXNMapper) |

From the official test split of each benchmark, 40 units are drawn at random (all units when the split is smaller).
Each unit is presented in a single call, from an empty directory, without tools, code execution, web search or
examples.

## Frozen suite

The 61 benchmarks cover molecules and materials (19), sequences (18), signals and images (10), health records and
society (6), cells and omics (4) and earth, space and physical systems (4). `benchmarks/specialists/published_specialists.csv`
lists the published scores of specialist models for each benchmark with the source and the place in it that reports
the score. On 57 benchmarks, 1,318 of these scores were obtained on the same test split with the same metric and input
records (`benchmarks/specialists/benchmark_protocol.csv`). The specialist models of the other four were evaluated with
a different protocol.

## Frozen results of eight models

data/standing.csv contains the frozen study results across eight models. Corrected-protocol results are versioned separately and exclude uncompleted runs.

| Model | Benchmarks | Interval above baseline | Median normalized score | Every specialist | At least half | At least one | Benchmarks with a list |
|---|---:|---:|---:|---:|---:|---:|---:|
| Claude Fable 5.2 | 61 | 47 of 58 | 0.533 | 18 | 21 | 36 | 57 |
| Claude Opus 5.5 | 61 | 42 of 58 | 0.442 | 12 | 14 | 34 | 57 |
| GPT-6.3 Astra | 61 | 43 of 58 | 0.425 | 10 | 15 | 30 | 57 |
| GPT-6.2 Astra | 61 | 42 of 58 | 0.412 | 9 | 15 | 29 | 57 |
| GPT-6.2 Sol | 61 | 41 of 58 | 0.422 | 8 | 15 | 30 | 57 |
| Gemini 4 Neon | 60 | 46 of 57 | 0.557 | 15 | 19 | 34 | 56 |
| Gemini 4 Hydrogen | 60 | 43 of 57 | 0.489 | 10 | 16 | 33 | 56 |
| Gemini 3.8 Flash | 44 | 26 of 43 | 0.311 | 4 | 10 | 21 | 42 |
| Best of eight |  |  |  | 20 | 24 | 40 | 57 |

The specialist columns count the benchmarks on which a model matched or exceeded every published specialist model, at
least half of them or at least one. The normalized score places the trivial baseline at 0 and the best possible score
at 1.

The best of the eight models reached the level of at least half of the published specialist models on 24 of 45
benchmarks with sequences, chemical strings, peak lists or tables, and on none of the 12 with waveforms or images.
Most scores were lower when the record was left out of the prompt.

## Evaluate a new model

| Revision | Inputs | Specialist comparisons |
|---|---|---|
| R2 | [14 prompt sets](benchmarks/revisions/R2/preflight.json) | [1,268 scores across 56 benchmarks](benchmarks/revisions/R2/specialists/benchmark_protocol.csv) |

Download the data archive, unzip it and give its folder in `RAWSCI_DATA`. Fifty of the 61 benchmarks can be scored
directly from the archive; the other 11 are first rebuilt from their sources (see Licenses). The evaluator needs
Python 3.10 or later and the scorer requirements of each benchmark (`scorer_requirements.txt` in the benchmark's
folder, where present). The FluSight scorer calls R 4.5.3 and expects the R home at `downloads/wave4-h5/flu-r/lib/R`
in the folder that contains the work folder; a symbolic link to an R installation is enough.

```sh
export RAWSCI_DATA=/path/to/rawsci-bench-2026-12   # the folder created by unzipping the archive
bench="$RAWSCI_DATA/experiment/exp1/conversions/w9-tdc-lipophilicity"

# A model called from the command line: the prompt arrives on standard input, the answer is read from standard output.
python3 rawbench/evaluate.py run "$bench" --name my-model --work my-runs --command "my-model-cli" --workers 4

# Answers produced elsewhere: export the prompts, then import one JSON line per unit and view (unit, view, answer).
python3 rawbench/evaluate.py prompts "$bench" --out prompts.jsonl
python3 rawbench/evaluate.py import "$bench" --name my-model --work my-runs --answers answers.jsonl

python3 rawbench/evaluate.py score --name my-model --work my-runs
python3 rawbench/evaluate.py report --name my-model --work my-runs
```

Each unit is asked twice, with the record (`record`) and with the record removed (`record_removed`). For the image
benchmarks, the paths of the images are passed as a JSON array in `RAWBENCH_ATTACHMENT_PATHS`, and the opaque unit identifier, view and
benchmark in `RAWBENCH_UNIT`, `RAWBENCH_VIEW` and `RAWBENCH_TASK`. A call that exits with an error or prints nothing is
recorded as a failure in `run.json`, and a view is scored only when every unit has an answer. The command should call
the model without tools, code execution, web search or examples, as in the paper.

`report` writes `my-runs/reports/my-model/report.csv` and `report.md` with four results for each benchmark: the score
and its 95% interval with the trivial baseline and the normalized score; the position among the published specialist
models (every, at least half, at least one or none); the score without the record and the paired difference; and, for
the two tests of data measured after training (water temperature forecasts and protein contacts), their scores. The
first two describe the accuracy of the predictions and the last two their dependence on the record. Check that the
measurement dates of the two tests fall after the training cutoff of the new model.

## Repository layout

| Path | Contents |
|---|---|
| `rawbench/rawbench.py` | Conversion, checks, model runs and scoring used for the paper |
| `rawbench/evaluate.py` | Runs, scores and reports a new model |
| `benchmarks/protocol.csv` | Input, question, output, ground truth, success criterion, source and license of each benchmark |
| `benchmarks/tasks/<id>/` | Card, checks, prompts and scores of each conversion, with its preparation or rebuild script and scorer where it has its own |
| `benchmarks/specialists/` | Published specialist scores with their sources, and the protocol of each list |
| `data/` | The tables behind the figures and tables of the paper |
| `scripts/analysis/` | The code that builds these tables from the model runs |
| `figures/code/` | The code of the figures |
| `site/` | The code of the explorer |

The data archive holds, under `experiment/exp1/conversions/<id>/`, the records, prompts, answer keys and scorer of each
benchmark and the answers of every model in `runs/<model>/`, with the run record of each call. `code/` holds the code
used for the paper, `LICENCES.tsv` the license decision for each conversion, `SOURCES.tsv` the source of each file and
`MANIFEST.tsv` the size and SHA-256 of every file.

The tables in `data/` can be rebuilt from the archive with `scripts/analysis/replay_paper.py`. Of the 36 tables, 23 are
rebuilt identically. The others depend on conversions whose source terms do not allow redistribution, or on call
records kept outside the archive (cost accounting, first-attempt usage), and are provided as computed.

## Licenses

The code is released under the MIT License. Each converted benchmark keeps the license of its source, given in the
`License` column of `benchmarks/protocol.csv` and in `LICENCES.tsv` of the data archive. Sources whose terms do not
allow redistribution of derived files or are unclear (11 benchmarks) are provided as the card, the scorer and a script that rebuilds
the conversion from the source; `REBUILD.tsv` of the data archive lists the source files with their URLs and SHA-256,
the command and the package versions. Each rebuild reproduces the records of the paper byte for byte.

## Citation

If you use RawSci-Bench, please cite the repository (`CITATION.cff`):

```bibtex
@misc{rawscibench2026,
  title     = {{RawSci-Bench}},
  author    = {Liu, Hanna and Ma, Carl and Mo, Kelvin and He, Zihuai and Lyu, Luna and de Lima Camillo, Lucas Paulo
               and Edelson, Jacob and Wang, Tianze and Guo, Minghao and Cong, Le and Sun, Eric D.
               and Ruohola-Baker, Hannele and Gladyshev, Vadim N. and Zou, James and Wyss-Coray, Tony and Ying, Kejun},
  year      = {2026},
  version   = {2026.12},
  url       = {https://github.com/kejunying-lab/RawSci-Bench}
}
```
