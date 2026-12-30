# RawSci-Bench

RawSci-Bench tests general-purpose language models on the raw records that specialist scientific models are trained
on: sequences, chemical strings, spectra and peak lists, tables, waveforms and images. Each of its 61 benchmarks keeps
the test split, question, answer key and metric of a published benchmark, so that a language model can be placed among
the specialist models evaluated on the same test data.

[Explorer](https://kejunying-lab.github.io/RawSci-Bench/) · [Data and model answers](https://github.com/kejunying-lab/RawSci-Bench/releases/tag/v2026.12)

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
allow redistribution of derived files (11 benchmarks) are provided as the card, the scorer and a script that rebuilds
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
