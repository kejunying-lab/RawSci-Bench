# RawSci-Bench

RawSci-Bench tests general-purpose language models on the raw records that specialist scientific models are trained on. This dataset holds all 61 benchmarks of the [RawSci-Bench repository](https://github.com/kejunying-lab/RawSci-Bench) as Harbor tasks, with 2,390 units in total. Fifty tasks (1,972 units) include their inputs and run as downloaded. The other 11 (418 units) need source data that you [prepare on your computer](#tasks-that-need-your-data). The two groups differ only in preparation.

## Quick start

You need Docker with Compose v2 and [uv](https://docs.astral.sh/uv/). Check the installation on one task with the oracle agent, which replays the reference answers and does not measure a model.

```sh
uv tool install --python 3.12 harbor==0.29.0
harbor run -d rawsci-bench/rawsci-bench@2.2.0 -i '*genomic-benchmarks-mouse-enhancers' --agent oracle   # expected reward: 1
```

To run a model on the same task, set its identifier and your API key on the host. This makes paid API calls.

```sh
export OPENAI_API_KEY="your-api-key"
MODEL="your-model-id"
harbor run -d rawsci-bench/rawsci-bench@2.2.0 -i '*genomic-benchmarks-mouse-enhancers' --agent terminus-2 --model "openai/$MODEL"
```

The [GitHub quick start](https://github.com/kejunying-lab/RawSci-Bench#quick-start) shows how to check all 50 tasks that include their inputs and how to run a model on all 61 tasks after preparation. Building the images needs internet access and can take substantial disk space and time.

## Tasks that need your data

The Hub packages of these 11 tasks contain no input records or answer keys. Obtain the source files from their original providers under their terms, then follow the [preparation steps](https://github.com/kejunying-lab/RawSci-Bench#rebuild-the-other-11-tasks-privately). They rebuild each task and its Docker images on your computer. You need to prepare only the tasks you want to run.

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

After preparation, the tasks run from this dataset like the others. For example, TAPE runs with this command.

```sh
harbor run -d rawsci-bench/rawsci-bench@2.2.0 -i '*w6-tape' --agent terminus-2 --model "openai/$MODEL"
```

Their oracle runs use `rawbench/byod.py` from the repository, which reads the reference answers from your computer. Keep the source files, prepared folders, Docker images, caches and logs private.

## Task format and scoring

The tasks use the `record` view, which includes the raw record. Fifty-eight tasks have 40 units, `w3-stargazer-easy` has 20, `w6-moleculeace-ar` has 32 and `w8-casmi-2016-cat1-resumed` has 18. The source data of `w3-stargazer-easy` are simulated. Nine tasks use images. Eight of them include the images, and `w8-isic2018-task3` needs your data.

Agents may use the tools in the task container, which has no network access. A separate container, also offline, grades the answers. The reward is `(score - baseline) / (best - baseline)`, clipped to between 0 and 1, where `best` is a perfect score on the metric. Every unit of a task needs a valid answer, or the task scores 0.

The published RawSci-Bench scores come from a single prompt per unit without tools, so report agent results separately from them.

The FluSight task uses a Python port of the weighted interval score, whose scores differed from those of the original R scorer by at most 5.33e-15 on 42 test cases.

## Versions and sources

Version 2.1.0 (the 50 tasks that include their inputs) and version 2.0.0 (the original 19 tasks) remain available.

The [repository](https://github.com/kejunying-lab/RawSci-Bench) has the full study, the other views, the data license of each benchmark and the citation.
