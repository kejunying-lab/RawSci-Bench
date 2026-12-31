# RawSci-Bench with your own data

This dataset holds the 11 [RawSci-Bench](https://github.com/kejunying-lab/RawSci-Bench) tasks whose source data are not redistributed, with 418 units in total. It adds to the 50 ready-to-run tasks in [`rawsci-bench/rawsci-bench@2.1.0`](https://hub.harborframework.com/datasets/rawsci-bench/rawsci-bench). You obtain the source files from their original providers, and a script in the repository rebuilds each task on your computer.

The published tasks contain no input records, answer keys, restricted source files or private Docker images. A task runs only after you have prepared it, and each one can be prepared without the others.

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

## Requirements

- A local Docker engine with Compose v2
- Harbor 0.29.0, installed with `uv tool install --python 3.12 harbor==0.29.0`
- A clone of the [repository](https://github.com/kejunying-lab/RawSci-Bench)
- The public data archive, unzipped, with `RAWSCI_DATA` set to its folder as described in the [GitHub README](https://github.com/kejunying-lab/RawSci-Bench#run-or-rebuild-tasks-from-the-repository)

## Prepare a task

This example prepares `w6-scgpt-hpancreas-allgenes`. Run it from the repository folder. The first command prints the file paths, source URLs, SHA-256 values and dependency versions.

```sh
task=w6-scgpt-hpancreas-allgenes
SOURCES="$HOME/rawsci-sources"
out="$HOME/private-w6-scgpt-hpancreas-allgenes"

python3 rawbench/byod.py sources --task "$task"
```

Check the terms of each source, install the listed dependencies in the active Python environment and place each file at `$SOURCES/$task/<path>`. After checking the terms, you can also fetch the files from their original sources with the next command. It does not accept any agreement for you, and some sources, such as Google Drive files and archives, may need manual steps.

```sh
python3 rawbench/byod.py download --task "$task" --sources "$SOURCES"
```

Then prepare the task and test it with the reference answers.

```sh
python3 rawbench/byod.py prepare --task "$task" --sources "$SOURCES" --out "$out"
python3 rawbench/byod.py oracle --task "$task" --local "$out"   # expected reward: 1
```

`prepare` verifies the source files, rebuilds the task in a new private folder and checks its records, prompts and answer key against the frozen hashes. It then builds two images on the local Docker engine and does not push them. `oracle` runs the Hub task and gives the reference answers to the oracle agent alone.

## Run a model

After `prepare`, the task runs from the Hub like any other. The nop agent submits nothing and tests the scorer. The second run makes paid API calls, billed to your account.

```sh
harbor run -d rawsci-bench/rawsci-bench-byod@2.1.0 -i '*w6-scgpt-hpancreas-allgenes' --agent nop   # expected reward: 0

export OPENAI_API_KEY="your-api-key"
MODEL="your-model-id"
harbor run -d rawsci-bench/rawsci-bench-byod@2.1.0 -i '*w6-scgpt-hpancreas-allgenes' --agent terminus-2 --model "openai/$MODEL"
```

The published RawSci-Bench scores come from a single prompt per unit without tools, so report agent results separately from them.

## Source terms and privacy

You are responsible for following the terms of each source. [`LICENCES.tsv`](https://github.com/kejunying-lab/RawSci-Bench/blob/main/benchmarks/LICENCES.tsv) records the terms found for each benchmark, and [`BYOD.tsv`](https://github.com/kejunying-lab/RawSci-Bench/blob/main/benchmarks/BYOD.tsv) lists the input files. Keep the source files, prepared folders, Docker images, caches and logs private, because they can contain source records or answers.
