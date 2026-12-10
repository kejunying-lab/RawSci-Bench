# RawSci-Bench

**Benchmarking general-purpose frontier language models against domain-trained specialists on pure raw scientific records, with zero tools and zero fine-tuning.**

[**Paper (PDF)**](https://kejunying-lab.github.io/RawSci-Bench/RawSci-Bench_paper.pdf) · [**Interactive Explorer**](https://kejunying-lab.github.io/RawSci-Bench/) · [**Companion Essay**](https://kejunying.com/blog/general-models-raw-scientific-data/)

![RawSci-Bench interactive hero showcase](assets/hero.png)

## Overview

Most scientific AI benchmarks evaluate models on human-written summaries, textbooks, or multiple-choice questions. **RawSci-Bench** skips secondary text and hands frontier language models the raw scientific records directly (protein, RNA and DNA sequences, SMILES graphs, 1H/13C NMR peak lists, tandem MS/MS spectra, ranked single-cell gene expression, resting-state brain fMRI functional connectomes, 12-lead ECG, multi-channel and intracranial epilepsy EEG, crystal CIF files, clinical ICU series, and raw clinical brain MRI, pathology, dermatology, astronomical and satellite images) using each benchmark's own test split, units, question, and native evaluation code.

Every run executes as a single-turn pure LLM call inside an isolated empty directory with all tools, code execution, web search, and external context disabled (`0 tools · 0 code · 0 fine-tuning`).

### Key findings

Numbers follow the paper, *A benchmark of general language models on raw scientific records* ([PDF](https://kejunying-lab.github.io/RawSci-Bench/RawSci-Bench_paper.pdf)). 54 benchmarks plus 2 post-cutoff controls, 7 frontier models, 24,020 scored answers.

- **Coverage:** Claude Fable 5.2, Claude Opus 5.5, GPT-6.2 Sol and GPT-6.2 Astra completed all 54 benchmarks plus both post-cutoff controls. Gemini 4 Neon, Gemini 4 Hydrogen and Gemini 3.8 Flash completed the 45 text benchmarks plus both controls; their text-only client cannot take the 9 image benchmarks.
- **Ranked among published specialists:** each model score is placed among 1,667 published specialist scores verified at their sources (`data/published_specialists.csv`), on the 48 benchmarks whose specialists were scored on the same split with the same metric. The best of the seven models equals or beats **every published specialist on 14 of 48**, **at least half on 20**, at least one on 34, and none on 14. In all it equals or beats 903 of the 1,667 scores. Six benchmarks (influenza forecasting, brain tumour MRI, ABIDE fMRI, Bonn EEG, Nine-Species MS/MS, BigEarthNet land cover) have published specialists evaluated under another protocol and are not ranked (`data/benchmark_protocol.csv`).
- **Sparse against dense records:** on sparse or symbolic records the best model reaches the upper half of the specialists on **20 of 36** benchmarks; on dense waveforms and images on **0 of 12**.
- **Record removal:** removing the raw record lowers the score on **95 of 143** paired comparisons (Claude Opus 5.5 35 of 51, GPT-6.2 Sol 29 of 48, Gemini 4 Neon 31 of 44) and raises it on none.
- **After the training cutoffs:** on NEON water-temperature forecasts measured after every cutoff, the models score 1.013 to 1.269 CRPS against 2.012 to 2.225 for three statistical baselines. On 40 PDB chains deposited July to November 2026 they predict long-range Cβ contacts at 25.5% to 39.2% precision, which falls to 1.8% to 2.7% on shuffled chains.
- **Channel ablations:** randomizing every SMILES traversal on USPTO-MIT leaves accuracy at 0.925 to 0.950 (0.950 to 0.975 canonical); masking the four hormone markers on pancreas cell types leaves 0.850 to 0.925; removing 3D coordinates on ProteinShake changes nothing; 7 of 40 CARE proteins have their UniProt accession recalled from sequence.

## Frontier leaderboard

Skill maps the trivial baseline to `0` and the best possible value to `1`. The specialist columns count benchmarks by the share of published specialists that the model's point estimate equals or beats.

| Model | Median skill | Interval above baseline | Every specialist | At least half | At least one | Benchmarks with a list |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Claude Fable 5.2** | **0.522** | 42 / 51 | **12** | **19** | **33** | 48 |
| **Gemini 4 Neon** | 0.500 | 33 / 44 | 10 | 14 | 26 | 41 |
| **Claude Opus 5.5** | 0.441 | 36 / 51 | 9 | 13 | 29 | 48 |
| **Gemini 4 Hydrogen** | 0.414 | 30 / 44 | 5 | 11 | 25 | 41 |
| **GPT-6.2 Astra** | 0.405 | 35 / 51 | 5 | 11 | 23 | 48 |
| **GPT-6.2 Sol** | 0.400 | 35 / 51 | 5 | 11 | 24 | 48 |
| **Gemini 3.8 Flash** | 0.333 | 28 / 44 | 4 | 10 | 21 | 41 |
| *Best of seven* | | | *14* | *20* | *34* | *48* |

Median skill is over the benchmarks each model took (54, or 45 for the Gemini models). On the 45 text benchmarks all seven took, the medians are Claude Fable 5.2 0.526, Gemini 4 Neon 0.500, Claude Opus 5.5 0.442, Gemini 4 Hydrogen 0.414, GPT-6.2 Astra 0.370, GPT-6.2 Sol 0.351 and Gemini 3.8 Flash 0.333.

## Knowledge source and input channel

The 48 benchmarks with a published list, by what could help the model and by how the record reaches it. Columns count benchmarks where the best of the seven models equals or beats the given share of published specialists.

| Group | Benchmarks | Every specialist | At least half | At least one | Median share beaten |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Named entities and literature | 12 | 7 | 8 | 12 | 1.00 |
| Domain rules and structural priors | 16 | 5 | 8 | 15 | 0.49 |
| No named entity | 20 | 2 | 4 | 7 | 0.00 |
| *No named entity, sparse* | 8 | 2 | 4 | 5 | 0.32 |
| *No named entity, dense* | 12 | 0 | 0 | 2 | 0.00 |
| **Sparse, discrete or symbolic records** | 36 | 14 | 20 | 32 | 0.68 |
| **Dense waveforms and images** | 12 | 0 | 0 | 2 | 0.00 |

![Figure 2 of the paper: each model's score among the published specialists of every benchmark](assets/paper_fig2.png)

## Repository Structure

```text
RawSci-Bench/
├── rawbench/
│   └── rawbench.py              # Core converter, runner, leakage checker, and native scorer harness
├── benchmarks/
│   ├── kept_v2_manifest.json    # Exact manifest of v2 tasks, post-cutoff controls, and ablations
│   ├── specialists_strongest.json
│   ├── specialists_spectrum.json # Earlier three-point specialist tables (superseded by data/published_specialists.csv)
│   └── tasks/<task_id>/         # Per-benchmark card.json, checks.json, prepare.py, scorer.py, scores.json
├── data/                        # All verified v2 summary CSVs powering the website and paper figures
├── scripts/                     # Analysis, paired statistics, post-cutoff, and ablation audit scripts
├── site/                        # Interactive explorer generator (build_site.py, template.html, DESIGN.md)
├── figures/                     # Publication figure scripts (make_figures.py)
└── assets/                      # README preview graphics
```

## Quick Start

Inspect the evaluation harness commands:

```bash
python3 rawbench/rawbench.py --help
```

Every score table behind the website and figures lives in `data/` (`tests.csv`, `scores.csv`, `published_specialists.csv` and `benchmark_protocol.csv` (the verified specialist lists used by the paper and the explorer), `specialist_spectrum.csv`, `specialist_spectrum_summary.csv` (earlier three-point tables), `pairs_strict.csv`, `paired_specialist.csv`, `channel_controls.csv`, `prospective.csv`, `post_contacts.csv`, and `memory_checks.csv`). Each task directory under `benchmarks/tasks/<task_id>/` stores its exact `card.json`, validation checks (`checks.json`), native scorer (`scorer.py` where custom), source manifest, and per-model scores (`scores.json`).

## Citation

```bibtex
@misc{ying2026rawscibench,
  title  = {RawSci-Bench: General-purpose language models predict from raw scientific records},
  author = {Ying, Kejun Albert},
  year   = {2026},
  url    = {https://github.com/kejunying-lab/RawSci-Bench}
}
```

## License

MIT License. Individual source scientific datasets retain their original licenses as documented in each task's `card.json` and `source-manifest.json`.
