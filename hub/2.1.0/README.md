# RawSci-Bench

RawSci-Bench tests general-purpose language models on the raw records that specialist scientific models are trained on. This dataset holds 50 benchmarks from the [RawSci-Bench repository](https://github.com/kejunying-lab/RawSci-Bench) as Harbor tasks. The tasks use the `record` view, which includes the raw record in the prompt, and have 1,972 units in total. Forty-eight tasks have 40 units, `w3-stargazer-easy` has 20 and `w6-moleculeace-ar` has 32. Eight tasks include images, and their containers provide Pillow for reading them. The source data of `w3-stargazer-easy` are simulated.

You need Docker with Compose v2 and [uv](https://docs.astral.sh/uv/). Check the installation with the oracle agent, which replays the reference answers and does not measure a model.

```sh
uv tool install --python 3.12 harbor==0.29.0
harbor run -d rawsci-bench/rawsci-bench@2.1.0 -i '*genomic-benchmarks-mouse-enhancers' --agent oracle
```

To check all 50 tasks one at a time, replace the `-i` option with `-n 1`. This builds a set of Docker images for each task and can take substantial disk space and time. Building the images needs internet access.

With `--agent nop`, nothing is submitted and every reward should be 0.

To run a model, set its identifier and your API key on the host. This makes paid API calls.

```sh
export OPENAI_API_KEY="your-api-key"
MODEL="your-model-id"
harbor run -d rawsci-bench/rawsci-bench@2.1.0 -i '*genomic-benchmarks-mouse-enhancers' --agent terminus-2 --model "openai/$MODEL"
```

Agents may use the tools in the task container, which has no network access. A separate container, also offline, grades the answers. The reward is `(score - baseline) / (best - baseline)`, clipped to between 0 and 1, where `best` is a perfect score on the metric. Every unit of a task needs a valid answer, or the task scores 0.

The published RawSci-Bench scores come from a single prompt per unit without tools, so report agent results separately from them.

The FluSight task uses a Python port of the weighted interval score, whose scores differed from those of the original R scorer by at most 5.33e-15 on 42 test cases.

The original release of 19 tasks remains available as `rawsci-bench/rawsci-bench@2.0.0`.

The [repository](https://github.com/kejunying-lab/RawSci-Bench) has the full 61-benchmark study, the other views, the data license of each benchmark, instructions for rebuilding the 11 benchmarks that are not redistributed here, and the citation.
