# RawSci-Bench

RawSci-Bench tests general-purpose language models on the raw records that specialist scientific models are trained on. This dataset holds 19 benchmarks from the [RawSci-Bench repository](https://github.com/kejunying-lab/RawSci-Bench) as Harbor tasks. Each task has 40 sampled units, 760 in total, given as text in the `record` view, which includes the raw record in the prompt.

You need Docker with Compose v2 and [uv](https://docs.astral.sh/uv/). Check the installation with the oracle agent, which replays the reference answers and does not measure a model.

```sh
uv tool install --python 3.12 harbor==0.29.0
harbor run -d rawsci-bench/rawsci-bench@2.0.0 --agent oracle -n 1
```

With `--agent nop`, nothing is submitted and every reward should be 0.

To run a model, set its identifier and your API key on the host. This makes paid API calls.

```sh
export OPENAI_API_KEY="your-api-key"
MODEL="your-model-id"
harbor run -d rawsci-bench/rawsci-bench@2.0.0 --agent terminus-2 --model "openai/$MODEL"
```

Agents may use the tools in the task container, which has no network access. A separate container grades the answers. The reward is `(score - baseline) / (best - baseline)`, clipped to between 0 and 1, where `best` is a perfect score on the metric. All 40 units need a valid answer, or the task scores 0.

The published RawSci-Bench scores come from a single prompt per unit without tools, so report agent results separately from them.

The [repository](https://github.com/kejunying-lab/RawSci-Bench) has the full 61-benchmark study, the other views, the data license of each benchmark and the citation.
