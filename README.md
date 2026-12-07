# COMPASS: Detection of Misfielded Values

COMPASS is an unsupervised detector for misfielded values, i.e., semantically
valid values that are recorded under the wrong column of a table, such as the
arrival time of a flight recorded under its departure time. COMPASS identifies
the misfielded values of a table and predicts the column each value belongs to
(its source column).

- **Layer 1** flags a cell if it fits another column better than its own,
  measured by a syntactic profile signal and a semantic embedding signal.
  Empty cells are never flagged.
- **Layer 2** (optional) verifies every flagged cell with an LLM, which
  confirms the flag and sets the source column, vetoes it, or abstains.

The repository also contains a benchmark generator that injects misfielded
values (insertion, swap, shift) into clean tables, and the baselines Raha,
srFn (our reimplementation) and LLM-only.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pip install -e ".[raha]"   # optional, for the Raha baseline
```

## Usage

```bash
python scripts/run_experiment.py experiments/config.yaml
```

This pollutes a clean table, runs COMPASS (Layer 1 only by default, no GPU
needed), and appends precision, recall, F1 and source-column accuracy to
`experiments/results.csv`. All settings are in `experiments/config.yaml`.

For Layer 2, uncomment the `compass` variant in the config's `sweep` and set
`llm_base_url` to a server with OpenAI's API format, such as vLLM. We served
Qwen3.6-27B with vLLM at `http://<host>:8000/v1`:

```bash
vllm serve Qwen/Qwen3.6-27B --served-model-name detector-llm --max-model-len 16384 \
  --language-model-only --reasoning-parser qwen3 --enforce-eager
```

For the OpenAI API, set `llm_api: openai`, `llm_base_url: https://api.openai.com/v1`,
the model name in `llm_model` and `llm_remote_model`, and export `OPENAI_API_KEY`.
On Slurm, see `scripts/run_experiment.sh` and `scripts/serve_vllm.sbatch`.

## Datasets

Each table lives at `data/clean/<name>/clean.csv`. Flights and Movies
(`flights`, `movies_1`) are downloaded from the
[Raha benchmark](https://github.com/BigDaMa/raha/tree/master/datasets) on first use.
Australian Weather (`australian_weather`) is included: a preprocessed copy, with
imputed missing values, of the
[Kaggle dataset](https://www.kaggle.com/datasets/arunavakrchakraborty/australia-weather-data)
(CC0). Any other table works the same way.

## Paper experiments

`scripts/make_grid.py` writes the configurations of all experiments in the
paper, and `analysis/` produces its tables and figures.

## Authors

Johanna Schlimme¹, Francesco Pugnaloni¹ and Lisa Ehrlinger¹ ²
(¹ Hasso Plattner Institute, University of Potsdam, Germany;
² Johannes Kepler University Linz, Austria)

## License

MIT, see `LICENSE`.
