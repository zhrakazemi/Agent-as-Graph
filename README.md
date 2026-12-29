# Agent-as-a-Graph · local replication

A Python 3.12 reproduction of [Nizar et al., Agent-as-a-Graph, v1](https://arxiv.org/abs/2511.18194v1) using the [LiveMCPBench](https://github.com/icip-cas/LiveMCPBench) catalog and CPU inference. This project ranks MCP servers. It does not execute tools, hire agents, generate plans, or call a hosted LLM.

**Result.** With equal weights, MiniLM retrieved all relevant agents for 148 of 175 eligible steps. Tool-only retrieval achieved the same Recall@5. The graph changed the first result on four steps. The reconstructed labels make this a conditional replication, not an exact match to the paper.

| MiniLM, unweighted | Recall@5 | mAP@5 | nDCG@5 |
|---|---:|---:|---:|
| Published Table 2 | 0.8000 | 0.3300 | 0.4500 |
| Local aligned steps | 0.8457 | 0.7718 | 0.7904 |
| Local minus paper | +0.0457 | +0.4418 | +0.3404 |

See the [Persian report and phase 3 proposal](docs/report.fa.html) (open the downloaded HTML in a browser), [evaluation protocol](protocol/README.md), [main results](results/metrics.csv), [coverage](results/coverage.json) and [N=50 check](results/metrics-n50.csv). The original step-level evaluation remains unchanged.

## First extension — tool intent enrichment

[راهنمای فارسی روش، مثال عددی و بازتولید آزمایش](docs/intent.fa.md)

This branch adapts query-shot intent fusion from [QS-Graph](https://arxiv.org/abs/2612.04768).
Only training requests that used a tool contribute to its history. Each request counts once per tool.
Spherical clustering starts with one center and adds the least covered example until
mean best cosine reaches 0.8 or five centers are used. Normalize the sum of each
center and its tool vector. At inference, average the resulting cosine similarities
with weights proportional to cluster size times exp(cosine / 0.1).
Agents and unseen tools retain plain cosine. The original owner traversal selects five distinct servers.

For the whole-request comparison, use the Live files below and place MCP-Atlas at
`../data/MCP-Atlas.parquet`. Run from the repository root with the pinned MiniLM files.

```sh
uv sync --locked --extra atlas
uv run --frozen aag download
uv run --frozen --extra atlas python -m aag.intent_eval live atlas
```

The fixed five-fold assignments in [the split manifest](protocol/intent-folds.json)
follow sorted task IDs. Training and evaluation share neither exact reference teams
nor request pairs with cosine at least 0.85. Predictions go to `runs/intent/`.
The historical pilot used these same folds, so these are exploratory results.

| Whole requests | Method | Complete team@5 | Recall@5 | nDCG@5 |
|---|---|---:|---:|---:|
| Live (67 direct) | Baseline | 62.69% | 73.63% | 63.38% |
| Live (67 direct) | Intent | 71.64% | 79.60% | 71.15% |
| Atlas (500) | Baseline | 9.00% | 38.68% | 36.09% |
| Atlas (500) | Intent | 23.80% | 59.65% | 58.51% |

These scores measure server retrieval per request. The step-level numbers above use different targets.

## Run

Install [uv](https://docs.astral.sh/uv/). Start at the repository root. Place the benchmark under `../data/LiveMCPBench-main` or pass its root via `--data`. Only two files are read.

- [tools/LiveMCPTool/original_tools.json](https://github.com/icip-cas/LiveMCPBench/blob/main/tools/LiveMCPTool/original_tools.json) contains 70 servers and 527 tool nodes. The alternate tools.json has fewer nodes.
- [annotated_data/all_annotations.json](https://github.com/icip-cas/LiveMCPBench/blob/main/annotated_data/all_annotations.json) has 95 tasks. Match the input SHA-256 values in [run.json](results/run.json). The alignment also checks the parsed text of every task.

```sh
uv sync --locked
uv run --frozen aag download
uv run --frozen aag evaluate --data ../data/LiveMCPBench-main --out runs/local
uv run --frozen aag evaluate --n 50 --out runs/n50
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen pytest -q
```

The download command fetches two verified files from the pinned [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) revision. After setup the evaluation runs offline. Run `aag evaluate --help` for alternative paths. Tests with the real model and dataset skip when those local assets are absent. Fresh runs overwrite the specified output filenames. Use a new directory to retain a run.

## Implementation map

| Paper | Implementation and assumptions |
|---|---|
| §3.1 | [Catalog](src/aag/catalog.py) uses a disjoint server and tool graph. Each (server key, tool name) has one ownership edge. Names and descriptions alone form node text. |
| §3.2 and Algorithm 1 | [Retriever](src/aag/retrieval.py) takes the first N of each type in an exact, stable cosine ordering, reassigns one global rank after the merge, reranks, traverses and deduplicates until K distinct servers remain. |
| §3.3, Eqs. 2 and 3 | Type weights divide by 60 plus global rank. Standard RRF instead sums reciprocal ranks on two lists of distinct agents. The projection for Eq. 2 is a documented assumption. |
| §4.1 | [Annotations](src/aag/annotations.py) validates a [frozen project alignment](protocol/alignment.csv). [Metrics](src/aag/metrics.py) computes binary relevance at 1, 3 and 5, with AP normalized by min(K, number relevant). |
| §§4.2–4.4 | [Experiments](src/aag/experiment.py) evaluates three protocols and 19 rankings. Table 2's MiniLM row is the only same-encoder reference. The seven Table 3 weights are repeated on MiniLM, not ada-002. |

The five comparison rankings are agent-only BM25, agent-only dense, tool-only dense followed by ownership traversal, concatenated parent and tool text, and a hierarchical proxy using [MCP-Zero Eq. 1](https://arxiv.org/abs/2506.01056) over the ten highest-ranked servers. The latter uses the same input for server and tool scores without generated summaries. Concatenation is a controlled representation baseline inspired by [ScaleMCP](https://arxiv.org/abs/2505.06416). Neither proxy replicates a complete interactive system. The other fourteen rankings are the two fusion rules at seven weight pairs.

## Audit the outputs

- `metrics.csv` provides macro scores and paired task-bootstrap intervals. Each difference is the row's Recall@5 minus the unweighted graph's Recall@5 within the same protocol.
- `comparison.json` contrasts the primary row with published MiniLM values. Reference numbers enter only after scoring.
- `predictions.jsonl` contains per-query server rankings, references and the first supporting nodes of the unweighted graph. A step index of zero denotes the original question.
- `audit.json` enumerates exclusions. `diagnostics.json` summarizes category recall and supporting nodes. `run.json` records versions, hashes, timing and settings.
- Only aggregate results and the project-specific alignment are tracked. Model files, PDFs, raw data, environment files and individual runs stay local. The published results are tied to the input hashes. Re-running on different hardware may affect near-ties or timings.

Contributions use English NumPy-style docstrings, type hints, Ruff, pytest and focused Conventional Commits. Keep benchmark labels out of the retrieval path and record any protocol change before comparing scores.
