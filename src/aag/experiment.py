"""Run a deterministic retrieval benchmark and export query-level evidence."""

import csv
import json
import platform
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from .annotations import Query, prepare
from .catalog import Catalog
from .encoder import REVISION, MiniLM, sha256
from .metrics import interval, metrics
from .retrieval import (
    BM25,
    WEIGHTS,
    Candidate,
    hierarchical,
    rerank,
    retrieve,
    standard_rrf,
    traverse,
)

PRIMARY = "graph_1_1"
REFERENCE = {"recall@5": 0.80, "map@5": 0.33, "ndcg@5": 0.45}


def _owners(items: list[Candidate]) -> list[str]:
    return [c.node.owner for c in items]


def rankings(
    candidates: list[Candidate],
    lexical: list[str],
    concatenated: list[str],
) -> dict[str, list[str]]:
    """Compare shared candidates without accessing the query's reference agents.

    Parameters
    ----------
    candidates : list of Candidate
        Results of per-type exact vector search.
    lexical, concatenated : list of str
        Rankings from the lexical and concatenated-text indexes.

    Returns
    -------
    dict
        Distinct agent IDs for each method and weight setting.
    """
    result = {
        "bm25": lexical,
        "concatenated": concatenated,
        "hierarchical": hierarchical(candidates),
    }
    for kind in ("agent", "tool"):
        result[kind] = _owners(traverse((c for c in candidates if c.node.kind == kind), 5))
    for a, t in WEIGHTS:
        result[f"graph_{a}_{t}"] = _owners(rerank(candidates, (a, t)))
        result[f"rrf_{a}_{t}"] = standard_rrf(candidates, (a, t))
    return result


def _csv(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def _json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


def _summary(mode: str, queries: list[Query], observations: dict[str, list[dict]]) -> list[dict]:
    tasks = [q.task_id for q in queries]
    baseline = np.array([v["recall@5"] for v in observations[PRIMARY]])
    result = []
    for method, rows in observations.items():
        scores = {
            key.replace("ap@", "map@"): float(np.mean([r[key] for r in rows])) for key in rows[0]
        }
        recall = np.array([v["recall@5"] for v in rows])
        low, high = interval(recall, tasks)
        delta = recall - baseline
        left, right = interval(delta, tasks)
        result.append(
            {
                "mode": mode,
                "method": method,
                "queries": len(tasks),
                "tasks": len(set(tasks)),
                **scores,
                "r5_low": low,
                "r5_high": high,
                "r5_minus_unweighted": float(delta.mean()),
                "delta_low": left,
                "delta_high": right,
            }
        )
    return result


def _evaluate(
    graph: Catalog,
    sets: dict[str, list[Query]],
    similarities: dict[str, np.ndarray],
    n: int,
    out: Path,
) -> list[dict]:
    lexical = BM25(graph.agents)
    boundary = len(graph.agents) + len(graph.tools)
    summaries = []
    with (out / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for mode, queries in sets.items():
            observations = defaultdict(list)
            for q in queries:
                scores = similarities[q.text]
                candidates = retrieve(graph, scores[:boundary], n)
                concat = list(
                    dict.fromkeys(
                        graph.tools[i].owner for i in np.argsort(-scores[boundary:], kind="stable")
                    )
                )[:5]
                predictions = rankings(candidates, lexical.rank(q.text), concat)
                for method, ranking in predictions.items():
                    row = {}
                    for k in (1, 3, 5):
                        row.update(metrics(ranking, q.gold, k))
                    observations[method].append(row)
                trace = [
                    {
                        "owner": c.node.owner,
                        "kind": c.node.kind,
                        "name": c.node.name,
                        "rank": c.rank,
                        "cosine": c.cosine,
                    }
                    for c in rerank(candidates)
                ]
                item = {
                    "mode": mode,
                    "task": q.task_id,
                    "step": q.step,
                    "category": q.category,
                    "gold": sorted(q.gold),
                    "predictions": predictions,
                    "unweighted_trace": trace,
                }
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            summaries.extend(_summary(mode, queries, observations))
    return summaries


def _breakdown(out: Path) -> dict:
    categories = defaultdict(list)
    support = Counter()
    for line in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["mode"] != "step":
            continue
        gold = frozenset(row["gold"])
        result = row["predictions"][PRIMARY]
        categories[row["category"]].append(metrics(result, gold, 5)["recall@5"])
        for entry in row["unweighted_trace"]:
            support[entry["kind"]] += 1
            if entry["owner"] in gold:
                support["relevant_" + entry["kind"]] += 1
    return {
        "source_counts": dict(support),
        "category_recall5": {k: [len(v), float(np.mean(v))] for k, v in sorted(categories.items())},
    }


def run(data: Path, mapping: Path, model: Path, out: Path, n: int = 527) -> dict:
    """Evaluate offline on one pinned catalog, aligned steps and two controls.

    Parameters
    ----------
    data : Path
        Root of LiveMCPBench.
    mapping : Path
        Frozen CSV with step-to-tool assignments.
    model : Path
        Local verified MiniLM directory.
    out : Path
        Output folder for coverage, predictions, metrics and run metadata.
    n : int, optional
        Maximum candidate count per node type.

    Returns
    -------
    dict
        Measured values and signed differences from the MiniLM row of Table 2.
    """
    if n < 1:
        raise ValueError("n must be positive")
    manifest = data / "tools/LiveMCPTool/original_tools.json"
    annotations = data / "annotated_data/all_annotations.json"
    graph = Catalog.load(manifest)
    sets, audit = prepare(graph, annotations, mapping)
    if any(not qs for qs in sets.values()):
        raise ValueError("At least one evaluation set has no resolvable queries")
    out.mkdir(parents=True, exist_ok=True)
    _json(out / "audit.json", audit)
    encoder = MiniLM(model)
    nodes = [v.text for v in graph.agents + graph.tools]
    parents = {a.owner: a.text for a in graph.agents}
    concat = [f"{parents[t.owner]} {t.text}" for t in graph.tools]
    texts = list(dict.fromkeys(q.text for qs in sets.values() for q in qs))
    start = perf_counter()
    index = encoder.encode(nodes + concat)
    indexed = perf_counter()
    vectors = encoder.encode(texts)
    encoded = perf_counter()
    scores = dict(zip(texts, vectors @ index.T, strict=True))
    searched = perf_counter()
    summary = _evaluate(graph, sets, scores, n, out)
    _csv(out / "metrics.csv", summary)
    main = next(r for r in summary if r["mode"] == "step" and r["method"] == PRIMARY)
    compare = {
        key: {"table2": value, "local": main[key], "difference": main[key] - value}
        for key, value in REFERENCE.items()
    }
    _json(out / "comparison.json", compare)
    _json(out / "diagnostics.json", _breakdown(out))
    _json(
        out / "run.json",
        {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "packages": {p: version(p) for p in ("numpy", "onnxruntime", "tokenizers")},
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "revision": REVISION,
            "sha256": {p.name: sha256(p) for p in (manifest, annotations, mapping)},
            "n_per_type": n,
            "k_rrf": 60,
            "cutoffs": [1, 3, 5],
            "weights": WEIGHTS,
            "unique_query_texts": len(texts),
            "bootstrap": {"seed": 42, "draws": 2000, "cluster": "task"},
            "seconds": {
                "index_including_concat": indexed - start,
                "queries": encoded - indexed,
                "matrix_multiply_and_lookup": searched - encoded,
                "all_evaluations": perf_counter() - searched,
            },
        },
    )
    return compare
