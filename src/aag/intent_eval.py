"""Evaluate whole-request retrieval on fixed, grouped Atlas and Live folds."""

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from aag.annotations import numbered, prepare
from aag.catalog import Catalog, Node
from aag.encoder import MiniLM
from aag.intent import IntentIndex
from aag.retrieval import retrieve, traverse

Record = tuple[str, str, tuple[int, ...]]


def atlas(path: Path) -> tuple[Catalog, list[Record]]:
    """Read the public tool pool and separate reference calls from retrieval inputs."""
    import duckdb

    with duckdb.connect() as db:
        data = db.execute(
            "SELECT TASK, ENABLED_TOOLS, PROMPT, TRAJECTORY FROM read_parquet(?) ORDER BY TASK",
            [str(path)],
        ).fetchall()
    pool = sorted(
        {
            x if isinstance(x, str) else x["name"]
            for _, enabled, _, _ in data
            for x in json.loads(enabled)
        }
    )
    ids = {t: i for i, t in enumerate(pool)}
    owners = sorted({t.split("_", 1)[0] for t in pool})
    graph = Catalog(
        tuple(Node(a, "agent", a) for a in owners),
        tuple(Node(t.split("_", 1)[0], "tool", t) for t in pool),
    )
    records = []
    for key, _, prompt, history in data:
        tools = tuple(
            ids[c["function"]["name"]]
            for msg in json.loads(history)
            for c in (msg.get("tool_calls") or [])
        )
        records.append((key, prompt, tools))
    return graph, records


def live(root: Path) -> tuple[Catalog, list[Record]]:
    """Use only the fully resolved direct requests from LiveMCPBench."""
    graph = Catalog.load(root / "tools/LiveMCPTool/original_tools.json")
    path = root / "annotated_data/all_annotations.json"
    sets, _ = prepare(graph, path, Path("protocol/alignment.csv"))
    ids = {t.name: i for i, t in enumerate(graph.tools)}
    tools = {
        r["task_id"]: numbered(r["Annotator Metadata"]["Tools"])
        for r in json.loads(path.read_text("utf8"))
    }
    return graph, [
        (r.task_id, r.text, tuple(ids[t] for t in tools[r.task_id]))
        for r in sorted(sets["direct"], key=lambda x: x.task_id)
    ]


def evaluate(dataset: str) -> None:
    """Encode the catalog once and fit each index on the training partition only."""
    if dataset == "atlas":
        graph, rows = atlas(Path("../data/MCP-Atlas.parquet"))
    elif dataset == "live":
        graph, rows = live(Path("../data/LiveMCPBench-main"))
    else:
        raise ValueError("Choose atlas or live")
    spec = json.loads(Path("protocol/intent-folds.json").read_text())[dataset]
    folds = np.asarray(spec["folds"])
    digest = hashlib.sha256(json.dumps([r[0] for r in rows]).encode()).hexdigest()
    if digest != spec["task_digest"] or len(folds) != len(rows) or set(folds) != set(range(5)):
        raise ValueError("Task order or split mismatch")
    model = MiniLM(Path("models/minilm"))
    q = model.encode([r[1] for r in rows])
    texts = [t.text for t in graph.agents + graph.tools]
    if dataset == "atlas":
        texts = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", re.sub("[_-]+", " ", t)) for t in texts]
    nodes = model.encode(texts)
    names = [a.owner for a in graph.agents]
    n = len(names)
    gold = np.zeros((len(rows), n), dtype=bool)
    for i, (_, _, tools) in enumerate(rows):
        if not tools:
            raise ValueError("Missing reference team")
        for t in tools:
            gold[i, names.index(graph.tools[t].owner)] = True
    sim = q @ q.T
    enriched = np.empty((len(q), len(nodes)), dtype=nodes.dtype)
    for f in range(5):
        train, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        if sim[np.ix_(test, train)].max() >= 0.85 or set(map(tuple, gold[test])) & set(
            map(tuple, gold[train])
        ):
            raise ValueError("Cross-fold near duplicate or repeated reference team")
        index = IntentIndex.fit(nodes, n, q[train], [rows[i][2] for i in train])
        enriched[test] = index.score(q[test])
    out = Path("runs/intent")
    out.mkdir(parents=True, exist_ok=True)
    for key, scores in [("aag", q @ nodes.T), ("intent", enriched)]:
        order = np.array(
            [
                [names.index(x.node.owner) for x in traverse(retrieve(graph, row, len(nodes)), 5)]
                for row in scores
            ]
        )
        hits = np.take_along_axis(gold, order, axis=1)
        size = gold.sum(1)
        count = hits.sum(1)
        discount = 1 / np.log2(np.arange(2, 7))
        ndcg = (hits @ discount) / discount.cumsum()[np.minimum(size, 5) - 1]
        print(
            dataset,
            key,
            "COMP@5 Recall@5 nDCG@5",
            np.round(
                np.array([(count == size).mean(), (count / size).mean(), ndcg.mean()]) * 100, 2
            ),
        )
        (out / f"{dataset}-{key}.json").write_text(
            json.dumps(np.array(names)[order].tolist()), encoding="utf8"
        )


if __name__ == "__main__":
    for dataset in sys.argv[1:] or ["live", "atlas"]:
        evaluate(dataset)
