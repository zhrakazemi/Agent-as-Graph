import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from aag import experiment
from aag.retrieval import WEIGHTS


def test_pipeline_keeps_gold_out_of_encoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class FixedEncoder:
        def __init__(self, directory: Path):
            self.inputs = []

        def encode(self, texts: list[str]) -> np.ndarray:
            assert all("answer-only" not in t and "private-id" not in t for t in texts)
            return np.array([[1.0, 0.0] if "weather" in t else [0.0, 1.0] for t in texts])

    monkeypatch.setattr(experiment, "MiniLM", FixedEncoder)
    tools = tmp_path / "tools/LiveMCPTool"
    tools.mkdir(parents=True)
    data = tmp_path / "annotated_data"
    data.mkdir()
    manifest = [
        {
            "name": "finance",
            "description": "stocks",
            "tools": {"b": {"tools": [{"name": "quote"}]}},
        },
        {
            "name": "weather",
            "description": "forecast",
            "tools": {"private-id": {"tools": [{"name": "weather"}]}},
        },
    ]
    (tools / "original_tools.json").write_text(json.dumps(manifest))
    meta = {
        "Steps": "1. check weather",
        "Tools": "1. weather",
        "Number of steps": "1",
        "Number of tools": "1",
    }
    row = {
        "Question": "weather?",
        "category": "demo",
        "task_id": "q",
        "Annotator Metadata": meta,
        "answers": "answer-only",
    }
    (data / "all_annotations.json").write_text(json.dumps([row]))
    digest = hashlib.sha256(json.dumps([["check weather"], ["weather"]]).encode()).hexdigest()
    mapping = tmp_path / "mapping.csv"
    mapping.write_text(f"task_id,annotation_sha256,steps\nq,{digest},1\n")
    output = tmp_path / "run"
    result = experiment.run(tmp_path, mapping, tmp_path, output)
    assert result["recall@5"]["local"] == 1
    with (output / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 * (5 + 2 * len(WEIGHTS))
    assert {r["mode"] for r in rows} == {"step", "positional", "direct"}
    assert all(r["recall@1"] == "1.0" for r in rows)
    mapping.write_text(f"task_id,annotation_sha256,steps\nother,{digest},1\n")
    with pytest.raises(ValueError, match="unique task"):
        experiment.run(tmp_path, mapping, tmp_path, output)


@pytest.mark.skipif(
    not Path("../data/LiveMCPBench-main").is_dir()
    or not Path("models/minilm/model.onnx").is_file(),
    reason="requires benchmark and model",
)
def test_real_run(tmp_path: Path):
    experiment.run(
        Path("../data/LiveMCPBench-main"),
        Path("protocol/alignment.csv"),
        Path("models/minilm"),
        tmp_path,
    )
    rows = [
        json.loads(line)
        for line in (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    steps = [row for row in rows if row["mode"] == "step"]
    assert len(steps) == 175
    assert len({r["task"] for r in steps}) == 91
    for row in rows:
        for ranking in row["predictions"].values():
            assert len(ranking) == len(set(ranking)) == 5
    with (tmp_path / "metrics.csv").open() as stream:
        metrics = list(csv.DictReader(stream))
    assert len(metrics) == 57
    for record in metrics:
        cases = [r for r in rows if r["mode"] == record["mode"]]
        relevance = np.array(
            [[a in r["gold"] for a in r["predictions"][record["method"]]] for r in cases],
            dtype=float,
        )
        sizes = np.array([len(r["gold"]) for r in cases])
        for k in (1, 3, 5):
            hits = relevance[:, :k]
            pos = np.arange(1, k + 1)
            p = np.cumsum(hits, axis=1) / pos
            discount = 1 / np.log2(1 + pos)
            ideal = (pos <= sizes[:, None]) @ discount
            assert np.mean(hits.sum(1) / sizes) == pytest.approx(float(record[f"recall@{k}"]))
            assert np.mean((p * hits).sum(1) / np.minimum(k, sizes)) == pytest.approx(
                float(record[f"map@{k}"])
            )
            assert np.mean((hits @ discount) / ideal) == pytest.approx(float(record[f"ndcg@{k}"]))
