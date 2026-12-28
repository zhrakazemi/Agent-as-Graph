from pathlib import Path

import numpy as np
import pytest

from aag.catalog import Catalog, Node
from aag.encoder import MiniLM, model_files
from aag.retrieval import BM25, Candidate, rerank, retrieve, standard_rrf

a, b, c = (
    Node(x, "agent", name) for x, name in zip("abc", ["alpha", "beta", "gamma"], strict=True)
)
t, u, v = Node("a", "tool", "x"), Node("a", "tool", "y"), Node("c", "tool", "z")
graph = Catalog((a, b, c), (t, u, v))


def test_candidates_are_selected_per_partition_then_ranked_globally():
    selected = retrieve(graph, [0.5, 0.6, 0.2, 0.8, 0.7, 0.6], 2)
    assert [(item.node, item.rank) for item in selected] == [(t, 1), (u, 2), (b, 3), (a, 4)]
    assert [s.node for s in rerank(selected)] == [t, b]
    assert [s.node for s in rerank(selected, (1.5, 1))] == [b, a]
    assert [s.node for s in rerank(selected, (1.5, 1), limit=1)] == [b]
    assert standard_rrf(selected, (1, 1)) == ["a", "b"]


def test_ties_and_traversal():
    selected = retrieve(graph, [1] * 6, 6)
    assert [x.node for x in selected] == [a, b, c, t, u, v]
    candidates = [Candidate(t, 1, 0.8), Candidate(b, 2, 0.7)]
    assert rerank(candidates, (62, 61))[0].node == t
    assert rerank(candidates, (63, 61))[0].node == b
    assert rerank(candidates, (1.5, 1), damping=0)[0].node == t
    assert BM25(graph.agents).rank("Beta", 1) == ["b"]


def test_invalid_inputs():
    with pytest.raises(ValueError):
        retrieve(graph, [float("nan")] * 6, 5)
    with pytest.raises(ValueError):
        retrieve(graph, [1] * 5, 5)
    with pytest.raises(ValueError):
        rerank([], (-1, 1))
    with pytest.raises(ValueError):
        rerank([], limit=0)


def test_encoder_does_not_download_implicitly(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        model_files(tmp_path)
    (tmp_path / "tokenizer.json").write_text("corrupt")
    with pytest.raises(ValueError):
        model_files(tmp_path)


@pytest.mark.skipif(not Path("models/minilm/model.onnx").is_file(), reason="optional model")
def test_real_encoder_normalizes_and_masks_padding():
    model = MiniLM(Path("models/minilm"))
    result = model.encode(
        ["stock prices", "get a detailed price history of a stock", "weather in Tehran"]
    )
    assert result.shape == (3, 384)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1, atol=1e-5)
    np.testing.assert_allclose(result[0], model.encode(["stock prices"])[0], atol=2e-6)
    assert result[0] @ result[1] > result[0] @ result[2]
