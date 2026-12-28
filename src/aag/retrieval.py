"""Exact semantic retrieval, Algorithm 1 and independent baselines."""

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .catalog import Catalog, Node

WEIGHTS = ((1, 3), (1, 2), (1, 1.5), (1, 1), (1.5, 1), (2, 1), (3, 1))


@dataclass(frozen=True)
class Candidate:
    """Associate a node with its one-based global rank and original cosine."""

    node: Node
    rank: int
    cosine: float


def retrieve(graph: Catalog, scores: Sequence[float], n: int) -> list[Candidate]:
    """Take up to N per type, merge by cosine, and assign global ranks.

    Parameters
    ----------
    graph : Catalog
        Disjoint corpora with explicit tool ownership.
    scores : sequence of float
        Cosines in agent-then-tool catalog order.
    n : int
        Per-type retrieval depth, before traversal.

    Returns
    -------
    list of Candidate
        Global ranking. Catalog position breaks exact cosine ties.
    """
    nodes = graph.agents + graph.tools
    if n < 1 or len(nodes) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Expected a positive depth and one finite score per node")
    boundary = len(graph.agents)
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")
    quotas = [n, n]
    result = []
    for i in order:
        partition = int(i >= boundary)
        if quotas[partition]:
            result.append(Candidate(nodes[i], len(result) + 1, float(scores[i])))
            quotas[partition] -= 1
    return result


def traverse(ranked: Iterable[Candidate], limit: int) -> list[Candidate]:
    """Keep the first supporting node for each distinct owner in ranking order."""
    if limit < 1:
        raise ValueError("limit must be positive")
    first = {}
    for entry in ranked:
        first.setdefault(entry.node.owner, entry)
        if len(first) == limit:
            break
    return list(first.values())


def rerank(
    candidates: list[Candidate],
    weights: tuple[float, float] = (1, 1),
    *,
    limit: int = 5,
    damping: int = 60,
) -> list[Candidate]:
    """Apply Eq. 3 before traversing ownership edges, as in Algorithm 1.

    Parameters
    ----------
    candidates : list of Candidate
        Global base ranks from the merged catalog.
    weights : tuple of float
        Positive (agent, tool) weights.
    limit, damping : int
        Output K and the nonnegative reciprocal-rank constant k.

    Returns
    -------
    list of Candidate
        At most K unique agents, represented by their best supporting nodes.
    """
    if damping < 0 or any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("Expected positive finite weights and nonnegative damping")
    alpha = {"agent": weights[0], "tool": weights[1]}
    ordered = sorted(candidates, key=lambda x: (-alpha[x.node.kind] / (damping + x.rank), x.rank))
    return traverse(ordered, limit)


def standard_rrf(
    candidates: list[Candidate], weights: tuple[float, float], *, limit: int = 5, damping: int = 60
) -> list[str]:
    """Fuse the agent list with the deduplicated tool-owner list by Eq. 2.

    Notes
    -----
    Project convention: first collapse tools to unique agents, then rank
    consecutively within each list. The paper does not specify this projection.
    Ties fall back to the first global occurrence of the agent.
    """
    scores = dict.fromkeys((c.node.owner for c in candidates), 0.0)
    for kind, weight in zip(("agent", "tool"), weights, strict=True):
        owners = dict.fromkeys(c.node.owner for c in candidates if c.node.kind == kind)
        for rank, owner in enumerate(owners, 1):
            scores[owner] += weight / (damping + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)[:limit]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold())


def hierarchical(candidates: list[Candidate], depth: int = 10, limit: int = 5) -> list[str]:
    """Apply MCP-Zero Eq. 1 with a single query and plain descriptions.

    Notes
    -----
    This offline proxy omits LLM-generated requests, server summaries and
    iterative invocation. Return distinct owners of the top-scoring tools.
    """
    servers = [c for c in candidates if c.node.kind == "agent"][:depth]
    score = {c.node.owner: c.cosine for c in servers}
    tools = [c for c in candidates if c.node.kind == "tool" and c.node.owner in score]

    def product(c: Candidate) -> float:
        s, t = score[c.node.owner], c.cosine
        return s * t * max(s, t)

    ordered = sorted(tools, key=product, reverse=True)
    return [c.node.owner for c in traverse(ordered, limit)]


class BM25:
    """Rank the agent-only corpus with Okapi BM25 and positive smoothed IDF."""

    def __init__(self, agents: tuple[Node, ...]) -> None:
        """Index word counts in the agent corpus."""
        self.agents = agents
        self.docs = [Counter(_tokens(a.text)) for a in agents]
        self.avg_length = sum(doc.total() for doc in self.docs) / len(agents)
        df = Counter(t for doc in self.docs for t in doc)
        self.idf = {t: math.log1p((len(agents) - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def rank(self, text: str, limit: int = 5) -> list[str]:
        """Return agents ranked by BM25 with k1=1.5 and b=0.75."""
        query = set(_tokens(text)).intersection(self.idf)
        scores = {}
        for node, doc in zip(self.agents, self.docs, strict=True):
            penalty = 1.5 * (0.25 + 0.75 * doc.total() / max(self.avg_length, 1e-12))
            scores[node.owner] = math.fsum(
                self.idf[t] * doc[t] * 2.5 / (doc[t] + penalty) for t in query
            )
        return sorted(scores, key=scores.__getitem__, reverse=True)[:limit]
