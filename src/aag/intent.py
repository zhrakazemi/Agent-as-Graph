"""Index historical requests by tool while preserving the original graph."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def unit(x: np.ndarray) -> np.ndarray:
    """Normalize rows, rejecting undefined directions."""
    scale = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(scale).all() or np.any(scale == 0):
        raise ValueError("Expected finite nonzero vectors")
    return x / scale


def prototypes(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit deterministic spherical clusters until average cosine reaches 0.8."""
    centers = x[:1]
    for k in range(1, min(5, len(x)) + 1):
        for _ in range(20):
            ix = (x @ centers.T).argmax(1)
            counts = np.bincount(ix, minlength=k)
            if not counts.all():
                return centers[counts > 0], counts[counts > 0]
            updated = unit(np.stack([x[ix == i].sum(0) for i in range(k)]))
            if np.allclose(updated, centers):
                break
            centers = updated
        quality = (x @ centers.T).max(1)
        if quality.mean() >= 0.8 or k == min(5, len(x)):
            return centers, counts
        centers = np.vstack([centers, x[quality.argmin()]])
    raise ValueError("Empty history")


def aggregate(q: np.ndarray, p: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Pool cosine scores with temperature 0.1 and support priors."""
    s = q @ p.T
    weights = np.exp((s - s.max(1, keepdims=True)) / 0.1) * c
    return (weights * s).sum(1) / weights.sum(1)


@dataclass(frozen=True)
class IntentIndex:
    """Keep immutable catalog order and a bank of prototypes per observed tool."""

    nodes: np.ndarray
    banks: dict[int, tuple[np.ndarray, np.ndarray]]

    @classmethod
    def fit(
        cls, nodes: np.ndarray, n_agents: int, queries: np.ndarray, tools: Sequence[Sequence[int]]
    ) -> "IntentIndex":
        """Build one bank per tool using training requests only.

        Parameters
        ----------
        nodes : numpy.ndarray
            Unit catalog vectors in agent-then-tool order.
        n_agents : int
            Length of the agent prefix.
        queries : numpy.ndarray
            Unit training vectors in stable task order.
        tools : sequence of sequences of int
            Zero-based tool positions within the tool partition per request.
            Repeated calls to one tool count once per request.

        Returns
        -------
        IntentIndex
            Catalog vectors and document-anchored intent centers with counts.
        """
        if (
            not 0 < n_agents <= len(nodes)
            or queries.ndim != 2
            or nodes.ndim != 2
            or queries.shape[1] != nodes.shape[1]
        ):
            raise ValueError("Invalid catalog or query shape")
        histories: dict[int, list[int]] = {}
        for i, ids in enumerate(tools):
            for t in set(ids):
                if not 0 <= t < len(nodes) - n_agents:
                    raise ValueError("Unknown tool")
                histories.setdefault(n_agents + t, []).append(i)
        if len(queries) != len(tools):
            raise ValueError("Expected one tool list per query")
        banks = {}
        for j, ids in histories.items():
            centers, counts = prototypes(queries[ids])
            banks[j] = unit(centers + nodes[j]), counts
        return cls(nodes, banks)

    def score(self, queries: np.ndarray) -> np.ndarray:
        """Return query-by-node scores, using plain cosine for unseen tools and agents."""
        scores = queries @ self.nodes.T
        for j, (p, c) in self.banks.items():
            scores[:, j] = aggregate(queries, p, c)
        return scores
