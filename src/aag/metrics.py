"""Binary relevance metrics and paired, task-clustered inference."""

from collections.abc import Sequence
from math import log2

import numpy as np


def metrics(ranking: Sequence[str], gold: frozenset[str], k: int) -> dict[str, float]:
    """Compute binary retrieval scores on one query.

    Parameters
    ----------
    ranking : sequence of str
        Ranked, unique server identifiers.
    gold : frozenset of str
        Nonempty reference set for this query.
    k : int
        Positive cutoff. Missing results contribute no gain.

    Returns
    -------
    dict
        Recall, AP with denominator min(k, |gold|), and normalized DCG.
        The arithmetic mean of the per-query AP scores gives mAP.
    """
    if not gold or k < 1 or len(ranking) != len(set(ranking)):
        raise ValueError("Expected distinct predictions, nonempty gold and positive k")
    hits, precision, dcg = 0, 0.0, 0.0
    for rank, agent in enumerate(ranking[:k], 1):
        if agent in gold:
            hits += 1
            precision += hits / rank
            dcg += 1 / log2(rank + 1)
    ideal = min(k, len(gold))
    idcg = sum(1 / log2(rank + 1) for rank in range(1, ideal + 1))
    return {f"recall@{k}": hits / len(gold), f"ap@{k}": precision / ideal, f"ndcg@{k}": dcg / idcg}


def interval(
    values: Sequence[float], tasks: Sequence[str], *, seed: int = 42, draws: int = 2000
) -> list[float]:
    """Estimate a percentile interval by resampling whole tasks.

    Parameters
    ----------
    values : sequence of float
        One score or paired difference per query.
    tasks : sequence of str
        Parent task identifiers in corresponding order.
    seed, draws : int
        Random seed and number of bootstrap replicates.

    Returns
    -------
    list of float
        Lower and upper bounds of a 95% interval, retaining query weighting.
    """
    if len(values) != len(tasks) or not tasks or draws < 1:
        raise ValueError("Expected aligned, nonempty observations and positive draws")
    _, indices = np.unique(tasks, return_inverse=True)
    totals = np.bincount(indices, weights=values)
    sizes = np.bincount(indices)
    samples = np.random.default_rng(seed).integers(len(totals), size=(draws, len(totals)))
    means = totals[samples].sum(axis=1) / sizes[samples].sum(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()
