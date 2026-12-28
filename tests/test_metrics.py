from math import log2

import pytest

from aag.metrics import interval, metrics


def test_multilabel_partial_credit_and_cutoff():
    gold = frozenset(["a", "b"])
    assert metrics(["a", "x", "b"], gold, 1) == {"recall@1": 0.5, "ndcg@1": 1, "ap@1": 1}
    actual = metrics(["a", "x", "b"], gold, 5)
    assert actual["recall@5"] == 1
    assert actual["ap@5"] == pytest.approx((1 + 2 / 3) / 2)
    assert actual["ndcg@5"] == pytest.approx(1.5 / (1 + 1 / log2(3)))
    assert metrics([], gold, 5)["recall@5"] == 0


def test_invalid_judgments():
    with pytest.raises(ValueError):
        metrics(["a", "a"], frozenset(["a"]), 5)
    with pytest.raises(ValueError):
        metrics([], frozenset(), 5)


def test_bootstrap_groups_steps():
    assert interval([0, 1], ["x", "x"]) == [0.5, 0.5]
    assert interval([-1, 1], ["x", "y"]) == [-1, 1]
    with pytest.raises(ValueError):
        interval([1], [])
