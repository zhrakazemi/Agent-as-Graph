import numpy as np
import pytest

from aag.intent import IntentIndex, aggregate, prototypes, unit


def test_observed_tool_only_and_repeated_calls():
    nodes = np.eye(3)
    q = nodes[:1]
    index = IntentIndex.fit(nodes, 1, q, [[0, 0]])
    assert set(index.banks) == {1}
    np.testing.assert_array_equal(index.banks[1][1], [1])
    np.testing.assert_allclose(index.score(q), [[1, 1 / np.sqrt(2), 0]])
    np.testing.assert_equal(nodes, np.eye(3))


def test_empty_history_is_baseline():
    x = np.eye(3)
    index = IntentIndex.fit(x, 1, x[:0], [])
    np.testing.assert_allclose(index.score(x), x)


def test_separated_intents_preserve_mass_and_cap():
    x = np.eye(10)
    p, c = prototypes(x)
    assert len(p) == 5 and c.sum() == 10
    p, c = prototypes(x[[0, 0, 1, 1]])
    assert sorted(c) == [2, 2]
    np.testing.assert_allclose(p @ p.T, np.eye(2))


def test_prior_favors_larger_cluster():
    x = np.eye(2)
    s = aggregate(x, x, np.array([1, 4]))
    assert 0 < s[0] < s[1] <= 1


def test_invalid_training_records():
    x = np.eye(2)
    with pytest.raises(ValueError):
        IntentIndex.fit(x, 1, x, [[0]])
    with pytest.raises(ValueError):
        IntentIndex.fit(x, 1, x, [[0], [1]])
    with pytest.raises(ValueError):
        unit(np.zeros(2))
