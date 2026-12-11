import numpy as np
import pytest

from warehouse_agent.judge.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    cosine,
    faithfulness,
    mean_or_none,
)

E1 = np.array([1.0, 0.0])
E2 = np.array([0.0, 1.0])


def test_faithfulness():
    assert faithfulness([True, True, False]) == pytest.approx(2 / 3)
    assert faithfulness([]) is None


def test_context_precision():
    assert context_precision([True, False, True]) == pytest.approx((1 + 2 / 3) / 2)
    assert context_precision([False, True]) == pytest.approx(0.5)
    assert context_precision([False, False]) == 0.0
    assert context_precision([]) is None


def test_answer_relevancy():
    assert answer_relevancy(E1, [E1, E2], False) == pytest.approx(0.5)
    assert answer_relevancy(E1, [E1, E2], True) == 0.0
    assert answer_relevancy(E1, [], False) is None


def test_cosine_zero_vector():
    assert cosine(np.zeros(2), E1) == 0.0
    assert cosine(E1, np.zeros(2)) == 0.0


def test_context_recall():
    assert context_recall([True, False]) == 0.5
    assert context_recall([]) is None


def test_mean_or_none():
    assert mean_or_none([None, 1.0, 0.5]) == pytest.approx(0.75)
    assert mean_or_none([None, None]) is None
