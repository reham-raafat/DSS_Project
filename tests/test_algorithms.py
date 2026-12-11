import numpy as np
import pytest

from dss import defaults
from dss.ahp import ahp_rank, build_pairwise_matrix, consistency, priority_vector
from dss.analysis import combined_ranking, spearman
from dss.topsis import topsis

CONSISTENT = np.array([[1, 2, 4], [1 / 2, 1, 2], [1 / 4, 1 / 2, 1]])


@pytest.mark.parametrize("method", ["eigenvector", "geometric", "columns"])
def test_ahp_consistent_matrix(method):
    w, lam = priority_vector(CONSISTENT, method)
    assert np.allclose(w, [4 / 7, 2 / 7, 1 / 7])
    assert lam == pytest.approx(3.0)
    assert consistency(lam, 3)[2] == pytest.approx(0.0, abs=1e-9)


def test_ahp_default_case_is_consistent_and_normalised():
    A = build_pairwise_matrix(5, defaults.PAIRWISE)
    X = defaults.matrix_df().to_numpy()
    benefit = (defaults.criteria_df()["Type"] == "Benefit").to_numpy()
    r = ahp_rank(A, X, benefit)
    assert r["cr"] < 0.10
    assert r["weights"].sum() == pytest.approx(1.0)
    assert r["scores"].sum() == pytest.approx(1.0)
    assert sorted(r["ranks"]) == [1, 2, 3, 4, 5]


def test_ahp_cost_criterion_prefers_lower_value():
    X = np.array([[100.0], [200.0]])
    r = ahp_rank(np.array([[1.0]]), X, [False])
    assert r["scores"][0] > r["scores"][1]


def test_topsis_dominant_alternative():
    # Alternative 1 is best on both criteria (higher benefit, lower cost)
    t = topsis([[10, 1], [5, 2]], [1, 1], [True, False])
    assert t["closeness"][0] == pytest.approx(1.0)
    assert t["closeness"][1] == pytest.approx(0.0)
    assert list(t["ranks"]) == [1, 2]


def test_topsis_hand_calculation():
    X = np.array([[3.0, 4.0], [4.0, 3.0]])  # both benefit, equal weights
    t = topsis(X, [0.5, 0.5], [True, True])
    # symmetric problem -> both alternatives are equally close to the ideal
    assert t["closeness"] == pytest.approx([0.5, 0.5])


def test_topsis_weights_are_scale_invariant():
    X = defaults.matrix_df().to_numpy()
    benefit = (defaults.criteria_df()["Type"] == "Benefit").to_numpy()
    a = topsis(X, [1, 2, 3, 4, 5], benefit)["closeness"]
    b = topsis(X, [10, 20, 30, 40, 50], benefit)["closeness"]
    assert np.allclose(a, b)


def test_spearman_and_combined_ranking():
    assert spearman([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    c = combined_ranking([0.5, 0.3, 0.2], [0.9, 0.5, 0.1], [1, 2, 3], [1, 2, 3])
    assert list(c["Final rank"]) == [1, 2, 3]
