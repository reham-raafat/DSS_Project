"""
AHP - Analytical Hierarchy Process (implemented from scratch).

Steps
-----
1. Build the pairwise comparison matrix A of the criteria (Saaty 1-9 scale),
   with a_ji = 1 / a_ij.
2. Derive the priority vector (criteria weights) w from A.
3. Check consistency:  CI = (lambda_max - n) / (n - 1),   CR = CI / RI   (CR < 0.10 is acceptable).
4. For every criterion, derive the local priorities of the alternatives.
   Here the pairwise matrix of the alternatives is generated from the data:
       benefit criterion : a_ik = x_i / x_k
       cost criterion    : a_ik = x_k / x_i
   (a perfectly consistent ratio-scale comparison).
5. Global score of alternative i = sum_j ( w_j * local_ij ).  Highest score wins.
"""
from __future__ import annotations

import numpy as np

# Saaty's Random Consistency Index, indexed by matrix size n
RANDOM_INDEX = {
    1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32,
    8: 1.41, 9: 1.45, 10: 1.49, 11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59,
}

# Saaty fundamental scale values offered in the UI: 1/9 ... 1 ... 9
SAATY_VALUES = [1.0 / k for k in range(9, 1, -1)] + [1.0] + [float(k) for k in range(2, 10)]

METHODS = {
    "Eigenvector (exact AHP)": "eigenvector",
    "Geometric mean": "geometric",
    "Normalised columns (hand method)": "columns",
}


def format_saaty(v: float) -> str:
    """Pretty label for a Saaty value: 1/3, 1, 5 ..."""
    if abs(v - 1.0) < 1e-9:
        return "1"
    if v > 1:
        return str(int(round(v)))
    return f"1/{int(round(1.0 / v))}"


def build_pairwise_matrix(n: int, upper: dict) -> np.ndarray:
    """Build a reciprocal matrix from the upper-triangle judgements {(i, j): value}, i < j."""
    A = np.ones((n, n), dtype=float)
    for (i, j), v in upper.items():
        if v <= 0:
            raise ValueError("Pairwise judgements must be positive.")
        A[i, j] = v
        A[j, i] = 1.0 / v
    return A


def priority_vector(A: np.ndarray, method: str = "eigenvector"):
    """Return (weights, lambda_max) for a pairwise comparison matrix."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    if n == 1:
        return np.array([1.0]), 1.0

    if method == "eigenvector":
        values, vectors = np.linalg.eig(A)
        k = int(np.argmax(values.real))
        w = np.abs(vectors[:, k].real)
        w = w / w.sum()
        lam = float(values[k].real)
    elif method == "geometric":
        gm = np.prod(A, axis=1) ** (1.0 / n)
        w = gm / gm.sum()
        lam = float(np.mean((A @ w) / w))
    elif method == "columns":
        w = (A / A.sum(axis=0)).mean(axis=1)
        lam = float(np.mean((A @ w) / w))
    else:
        raise ValueError(f"Unknown method: {method}")
    return w, lam


def consistency(lam: float, n: int):
    """Return (CI, RI, CR)."""
    if n <= 2:
        return 0.0, 0.0, 0.0
    ci = (lam - n) / (n - 1)
    ri = RANDOM_INDEX.get(n, 1.59)
    return float(ci), float(ri), float(ci / ri)


def ratio_matrix(column: np.ndarray, benefit: bool) -> np.ndarray:
    """Pairwise matrix of the alternatives for ONE criterion, generated from the data."""
    x = np.asarray(column, dtype=float)
    if np.any(x <= 0):
        raise ValueError("AHP needs strictly positive values in the decision matrix.")
    return x[:, None] / x[None, :] if benefit else x[None, :] / x[:, None]


def local_priorities(X: np.ndarray, is_benefit) -> np.ndarray:
    """Local priority of every alternative under every criterion (each column sums to 1)."""
    X = np.asarray(X, dtype=float)
    if np.any(X <= 0):
        raise ValueError("AHP needs strictly positive values in the decision matrix.")
    out = np.zeros_like(X)
    for j in range(X.shape[1]):
        col = X[:, j] if is_benefit[j] else 1.0 / X[:, j]
        out[:, j] = col / col.sum()
    return out


def ahp_rank(criteria_matrix: np.ndarray, X: np.ndarray, is_benefit, method: str = "eigenvector") -> dict:
    """Run the complete AHP and return every intermediate result."""
    A = np.asarray(criteria_matrix, dtype=float)
    n = A.shape[0]
    weights, lam = priority_vector(A, method)
    ci, ri, cr = consistency(lam, n)
    local = local_priorities(X, is_benefit)
    scores = local @ weights
    ranks = (-scores).argsort().argsort() + 1  # 1 = best (ties are not expected with real data)
    return {
        "matrix": A,
        "normalized_matrix": A / A.sum(axis=0),
        "weights": weights,
        "lambda_max": lam,
        "ci": ci,
        "ri": ri,
        "cr": cr,
        "consistent": cr < 0.10,
        "local": local,
        "scores": scores,
        "ranks": ranks,
    }
