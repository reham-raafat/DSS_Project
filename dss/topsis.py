"""
TOPSIS - Technique for Order Preference by Similarity to Ideal Solution (from scratch).

Steps
-----
1. Vector-normalise the decision matrix:  r_ij = x_ij / sqrt(sum_i x_ij^2)
2. Weight it:                             v_ij = w_j * r_ij
3. Ideal solution A+ (best value per criterion) and anti-ideal A- (worst value):
       benefit criterion : A+ = max(v_j),  A- = min(v_j)
       cost criterion    : A+ = min(v_j),  A- = max(v_j)
4. Euclidean distances:  D+_i = ||v_i - A+||,   D-_i = ||v_i - A-||
5. Relative closeness:   C_i = D-_i / (D+_i + D-_i)   (0..1, higher is better)
6. Rank alternatives by C_i in descending order.
"""
from __future__ import annotations

import numpy as np


def topsis(X, weights, is_benefit) -> dict:
    X = np.asarray(X, dtype=float)
    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0:
        raise ValueError("Weights must sum to a positive number.")
    w = w / w.sum()
    benefit = np.asarray(is_benefit, dtype=bool)

    norms = np.sqrt((X ** 2).sum(axis=0))
    norms[norms == 0] = 1.0
    R = X / norms
    V = R * w

    ideal = np.where(benefit, V.max(axis=0), V.min(axis=0))
    anti = np.where(benefit, V.min(axis=0), V.max(axis=0))

    d_plus = np.sqrt(((V - ideal) ** 2).sum(axis=1))
    d_minus = np.sqrt(((V - anti) ** 2).sum(axis=1))
    denom = d_plus + d_minus
    closeness = np.divide(d_minus, denom, out=np.zeros_like(d_minus), where=denom > 0)
    ranks = (-closeness).argsort().argsort() + 1

    return {
        "weights": w,
        "normalized": R,
        "weighted": V,
        "ideal": ideal,
        "anti_ideal": anti,
        "d_plus": d_plus,
        "d_minus": d_minus,
        "closeness": closeness,
        "ranks": ranks,
    }
