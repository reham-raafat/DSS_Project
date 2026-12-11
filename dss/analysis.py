"""Helpers shared by the app: comparison of the two techniques and sensitivity analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd


def spearman(r1, r2) -> float:
    """Spearman rank correlation between two rankings (no-ties formula)."""
    r1 = np.asarray(r1, dtype=float)
    r2 = np.asarray(r2, dtype=float)
    n = len(r1)
    if n < 2:
        return float("nan")
    d = r1 - r2
    return float(1 - 6 * np.sum(d ** 2) / (n * (n ** 2 - 1)))


def combined_ranking(ahp_scores, topsis_scores, ahp_ranks, topsis_ranks) -> pd.DataFrame:
    """Borda-style consensus: average of the two ranks (ties broken by the mean normalised score)."""
    a = np.asarray(ahp_scores, dtype=float)
    t = np.asarray(topsis_scores, dtype=float)
    avg_rank = (np.asarray(ahp_ranks) + np.asarray(topsis_ranks)) / 2.0
    mean_share = (a / a.sum() + t / t.sum()) / 2.0 if t.sum() > 0 else a / a.sum()
    order = np.lexsort((-mean_share, avg_rank))  # primary: avg_rank asc, secondary: share desc
    final_rank = np.empty(len(order), dtype=int)
    final_rank[order] = np.arange(1, len(order) + 1)
    return pd.DataFrame({"Average rank": avg_rank, "Mean score share": mean_share, "Final rank": final_rank})


def weight_sweep(base_weights, k: int, steps: int = 21):
    """Yield (w_k, weight_vector) where criterion k goes 0..1 and the others keep their proportions."""
    base = np.asarray(base_weights, dtype=float)
    base = base / base.sum()
    others = base.sum() - base[k]
    for wk in np.linspace(0, 1, steps):
        w = base * ((1 - wk) / others) if others > 0 else np.full_like(base, (1 - wk) / max(len(base) - 1, 1))
        w[k] = wk
        yield float(wk), w


def sensitivity_table(score_fn, base_weights, k: int, alt_names, steps: int = 21) -> pd.DataFrame:
    """Scores of every alternative as the weight of criterion k changes. score_fn(weights) -> array."""
    rows = []
    for wk, w in weight_sweep(base_weights, k, steps):
        rows.append(np.asarray(score_fn(w), dtype=float))
    df = pd.DataFrame(rows, columns=list(alt_names))
    df.insert(0, "Weight of criterion", np.linspace(0, 1, steps))
    return df
