"""Soft-voting ensemble and weighted fusion."""
import numpy as np
import pandas as pd

from .metrics import compute_metrics


def soft_vote(prob_dict: dict, names) -> np.ndarray:
    return np.mean([prob_dict[n] for n in names], axis=0)


def select_fusion_weights(y_val, ens_val, llm_val, grid):
    """Pick (w_ens, w_llm) by validation Macro-F1. Never touches the test set."""
    rows = []
    for w_ens, w_llm in grid:
        fused = w_ens * ens_val + w_llm * llm_val
        rows.append({"w_ens": w_ens, "w_llm": w_llm, **compute_metrics(y_val, fused)})
    table = pd.DataFrame(rows).sort_values("Macro_F1", ascending=False).reset_index(drop=True)
    return float(table.loc[0, "w_ens"]), float(table.loc[0, "w_llm"]), table


def fuse(w_ens: float, w_llm: float, ens_prob, llm_prob) -> np.ndarray:
    return w_ens * np.asarray(ens_prob) + w_llm * np.asarray(llm_prob)
