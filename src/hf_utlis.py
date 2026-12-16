"""Uncertainty estimates and significance testing."""
import numpy as np
from scipy.stats import chi2
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def bootstrap_ci(y_true, y_prob, n_boot: int = 1000, seed: int = 42,
                 threshold: float = 0.5) -> dict:
    """95% percentile bootstrap CI for Accuracy, Macro-F1 and ROC-AUC."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc, mf1, auc = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        pred = (yp >= threshold).astype(int)
        acc.append(accuracy_score(yt, pred))
        mf1.append(f1_score(yt, pred, average="macro", zero_division=0))
        auc.append(roc_auc_score(yt, yp))

    def summarize(values):
        return (float(np.mean(values)),
                float(np.percentile(values, 2.5)),
                float(np.percentile(values, 97.5)))

    return {"Accuracy": summarize(acc), "Macro_F1": summarize(mf1), "ROC_AUC": summarize(auc)}


def mcnemar(y_true, prob_a, prob_b, threshold: float = 0.5) -> dict:
    """McNemar test with continuity correction on paired predictions."""
    y_true = np.asarray(y_true)
    a_ok = (np.asarray(prob_a) >= threshold).astype(int) == y_true
    b_ok = (np.asarray(prob_b) >= threshold).astype(int) == y_true
    only_a, only_b = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    total = only_a + only_b
    p_value = 1.0 if total == 0 else float(
        1 - chi2.cdf((abs(only_a - only_b) - 1) ** 2 / total, df=1))
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p_value}
