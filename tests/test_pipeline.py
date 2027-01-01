import numpy as np
import pandas as pd
import pytest

from nsclc.pipeline import evaluate, load_expression


def _data(signal: float, n: int = 120, genes: int = 1500):
    rng = np.random.default_rng(0)
    y = pd.Series((np.arange(n) % 3 > 0).astype(int))
    X = rng.normal(size=(n, genes))
    X[:, :20] += signal * y.to_numpy()[:, None]
    return pd.DataFrame(X, columns=[f"g{i}" for i in range(genes)]), y


def test_noise_scores_at_chance():
    """Random features must score near 0.5; a higher score means leakage."""
    X, y = _data(signal=0.0)
    results = evaluate(X, y, k_genes=50, folds=5, repeats=2)
    assert results["roc_auc_mean"].between(0.35, 0.65).all()


def test_real_signal_is_found():
    X, y = _data(signal=1.5)
    results = evaluate(X, y, k_genes=50, folds=5, repeats=1)
    assert (results["roc_auc_mean"] > 0.9).all()


def test_duplicate_samples_are_rejected(tmp_path):
    path = tmp_path / "d.csv"
    pd.DataFrame({"Sample_Names": ["a", "a"], "disease": [0, 1], "g": [1.0, 2.0]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValueError, match="duplicated"):
        load_expression(str(path))


def test_labels_must_be_binary(tmp_path):
    path = tmp_path / "d.csv"
    pd.DataFrame({"Sample_Names": ["a", "b"], "disease": [1, 2], "g": [1.0, 2.0]}).to_csv(
        path, index=False
    )
    with pytest.raises(ValueError, match="0 and 1"):
        load_expression(str(path))
