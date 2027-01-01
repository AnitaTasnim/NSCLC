"""Model definitions and nested-safe evaluation.

Every step that learns from data (variance filter, scaling, gene selection,
oversampling) sits inside the pipeline, so it is fitted on training folds only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SCORING = {
    "roc_auc": "roc_auc",
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1",
    "mcc": "matthews_corrcoef",
}


def load_expression(
    path: str, label: str = "disease", sample_id: str = "Sample_Names"
) -> tuple[pd.DataFrame, pd.Series]:
    """Load a samples-by-genes CSV and return (features, binary labels)."""
    df = pd.read_csv(path)
    if label not in df.columns:
        raise ValueError(f"Label column '{label}' not found in {path}")
    if sample_id in df.columns:
        duplicates = int(df[sample_id].duplicated().sum())
        if duplicates:
            raise ValueError(f"{duplicates} duplicated sample IDs; resolve them before splitting")
    y = df[label]
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError(f"'{label}' must contain both 0 and 1 and no missing values")
    X = df.drop(columns=[c for c in (label, sample_id) if c in df.columns])
    non_numeric = X.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns: {non_numeric[:5]}")
    if X.isna().any().any():
        raise ValueError("Missing expression values; impute or drop them first")
    return X, y.astype(int)


def build_models(k_genes: int = 500, seed: int = 42) -> dict[str, Pipeline]:
    """Return candidate pipelines keyed by name."""
    classifiers = {
        "logistic_regression": LogisticRegression(C=0.1, max_iter=5000, random_state=seed),
        "linear_svm": SVC(kernel="linear", C=0.01, random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=seed
        ),
    }
    return {
        name: Pipeline(
            [
                ("variance", VarianceThreshold()),
                ("scale", StandardScaler()),
                ("select", SelectKBest(f_classif, k=k_genes)),
                ("oversample", RandomOverSampler(random_state=seed)),
                ("classifier", clf),
            ]
        )
        for name, clf in classifiers.items()
    }


def evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    k_genes: int = 500,
    folds: int = 5,
    repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Repeated stratified cross-validation; one row of mean and SD per model."""
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    rows = []
    for name, model in build_models(k_genes, seed).items():
        scores = cross_validate(model, X, y, cv=cv, scoring=SCORING, error_score="raise")
        row: dict[str, object] = {"model": name}
        for metric in SCORING:
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_sd"] = float(np.std(values, ddof=1))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False, ignore_index=True)
