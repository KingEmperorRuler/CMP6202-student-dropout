"""Leakage-safe modelling helpers.

All preprocessing lives INSIDE a scikit-learn Pipeline. When the Pipeline is
passed to cross_validate or GridSearchCV, the encoder and the scaler are re-fitted
on the training folds only, and then applied to the held-out fold. So no
statistics from a validation fold (or from the test set) leak into training.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data_utils import BINARY_COLS, NOMINAL_COLS, RANDOM_STATE

ENGINEERED_COLS = ["passed_any_1st", "approval_rate_1st"]

SCORING = {
    "accuracy": "accuracy",
    # of the students flagged, how many really dropped out (0 when nobody is flagged, e.g. the dummy)
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",         # of the real dropouts, how many were flagged
    "f1": "f1",
    "roc_auc": "roc_auc",       # ranking quality across all thresholds
}

# One fixed set of folds, so every model is compared on identical data.
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Row-wise features. Each new value uses only that student's own row, so
    nothing is learned from other rows and there is no leakage.

    - passed_any_1st: 1 if at least one 1st-semester unit was passed. EDA showed
      that grade = 0 means 'no unit passed', which is a step change that a
      linear model cannot represent from the grade alone.
    - approval_rate_1st: units passed / units enrolled (0 if none enrolled).
    """
    X = X.copy()
    approved = X["Curricular units 1st sem (approved)"]
    enrolled = X["Curricular units 1st sem (enrolled)"]
    X["passed_any_1st"] = (approved > 0).astype(int)
    X["approval_rate_1st"] = np.where(enrolled > 0, approved / enrolled.where(enrolled > 0, 1), 0.0)
    return X


def build_pipeline(model, columns, scale_numeric=True, engineered=False):
    """Return Pipeline: [optional feature engineering] -> encode/scale -> model.

    columns       : the raw feature columns the pipeline will receive
    scale_numeric : StandardScaler for numeric columns (needed for Logistic
                    Regression; irrelevant for tree models, which split on
                    thresholds and are not affected by scale)
    engineered    : add the two row-wise engineered features
    """
    columns = list(columns) + (ENGINEERED_COLS if engineered else [])
    nominal = [c for c in columns if c in NOMINAL_COLS]
    binary = [c for c in columns if c in BINARY_COLS]
    numeric = [c for c in columns if c not in NOMINAL_COLS + BINARY_COLS]

    # Categories rarer than 1% of the training rows are grouped into one
    # "infrequent" column. Categories never seen in training (possible in a
    # validation fold or the test set) are mapped to that column instead of
    # raising an error.
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                           sparse_output=False)
    prep = ColumnTransformer([
        ("nominal", onehot, nominal),
        ("binary", "passthrough", binary),
        ("numeric", StandardScaler() if scale_numeric else "passthrough", numeric),
    ])
    steps = []
    if engineered:
        steps.append(("engineer", FunctionTransformer(add_engineered_features)))
    steps += [("prep", prep), ("model", model)]
    return Pipeline(steps)


def cv_evaluate(pipe, X, y, label):
    """5-fold stratified CV on the TRAINING data. Returns one row with the mean
    and standard deviation of each metric, for the validation folds and for
    the training folds (the train-vs-validation gap shows overfitting)."""
    res = cross_validate(pipe, X, y, cv=CV, scoring=SCORING, return_train_score=True)
    row = {"model": label}
    for m in SCORING:
        row[f"cv_{m}_mean"] = res[f"test_{m}"].mean()
        row[f"cv_{m}_std"] = res[f"test_{m}"].std()
        row[f"train_{m}_mean"] = res[f"train_{m}"].mean()
    row["fold_f1"] = np.round(res["test_f1"], 3).tolist()
    return row
