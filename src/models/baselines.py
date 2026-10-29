"""Reference baselines from the spec: uniform, previous-event transition table, template logistic regression.

All models share the sklearn interface: fit(X, y), predict_proba(X), classes_.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class UniformModel:
    """Equal probability for every class seen in training."""

    def fit(self, X, y):
        self.classes_ = np.sort(pd.unique(y))
        return self

    def predict_proba(self, X):
        k = len(self.classes_)
        return np.full((len(X), k), 1.0 / k)


class TransitionTableModel:
    """P(next event | current event), estimated by counting with add-alpha smoothing.

    A current event never seen in training falls back to the overall next-event frequencies.
    """

    def __init__(self, alpha: float = 1.0, event_col: str = "event_type"):
        self.alpha = alpha
        self.event_col = event_col

    def fit(self, X, y):
        self.classes_ = np.sort(pd.unique(y))
        counts = pd.crosstab(X[self.event_col].to_numpy(), np.asarray(y)).reindex(columns=self.classes_, fill_value=0)
        smoothed = counts + self.alpha
        self.table_ = smoothed.div(smoothed.sum(axis=1), axis=0)
        prior = counts.sum(axis=0) + self.alpha
        self.prior_ = (prior / prior.sum()).to_numpy()
        return self

    def predict_proba(self, X):
        proba = self.table_.reindex(X[self.event_col].to_numpy()).to_numpy()
        unseen = np.isnan(proba).any(axis=1)
        proba[unseen] = self.prior_
        return proba


def make_template_logreg(categorical_cols, numeric_cols, max_iter: int = 400) -> Pipeline:
    """Course template: one-hot categoricals + median-imputed, standardised numerics -> multinomial LR."""
    preprocessor = ColumnTransformer([
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical_cols),
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_cols),
    ])
    return Pipeline([("preprocess", preprocessor), ("model", LogisticRegression(max_iter=max_iter))])


def model_classes(model):
    """classes_ of a plain model or of the final step of a Pipeline."""
    return model[-1].classes_ if isinstance(model, Pipeline) else model.classes_


def sklearn_fit_predict(model_factory, feature_cols):
    """Adapter for src.evaluation.run_cv: a fresh model per fold, fitted on that fold's training rows only."""
    def fit_predict(train_rows, frames, fold=None):
        model = model_factory()
        model.fit(train_rows[feature_cols], train_rows["target"])
        return model_classes(model), [model.predict_proba(f[feature_cols]) for f in frames]
    return fit_predict
