"""The three reference baselines from the project brief.

* Uniform: probability 1/14 for every event. Log loss ln(14) = 2.639 on any data.
* Transition table: P(next event | current event), counted on the training data.
* Template logistic regression: the course template's model on the current row only.

All three follow the scikit-learn interface: fit(X, y), predict_proba(X) and classes_.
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
        n_classes = len(self.classes_)
        return np.full((len(X), n_classes), 1.0 / n_classes)


class TransitionTableModel:
    """P(next event | current event), estimated by counting, with add-alpha smoothing.

    Count how often each current event is followed by each next event, add `alpha` to every count
    (so that no transition gets probability 0, which would cost infinite log loss), then divide
    each row by its total. Example with alpha = 1: if TEMP_WARNING was followed 8 times by
    COOLING_ACTIVATED and never by the other 13 events, then
    P(COOLING_ACTIVATED | TEMP_WARNING) = (8 + 1) / (8 + 14) = 0.41.

    A current event never seen in training falls back to the overall next-event frequencies.
    """

    def __init__(self, alpha: float = 1.0, event_col: str = "event_type"):
        self.alpha = alpha
        self.event_col = event_col

    def fit(self, X, y):
        self.classes_ = np.sort(pd.unique(y))
        # counts.loc[current, next] = how often `current` was followed by `next`
        counts = pd.crosstab(X[self.event_col].to_numpy(), np.asarray(y)).reindex(columns=self.classes_, fill_value=0)
        smoothed = counts + self.alpha
        self.table_ = smoothed.div(smoothed.sum(axis=1), axis=0)  # each row sums to 1
        prior = counts.sum(axis=0) + self.alpha
        self.prior_ = (prior / prior.sum()).to_numpy()
        return self

    def predict_proba(self, X):
        proba = self.table_.reindex(X[self.event_col].to_numpy()).to_numpy()
        unseen = np.isnan(proba).any(axis=1)  # current events that were not in the training table
        proba[unseen] = self.prior_
        return proba


def make_template_logreg(categorical_cols, numeric_cols, max_iter: int = 400) -> Pipeline:
    """The course template's model: one-hot encoded categoricals and median-imputed, standardised
    numbers, fed to a multinomial logistic regression."""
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
    """classes_ of a plain model, or of the last step of a Pipeline."""
    return model[-1].classes_ if isinstance(model, Pipeline) else model.classes_


def sklearn_fit_predict(model_factory, feature_cols):
    """Adapter for src.evaluation.run_cv: a fresh model per fold, fitted on that fold's training rows only."""
    def fit_predict(train_rows, frames, fold=None):
        model = model_factory()
        model.fit(train_rows[feature_cols], train_rows["target"])
        probas = [model.predict_proba(frame[feature_cols]) for frame in frames]
        return model_classes(model), probas
    return fit_predict
