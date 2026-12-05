"""Experiment: drop the raw date string."""
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": True}


class DropDate(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=["date"], errors="ignore")


pipeline = Pipeline([
    ("drop_date", DropDate()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "PREPROCESS_TRANSFORMS": [
                {**PIPE, "name": "none", "categorical_name": "ordinal"},
                {**PIPE, "name": "safepower", "categorical_name": "ordinal_shuffled"},
            ],
            "OUTLIER_REMOVAL_STD": None,
        },
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="drop_date",
    description="005 + drop `date`: as a >30-unique string it is read as text and ordinal-encoded, so every future date is an unseen code; season is already in doy_sin/doy_cos.",
    based_on="005_no_outlier_clip",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
