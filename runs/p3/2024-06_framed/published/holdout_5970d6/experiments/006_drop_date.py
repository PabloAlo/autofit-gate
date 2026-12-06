"""Experiment template (multi-table).

Extra tables are available via ExtraTablesTransformer. Subclass it
and override build_features() to engineer features from lookup tables:

    from autofit.core import ExtraTablesTransformer

    class MyFeatures(ExtraTablesTransformer):
        def build_features(self, X, extra_tables):
            table = extra_tables["geoscf"]
            agg = table.groupby("ID").size().rename("n_rows").reset_index()
            return X.merge(agg, on="ID", how="left").fillna(0)

    pipeline = Pipeline([
    ("drop_date", DropDate()),
        ("features", MyFeatures(extra_tables=extra_tables)),
        ("model", get_model("tabpfn-regressor")),
    ])

Extra tables are stored inside the transformer and survive clone() during
cross-validation and serialization for deployment.
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline


class DropDate(BaseEstimator, TransformerMixin):
    """Forecast days always come after the training days: date is not a feature."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=["date"], errors="ignore")


from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
geoscf = load_table("<repo>/runs/p3/2024-06_framed/sessions/5970d6/work/data/geoscf.csv")
extra_tables = {"geoscf": geoscf}

pipeline = Pipeline([
    ("drop_date", DropDate()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "PREPROCESS_TRANSFORMS": [
                {
                    "name": "none",
                    "categorical_name": "ordinal",
                    "append_original": False,
                    "differentiable": False,
                    "global_transformer_name": None,
                    "max_features_per_estimator": 2048,
                    "max_onehot_cardinality": None,
                    "random_sign_flip_numericals": True,
                },
                {
                    "name": "safepower",
                    "categorical_name": "ordinal_shuffled",
                    "append_original": False,
                    "differentiable": False,
                    "global_transformer_name": None,
                    "max_features_per_estimator": 2048,
                    "max_onehot_cardinality": None,
                    "random_sign_flip_numericals": True,
                },
            ],
        },
        categorical_features=["dow"],
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="drop_date",
    description="portfolio_combo minus the raw date column (user: forecast days come after all training days, so date is not a feature).",
    based_on="005_portfolio_combo",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
