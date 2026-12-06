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
        ("features", MyFeatures(extra_tables=extra_tables)),
        ("model", get_model("tabpfn-regressor")),
    ])

Extra tables are stored inside the transformer and survive clone() during
cross-validation and serialization for deployment.
"""
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
geoscf = load_table("<repo>/runs/p3/2024-06_framed/sessions/5970d6/work/data/geoscf.csv")
extra_tables = {"geoscf": geoscf}

pipeline = Pipeline([
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"]},
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="portfolio_target_safepower",
    description="Portfolio: power-transform the target (safepower), keeping all default preprocessing pipelines.",
    based_on="baseline",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
