import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

geoscf = load_table("<repo>/runs/p3/2023-06_framed/sessions/3e2cec/work/data/geoscf.csv")
extra_tables = {"geoscf": geoscf}


class DropDate(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=["date"], errors="ignore")


pipeline = Pipeline([
    ("drop_date", DropDate()),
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
    experiment_name="drop_date",
    description="Drop the raw date column (future days lie outside the training date range, so date cannot generalize; user instruction). On top of safepower target.",
    based_on="003_portfolio_target_safepower",
    single_fold=False,
    timeout=1800,
)
