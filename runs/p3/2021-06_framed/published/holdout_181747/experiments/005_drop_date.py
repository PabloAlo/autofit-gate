import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
geoscf = load_table("<repo>/runs/p3/2021-06_framed/sessions/181747/work/data/geoscf.csv")
extra_tables = {"geoscf": geoscf}


class DropDate(BaseEstimator, TransformerMixin):
    """Forecast days all come after the training days: date is not a feature."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=["date"], errors="ignore")


pipeline = Pipeline([
    ("drop_date", DropDate()),
    ("model", get_model("tabpfn-regressor")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="drop_date",
    description="Drop the date column (user: forecast days come after all training days, date is not a feature).",
    based_on="baseline",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
