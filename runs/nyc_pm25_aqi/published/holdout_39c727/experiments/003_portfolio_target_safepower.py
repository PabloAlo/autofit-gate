"""Experiment template."""
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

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
    metric="aqi_mae",
    custom_metric_path="<repo>/runs/nyc_pm25_aqi/sessions/39c727/work/custom_metric.py",
    experiment_name="portfolio_target_safepower",
    description="Portfolio: power-transform the target (safepower), keeping all default preprocessing pipelines.",
    based_on="baseline",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
