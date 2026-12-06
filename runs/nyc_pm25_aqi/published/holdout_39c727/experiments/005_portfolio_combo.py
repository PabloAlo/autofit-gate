"""Experiment template."""
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

pipeline = Pipeline([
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
            "REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"],
        },
        categorical_features=["dow"],
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="aqi_mae",
    custom_metric_path="<repo>/runs/nyc_pm25_aqi/sessions/39c727/work/custom_metric.py",
    experiment_name="portfolio_combo",
    description="Portfolio: combination of the probes that beat the baseline (portfolio_preprocess + portfolio_target_safepower + portfolio_autocat).",
    based_on="baseline",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
