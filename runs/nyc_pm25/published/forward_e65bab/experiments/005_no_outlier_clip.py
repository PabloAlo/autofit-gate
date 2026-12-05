"""Experiment: no feature outlier clipping (smoke-day extremes are real signal)."""
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": True}

pipeline = Pipeline([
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
    experiment_name="no_outlier_clip",
    description="002 + OUTLIER_REMOVAL_STD=None: the 2023 wildfire-smoke lags (pm_lag1 up to 202, upstate up to 129) are ~45 SD above the mean and get clipped at 12 SD; they are real signal.",
    based_on="002_portfolio_preprocess",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
