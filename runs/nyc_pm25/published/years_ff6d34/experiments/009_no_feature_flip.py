"""Experiment: combo + no outlier clipping."""
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": False}

pipeline = Pipeline([
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "PREPROCESS_TRANSFORMS": [
                {**PIPE, "name": "none", "categorical_name": "ordinal"},
                {**PIPE, "name": "safepower", "categorical_name": "ordinal_shuffled"},
            ],
            "REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"],
            "OUTLIER_REMOVAL_STD": None,
            "REGRESSION_TARGET_SIGN_FLIP": False,
        },
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="no_feature_flip",
    description="no_target_flip + random_sign_flip_numericals=False on both pipelines: the skewed PM lags carry the signal; flips show them mirrored.",
    based_on="008_no_target_flip",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
