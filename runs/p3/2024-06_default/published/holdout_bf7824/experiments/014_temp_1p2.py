"""Experiment template."""
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

pipeline = Pipeline([
    ("model", get_model(
        "tabpfn-regressor",
        softmax_temperature=1.2,
        inference_config={
            "OUTLIER_REMOVAL_STD": None,
            "REGRESSION_TARGET_SIGN_FLIP": False,
            "REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"],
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
    experiment_name="temp_1p2",
    description="011 + softmax_temperature=1.2: smoke-day predictive distributions are too narrow; softer logits raise the mean in the right tail.",
    based_on="011_noflip_target_safepower",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
