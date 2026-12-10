import json
from math import exp, isfinite, log1p
from pathlib import Path


PARAMETERS = Path(__file__).resolve().parents[1] / "models" / "parameters.json"


def load_parameters():
    if PARAMETERS.is_file():
        return json.loads(PARAMETERS.read_text(encoding="utf-8"))
    return {}


def predict_probability(model, values):
    """Apply the saved R preprocessing and glmnet coefficients to raw inputs."""
    linear = model["intercept"]
    for feature, fill, mean, sd, coefficient in zip(
        model["features"], model["impute"], model["mean"], model["sd"],
        model["coefficients"], strict=True,
    ):
        value = values.get(feature.removeprefix("log_"))
        if value is None:
            value = fill
        elif feature.startswith("log_"):
            value = log1p(value)
        if not isfinite(value):
            raise ValueError(f"Nonfinite value for {feature}")
        linear += coefficient * (value - mean) / sd
    if linear >= 0:
        return 1 / (1 + exp(-linear))
    odds = exp(linear)
    return odds / (1 + odds)
