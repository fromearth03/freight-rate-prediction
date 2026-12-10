"""Compare a mileage baseline and four LightGBM specifications."""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import CATEGORIES, LoadFeatures


HOLDOUT_START = pd.Timestamp("2025-09-01")


@dataclass(frozen=True)
class ModelSpec:
    target: str
    use_market: bool

    @property
    def label(self) -> str:
        market = "with market" if self.use_market else "without market"
        return f"LightGBM {self.target}, {market}"


@dataclass
class FittedModel:
    spec: ModelSpec
    features: LoadFeatures
    model: lgb.Booster

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        predictions = self.model.predict(self.features.transform(rows), num_threads=2)
        if self.spec.target == "USD per mile":
            predictions = predictions * rows["distance"].to_numpy()
        return predictions


def fit_model(rows: pd.DataFrame, spec: ModelSpec) -> FittedModel:
    features = LoadFeatures(rows, spec.use_market)
    target = rows["posted_rate"]
    if spec.target == "USD per mile":
        target = target / rows["distance"]

    dataset = lgb.Dataset(features.transform(rows), label=target, categorical_feature=CATEGORIES)
    # Absolute error limits the influence of the high-rate tail.
    model = lgb.train({
        "objective": "regression_l1",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 45,
        "lambda_l2": 3.0,
        "seed": 42,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": 2,
        "verbosity": -1,
    }, dataset, num_boost_round=450)
    return FittedModel(spec, features, model)


def mileage_baseline(train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    per_mile = train["posted_rate"] / train["distance"]
    medians = per_mile.groupby(train["equipment"]).median()
    return (rows["equipment"].map(medians).fillna(per_mile.median()) * rows["distance"]).to_numpy()


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = actual - predicted
    absolute_error = np.abs(error)
    return {
        "mae": float(absolute_error.mean()),
        "mape": float(100 * (absolute_error / actual).mean()),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
    }


def evaluate(labeled: pd.DataFrame) -> tuple[dict, ModelSpec, ModelSpec]:
    train = labeled.loc[labeled["date"] < HOLDOUT_START]
    holdout = labeled.loc[labeled["date"] >= HOLDOUT_START]
    actual = holdout["posted_rate"].to_numpy()
    scores = [{
        "model": "Equipment median per mile",
        **metrics(actual, mileage_baseline(train, holdout)),
    }]
    specs = [ModelSpec(target, use_market) for target in ("USD", "USD per mile")
             for use_market in (True, False)]
    for spec in specs:
        prediction = fit_model(train, spec).predict(holdout)
        scores.append({"model": spec.label, **metrics(actual, prediction)})

    mae_by_model = {score["model"]: score["mae"] for score in scores}
    validation = min(specs, key=lambda spec: mae_by_model[spec.label])
    december = min(
        (spec for spec in specs if not spec.use_market), key=lambda spec: mae_by_model[spec.label]
    )
    results = {
        "train_rows": len(train),
        "holdout_rows": len(holdout),
        "scores": scores,
        "validation_model": validation.label,
        "december_model": december.label,
    }
    return results, validation, december
