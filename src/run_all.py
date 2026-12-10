"""Run EDA, compare models, refit, score the output files, and build the report."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .eda import profile, save_figures
from .report import build_report
from .train import FittedModel, evaluate, fit_model


ROOT = Path(__file__).resolve().parents[1]


def predict_validation(
    model: FittedModel, validation: pd.DataFrame, template: pd.DataFrame
) -> pd.DataFrame:
    rates = pd.Series(model.predict(validation), index=validation["load_id"])
    keys = template["load_id"]
    if not rates.index.is_unique or not keys.is_unique or set(rates.index) != set(keys):
        raise ValueError("Validation loads and prediction template must have the same unique IDs.")
    return template.assign(predicted_rate=keys.map(rates))


def december_summary(december: pd.DataFrame) -> dict:
    ordered = december.sort_values("date").set_index("date")["predicted_rate"]
    weekday = ordered.index.dayofweek < 5
    changes = ordered.diff().abs()
    return {
        "min_rate": float(ordered.min()),
        "min_date": ordered.idxmin().strftime("%Y-%m-%d"),
        "max_rate": float(ordered.max()),
        "max_date": ordered.idxmax().strftime("%Y-%m-%d"),
        "largest_daily_change": float(changes.max()),
        "weekday_mean": float(ordered[weekday].mean()),
        "weekend_mean": float(ordered[~weekday].mean()),
        "christmas_rate": float(ordered.loc["2025-12-25"]),
        "previous_thursday_rate": float(ordered.loc["2025-12-18"]),
    }


def main() -> None:
    data = ROOT / "data"
    reports = ROOT / "reports"
    labeled = pd.read_csv(data / "train_test.csv", parse_dates=["date"])
    validation = pd.read_csv(data / "validation.csv", parse_dates=["date"])
    template = pd.read_csv(data / "validation_predictions_template.csv")
    chart_inputs = pd.read_csv(data / "december_chart_inputs.csv", parse_dates=["date"])

    if not np.isfinite(labeled["posted_rate"]).all() or labeled["posted_rate"].le(0).any():
        raise ValueError("Posted rates must be finite and positive.")
    if not np.isfinite(labeled["distance"]).all() or labeled["distance"].le(0).any():
        raise ValueError("Labeled distances must be finite and positive.")

    save_figures(labeled, validation, reports / "figures")
    results, validation_spec, december_spec = evaluate(labeled)
    print(pd.DataFrame(results["scores"]).to_string(index=False, float_format="{:.4f}".format))

    validation_model = fit_model(labeled, validation_spec)
    december_model = (
        validation_model if validation_spec == december_spec else fit_model(labeled, december_spec)
    )
    predictions = predict_validation(validation_model, validation, template)
    december = chart_inputs.assign(predicted_rate=december_model.predict(chart_inputs))
    predictions.to_csv(ROOT / "validation_predictions.csv", index=False, float_format="%.2f")
    december["predicted_rate"] = december["predicted_rate"].round(2)
    december.to_csv(data / "december_chart_inputs.csv", index=False, date_format="%Y-%m-%d",
                    float_format="%.2f")
    print("\nDecember prices (USD)")
    print(december[["date", "predicted_rate"]].to_string(index=False, float_format="{:.2f}".format),
          flush=True)

    subprocess.run([
        sys.executable, "score.py", "--predictions", "validation_predictions.csv",
        "--december-predictions", "data/december_chart_inputs.csv",
    ], cwd=ROOT, check=True)

    results["data"] = profile(labeled, validation)
    results["december"] = december_summary(december)
    (reports / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    build_report(results, reports, ROOT / "scorer_results" / "candidate_december.png")


if __name__ == "__main__":
    main()
