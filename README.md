# Freight rate prediction

This project predicts the posted USD rate for a truck load. It uses 48,000 labeled loads from January through October 2025 and produces rates for 12,000 November and December loads, plus a daily December forecast for one fixed lane.

## Run

The pipeline was run with Python 3.14.7 on Linux. Run these commands from the repository root.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
.venv/bin/python -m src.run_all
```

The pipeline runs on CPU. It prints the holdout metrics and all 31 December predictions, runs the scorer and builds the PDF. Reruns replace the generated outputs. You can also run the scorer directly on the saved files.

```bash
.venv/bin/python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Validation and model

I trained on January through August (38,477 loads) and held out September and October (9,523). This approximates the timing of the later, unlabeled validation file. Medians, category levels and the coordinate lookup came from the fitting rows. The baseline is the fitting-set median rate per mile by equipment multiplied by distance.

| Model | MAE (USD) | MAPE | RMSE (USD) |
| --- | ---: | ---: | ---: |
| Equipment median per mile | 229.10 | 10.49% | 670.66 |
| LightGBM, USD with market signals | 120.36 | 5.21% | 637.96 |
| **LightGBM, USD without market signals** | **119.65** | **5.25%** | **636.27** |
| LightGBM, USD per mile with market signals | 120.02 | 5.09% | 636.94 |
| LightGBM, USD per mile without market signals | 120.25 | 5.15% | 637.15 |

The LightGBM comparisons use an absolute-error objective and retain all labeled rates, including the high-rate tail. Candidate inputs include mileage, equipment, weight, directional lane, origin and destination categories and coordinates, weekday, month, annual sine and cosine, and holiday flags. The market variants add market index, quote signal and a market-index missing indicator. I treated missing and nonpositive weights as invalid, imputed with equipment medians and kept a flag.

The direct-dollar model without market signals had the lowest MAE, a 47.8% improvement over the baseline. Market signals changed MAE by less than $1 in either target comparison, and the per-mile model with signals had the lowest MAPE. I refit the MAE winner on all 48,000 labeled loads and used it for both outputs. The holdout was used for model selection. Spotter computes the future validation score.

## December forecast

The chart varies only the date for a Lexington to Fort Wayne Dry Van load at 360 miles and 32,000 lb. The file omits market signals and coordinates. The selected model uses no market signals, and the pipeline fills coordinates from the training city lookup. Rates range from $796.77 to $831.99, with a largest day-to-day move of $11.37. The holiday signal comes from earlier federal holidays because the fitting period ends in October.

## Files

| Path | Purpose |
| --- | --- |
| `data/` | Labeled data, future loads, submission template and completed December inputs |
| `src/eda.py`, `src/features.py` | Profiles, plots and fit-only feature preparation |
| `src/train.py`, `src/run_all.py` | Baseline, model comparison, final refit and predictions |
| `validation_predictions.csv` | Rates aligned to the original template IDs and row order |
| `score.py`, `scorer_results/candidate_december.png` | Provided scorer and its fixed-lane chart |
| `reports/report.pdf`, `src/report.py` | Assessment report and its source |
| `reports/metrics.json`, `reports/figures/` | Holdout results, data profile and exploratory plots |
