"""Profile the supplied data and save four exploratory figures."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = ["#066A73", "#AD5D33", "#53578F"]
DARK = "#182E37"


def quality_counts(rows: pd.DataFrame) -> dict[str, int]:
    return {
        "missing_weight": int(rows["weight"].isna().sum()),
        "nonpositive_weight": int(rows["weight"].le(0).sum()),
        "missing_market_index": int(rows["market_index"].isna().sum()),
    }


def profile(labeled: pd.DataFrame, validation: pd.DataFrame) -> dict:
    per_mile = labeled["posted_rate"] / labeled["distance"]
    months = per_mile.groupby(labeled["date"].dt.month).median()
    weekdays = per_mile.groupby(labeled["date"].dt.dayofweek).median()
    cities = set(labeled["pickup"]) | set(labeled["delivery"])
    new_city = ~validation["pickup"].isin(cities) | ~validation["delivery"].isin(cities)
    new_cities = (set(validation["pickup"]) | set(validation["delivery"])) - cities
    return {
        "labeled_rows": len(labeled),
        "validation_rows": len(validation),
        "labeled_quality": quality_counts(labeled),
        "validation_quality": quality_counts(validation),
        "cities": len(cities),
        "lanes": len(labeled[["pickup", "delivery"]].drop_duplicates()),
        "unseen_cities": len(new_cities),
        "validation_rows_with_unseen_city": int(new_city.sum()),
        "distance_correlation": float(labeled["distance"].corr(labeled["posted_rate"])),
        "market_index_correlation": float(labeled["market_index"].corr(labeled["posted_rate"])),
        "quote_signal_correlation": float(labeled["quote_signal"].corr(labeled["posted_rate"])),
        "median_rate": float(labeled["posted_rate"].median()),
        "p99_rate": float(labeled["posted_rate"].quantile(0.99)),
        "max_rate": float(labeled["posted_rate"].max()),
        "rates_over_10000": int(labeled["posted_rate"].gt(10_000).sum()),
        "max_rate_per_mile": float(per_mile.max()),
        "january_median_per_mile": float(months.loc[1]),
        "june_median_per_mile": float(months.loc[6]),
        "october_median_per_mile": float(months.loc[10]),
        "sunday_median_per_mile": float(weekdays.loc[6]),
        "thursday_median_per_mile": float(weekdays.loc[3]),
        "chart_lane_rows": int(
            (labeled["pickup"].eq("Lexington") & labeled["delivery"].eq("Fort Wayne")).sum()
        ),
    }


def save_chart(fig: plt.Figure, ax: plt.Axes, title: str, path: Path) -> None:
    ax.set_title(title, loc="left", fontweight="bold", color=DARK, pad=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE8EA", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#97A8AD")
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def save_figures(labeled: pd.DataFrame, validation: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.9, 3.4), layout="constrained")
    ax.hist(labeled["posted_rate"], bins=np.arange(0, 26_001, 500), log=True, color=COLORS[0])
    ax.set_xlabel("Posted rate (USD)")
    ax.set_ylabel("Loads (log scale)")
    save_chart(fig, ax, "Posted rates have a long upper tail", output / "rate_distribution.png")

    fig, ax = plt.subplots(figsize=(6.9, 3.4), layout="constrained")
    per_mile = labeled["posted_rate"] / labeled["distance"]
    monthly = per_mile.groupby(labeled["date"].dt.month).agg(["mean", "median"])
    ax.axvspan(8.5, 10.4, color="#EAF1F2", label="Holdout months")
    ax.plot(monthly.index, monthly["median"], marker="o", color=COLORS[0], label="Median")
    ax.plot(monthly.index, monthly["mean"], linestyle="--", color=COLORS[1], label="Mean")
    ax.set_xticks(range(1, 11), "Jan Feb Mar Apr May Jun Jul Aug Sep Oct".split())
    ax.set(xlim=(0.8, 10.4), ylabel="Posted rate per mile (USD)")
    ax.legend(loc="lower right", frameon=False, ncols=3, fontsize=8)
    save_chart(fig, ax, "Rate per mile peaked in June", output / "monthly_rate_per_mile.png")

    fig, ax = plt.subplots(figsize=(6.9, 3.4), layout="constrained")
    for color, (equipment, rows) in zip(COLORS, labeled.groupby("equipment")):
        sample = rows.sample(n=min(1_500, len(rows)), random_state=42)
        ax.scatter(sample["distance"], sample["posted_rate"], s=4, alpha=0.28,
                   color=color, label=equipment, rasterized=True)
    ax.set(xlabel="Distance (miles)", ylabel="Posted rate (USD)", yscale="log")
    ax.legend(frameon=False, markerscale=2.5, fontsize=8)
    save_chart(fig, ax, "Longer trips usually cost more", output / "rate_vs_distance.png")

    fig, ax = plt.subplots(figsize=(6.9, 3.4), layout="constrained")
    positions = np.arange(3)
    for offset, color, label, rows in (
        (-0.18, COLORS[0], "Jan-Oct labeled loads", labeled),
        (0.18, COLORS[1], "Nov-Dec validation loads", validation),
    ):
        percentages = np.array(list(quality_counts(rows).values())) / len(rows) * 100
        bars = ax.bar(positions + offset, percentages, width=0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
    ax.set_xticks(positions, ["Missing weight", "Weight at or below zero", "Missing market index"])
    ax.set_ylabel("Share of loads (%)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
    ax.legend(frameon=False, fontsize=8)
    save_chart(fig, ax, "Input gaps are more frequent in validation", output / "data_quality.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    train = pd.read_csv(args.data_dir / "train_test.csv", parse_dates=["date"])
    future = pd.read_csv(args.data_dir / "validation.csv", parse_dates=["date"])
    save_figures(train, future, args.output)
