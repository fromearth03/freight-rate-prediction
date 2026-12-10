"""Render the three-page assessment report from pipeline results and figures."""

from pathlib import Path
from textwrap import fill

from matplotlib import rc_context
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.image import imread
from matplotlib.lines import Line2D


INK = "#162E37"
TEAL = "#066A73"
MUTED = "#4A626B"
LEFT = 0.095
RIGHT = 0.905


def page(title: str, number: int) -> Figure:
    figure = Figure(figsize=(8.5, 11), facecolor="white")
    figure.text(LEFT, 0.953, "SPOTTER  /  ML ENGINEER ASSESSMENT",
                color=TEAL, fontsize=9, fontweight="bold")
    figure.text(LEFT, 0.921, title, color=INK, fontsize=25, fontweight="bold", va="top")
    figure.add_artist(Line2D([LEFT, RIGHT], [0.068, 0.068], color="#CDDBDF", linewidth=0.8))
    figure.text(LEFT, 0.047, "Ali Akbar", color=MUTED, fontsize=9)
    figure.text(RIGHT, 0.047, f"{number} / 3", ha="right", color=MUTED, fontsize=9)
    return figure


def heading(figure: Figure, y: float, title: str) -> None:
    figure.text(LEFT, y, title, color=TEAL, fontsize=13, fontweight="bold", va="top")


def paragraph(figure: Figure, y: float, text: str) -> None:
    figure.text(LEFT, y, fill(text, width=88), color=INK, fontsize=10.5,
                linespacing=1.43, va="top", parse_math=False)


def picture(figure: Figure, path: Path, left: float, bottom: float, width: float, height: float) -> None:
    axis = figure.add_axes([left, bottom, width, height])
    axis.imshow(imread(path))
    axis.set_axis_off()


def table(figure: Figure, y: float, headers: list[str], rows: list[list[str]],
          widths: list[float], selected: str | None = None) -> None:
    height = 0.033 * (len(rows) + 1)
    axis = figure.add_axes([LEFT, y - height, RIGHT - LEFT, height])
    axis.set_axis_off()
    cells = axis.table(cellText=rows, colLabels=headers, colWidths=widths,
                       cellLoc="right", colLoc="right", bbox=[0, 0, 1, 1])
    cells.auto_set_font_size(False)
    cells.set_fontsize(10)
    for (row, column), cell in cells.get_celld().items():
        cell.set_linewidth(0)
        cell.PAD = 0.07
        style = cell.get_text()
        style.set_parse_math(False)
        style.set_color(INK)
        if column == 0:
            style.set_ha("left")
            cell.PAD = 0.028
        if row == 0:
            cell.set_facecolor(TEAL)
            style.set_color("white")
            style.set_weight("bold")
        elif rows[row - 1][0] == selected:
            cell.set_facecolor("#D8ECEE")
            style.set_weight("bold")
        else:
            cell.set_facecolor("#F0F5F6" if row % 2 else "white")


def data_page(results: dict, figures: Path) -> Figure:
    figure = page("Predicting posted freight rates", 1)
    data = results["data"]
    baseline, *models = results["scores"]
    chosen = next(score for score in models if score["model"] == results["validation_model"])
    improvement = 100 * (1 - chosen["mae"] / baseline["mae"])

    heading(figure, 0.852, "Summary")
    paragraph(figure, 0.824,
              f"I fit a LightGBM model to {data['labeled_rows']:,} labeled loads from 2025. "
              f"On the September-October holdout, mean absolute error fell from "
              f"${baseline['mae']:.2f} for the mileage baseline to ${chosen['mae']:.2f}, "
              f"a {improvement:.1f}% reduction. I then refit on January-October and predicted "
              f"all {data['validation_rows']:,} November-December loads.")

    heading(figure, 0.722, "What I found in the data")
    paragraph(figure, 0.694,
              f"Distance had a {data['distance_correlation']:.2f} correlation with posted rate. "
              f"The median rate was ${data['median_rate']:,.0f}. Median rate per mile rose "
              f"from ${data['january_median_per_mile']:.2f} in January to "
              f"${data['june_median_per_mile']:.2f} in June, then reached "
              f"${data['october_median_per_mile']:.2f} in October. "
              f"The sample covers {data['cities']} cities and {data['lanes']:,} directional lanes.")
    picture(figure, figures / "rate_vs_distance.png", LEFT, 0.417, 0.399, 0.197)
    picture(figure, figures / "monthly_rate_per_mile.png", 0.506, 0.417, 0.399, 0.197)

    heading(figure, 0.407, "What I cleaned")
    labels = {
        "missing_weight": "Missing weight",
        "nonpositive_weight": "Weight at or below zero",
        "missing_market_index": "Missing market index",
    }
    rows = [[label, f"{data['labeled_quality'][key]:,}", f"{data['validation_quality'][key]:,}"]
            for key, label in labels.items()]
    table(figure, 0.376, ["Input issue", "Jan-Oct", "Nov-Dec"], rows, [0.54, 0.23, 0.23])
    paragraph(figure, 0.221,
              "I imputed invalid weights with the fitting-set median for each equipment type and "
              "used the overall fitting median for unfamiliar equipment. I imputed missing market "
              "index with its fitting-set median. Both imputations have an indicator.")
    paragraph(figure, 0.138,
              f"The 99th percentile was ${data['p99_rate']:,.0f}. "
              f"{data['rates_over_10000']} loads exceeded $10,000, and the maximum was "
              f"${data['max_rate']:,.0f}. I kept these rows and used absolute-error training "
              "to limit their influence.")
    return figure


def modeling_page(results: dict) -> Figure:
    figure = page("Training and evaluation", 2)
    heading(figure, 0.852, "A chronological split")
    paragraph(figure, 0.823,
              f"I fit on Jan 1-Aug 31 ({results['train_rows']:,} loads) and evaluated on "
              f"Sep 1-Oct 31 ({results['holdout_rows']:,}). The November-December file is later "
              "and unlabeled. This split reflects that ordering. I learned imputation values, "
              "category levels, city coordinates and baseline medians from the fitting rows.")

    heading(figure, 0.724, "Baseline and model")
    paragraph(figure, 0.695,
              "The baseline multiplies mileage by the median posted rate per mile for the "
              "equipment type. I used LightGBM to capture nonlinear distance and weight effects "
              "and interactions with equipment, geography and the calendar. I compared absolute-error "
              "models trained in USD and USD per mile, and converted all predictions to USD.")
    paragraph(figure, 0.599,
              "The inputs were mileage, equipment, weight and its indicator, origin and destination "
              "cities and coordinates, directional lane, weekday, month, annual sine and cosine, "
              "and holiday flags. The market variants added market index, its missing-value flag "
              "and quote signal. Load IDs were used to align outputs.")

    heading(figure, 0.496, "September-October holdout")
    selected = results["validation_model"]
    rows = [[score["model"].removeprefix("LightGBM "), f"{score['mae']:,.2f}",
             f"{score['mape']:.2f}%", f"{score['rmse']:,.2f}"] for score in results["scores"]]
    table(figure, 0.463, ["Training target and inputs", "MAE (USD)", "MAPE", "RMSE (USD)"],
          rows, [0.53, 0.16, 0.14, 0.17], selected.removeprefix("LightGBM "))
    target, market = selected.removeprefix("LightGBM ").split(", ")
    paragraph(figure, 0.242,
              f"I used holdout MAE to choose the model trained in {target} {market} signals "
              "for the 12,000 loads. MAE measures the average dollar error, MAPE the average "
              "absolute percentage of the actual rate, and RMSE gives more weight to large misses.")
    raw, raw_reduced, mileage, mileage_reduced = results["scores"][1:]
    paragraph(figure, 0.166,
              f"Adding both market signals changed MAE by "
              f"{raw['mae'] - raw_reduced['mae']:+.2f} USD for the USD target and "
              f"{mileage['mae'] - mileage_reduced['mae']:+.2f} USD for the USD-per-mile target. "
              "I used this holdout to choose the model, so its scores may be optimistic.")
    return figure


def december_page(results: dict, chart: Path) -> Figure:
    figure = page("A fixed lane in December", 3)
    data = results["data"]
    stats = results["december"]
    selected = results["december_model"]
    score = next(score for score in results["scores"] if score["model"] == selected)
    target, market = selected.removeprefix("LightGBM ").split(", ")

    paragraph(figure, 0.845,
              "I held the lane, mileage, equipment and weight fixed and changed only the date. "
              f"I used the model trained in {target} {market} signals "
              f"(holdout MAE ${score['mae']:.2f}). The chart inputs omit market index "
              "and quote signal. I recovered the city coordinates from the Jan-Oct training data. "
              f"That data includes {data['chart_lane_rows']} Lexington to Fort Wayne loads.")
    picture(figure, chart, LEFT, 0.409, RIGHT - LEFT, 0.326)
    heading(figure, 0.383, "How I checked the curve")
    paragraph(figure, 0.353,
              f"Rates range from ${stats['min_rate']:.2f} to ${stats['max_rate']:.2f}. "
              f"The largest day-to-day change is ${stats['largest_daily_change']:.2f}. "
              f"The weekday average is ${stats['weekday_mean']:.2f} and the weekend average "
              f"is ${stats['weekend_mean']:.2f}. Thursday had a slightly higher "
              "historical median rate per mile than Sunday across all lanes.")
    paragraph(figure, 0.256,
              f"Christmas is ${stats['christmas_rate']:.2f}, compared with "
              f"${stats['previous_thursday_rate']:.2f} on the previous Thursday. The calendar "
              "includes a shared federal-holiday flag. January-October has examples of other "
              "holidays. Any Christmas effect is an extrapolation from that history.")
    heading(figure, 0.168, "What the evaluation leaves open")
    paragraph(figure, 0.139,
              f"The future file includes {data['unseen_cities']} new cities across "
              f"{data['validation_rows_with_unseen_city']:,} loads. The model can use their "
              "coordinates and other inputs. Spotter will compute November-December accuracy.")
    return figure


def build_report(results: dict, output: Path, chart: Path) -> None:
    metadata = {"Title": "Predicting posted freight rates", "Author": "Ali Akbar"}
    with rc_context({"pdf.fonttype": 42}), PdfPages(output / "report.pdf", metadata=metadata) as pdf:
        pdf.savefig(data_page(results, output / "figures"))
        pdf.savefig(modeling_page(results))
        pdf.savefig(december_page(results, chart))
