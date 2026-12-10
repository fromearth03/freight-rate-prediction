"""Build model inputs using statistics learned from the fitting rows."""

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USThanksgivingDay, USFederalHolidayCalendar


CATEGORIES = ["pickup", "delivery", "equipment", "lane"]
COORDINATES = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


class LoadFeatures:
    def __init__(self, train: pd.DataFrame, use_market: bool):
        self.use_market = use_market
        valid_weight = train["weight"].where(train["weight"].gt(0))
        self.weight_medians = valid_weight.groupby(train["equipment"]).median()
        self.weight_median = valid_weight.median()
        if use_market:
            self.market_median = train["market_index"].median()

        cities = pd.concat([
            train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1),
            train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1),
        ])
        self.coordinates = cities.groupby("city")[["lat", "lon"]].median()
        self.categories = {
            name: pd.CategoricalDtype(sorted(values.dropna().unique()))
            for name, values in self.category_values(train).items()
        }

    @staticmethod
    def category_values(frame: pd.DataFrame) -> dict[str, pd.Series]:
        return {
            "pickup": frame["pickup"],
            "delivery": frame["delivery"],
            "equipment": frame["equipment"],
            "lane": frame["pickup"] + " to " + frame["delivery"],
        }

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        features = frame[["distance"]].copy()
        for name, values in self.category_values(frame).items():
            features[name] = values.astype(self.categories[name])

        weight = frame["weight"].where(frame["weight"].gt(0))
        features["invalid_weight"] = weight.isna().astype("int8")
        features["weight"] = (
            weight.fillna(frame["equipment"].map(self.weight_medians))
            .fillna(self.weight_median)
        )

        for column in COORDINATES:
            city, axis = column.split("_")
            fallback = frame[city].map(self.coordinates[axis])
            features[column] = frame[column].fillna(fallback) if column in frame else fallback

        dates = frame["date"]
        features["weekday"] = dates.dt.dayofweek
        features["month"] = dates.dt.month
        year_length = np.where(dates.dt.is_leap_year, 366, 365)
        angle = 2 * np.pi * (dates.dt.dayofyear - 1) / year_length
        features["year_sin"] = np.sin(angle)
        features["year_cos"] = np.cos(angle)

        start, end = dates.min(), dates.max()
        federal = USFederalHolidayCalendar().holidays(start, end)
        thanksgiving = USThanksgivingDay.dates(start, end)
        new_year = (dates.dt.month == 1) & (dates.dt.day == 1)
        christmas = (dates.dt.month == 12) & (dates.dt.day == 25)
        features["thanksgiving"] = dates.isin(thanksgiving).astype("int8")
        features["christmas"] = christmas.astype("int8")
        features["new_year"] = new_year.astype("int8")
        features["federal_holiday"] = (dates.isin(federal) | new_year | christmas).astype("int8")

        if self.use_market:
            market = frame["market_index"]
            features["market_index_missing"] = market.isna().astype("int8")
            features["market_index"] = market.fillna(self.market_median)
            features["quote_signal"] = frame["quote_signal"]
        return features
