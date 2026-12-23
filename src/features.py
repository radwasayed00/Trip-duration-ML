"""Fold-safe feature preparation for the team's NYC Taxi Trip Duration (2016).

Use the original *inputs_train.parquet* (38 columns), not X_train.npz,
with build_pipeline() and make_folds() in GridSearchCV.

Example:
    from features import load_development_data, make_folds, build_pipeline
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.model_selection import GridSearchCV
    data = load_development_data("NYC_Prepared_Data_300K.zip")
    folds = make_folds(data.inputs_train, data.y_train)
    pipe = build_pipeline(DecisionTreeRegressor(random_state=42))
    search = GridSearchCV(pipe, {"model__max_depth": [8, 15]},
                          cv=folds, scoring="neg_root_mean_squared_error",
                          return_train_score=True, n_jobs=1, error_score="raise")
    search.fit(data.inputs_train, data.y_train)
    may_predictions = search.best_estimator_.predict(data.inputs_val)

No June rows or labels are loaded by load_development_data().
Training features match Sections 9–12 of NYC_Trip_Data_Only_300K.ipynb.
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

NY = "America/New_York"
ORIGIN = pd.Timestamp("2016-01-01", tz=NY)
WEEK_SECONDS = 7 * 24 * 3600
N_ZONES = 266
HOURS_PER_WEEK = 168
SEED = 42
WEATHER = [
    "temp_c", "wind_kmh", "visibility_km", "precip_mm", "precip_3h_mm",
    "rain", "snow", "weather_gap",
]
NUMERIC_FEATURES = [
    "passenger_count", "haversine_km", "grid_km", "log_km",
    "bearing_sin", "bearing_cos", "hour_sin", "hour_cos",
    "weekday_sin", "weekday_cos", "is_weekend", "is_rush", "is_holiday",
    "jfk", "lga", "ewr", *WEATHER, "traffic_kmh", "traffic_eta_log",
]
CATEGORICAL_FEATURES = [
    "vendor_id", "pickup_borough", "dropoff_borough", "pickup_area", "dropoff_area",
]
FIELDS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
FORBIDDEN = {
    "id", "trip_id", "trip_duration", "log_duration", "actual_seconds",
    "predicted_seconds", "dropoff_datetime", "actual_speed", "current_trip_speed",
    "actual_duration", "fare", "tip",
}
DERIVED = {"traffic_kmh", "traffic_eta_log", "pickup_area", "dropoff_area"}
REQUIRED_INPUTS = (set(FIELDS) - DERIVED) | {
    "pickup_datetime", "pickup_zone", "weekday", "hour",
    "pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude",
}
# Fixed by design in the original notebook; not estimated from any outcomes.
ANCHORS = (
    ("Lower_Manhattan", -74.009, 40.711),
    ("Village", -73.998, 40.732),
    ("Midtown_West", -73.991, 40.757),
    ("Midtown_East", -73.972, 40.753),
    ("Upper_West", -73.980, 40.785),
    ("Upper_East", -73.955, 40.775),
    ("Harlem", -73.946, 40.811),
    ("Bronx", -73.890, 40.850),
    ("Brooklyn", -73.971, 40.680),
    ("LaGuardia", -73.874, 40.775),
    ("JFK", -73.778, 40.645),
    ("Newark", -74.174, 40.690),
)


def _dates(X: pd.DataFrame) -> pd.Series:
    if not isinstance(X, pd.DataFrame) or "pickup_datetime" not in X:
        raise TypeError("Provide the raw inputs DataFrame with pickup_datetime.")
    dates = pd.to_datetime(X["pickup_datetime"], errors="raise")
    if not isinstance(dates.dtype, pd.DatetimeTZDtype) or dates.isna().any():
        raise ValueError("pickup_datetime must be timezone-aware and nonmissing.")
    return dates.dt.tz_convert(NY)


def _seconds(X: pd.DataFrame) -> np.ndarray:
    dates = _dates(X)
    seconds = (dates - ORIGIN).dt.total_seconds().to_numpy(dtype=np.float64)
    if not np.isfinite(seconds).all() or (seconds < 0).any():
        raise ValueError("Pickups must be at or after 2016-01-01.")
    if not np.equal(seconds, np.floor(seconds)).all():
        raise ValueError("Expected whole-second pickup timestamps.")
    return seconds.astype(np.int64)


def _target(y, X: pd.DataFrame) -> np.ndarray:
    if y is None:
        raise ValueError("Fitting requires training durations in seconds.")
    if isinstance(y, (pd.Series, pd.DataFrame)) and not y.index.equals(X.index):
        raise ValueError("X and y pandas indices are not aligned.")
    result = np.asarray(y, dtype=np.float64)
    if result.ndim != 1 or len(result) != len(X):
        raise ValueError("y must be a 1D duration array aligned with X.")
    if not np.isfinite(result).all() or (result <= 0).any():
        raise ValueError("Durations must be finite and strictly positive.")
    if not np.equal(result, np.floor(result)).all():
        raise ValueError("Expected whole-second target durations.")
    return result


def _traffic_keys(X: pd.DataFrame) -> np.ndarray:
    dates = _dates(X)
    z = X["pickup_zone"].to_numpy(dtype=np.float64)
    weekday = X["weekday"].to_numpy(dtype=np.float64)
    hour = X["hour"].to_numpy(dtype=np.float64)
    for v, maximum, name in ((z, N_ZONES, "pickup_zone"),
                             (weekday, 7, "weekday"), (hour, 24, "hour")):
        if (not np.isfinite(v).all() or (v < 0).any()
                or (v >= maximum).any() or not np.equal(v, np.floor(v)).all()):
            raise ValueError(f"Invalid {name}.")
    if not np.array_equal(weekday, dates.dt.dayofweek.to_numpy()):
        raise ValueError("weekday differs from the local pickup timestamp.")
    if not np.array_equal(hour, dates.dt.hour.to_numpy()):
        raise ValueError("hour differs from the local pickup timestamp.")
    return (z * HOURS_PER_WEEK + weekday * 24 + hour).astype(np.int64)


def _check_inputs(X: pd.DataFrame) -> None:
    if not isinstance(X, pd.DataFrame) or len(X) == 0 or not X.columns.is_unique:
        raise ValueError("Expected a nonempty raw inputs DataFrame with unique columns.")
    illegal = (FORBIDDEN | DERIVED).intersection(X.columns)
    if illegal:
        raise ValueError(f"Remove forbidden or already-derived columns: {sorted(illegal)}")
    missing = REQUIRED_INPUTS.difference(X.columns)
    if missing:
        raise ValueError(f"Missing raw input columns: {sorted(missing)}")
    _seconds(X)
    _traffic_keys(X)
    km = X["haversine_km"].to_numpy(dtype=float)
    if not np.isfinite(km).all() or (km < 0).any():
        raise ValueError("haversine_km must be finite and nonnegative.")
    coords = ["pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude"]
    if not np.isfinite(X[coords].to_numpy(dtype=float)).all():
        raise ValueError("Coordinates must be finite.")


def make_folds(X: pd.DataFrame, y=None, gap_hours: int = 3):
    """Expanding chronological splits, with a strict pre-validation gap.

    If y is supplied, also prove all training rides end before validation.
    Rebuild these positions after taking a chronologically ordered subset.
    """
    if gap_hours < 3:
        raise ValueError("The project requires at least a three-hour gap.")
    dates = _dates(X)
    if not dates.is_monotonic_increasing:
        raise ValueError("Sort inputs chronologically and align y and IDs first.")
    if not (dates.dt.year.eq(2016) & dates.dt.month.isin([1, 2, 3, 4])).all():
        raise ValueError("Cross-validation accepts only January–April 2016.")
    durations = _target(y, X) if y is not None else None
    seconds = _seconds(X)
    result = []
    for month in (2, 3, 4):
        start = pd.Timestamp(year=2016, month=month, day=1, tz=NY)
        stop = start + pd.DateOffset(months=1)
        train = np.flatnonzero(dates < start - pd.Timedelta(hours=gap_hours))
        valid = np.flatnonzero((dates >= start) & (dates < stop))
        if not len(train) or not len(valid):
            raise ValueError(f"Empty training or validation fold for month {month}.")
        if seconds[train].max() + gap_hours * 3600 >= seconds[valid].min():
            raise ValueError("The chronological gap was violated.")
        if durations is not None and np.max(seconds[train] + durations[train]) >= seconds[valid].min():
            raise ValueError("A training ride ends at or after validation pickup.")
        result.append((train, valid))
    return result


def _areas(X: pd.DataFrame) -> pd.DataFrame:
    anchors = pd.DataFrame(ANCHORS, columns=["area", "longitude", "latitude"])
    out = pd.DataFrame(index=X.index)
    for side in ("pickup", "dropoff"):
        dx = (X[f"{side}_longitude"].to_numpy()[:, None]
              - anchors.longitude.to_numpy()) * 84.3
        dy = (X[f"{side}_latitude"].to_numpy()[:, None]
              - anchors.latitude.to_numpy()) * 111.2
        nearest = np.argmin(dx * dx + dy * dy, axis=1)
        out[f"{side}_area"] = pd.Categorical(
            anchors.area.to_numpy()[nearest], categories=anchors.area.tolist())
    return out


class FoldSafePreprocessor(TransformerMixin, BaseEstimator):
    """Sklearn-compatible transformer; every clone learns only its fit rows.

    Fit learns weekly and frozen traffic tables from completed training rides,
    imputation, scaling and observed categories. Transform never accepts y.
    Training timestamps receive weekly historical traffic; later timestamps
    receive frozen traffic only after every fitted ride has completed.
    """
    def __init__(self, *, dense=False, prior=12.0, weight=30.0):
        self.dense = dense
        self.prior = prior
        self.weight = weight

    def _fit_traffic(self, X, y):
        starts = _seconds(X)
        ends = starts + y.astype(np.int64)
        keys = _traffic_keys(X)
        speeds = 3600 * X.haversine_km.to_numpy(dtype=float) / y
        size = N_ZONES * HOURS_PER_WEEK

        def summary(include):
            counts = np.bincount(keys[include], minlength=size).reshape(N_ZONES, HOURS_PER_WEEK)
            total = np.bincount(keys[include], weights=speeds[include],
                                minlength=size).reshape(N_ZONES, HOURS_PER_WEEK)
            city = (total.sum(axis=0) + self.weight * self.prior) / (
                counts.sum(axis=0) + self.weight)
            return ((total + self.weight * city) / (counts + self.weight)
                    ).astype(np.float32).ravel()

        # Extra week, if any, only protects predictions during the last rides.
        self.last_pickup_ = int(starts.max())
        self.last_completion_ = int(ends.max())
        last_week = self.last_completion_ // WEEK_SECONDS
        self.weekly_ = np.stack([
            summary(ends < week * WEEK_SECONDS) for week in range(last_week + 1)
        ])
        self.frozen_ = summary(np.ones(len(X), dtype=bool))

    def _traffic(self, X):
        starts = _seconds(X)
        keys = _traffic_keys(X)
        speed = np.empty(len(X), dtype=np.float32)
        # Frozen history is available only after the final fit ride is completed.
        future = starts > self.last_completion_
        speed[future] = self.frozen_[keys[future]]
        historic = ~future
        speed[historic] = self.weekly_[starts[historic] // WEEK_SECONDS, keys[historic]]
        eta = np.log1p(3600 * X.haversine_km / np.maximum(speed, 1)).astype(np.float32)
        return pd.DataFrame({"traffic_kmh": speed, "traffic_eta_log": eta}, index=X.index)

    def raw_features(self, X):
        """Return the 31 pre-encoding fields; useful for auditing traffic."""
        check_is_fitted(self, ["weekly_", "frozen_", "last_completion_"])
        _check_inputs(X)
        out = X.copy()
        traffic = self._traffic(X)
        areas = _areas(X)
        for col in traffic:
            out[col] = traffic[col]
        for col in areas:
            out[col] = areas[col]
        return out[FIELDS]

    def fit(self, X, y=None):
        _check_inputs(X)
        dates = _dates(X)
        if not (dates.dt.year.eq(2016) & dates.dt.month.isin([1, 2, 3, 4])).all():
            raise ValueError("Fit only on January–April 2016, never May or June.")
        if not (np.isfinite(self.prior) and np.isfinite(self.weight)
                and self.prior > 0 and self.weight > 0):
            raise ValueError("prior and weight must be finite and positive.")
        y = _target(y, X)
        self._fit_traffic(X, y)
        frame = self.raw_features(X)
        numeric = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ])
        categories = OneHotEncoder(handle_unknown="ignore", sparse_output=True,
                                   dtype=np.float32)
        self.preprocessor_ = ColumnTransformer([
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categories, CATEGORICAL_FEATURES),
        ], remainder="drop", sparse_threshold=1.0, verbose_feature_names_out=False)
        self.preprocessor_.fit(frame)
        self.feature_names_out_ = self.preprocessor_.get_feature_names_out()
        self.train_rows_ = len(X)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, ["preprocessor_", "feature_names_out_"])
        matrix = sparse.csr_matrix(
            self.preprocessor_.transform(self.raw_features(X)), dtype=np.float32)
        if matrix.shape[1] != len(self.feature_names_out_):
            raise RuntimeError("Unexpected output feature count.")
        if not np.isfinite(matrix.data).all():
            raise ValueError("Non-finite value in processed features.")
        return matrix.toarray() if self.dense else matrix

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_out_")
        return self.feature_names_out_.copy()


def build_pipeline(model, *, dense=False):
    """Pass raw inputs to this Pipeline; use model__parameter in GridSearchCV."""
    return Pipeline([
        ("features", FoldSafePreprocessor(dense=dense)),
        ("model", model),
    ])


@dataclass
class DevelopmentData:
    inputs_train: pd.DataFrame
    y_train: np.ndarray
    train_ids: np.ndarray
    inputs_val: pd.DataFrame
    y_val: np.ndarray
    val_ids: np.ndarray
    feature_names: list[str]


def load_development_data(path: str | Path = "NYC_Prepared_Data_300K.zip") -> DevelopmentData:
    """Load only the original January–April and May development splits."""
    with zipfile.ZipFile(path) as z:
        def read(name):
            return pd.read_parquet(io.BytesIO(z.read(name)))

        inputs_train, inputs_val = read("inputs_train.parquet"), read("inputs_val.parquet")
        train, val = read("y_train.parquet"), read("y_val.parquet")
        feature_names = json.loads(z.read("feature_names.json"))

    for X, frame, expected, months in (
        (inputs_train, train, 200_000, [1, 2, 3, 4]),
        (inputs_val, val, 50_000, [5]),
    ):
        _check_inputs(X)
        dates = _dates(X)
        if X.shape != (expected, 38) or len(frame) != expected:
            raise ValueError("Unexpected rows or raw input shape; use the shared archive.")
        if not dates.is_monotonic_increasing or not (
            dates.dt.year.eq(2016) & dates.dt.month.isin(months)
        ).all():
            raise ValueError("Unexpected split dates or unsorted rows.")
        if frame.id.isna().any() or not frame.id.is_unique:
            raise ValueError("Missing or duplicate trip IDs.")
        if not frame.trip_duration.between(60, 10800).all():
            raise ValueError("Target outside the shared prepared sample's duration range.")
    train_ids, val_ids = train.id.to_numpy(), val.id.to_numpy()
    if set(train_ids).intersection(val_ids):
        raise ValueError("Training and May trip IDs overlap.")
    if len(feature_names) != 64 or len(set(feature_names)) != 64:
        raise ValueError("Expected 64 unique final feature names.")
    y_train = train.trip_duration.to_numpy()
    y_val = val.trip_duration.to_numpy()
    if np.max(_seconds(inputs_train) + y_train) >= _seconds(inputs_val).min():
        raise ValueError("A training ride ends at or after the first May pickup.")
    make_folds(inputs_train, y_train)
    return DevelopmentData(inputs_train, y_train, train_ids,
                           inputs_val, y_val, val_ids, feature_names)
