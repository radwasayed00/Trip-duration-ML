"""Turns what the user picks into the 64 model features, then predicts the trip duration.

The steps are the same as the team's notebook 00 and features.py. The fitted numbers
(medians, scaling, traffic table) are loaded from assets/, so nothing is trained here.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import sparse
from pandas.tseries.holiday import USFederalHolidayCalendar

if tuple(int(v) for v in xgb.__version__.split(".")[:2]) < (3, 1):
    # Older versions open the model file without an error but give wrong predictions.
    raise ImportError(f"xgboost {xgb.__version__} is too old for this model. Run: pip install -U 'xgboost>=3.1'")

ASSETS = Path(__file__).parent / "assets"
NY = "America/New_York"
ORIGIN = pd.Timestamp("2016-01-01", tz=NY)
FIRST, LAST = ORIGIN, pd.Timestamp("2016-07-01", tz=NY)
WEEK_SECONDS = 7 * 24 * 3600
JFK, LGA, EWR = 132, 138, 1

NUMERIC = ["passenger_count", "haversine_km", "grid_km", "log_km", "bearing_sin", "bearing_cos",
           "hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "is_weekend", "is_rush", "is_holiday",
           "jfk", "lga", "ewr", "temp_c", "wind_kmh", "visibility_km", "precip_mm", "precip_3h_mm",
           "rain", "snow", "weather_gap", "traffic_kmh", "traffic_eta_log"]
CATEGORICAL = ["vendor_id", "pickup_borough", "dropoff_borough", "pickup_area", "dropoff_area"]
WEATHER = ["temp_c", "wind_kmh", "visibility_km", "precip_mm", "precip_3h_mm", "rain", "snow", "weather_gap"]
AREAS = {"Lower_Manhattan": (-74.009, 40.711), "Village": (-73.998, 40.732), "Midtown_West": (-73.991, 40.757),
         "Midtown_East": (-73.972, 40.753), "Upper_West": (-73.980, 40.785), "Upper_East": (-73.955, 40.775),
         "Harlem": (-73.946, 40.811), "Bronx": (-73.890, 40.850), "Brooklyn": (-73.971, 40.680),
         "LaGuardia": (-73.874, 40.775), "JFK": (-73.778, 40.645), "Newark": (-74.174, 40.690)}

# Weather the user can choose by hand: the median station readings for hours like this in January-April 2016.
# Heavy rain means 2.5 mm or more in one hour.
MANUAL_WEATHER = {
    "Clear": dict(wind_kmh=16.09, visibility_km=16.09, precip_mm=0.0, precip_3h_mm=0.0, rain=0, snow=0),
    "Light rain": dict(wind_kmh=20.92, visibility_km=11.27, precip_mm=0.25, precip_3h_mm=0.89, rain=1, snow=0),
    "Heavy rain": dict(wind_kmh=24.14, visibility_km=4.02, precip_mm=4.57, precip_3h_mm=7.37, rain=1, snow=0),
    "Snow": dict(wind_kmh=22.53, visibility_km=3.22, precip_mm=0.25, precip_3h_mm=0.89, rain=0, snow=1),
}

# Usual temperature of each month at LaGuardia, °C (NOAA climate normals 1991-2020)
MONTH_TEMP = [1.3, 2.4, 6.2, 12.0, 17.6, 23.0, 26.2, 25.4, 21.6, 15.3, 9.5, 4.4]

_prep = json.loads((ASSETS / "preprocessing.json").read_text())
_median, _mean, _scale = (np.array(_prep[k]) for k in ("median", "mean", "scale"))
_traffic = np.load(ASSETS / "traffic.npz")
_weekly, _frozen = _traffic["weekly"], _traffic["frozen"]
_range = json.loads((ASSETS / "typical_range.json").read_text())
_weather = pd.read_csv(ASSETS / "weather_2016.csv.gz", index_col="hour_utc", parse_dates=True)
_model = xgb.Booster(model_file=str(ASSETS / "xgboost_tuned_model.json"))
_all_zones = pd.read_csv(ASSETS / "zones.csv", index_col="zone_id")
_borough = _all_zones.borough
ZONES = _all_zones[_all_zones.pickup_rides + _all_zones.dropoff_rides > 0].copy()   # zones the model has seen
ZONES["label"] = ZONES.name + " (" + ZONES.borough + ")"


def recorded_weather(times):
    """Weather measured at LaGuardia for each pickup hour (January-June 2016)."""
    hours = pd.DatetimeIndex(times).tz_convert("UTC").floor("h")
    return _weather.reindex(hours)[WEATHER].reset_index(drop=True)


def in_project_data(times):
    """True for pickups in January-June 2016, where recorded weather exists."""
    t = pd.DatetimeIndex(times)
    return np.asarray((t >= FIRST) & (t < LAST))


def automatic_weather(times):
    """Recorded weather inside the project months. Any other date gets a dry day at the usual temperature."""
    t = pd.DatetimeIndex(times)
    out = recorded_weather(t).astype("float64")
    other = ~in_project_data(t)
    if other.any():
        usual = manual_weather("Clear", 0, int(other.sum()))
        usual["temp_c"] = [MONTH_TEMP[m - 1] for m in t.month[other]]
        out.loc[other, WEATHER] = usual.to_numpy(float)
    return out


def manual_weather(kind, temp_c, n=1):
    row = dict(MANUAL_WEATHER[kind], temp_c=temp_c, weather_gap=0)
    return pd.DataFrame([row] * n)[WEATHER]


def make_features(rides, weather=None):
    """The 31 selected fields. rides: pickup_time, coordinates, zones, passenger_count, vendor_id."""
    r = rides.reset_index(drop=True)
    t = pd.DatetimeIndex(r.pickup_time)
    hour, weekday = t.hour.to_numpy(), t.dayofweek.to_numpy()
    f = pd.DataFrame({"passenger_count": r.passenger_count.astype(float)})

    # Distance and direction
    lon1, lat1, lon2, lat2 = (np.deg2rad(r[c].to_numpy(float)) for c in
        ("pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude"))
    dx, dy = lon2 - lon1, lat2 - lat1
    h = np.sin(dy / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dx / 2) ** 2
    km = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    angle = np.arctan2(np.sin(dx) * np.cos(lat2),
                       np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dx))
    f["haversine_km"] = km.astype("float32")
    f["grid_km"] = 6371.0088 * (np.abs(dy) + np.abs(dx) * np.cos((lat1 + lat2) / 2))
    f["log_km"] = np.log1p(km)
    f["bearing_sin"] = np.where(km == 0, 0, np.sin(angle))
    f["bearing_cos"] = np.where(km == 0, 0, np.cos(angle))

    # Time
    day_part = 2 * np.pi * (hour + t.minute.to_numpy() / 60) / 24
    week_part = 2 * np.pi * weekday / 7
    f["hour_sin"], f["hour_cos"] = np.sin(day_part), np.cos(day_part)
    f["weekday_sin"], f["weekday_cos"] = np.sin(week_part), np.cos(week_part)
    f["is_weekend"] = (weekday >= 5).astype(float)
    rush = ((hour >= 7) & (hour <= 9)) | ((hour >= 16) & (hour <= 18))
    f["is_rush"] = ((weekday < 5) & rush).astype(float)
    days = t.tz_localize(None).normalize()
    holidays = USFederalHolidayCalendar().holidays(days.min(), days.max())
    f["is_holiday"] = days.isin(holidays).astype(float)

    # Airports and weather
    for name, code in (("jfk", JFK), ("lga", LGA), ("ewr", EWR)):
        f[name] = ((r.pickup_zone == code) | (r.dropoff_zone == code)).astype(float)
    f[WEATHER] = (automatic_weather(t) if weather is None else weather)[WEATHER].to_numpy(float)

    # Usual traffic speed for this pickup zone at this hour of the week
    seconds = (t - ORIGIN).total_seconds().to_numpy().astype(np.int64)
    key = r.pickup_zone.to_numpy(int) * 168 + weekday * 24 + hour
    week = np.clip(seconds // WEEK_SECONDS, 0, len(_weekly) - 1)
    speed = np.where((seconds > _prep["last_completion"]) | (seconds < 0), _frozen[key], _weekly[week, key])
    f["traffic_kmh"] = speed
    f["traffic_eta_log"] = np.log1p(3600 * f.haversine_km.to_numpy() / np.maximum(speed, 1))

    # Categories
    f["vendor_id"] = r.vendor_id.astype(int)
    names, points = list(AREAS), np.array(list(AREAS.values()))
    for side in ("pickup", "dropoff"):
        f[f"{side}_borough"] = _borough.reindex(r[f"{side}_zone"]).fillna("Unknown").to_numpy()
        ex = (r[f"{side}_longitude"].to_numpy(float)[:, None] - points[:, 0]) * 84.3
        ey = (r[f"{side}_latitude"].to_numpy(float)[:, None] - points[:, 1]) * 111.2
        f[f"{side}_area"] = np.array(names)[np.argmin(ex ** 2 + ey ** 2, axis=1)]
    return f


def encode(f):
    """31 fields -> 64 columns: fill missing, standardize, one-hot."""
    # Same 32-bit arithmetic as the notebook: tree splits sit exactly on training values,
    # so even a tiny rounding difference can send a ride down another branch.
    x = f[NUMERIC].to_numpy("float32", copy=True)
    x = np.where(np.isnan(x), _median.astype("float32"), x)
    x = (x - _mean.astype("float32")) / _scale.astype("float32")
    hot = [(f[c].to_numpy()[:, None] == np.array(values)[None, :])
           for c, values in zip(CATEGORICAL, _prep["categories"])]
    # Keep it sparse: the model was trained on a sparse matrix, where XGBoost reads zeros as "missing".
    # A normal (dense) array with the same numbers gives wrong predictions.
    return sparse.csr_matrix(np.hstack([x, *hot]).astype("float32"))


def predict_seconds(rides, weather=None):
    fields = make_features(rides, weather)
    return _model.inplace_predict(encode(fields)).astype(float), fields


def typical_range(seconds):
    """Range that held 8 out of 10 May rides with a similar prediction."""
    k = int(np.searchsorted(_range["edges"], seconds) - 1)
    k = min(max(k, 0), len(_range["low"]) - 1)
    return seconds * _range["low"][k], seconds * _range["high"][k]


def one_ride(pickup_zone, dropoff_zone, time, passengers=1, vendor=2):
    """A ride between the usual pickup point and the usual drop-off point of two zones."""
    a, b = ZONES.loc[pickup_zone], ZONES.loc[dropoff_zone]
    return pd.DataFrame([dict(pickup_time=time, pickup_longitude=a.pickup_lon, pickup_latitude=a.pickup_lat,
        dropoff_longitude=b.dropoff_lon, dropoff_latitude=b.dropoff_lat, pickup_zone=pickup_zone,
        dropoff_zone=dropoff_zone, passenger_count=passengers, vendor_id=vendor)])


def parse_time(day, clock):
    """Checks the date and time the user typed. Raises ValueError with a readable message."""
    if not str(day or "").strip():
        raise ValueError("Write the date like 2016-06-15.")
    try:
        t = pd.Timestamp(f"{str(day).strip()} {str(clock).strip()}")
    except ValueError:
        t = pd.NaT
    if pd.isna(t) or t.tzinfo is not None:
        raise ValueError("Write the date like 2016-06-15.")
    try:
        t = t.tz_localize(NY, ambiguous=True)
    except Exception:
        raise ValueError("This hour does not exist in New York on that day (the clocks changed).") from None
    if not 1990 <= t.year <= 2100:
        raise ValueError("Pick a year from 1990 to 2100.")
    return t
