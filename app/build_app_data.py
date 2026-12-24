"""Collects everything the app needs into assets/. The model is NOT retrained here.

This was run once. You only need it again if the team changes the final model.

    python build_app_data.py DATA_ZIP PIPELINE_JOBLIB MODEL_JSON TAXI_ZONES_ZIP

features.py (the team's preprocessing) must be next to this file or on PYTHONPATH.
"""
import io, json, shutil, sys, zipfile
from pathlib import Path
import joblib, numpy as np, pandas as pd

data_zip, pipeline_path, model_path, zones_zip = map(Path, sys.argv[1:5])
OUT = Path(__file__).parent / "assets"; OUT.mkdir(exist_ok=True)

def member(name):
    with zipfile.ZipFile(data_zip) as z:
        return io.BytesIO(z.read(name))

pipeline = joblib.load(pipeline_path)
prep = pipeline[0]
shutil.copy(model_path, OUT / "xgboost_tuned_model.json")

# 1) Fitted preprocessing: medians, scaling, categories (all learned on January-April)
num = prep.preprocessor_.named_transformers_["num"]
cat = prep.preprocessor_.named_transformers_["cat"]
json.dump({
    "median": num["impute"].statistics_.tolist(),
    "mean": num["scale"].mean_.tolist(),
    "scale": num["scale"].scale_.tolist(),
    "categories": [[int(v) if isinstance(v, (int, np.integer)) else str(v) for v in c] for c in cat.categories_],
    "feature_names": prep.feature_names_out_.tolist(),
    "last_completion": int(prep.last_completion_),
}, open(OUT / "preprocessing.json", "w"), indent=1)

# 2) Historical traffic speed for each zone and hour of the week
np.savez_compressed(OUT / "traffic.npz", weekly=prep.weekly_, frozen=prep.frozen_)

# 3) Recorded hourly weather, January-June 2016
weather = pd.read_parquet(member("hourly_weather.parquet")).drop(columns="observed_utc")
weather.astype("float32").to_csv(OUT / "weather_2016.csv.gz")

# 4) Taxi zones: name, borough, and the usual pickup / drop-off point inside each zone
train = pd.read_parquet(member("inputs_train.parquet"))
zones = pd.read_csv(member("zones.csv")).drop_duplicates("zone_id").set_index("zone_id")
for side in ("pickup", "dropoff"):
    g = train.groupby(f"{side}_zone")
    zones[f"{side}_lon"] = g[f"{side}_longitude"].median()
    zones[f"{side}_lat"] = g[f"{side}_latitude"].median()
    zones[f"{side}_rides"] = g.size()
rides = ["pickup_rides", "dropoff_rides"]
zones[rides] = zones[rides].fillna(0).astype(int)
for a, b in (("pickup", "dropoff"), ("dropoff", "pickup")):      # a zone seen on one side only
    for c in ("lon", "lat"):
        zones[f"{a}_{c}"] = zones[f"{a}_{c}"].fillna(zones[f"{b}_{c}"])
zones.round(6).to_csv(OUT / "zones.csv")

# 5) Zone outlines for the small map
import pyproj, shapefile, shapely
from shapely.geometry import shape
with zipfile.ZipFile(zones_zip) as z:
    parts = {Path(n).suffix[1:]: z.read(n) for n in z.namelist() if Path(n).suffix in {".shp", ".dbf", ".shx", ".prj"}}
to_deg = pyproj.Transformer.from_crs(pyproj.CRS.from_wkt(parts["prj"].decode()), "EPSG:4326", always_xy=True)
outlines = {}
for s in shapefile.Reader(**{k: io.BytesIO(parts[k]) for k in ("shp", "dbf", "shx")}).iterShapeRecords():
    g = shapely.make_valid(shape(s.shape.__geo_interface__)).simplify(250)       # feet
    rings = [p.exterior.coords for p in getattr(g, "geoms", [g]) if p.geom_type == "Polygon" and p.area > 3e5]
    outlines.setdefault(int(s.record["LocationID"]), []).extend(
        [[round(v, 4) for v in to_deg.transform(x, y)] for x, y, *_ in r] for r in rings)
json.dump(outlines, open(OUT / "zone_outlines.json", "w"), separators=(",", ":"))

# 6) Typical error, measured on May (unseen in training): actual / predicted, by predicted length
may = pd.read_parquet(member("inputs_val.parquet"))
actual = pd.read_parquet(member("y_val.parquet")).trip_duration.to_numpy()
pred = pipeline.predict(may)
edges = [0, 300, 480, 720, 1020, 1500, 2100, 3000, 1e9]
ratio = pd.Series(actual / pred).groupby(pd.cut(pred, edges, labels=False))
json.dump({"edges": edges, "low": ratio.quantile(.1).round(4).tolist(), "high": ratio.quantile(.9).round(4).tolist(),
           "rides": ratio.size().tolist()}, open(OUT / "typical_range.json", "w"))

# 7) All 50,000 June test rides, for the "real rides" screen and the final check
june = pd.read_parquet(member("inputs_test.parquet"))
lab = pd.read_parquet(member("y_test.parquet"))
sample = june[["pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude",
               "pickup_zone", "dropoff_zone", "passenger_count", "vendor_id"]].copy()
sample.insert(0, "id", lab.id)
sample.insert(1, "pickup_time", june.pickup_datetime.dt.strftime("%Y-%m-%d %H:%M:%S"))
sample["actual_seconds"] = lab.trip_duration
sample.to_csv(OUT / "real_june_rides.csv.gz", index=False)
print({p.name: p.stat().st_size for p in OUT.iterdir()})
