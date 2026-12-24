"""NYC taxi trip duration: a simple screen for the team's final XGBoost model.

Run:  python app.py      then open the link that appears.
"""
import json
import random

import gradio as gr
import pandas as pd

import predictor as P

OUTLINES = json.loads((P.ASSETS / "zone_outlines.json").read_text())
REAL = pd.read_csv(P.ASSETS / "real_june_rides.csv.gz")
RECORDED = "Automatic"
VENDORS = [("Company 1", 1), ("Company 2 (most common)", 2)]
TIMES = [f"{h:02}:{m:02}" for h in range(24) for m in (0, 15, 30, 45)]
ZONE_CHOICES = sorted(((label, int(i)) for i, label in P.ZONES.label.items()))

STYLE = """<style>
.nyc{--ink:#191919;--soft:#666;--line:#ddd;--land:#ebebeb;--card:#fff;--from:#257de0;--to:#f47230;--bar:#a9cbf3;
 color:var(--ink);font-size:15px;line-height:1.5}
.dark .nyc{--ink:#efefef;--soft:#aaa;--line:#444;--land:#383838;--card:#191919;--from:#338ced;--to:#e76624;--bar:#35597f}
.nyc .card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 20px;margin-bottom:12px}
.nyc .big{font-size:42px;font-weight:700;line-height:1.15;color:var(--ink)}
.nyc .soft{color:var(--soft)} .nyc p{margin:4px 0;color:inherit}
.nyc h4{margin:0 0 8px!important;font-size:15px!important;color:var(--ink)}
.nyc table{width:100%;border-collapse:collapse;margin:0!important;border:0!important} .nyc tr{background:none!important;border:0!important}
.nyc td{padding:6px 0!important;border:0!important;border-top:1px solid var(--line)!important;color:var(--ink)}
.nyc td:last-child{text-align:right;font-weight:600;white-space:nowrap;padding-left:12px!important}
.nyc svg{width:100%;height:auto;display:block} .nyc svg text{fill:var(--soft);font-size:11px}
.nyc .key{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.nyc .bar{fill:var(--bar)} .nyc .bar.on{fill:var(--from)} .nyc g:hover .bar{opacity:.7}
.nyc .note{border-left:3px solid var(--to);padding-left:10px;margin-top:10px}
.nyc .two{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px} .nyc .two .card{margin:0!important}
</style>"""


def page(*parts):
    return STYLE + '<div class="nyc">' + "".join(parts) + "</div>"


def minutes(seconds):
    m = int(round(seconds / 60))
    return f"{m}&nbsp;min" if m < 60 else f"{m // 60}&nbsp;h&nbsp;{m % 60:02}&nbsp;min"


def ride_map(ride):
    """Taxi zones with the pickup (blue) and the drop-off (orange)."""
    a = (float(ride.pickup_longitude), float(ride.pickup_latitude))
    b = (float(ride.dropoff_longitude), float(ride.dropoff_latitude))
    # A 4:3 window around the ride, never closer than about 6 km high
    kx = 84.3 / 111.2
    height = max(abs(a[1] - b[1]) * 1.5, abs(a[0] - b[0]) * kx * 1.5 * 3 / 4, 0.055)
    width = height * 4 / 3 / kx
    left, top = (a[0] + b[0]) / 2 - width / 2, (a[1] + b[1]) / 2 + height / 2
    xy = lambda p: (round((p[0] - left) / width * 480, 1), round((top - p[1]) / height * 360, 1))
    shapes = []
    for zone, rings in OUTLINES.items():
        fill = "var(--from)" if int(zone) == ride.pickup_zone else "var(--to)" if int(zone) == ride.dropoff_zone else None
        for ring in rings:
            pts = [xy(p) for p in ring]
            if all(x < 0 for x, _ in pts) or all(x > 480 for x, _ in pts) or all(y < 0 for _, y in pts) or all(y > 360 for _, y in pts):
                continue
            style = f'fill="{fill}" fill-opacity=".35"' if fill else 'fill="var(--land)"'
            shapes.append(f'<polygon points="{" ".join(f"{x},{y}" for x, y in pts)}" {style} stroke="var(--card)" stroke-width="1"/>')
    (x1, y1), (x2, y2) = xy(a), xy(b)
    return f"""<div class="card"><h4>Map</h4>
<svg viewBox="0 0 480 360" role="img" aria-label="Map of the ride">{"".join(shapes)}
<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="var(--ink)" stroke-width="2" stroke-dasharray="5 4"/>
<circle cx="{x1}" cy="{y1}" r="7" fill="var(--from)" stroke="var(--card)" stroke-width="2"/>
<circle cx="{x2}" cy="{y2}" r="7" fill="var(--to)" stroke="var(--card)" stroke-width="2"/></svg>
<p class="soft"><span class="key" style="background:var(--from)"></span>Pickup: {P.ZONES.name.get(ride.pickup_zone, "")}
&nbsp;&nbsp;<span class="key" style="background:var(--to)"></span>Drop-off: {P.ZONES.name.get(ride.dropoff_zone, "")}</p></div>"""


def day_chart(ride, chosen, weather):
    """The same ride at every hour of the chosen day."""
    day = chosen.tz_localize(None).normalize()
    hours = pd.date_range(day, periods=24, freq="h").tz_localize(P.NY, nonexistent="NaT", ambiguous=[True] * 24)
    hours = hours[~hours.isna()]
    rides = pd.concat([ride] * len(hours), ignore_index=True).assign(pickup_time=hours)
    same_weather = None if weather is None else pd.concat([weather] * len(hours), ignore_index=True)
    values, _ = P.predict_seconds(rides, same_weather)
    values = values / 60
    top = values.max() * 1.12
    slowest, fastest = int(values.argmax()), int(values.argmin())
    bars = []
    for i, (t, v) in enumerate(zip(hours, values)):
        x, h = 8 + t.hour * 19.5, v / top * 130
        on = " on" if t.hour == chosen.hour else ""
        bars.append(f'<g><title>{t.hour:02}:00: {v:.0f} min</title><rect x="{x}" y="10" width="19.5" height="140" fill="transparent"/>'
                    f'<path class="bar{on}" d="M{x},150 v{-(h - 4):.1f} q0,-4 4,-4 h9.5 q4,0 4,4 v{h - 4:.1f} z"/></g>')
        if i in (slowest, fastest) or on:
            bars.append(f'<text x="{x + 8.7}" y="{146 - h:.1f}" text-anchor="middle">{v:.0f}</text>')
    ticks = "".join(f'<text x="{16.7 + h * 19.5}" y="166" text-anchor="middle">{h:02}:00</text>' for h in range(0, 24, 3))
    return f"""<div class="card"><h4>Same ride at other hours of this day (minutes)</h4>
<svg viewBox="0 0 480 172" role="img" aria-label="Predicted minutes for each pickup hour">{"".join(bars)}
<line x1="8" y1="150" x2="474" y2="150" stroke="var(--line)"/>{ticks}</svg>
<p class="soft">Highlighted bar: the hour you picked. Slowest at {hours[slowest].hour:02}:00 ({values[slowest]:.0f} min),
fastest at {hours[fastest].hour:02}:00 ({values[fastest]:.0f} min).</p></div>"""


def details(f):
    """What the app filled in, so the user can see what the model used."""
    r = f.iloc[0]
    day = "Holiday" if r.is_holiday else "Weekend" if r.is_weekend else "Weekday"
    sky = "Snow" if r.snow else "Rain" if r.rain else "Dry"
    temp = "unknown" if pd.isna(r.temp_c) else f"{r.temp_c:.0f} °C"
    rows = [("Straight-line distance", f"{r.haversine_km:.1f} km"),
            ("Usual speed from this area at this hour", f"{r.traffic_kmh:.0f} km/h"),
            ("Type of day", day + (", rush hour" if r.is_rush else "")),
            ("Weather", f"{sky}, {temp}")]
    return '<div class="card"><h4>What the app worked out for you</h4><table>' + "".join(
        f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows) + "</table></div>"


def problem(text):
    return page(f'<div class="card"><h4>Please check your choices</h4><p>{text}</p></div>')


def predict(pickup, dropoff, day, clock, passengers, weather_kind, temp, vendor):
    if pickup is None or dropoff is None:
        return problem("Pick both a pickup area and a drop-off area."), ""
    if pickup == dropoff:
        return problem("Pick two different areas. Inside one area the app cannot tell how far the ride goes."), ""
    try:
        time = P.parse_time(day, clock)
    except ValueError as error:
        return problem(str(error)), ""
    weather = None if weather_kind == RECORDED else P.manual_weather(weather_kind, temp)
    ride = P.one_ride(int(pickup), int(dropoff), time, int(passengers), int(vendor))
    seconds, fields = P.predict_seconds(ride, weather)
    low, high = P.typical_range(seconds[0])
    few = [P.ZONES.name[z] for z, side in ((pickup, "pickup_rides"), (dropoff, "dropoff_rides")) if P.ZONES.at[z, side] < 30]
    note = (f'<p class="note">The training data has fewer than 30 rides for {" and ".join(few)}, '
            "so this estimate is less reliable.</p>") if few else ""
    if not P.in_project_data([time])[0]:
        auto = "the usual temperature of the month, no rain, and " if weather is None else ""
        note += (f'<p class="note">The model learned from 2016 rides. For this date the app uses {auto}'
                 "the usual 2016 traffic, so treat the result as an estimate.</p>")
    arrive = time + pd.Timedelta(int(seconds[0]), "s")
    result = f"""<div class="card"><p class="soft">Predicted trip duration, {time:%A} {time.day} {time:%B %Y, %H:%M}</p><div class="big">{minutes(seconds[0])}</div>
<p>Arrives around {arrive:%H:%M}. Most similar rides took {minutes(low)} to {minutes(high)}.</p>{note}</div>"""
    return page(result, day_chart(ride, time, weather)), page(ride_map(ride.iloc[0]), details(fields))


def real_ride():
    row = REAL.sample(1, random_state=random.randrange(10**9)).copy()
    row["pickup_time"] = pd.DatetimeIndex(row.pickup_time).tz_localize(P.NY)
    seconds, fields = P.predict_seconds(row)
    ride = row.iloc[0]
    miss = (seconds[0] - ride.actual_seconds) / 60
    verdict = ("The model was within a minute." if abs(miss) < 1 else
               f"The model said {abs(miss):.0f} min too {'long' if miss > 0 else 'short'}.")
    top = f"""<div class="two"><div class="card"><p class="soft">Model predicted</p><div class="big">{minutes(seconds[0])}</div></div>
<div class="card"><p class="soft">Ride really took</p><div class="big">{minutes(ride.actual_seconds)}</div></div></div>
<div class="card"><p>{verdict}</p><p class="soft">Ride {ride.id}, {ride.pickup_time:%A %d %B 2016, %H:%M}</p></div>"""
    return page(top, details(fields)), page(ride_map(ride))


ABOUT = """
### What this app does
It predicts how long a New York yellow taxi ride takes, at the moment of pickup. The model is the team's final choice: **XGBoost, tuned, with 64 features**.

### How good is the model?
| Data | Rides | R² | RMSE |
|---|---:|---:|---:|
| Training, January to April 2016 | 200,000 | 0.816 | 266 s |
| May 2016, used to choose the model | 50,000 | 0.786 | 326 s |
| **June 2016, final test** | **50,000** | **0.789** | **323 s** |

### From your choices to a prediction
1. You pick the areas, date, time, passengers and weather.
2. The app uses the usual pickup or drop-off point inside each area, and calculates distance and direction.
3. It adds the weather and the usual traffic speed for that area and hour, learned from January to April.
4. It builds the same 64 columns used in training, and XGBoost predicts the seconds.

### Limits
- The model learned from January to June 2016 rides. It predicts for any date, but it assumes 2016 traffic. Its accuracy was measured on 2016 rides only.
- The model does not see accidents, road closures or the exact route.
- Rides over 30 minutes are usually predicted too short.
- "Most similar rides" is the middle 80% of May rides with a similar prediction.
"""


def build():
    with gr.Blocks(title="NYC taxi trip duration") as demo:
        gr.Markdown("# NYC taxi trip duration\nPick a ride and see how long it should take.")
        with gr.Tab("Predict a ride"):
            with gr.Row():
                with gr.Column(scale=4):
                    pickup = gr.Dropdown(ZONE_CHOICES, value=230, label="Pickup area", info="Type to search")
                    dropoff = gr.Dropdown(ZONE_CHOICES, value=132, label="Drop-off area", info="Type to search")
                    with gr.Row():
                        day = gr.Textbox("2016-06-15", label="Date", info="Any day, like 2026-12-25")
                        clock = gr.Dropdown(TIMES, value="17:00", label="Pickup time", info="New York time")
                    passengers = gr.Slider(1, 6, value=1, step=1, label="Passengers")
                    weather = gr.Radio([RECORDED, *P.MANUAL_WEATHER], value=RECORDED, label="Weather",
                                       info="Automatic: the recorded weather, or the usual weather of the month")
                    temp = gr.Slider(-15, 35, value=12, step=1, label="Temperature (°C)", visible=False)
                    with gr.Accordion("More options", open=False):
                        vendor = gr.Radio(VENDORS, value=2, label="Taxi meter company")
                    go = gr.Button("Predict", variant="primary")
                with gr.Column(scale=5):
                    result = gr.HTML()
                with gr.Column(scale=5):
                    side = gr.HTML()
            inputs = [pickup, dropoff, day, clock, passengers, weather, temp, vendor]
            weather.change(lambda w: gr.update(visible=w != RECORDED, value=-1 if w == "Snow" else 12), weather, temp)
            go.click(predict, inputs, [result, side])
            demo.load(predict, inputs, [result, side])
        with gr.Tab("Test on real rides"):
            gr.Markdown("Each click picks a random ride from the 50,000 June 2016 test rides, which the model never saw in training. "
                        "Compare the prediction with what really happened.")
            another = gr.Button("Show another real ride", variant="primary")
            with gr.Row():
                real_result, real_side = gr.HTML(), gr.HTML()
            another.click(real_ride, None, [real_result, real_side])
            demo.load(real_ride, None, [real_result, real_side])
        with gr.Tab("About the model"):
            gr.Markdown(ABOUT)
    return demo


if __name__ == "__main__":
    build().launch()
