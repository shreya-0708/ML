"""Flask backend: risk prediction API + V2V simulation UI.   Run: python app.py"""
import json, os
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from features import FEATURES, LABELS, add_features
from generate_dataset import ROADS

app = Flask(__name__)
MODEL_PATH = "model/best_model.joblib"
model = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

DEFAULTS = dict(road=list(ROADS)[0], vehicle_type="car", weather="clear", time_of_day="day",
                road_surface="dry", animal_type="none", speed_kmph=50, lead_distance_m=300,
                lead_speed_kmph=50, lead_braking_received=0, v2v_latency_ms=45,
                v2v_packet_loss_pct=10, animal_distance_m=999, pothole_distance_m=999,
                pothole_depth_cm=0, gradient_pct=0, visibility_m=800, traffic_density_per_km=100,
                nearby_vehicles_v2v=5, wrong_way=0, v2v_hazard_alert=0)
PREFIX = ["", "Caution: ", "WARNING: ", "BRAKE NOW: "]


def advise(r, level):
    """Human-readable reason: the most threatening factor wins."""
    if level == 0:
        return "Road clear - maintain safe speed and gap"
    v = r["speed_kmph"] / 3.6
    stop = v * 1.3 + v * v / (2 * 6)
    items = []
    src = " (via V2V)" if r["v2v_hazard_alert"] else ""
    if r["animal_distance_m"] < 999:
        items.append((stop / max(r["animal_distance_m"], 1),
                      f"{r['animal_type'].capitalize()} on road {r['animal_distance_m']:.0f} m ahead{src}"))
    if r["pothole_distance_m"] < 999:
        sev = r["pothole_depth_cm"] / 15 * min(1, max(0, (r["speed_kmph"] - 15) / 50)) * 1.5
        items.append((sev, f"Pothole ({r['pothole_depth_cm']:.0f} cm deep) {r['pothole_distance_m']:.0f} m ahead{src} - slow down"))
    if r["lead_braking_received"]:
        items.append((1.2 * stop / max(r["lead_distance_m"], 1), f"Vehicle {r['lead_distance_m']:.0f} m ahead is braking hard (V2V)"))
    elif r["lead_speed_kmph"] < r["speed_kmph"] - 3:
        cl = (r["speed_kmph"] - r["lead_speed_kmph"]) / 3.6
        items.append((cl * 2 / max(r["lead_distance_m"], 1) * 3, f"Closing on vehicle {r['lead_distance_m']:.0f} m ahead at {cl*3.6:.0f} km/h"))
    if r["wrong_way"]:
        items.append((2, "Wrong-way vehicle detected"))
    if r["visibility_m"] < 100:
        items.append((.2, f"Low visibility ({r['visibility_m']:.0f} m)"))
    reason = max(items)[1] if items else "Combined road/traffic conditions risky"
    return PREFIX[level] + reason


def run(rows):
    df = pd.DataFrame([{**DEFAULTS, **r} for r in rows])[FEATURES]
    proba = model.predict_proba(add_features(df))
    out = []
    for i, r in enumerate(df.to_dict("records")):
        lvl = int(proba[i].argmax())
        out.append(dict(level=lvl, label=LABELS[lvl], proba=[round(float(x), 3) for x in proba[i]], advice=advise(r, lvl)))
    return out


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/meta")
def meta():
    return jsonify(roads=ROADS, labels=LABELS, defaults=DEFAULTS, model_ready=model is not None)


@app.route("/api/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify(error="Model missing. Run generate_dataset.py then train_model.py"), 503
    return jsonify(run([request.get_json(force=True)])[0])


@app.route("/api/predict_batch", methods=["POST"])
def predict_batch():
    if model is None:
        return jsonify(error="Model missing"), 503
    rows = request.get_json(force=True).get("rows", [])
    return jsonify(results=run(rows) if rows else [])


@app.route("/api/metrics")
def metrics():
    p = "model/metrics.json"
    return jsonify(json.load(open(p))) if os.path.exists(p) else (jsonify(error="no metrics"), 404)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
