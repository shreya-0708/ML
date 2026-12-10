"""Shared feature definitions (used by training AND the Flask app)."""
import numpy as np
import pandas as pd

CAT = ["road", "vehicle_type", "weather", "time_of_day", "road_surface", "animal_type"]
NUM_RAW = [
    "speed_kmph", "lead_distance_m", "lead_speed_kmph", "lead_braking_received",
    "v2v_latency_ms", "v2v_packet_loss_pct", "animal_distance_m", "pothole_distance_m",
    "pothole_depth_cm", "gradient_pct", "visibility_m", "traffic_density_per_km",
    "nearby_vehicles_v2v", "wrong_way", "v2v_hazard_alert",
]
FEATURES = CAT + NUM_RAW
DERIVED = ["closing_ms", "time_headway_s", "ttc_s", "stop_dist_est_m", "animal_ratio", "pothole_exposure"]
NUM_ALL = NUM_RAW + DERIVED
LABELS = ["SAFE", "CAUTION", "WARNING", "EMERGENCY_BRAKE"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Physics-informed features (closing speed, TTC, stopping distance...)."""
    d = df[FEATURES].copy()
    v = d["speed_kmph"].to_numpy(float) / 3.6
    lv = d["lead_speed_kmph"].to_numpy(float) / 3.6
    gap = d["lead_distance_m"].to_numpy(float)
    closing = v - lv
    mu = np.where(d["road_surface"].to_numpy() == "wet", 0.4, 0.7)
    a = np.maximum(1.5, 9.81 * (mu + d["gradient_pct"].to_numpy(float) / 100))
    stop = v * 1.3 + v ** 2 / (2 * a)
    d["closing_ms"] = closing
    d["time_headway_s"] = gap / np.maximum(v, 0.5)
    d["ttc_s"] = np.clip(np.where(closing > 0.5, gap / np.maximum(closing, 0.5), 99), 0, 99)
    d["stop_dist_est_m"] = stop
    d["animal_ratio"] = stop / np.maximum(d["animal_distance_m"].to_numpy(float), 1)
    d["pothole_exposure"] = (
        d["pothole_depth_cm"].to_numpy(float)
        * np.clip((d["speed_kmph"].to_numpy(float) - 15) / 50, 0, 1)
        * np.clip(1.2 - d["pothole_distance_m"].to_numpy(float) / 80, 0, 1)
    )
    return d
