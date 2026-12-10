"""
Synthetic ADAS + V2V dataset for Indian roads (default: 1,00,000 rows).

Roads are some of India's busiest corridors. Each has its own speed limit, traffic
density, stray-animal rate, pothole rate, gradient (ghats / flyovers), fog and rain.

Label (risk_level) is derived from physics (stopping distance, time-to-collision,
animal / pothole exposure) using the TRUE situation, while the model only sees what a
vehicle could actually know: own sensors (range limited by visibility) + V2V messages
(which can be delayed or lost). That is what makes V2V valuable in the data.

Run:  python generate_dataset.py
"""
import os
import numpy as np
import pandas as pd
from features import FEATURES, LABELS

ROADS = {
    "NH-48 Delhi-Gurugram":         dict(limit=80,  dens=110, animal=.08, pothole=.12, grad=.5,  fog=.15, rain=.05),
    "Mumbai Western Express Hwy":   dict(limit=60,  dens=120, animal=.05, pothole=.25, grad=.8,  fog=.01, rain=.25),
    "Mumbai-Pune Expressway":       dict(limit=100, dens=70,  animal=.06, pothole=.08, grad=4.5, fog=.08, rain=.20),
    "Bengaluru Outer Ring Road":    dict(limit=50,  dens=130, animal=.04, pothole=.28, grad=1.5, fog=.01, rain=.15),
    "Hyderabad Outer Ring Road":    dict(limit=100, dens=60,  animal=.05, pothole=.06, grad=1.5, fog=.02, rain=.12),
    "Hyderabad-Vijayawada NH-65":   dict(limit=80,  dens=85,  animal=.14, pothole=.18, grad=1.0, fog=.04, rain=.12),
    "Chennai GST Road NH-32":       dict(limit=60,  dens=110, animal=.08, pothole=.22, grad=.4,  fog=.01, rain=.18),
    "Kolkata EM Bypass":            dict(limit=50,  dens=125, animal=.06, pothole=.24, grad=.3,  fog=.03, rain=.20),
    "Yamuna Expressway Delhi-Agra": dict(limit=100, dens=50,  animal=.10, pothole=.05, grad=.3,  fog=.18, rain=.04),
    "NH-44 Nagpur-Hyderabad":       dict(limit=80,  dens=60,  animal=.20, pothole=.15, grad=1.5, fog=.05, rain=.10),
    "Ahmedabad SG Highway":         dict(limit=60,  dens=105, animal=.10, pothole=.15, grad=.3,  fog=.02, rain=.10),
    "Delhi-Meerut Expressway":      dict(limit=100, dens=100, animal=.07, pothole=.07, grad=.3,  fog=.18, rain=.04),
}
VTYPES = ["two_wheeler", "car", "auto_rickshaw", "truck", "bus"]
VPROB = [.42, .28, .10, .10, .10]
ANIMALS = ["cow", "dog", "buffalo", "goat"]
APROB = [.45, .30, .10, .15]
TYPE_CAP = dict(two_wheeler=75, car=130, auto_rickshaw=55, truck=70, bus=85)
REACTION = dict(two_wheeler=1.0, car=1.2, auto_rickshaw=1.3, truck=1.6, bus=1.5)
BRAKE_FACTOR = dict(two_wheeler=.85, car=1.0, auto_rickshaw=.8, truck=.65, bus=.7)
ANIMAL_SIZE = dict(cow=1.15, buffalo=1.15, dog=.8, goat=.9)


def generate(n=100_000, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(ROADS)
    P = pd.DataFrame(ROADS).T.astype(float)
    ridx = rng.integers(0, len(names), n)
    p = P.iloc[ridx].reset_index(drop=True)
    road = np.array(names)[ridx]

    vtype = rng.choice(VTYPES, n, p=VPROB)
    tod = rng.choice(["day", "evening", "night"], n, p=[.55, .20, .25])
    night = tod == "night"

    # ---- weather / visibility / surface
    u = rng.random(n)
    fog, rain = p.fog.values, p.rain.values
    weather = np.where(u < fog, "fog", np.where(u < fog + rain, "rain",
                       np.where(u < fog + rain + .04, "dust", "clear")))
    vis_base = np.select(
        [weather == "clear", weather == "rain", weather == "fog"],
        [rng.uniform(600, 1000, n), rng.uniform(120, 350, n), rng.uniform(20, 150, n)],
        default=rng.uniform(80, 300, n))
    visibility = vis_base * np.where(night, .45, 1.0)
    wet = (weather == "rain") | (rng.random(n) < .03)
    surface = np.where(wet, "wet", "dry")

    # ---- traffic & own speed
    density = np.clip(rng.normal(p.dens.values, p.dens.values * .3), 10, 250)
    density = np.clip(density * np.where(tod == "evening", 1.2, 1.0), 10, 250)
    free = p.limit.values * rng.uniform(.7, 1.15, n)
    speed = free * (1 - .9 * density / 260)
    speed *= np.where(np.isin(weather, ["fog", "rain"]), .85, 1.0)
    cap = pd.Series(vtype).map(TYPE_CAP).values
    speed = np.clip(np.minimum(speed, cap) + rng.normal(0, 3, n), 3, 140)

    # ---- lead vehicle (true state)
    nolead = rng.random(n) < .15
    lead_dist = np.clip(rng.exponential(np.maximum(10, 4500 / density)), 2, 300)
    lead_dist = np.where(nolead, 300, lead_dist)
    lead_speed = np.clip(speed + rng.normal(0, 8, n), 0, 140)
    lead_speed = np.where(nolead, speed, lead_speed)
    lead_brake = (~nolead) & (rng.random(n) < (.05 + density / 1500))
    lead_speed = np.where(lead_brake, lead_speed * rng.uniform(.2, .7, n), lead_speed)

    # ---- V2V channel
    loss = rng.beta(2, 12, n) * 100
    latency = np.clip(rng.lognormal(np.log(45), .55, n), 5, 500)
    rx_ok = (rng.random(n) >= loss / 100) & (latency < 300)
    lead_brake_rx = (lead_brake & rx_ok).astype(int)
    nearby = np.minimum(rng.poisson(density / 8), 40)

    # ---- hazards (true state)
    a_present = rng.random(n) < p.animal.values
    a_true = np.where(a_present, rng.uniform(5, 250, n), 999.)
    a_type = rng.choice(ANIMALS, n, p=APROB)
    ph_present = rng.random(n) < p.pothole.values
    ph_true = np.where(ph_present, rng.uniform(5, 250, n), 999.)
    ph_depth = np.where(ph_present, rng.uniform(3, 22, n), 0.)

    # what the vehicle KNOWS: own sensor (visibility limited) or V2V relay from vehicles ahead
    sensor = np.minimum(80, visibility * .8)
    can_relay = rx_ok & (nearby > 0)
    a_direct = a_present & (a_true <= sensor)
    a_relay = a_present & ~a_direct & can_relay
    ph_direct = ph_present & (ph_true <= sensor)
    ph_relay = ph_present & ~ph_direct & can_relay
    a_known, ph_known = a_direct | a_relay, ph_direct | ph_relay

    gradient = np.clip(rng.normal(0, p.grad.values), -9, 9)   # +ve uphill, -ve downhill
    wrong = (rng.random(n) < .012).astype(int)

    # ---- ground-truth risk (physics, using TRUE state)
    v = speed / 3.6
    lv = lead_speed / 3.6
    tr = pd.Series(vtype).map(REACTION).values + .3 * night + .2 * (weather == "fog")
    mu = np.where(wet, .4, .7)
    a_dec = np.maximum(1.5, 9.81 * (mu + gradient / 100) * pd.Series(vtype).map(BRAKE_FACTOR).values)
    stop = v * tr + v ** 2 / (2 * a_dec)

    required = np.where(lead_brake, stop - lv ** 2 / (2 * 6), v * 0.6 + np.maximum(0, v - lv) * 1.5)
    r_lead = np.clip(.55 * required / lead_dist, 0, 1)
    closing = v - lv
    ttc = np.where(closing > .5, lead_dist / np.maximum(closing, .5), 99)
    r_ttc = np.clip((3.0 - ttc) / 3.0, 0, 1)
    size = pd.Series(a_type).map(ANIMAL_SIZE).values
    r_an = np.where(a_present, np.clip(.7 * stop / np.maximum(a_true, 1) * size, 0, 1), 0)
    r_ph = np.where(ph_present, np.clip(.8 * np.clip(ph_depth / 15, 0, 1.2) * np.clip((speed - 15) / 50, 0, 1)
                                        * np.clip(1.2 - ph_true / 80, 0, 1), 0, 1), 0)
    r_ww = np.where(wrong == 1, np.where(speed > 20, .85, .4), 0)
    env = .06 * (visibility < 100) + .04 * (density > 150) + .04 * wet
    score = np.max([r_lead, r_ttc, r_an, r_ph, r_ww], axis=0) + env + rng.normal(0, .03, n)
    level = np.digitize(score, [.25, .5, .75])

    df = pd.DataFrame({
        "road": road, "vehicle_type": vtype, "weather": weather, "time_of_day": tod,
        "road_surface": surface,
        "animal_type": np.where(a_known, a_type, "none"),
        "speed_kmph": speed.round(1),
        "lead_distance_m": lead_dist.round(1),
        "lead_speed_kmph": lead_speed.round(1),
        "lead_braking_received": lead_brake_rx,
        "v2v_latency_ms": latency.round(0),
        "v2v_packet_loss_pct": loss.round(1),
        "animal_distance_m": np.where(a_known, a_true, 999.).round(1),
        "pothole_distance_m": np.where(ph_known, ph_true, 999.).round(1),
        "pothole_depth_cm": np.where(ph_known, ph_depth, 0.).round(1),
        "gradient_pct": gradient.round(2),
        "visibility_m": visibility.round(0),
        "traffic_density_per_km": density.round(0),
        "nearby_vehicles_v2v": nearby,
        "wrong_way": wrong,
        "v2v_hazard_alert": (a_relay | ph_relay).astype(int),
    })[FEATURES]
    df["risk_level"] = level
    df["risk_label"] = pd.Series(level).map(dict(enumerate(LABELS))).values
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate()
    df.to_csv("data/indian_roads_adas.csv", index=False)
    print(f"Saved {len(df):,} rows -> data/indian_roads_adas.csv")
    print(df.risk_label.value_counts(normalize=True).round(3))
