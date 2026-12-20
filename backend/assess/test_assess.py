"""Checks for the risk engine. Run from anywhere: python backend/assess/test_assess.py
Uses the SIMULATED sample tables and a fake fog forecast, so no internet is needed."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ["DATA_DIR"] = str(HERE.parents[1] / "datasets" / "sample")  # force sample data

import fog  # noqa: E402
import lambda_function as lf  # noqa: E402
from risk import NOT_ENOUGH_DATA, hhmm_to_min, live_margin, status  # noqa: E402

FORECAST = {"fogLikely": True}
fog.tonight = lambda station, d: {"label": "FORECAST", "source": "test", **FORECAST}


def call(method="POST", path="/assess", body=None, v1=False):
    if v1:
        event = {"httpMethod": method, "path": path}
    else:
        event = {"requestContext": {"http": {"method": method}}, "rawPath": path}
    event["body"] = json.dumps(body) if body is not None else None
    out = lf.lambda_handler(event, None)
    return out["statusCode"], json.loads(out["body"])


BASE = {"trainA": "90102", "trainB": "90103", "station": "CNB", "date": "2026-12-18"}

# routes
assert call("GET", "/health")[1]["ok"]
code, body = call("GET", "/connections")
assert code == 200 and len(body["connections"]) > 10, body
assert call("OPTIONS")[0] == 204 and call("OPTIONS", v1=True)[0] == 204
assert call("GET", "/nope")[0] == 404

# fog night: uses fog-day history (18 of 20 failed in the sample)
code, body = call(body=BASE)
assert code == 200, body
assert body["history"]["basis"] == "fog" and body["riskPct"] == 90 and body["status"] == "LIKELY_MISS", body
assert body["history"]["label"] == "SIMULATED" and body["dataSource"] == "sample"
assert body["margin"]["label"] == "ESTIMATE" and body["explanation"]["en"]
assert body["alternatives"] and all(a["train"] != "90103" for a in body["alternatives"])

# clear night: clear-day history (3 of 45)
FORECAST["fogLikely"] = False
code, body = call(body=BASE)
assert body["history"]["basis"] == "clear" and body["riskPct"] == 7 and body["status"] == "COMFORTABLE", body

# no forecast: whole winter
FORECAST["fogLikely"] = None
assert call(body=BASE)[1]["history"]["basis"] == "all"

# live delay that makes the connection impossible -> likely miss whatever the history
code, body = call(body={**BASE, "currentDelayA": 60})
assert body["status"] == "LIKELY_MISS" and body["margin"]["label"] == "OBSERVED" and body["marginMin"] < 0, body

# pair with no history: decided from the estimated margin, never "comfortable" by default
code, body = call(body={**BASE, "trainA": "90109", "trainB": "90101"})
assert code == 200 and body["history"] is None and body["riskPct"] is None, body

# errors
assert call(body={"trainA": "1"})[0] == 400
assert call(body={**BASE, "transferMin": "abc"})[0] == 400
assert call(body={**BASE, "currentDelayA": "late"})[0] == 400
assert call(body={**BASE, "date": "18-12-2026"})[0] == 400
assert call(body={**BASE, "trainB": "90102"})[0] == 400
assert call(body={**BASE, "trainA": "12345"})[0] == 404

# rules
assert live_margin(hhmm_to_min("00:30"), 0, hhmm_to_min("23:50"), 0, 15) == 25   # across midnight
assert live_margin(hhmm_to_min("10:40"), 0, hhmm_to_min("10:00"), 0, 15) == 25
assert status(None, None) == NOT_ENOUGH_DATA
assert status(None, 5) == "TIGHT" and status(None, -1) == "LIKELY_MISS"
assert status(5) == "COMFORTABLE" and status(20) == "TIGHT" and status(45) == "HIGH_RISK" and status(61) == "LIKELY_MISS"
for bad in ("25:00", "10-40", "ab:cd"):
    try:
        hhmm_to_min(bad)
        raise AssertionError(bad)
    except ValueError:
        pass

# route_predict + GET /route with mocked route data (still offline)
import data as _data
import route_predict as _rp

_data._cache[("routes_all",)] = {
    "90102": [
        {"seq": 1, "station": "PRYJ", "name": "Prayagraj", "lat": 25.44, "lon": 81.83, "schedArr": "03:50", "schedDep": "04:00", "haltMin": 10.0, "segKm": 115.0, "schedRunMin": 80.0},
        {"seq": 2, "station": "FTP", "name": "Fatehpur", "lat": 25.92, "lon": 80.81, "schedArr": "05:20", "schedDep": "05:22", "haltMin": 2.0, "segKm": 75.0, "schedRunMin": 50.0},
        {"seq": 3, "station": "CNB", "name": "Kanpur Central", "lat": 26.45, "lon": 80.35, "schedArr": "06:12", "schedDep": "06:22", "haltMin": 10.0, "segKm": 0.0, "schedRunMin": 0.0},
    ]
}
_data._cache[("route", "90102")] = _data._cache[("routes_all",)]["90102"]
_data._cache[("route_model",)] = {
    "global": {"medDelta": 1.0, "p20Delta": -3.0, "p80Delta": 6.0},
    "segmentPriors": {"PRYJ->FTP": {"medDelta": 0.0, "p20Delta": -4.0, "p80Delta": 5.0}},
    "trainSegmentPriors": {},
    "weatherBuckets": {
        "dense_fog|late|mid": {"extraMedMin": 10.0, "extraP85Min": 18.0, "speedRatioMed": 0.72},
        "clear|late|late_stage": {"extraMedMin": -5.0, "extraP85Min": 1.0, "speedRatioMed": 1.15},
    },
    "visFallback": {"clear": {"extraMedMin": 0.0, "extraP85Min": 4.0, "speedRatioMed": 1.0}},
}
fog.batch_route_weather = lambda stops: {
    "FTP": {"time": ["2026-12-18T05:00", "2026-12-18T06:00"], "visibility": [150, 150], "relative_humidity_2m": [99, 99], "temperature_2m": [8.0, 8.0], "wind_speed_10m": [3.0, 3.0], "precipitation": [0.0, 0.0]},
    "CNB": {"time": ["2026-12-18T06:00", "2026-12-18T07:00"], "visibility": [6000, 6000], "relative_humidity_2m": [75, 75], "temperature_2m": [11.0, 11.0], "wind_speed_10m": [8.0, 8.0], "precipitation": [0.0, 0.0]},
}
rc, rbody = call("GET", "/route")
assert rc == 200 and rbody["stops"] == [], rbody
r2 = lf.lambda_handler({"requestContext": {"http": {"method": "GET"}}, "rawPath": "/route", "queryStringParameters": {"trainA": "90102", "station": "CNB"}}, None)
assert r2["statusCode"] == 200 and len(json.loads(r2["body"])["stops"]) == 2
rp_out = _rp.rollout_route("90102", "CNB", "2026-12-18", current_station="PRYJ", start_delay_min=35)
assert rp_out["stopsAhead"] == 2 and rp_out["weatherCoveragePct"] == 100, rp_out
assert rp_out["segments"][0]["deltaMin"] > 0 and rp_out["segments"][1]["deltaMin"] < 0, rp_out

# Source -> Destination planner (/stations and /plan)
sc, sbody = call("GET", "/stations")
assert sc == 200 and len(sbody["stations"]) == 3, sbody
assert call("POST", "/plan", {"source": "PRYJ", "destination": "PRYJ", "date": "2026-12-18"})[0] == 400
pc, pbody = call("POST", "/plan", {"source": "PRYJ", "destination": "CNB", "date": "2026-12-18"})
assert pc == 200 and pbody["directCount"] == 1 and pbody["direct"][0]["train"] == "90102", pbody
assert pbody["direct"][0]["routePrediction"]["weatherCoveragePct"] == 100

# Mid-journey rescue (/rescue)
_data._cache[("routes_all",)]["90103"] = [
    {"seq": 1, "station": "FTP", "name": "Fatehpur", "lat": 25.92, "lon": 80.81, "schedArr": "07:10", "schedDep": "07:20", "haltMin": 10.0, "segKm": 75.0, "schedRunMin": 18.0},
    {"seq": 2, "station": "CNB", "name": "Kanpur Central", "lat": 26.45, "lon": 80.35, "schedArr": "07:38", "schedDep": "07:48", "haltMin": 10.0, "segKm": 0.0, "schedRunMin": 0.0},
]
assert call("POST", "/rescue", {"trainA": "90102"})[0] == 400
rc_res, r_res = call("POST", "/rescue", {"trainA": "90102", "currentStation": "PRYJ", "currentDelayMin": 90, "destination": "CNB", "date": "2026-12-18"})
assert rc_res == 200 and r_res["switchCount"] >= 1 and r_res["switches"][0]["trainB"] == "90103", r_res
assert r_res["switches"][0]["minutesSaved"] > 0, r_res
print("All checks passed")
