"""WinterShield AI - Historical Fog Replay & Live Re-Anchoring Simulator.

Steps through real recorded December 2025 dense-fog runs (`replay_scenarios.json`),
re-anchoring on the actual observed delay at each station reached so far and
freshly forecasting downstream stops & connection margin to Train B.
"""
import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import data
import ensemble_infer
import route_predict
from risk import hhmm_to_min, live_margin, status

_SESSIONS = {}


def _scenarios_list():
    if "scenarios" in data._cache:
        return data._cache["scenarios"]
    for p in (
        data._csv_dir() / "replay_scenarios.json",
        Path(__file__).resolve().parent / "replay_scenarios.json",
    ):
        if p.exists():
            data._cache["scenarios"] = json.loads(p.read_text(encoding="utf-8"))
            return data._cache["scenarios"]
    data._cache["scenarios"] = []
    return []


def list_scenarios():
    return [
        {
            "id": s["id"],
            "name": s["name"],
            "historicalDate": s["historicalDate"],
            "trainA": s["trainA"],
            "trainB": s["trainB"],
            "stopsCount": len(s["stops"]),
        }
        for s in _scenarios_list()
    ]


def _evaluate_at_step(sc, anchor_idx):
    stops = sc["stops"]
    model = data.get_route_model()
    meta_a = data.get_train_meta(sc["trainA"])
    use_lgb = bool(data._db() is not None and ensemble_infer.is_loaded())
    tier = meta_a.get("tier") or "EXPRESS"
    cat = meta_a.get("category") or "SUF"

    base_day = datetime.strptime(sc["historicalDate"], "%Y-%m-%d")
    timeline = []
    cur_p50 = float(stops[anchor_idx]["actualDelayMin"])
    cur_p85 = cur_p50
    prev_1 = cur_p50
    prev_2 = float(stops[max(0, anchor_idx - 1)]["actualDelayMin"])
    cum_fog_exp = 0.0

    for i, st in enumerate(stops):
        if i <= anchor_idx:
            d_val = int(st["actualDelayMin"])
            timeline.append({
                "seq": i + 1,
                "station": st["station"],
                "name": st["name"],
                "lat": st["lat"],
                "lon": st["lon"],
                "schedArr": st["schedArr"],
                "delayMin": d_val,
                "p85DelayMin": d_val,
                "visibilityM": st["visibilityM"],
                "visBucket": route_predict._vis_bucket(st["visibilityM"]),
                "status": "ACTUAL",
                "label": "OBSERVED",
            })
        else:
            prev_st = stops[i - 1]
            sched_run = float(st.get("schedRunFromPrevMin") or 30.0)
            wx = {
                "tempC": st["tempC"],
                "dewPointC": st["dewPointC"],
                "humidity": st["humidity"],
                "windKmh": st["windKmh"],
                "visibilityM": st["visibilityM"],
            }
            lgb_res = None
            if use_lgb:
                h_m = hhmm_to_min(prev_st["schedArr"])
                dep_dt = base_day + timedelta(minutes=h_m + cur_p50)
                lgb_res = ensemble_infer.predict_next_stop(
                    train_number=sc["trainA"],
                    category=cat,
                    from_station=prev_st["station"],
                    to_station=st["station"],
                    seq=i,
                    dep_dt=dep_dt,
                    scheduled_run_min=sched_run,
                    current_delay_min=cur_p50,
                    prev_1_delay_min=prev_1,
                    prev_2_delay_min=prev_2,
                    wx=wx,
                    cum_prev_fog_exposure_min=cum_fog_exp,
                )
            if lgb_res is not None:
                nxt_p50, nxt_p90, f_exp = lgb_res
                prev_2, prev_1 = prev_1, cur_p50
                cur_p50 = max(-5.0, float(nxt_p50))
                cur_p85 = max(cur_p50, float(nxt_p90))
                cum_fog_exp += f_exp
            elif model:
                vb = route_predict._vis_bucket(st["visibilityM"])
                lb = "late" if cur_p50 >= 30 else "moderate" if cur_p50 >= 10 else "ontime"
                base = data.get_segment_prior(sc["trainA"], prev_st["station"], st["station"]) or model["global"].get("meanDelta", 2.0)
                adj = model.get("tierWeatherBuckets", {}).get(f"{tier}|{vb}|{lb}") or model["visFallback"].get(vb) or {"extraMeanMin": 0.0, "extraP85Min": 6.0}
                delta = float(base) + float(adj.get("extraMeanMin", 0.0))
                prev_2, prev_1 = prev_1, cur_p50
                cur_p50 = max(-5.0, cur_p50 + delta)
                cur_p85 = max(cur_p50, cur_p85 + float(base) + float(adj.get("extraP85Min", 6.0)))

            timeline.append({
                "seq": i + 1,
                "station": st["station"],
                "name": st["name"],
                "lat": st["lat"],
                "lon": st["lon"],
                "schedArr": st["schedArr"],
                "delayMin": round(cur_p50),
                "p85DelayMin": round(cur_p85),
                "visibilityM": st["visibilityM"],
                "visBucket": route_predict._vis_bucket(st["visibilityM"]),
                "status": "PREDICTED",
                "label": "FORECAST",
            })

    cnb_delay = timeline[-1]["delayMin"]
    cnb_p85 = timeline[-1]["p85DelayMin"]
    arr_a_min = hhmm_to_min(sc["schedArrCnbA"])
    dep_b_min = hhmm_to_min(sc["schedDepCnbB"])
    typ_b = int(sc.get("typicalDelayB") or 0)
    margin = live_margin(dep_b_min, typ_b, arr_a_min, cnb_delay, 15)
    margin_p85 = live_margin(dep_b_min, typ_b, arr_a_min, cnb_p85, 15)
    st_label = status(None, margin)

    return {
        "trainA": sc["trainA"],
        "nameA": sc["nameA"],
        "trainB": sc["trainB"],
        "nameB": sc["nameB"],
        "historicalDate": sc["historicalDate"],
        "schedArrCnbA": sc["schedArrCnbA"],
        "schedDepCnbB": sc["schedDepCnbB"],
        "currentStop": stops[anchor_idx]["station"],
        "currentStopName": stops[anchor_idx]["name"],
        "observedDelayAtStop": stops[anchor_idx]["actualDelayMin"],
        "predictedCnbDelayMin": cnb_delay,
        "predictedCnbP85Min": cnb_p85,
        "actualFinalCnbDelayMin": stops[-1]["actualDelayMin"],
        "marginMin": margin,
        "marginP85Min": margin_p85,
        "status": st_label,
        "modelUsed": "LightGBM Ensemble v1" if use_lgb else "Route Prior Model",
        "stops": timeline,
    }


def start_replay(scenario_id=None):
    scenarios = _scenarios_list()
    if not scenarios:
        return {"error": "No replay scenarios found"}
    sc = next((s for s in scenarios if s["id"] == scenario_id), scenarios[0])
    sid = str(uuid.uuid4())
    state = {"scenarioId": sc["id"], "idx": 0, "step": 0}
    assessment = _evaluate_at_step(sc, 0)
    state["lastMargin"] = assessment["marginMin"]
    state["lastStatus"] = assessment["status"]
    _SESSIONS[sid] = state
    return {
        "sessionId": sid,
        "step": 0,
        "totalSteps": len(sc["stops"]) - 1,
        "scenario": {"id": sc["id"], "name": sc["name"], "historicalDate": sc["historicalDate"]},
        "finished": len(sc["stops"]) <= 1,
        "whatChanged": None,
        "assessment": assessment,
    }


def step_replay(session_id):
    state = _SESSIONS.get(session_id)
    if not state:
        return {"error": "Replay session not found; start a scenario first"}
    sc = next((s for s in _scenarios_list() if s["id"] == state["scenarioId"]), None)
    if not sc:
        return {"error": "Scenario no longer exists"}
    if state["idx"] < len(sc["stops"]) - 1:
        state["idx"] += 1
        state["step"] += 1

    prev_margin = state["lastMargin"]
    prev_status = state["lastStatus"]
    assessment = _evaluate_at_step(sc, state["idx"])
    state["lastMargin"] = assessment["marginMin"]
    state["lastStatus"] = assessment["status"]

    st = sc["stops"][state["idx"]]
    return {
        "sessionId": session_id,
        "step": state["step"],
        "totalSteps": len(sc["stops"]) - 1,
        "scenario": {"id": sc["id"], "name": sc["name"], "historicalDate": sc["historicalDate"]},
        "finished": state["idx"] >= len(sc["stops"]) - 1,
        "whatChanged": {
            "station": st["station"],
            "stationName": st["name"],
            "observedDelayMin": st["actualDelayMin"],
            "visibilityM": st["visibilityM"],
            "prevMarginMin": prev_margin,
            "newMarginMin": assessment["marginMin"],
            "prevStatus": prev_status,
            "newStatus": assessment["status"],
        },
        "assessment": assessment,
    }
