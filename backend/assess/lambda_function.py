"""WinterShield AI - the risk-engine Lambda.

Routes (HTTP API on AWS, or backend/local_server.py on a laptop):
  POST /assess        will I make my connection?  (main feature)
  GET  /connections   connections we have records for (fills the app's dropdowns)
  GET  /health        which data source is in use

Every number in the answer carries a label: OBSERVED, FORECAST, ESTIMATE or SIMULATED.
"""
import json
from datetime import date

import data
import ensemble_infer
import fog as fog_forecast
import replay
import route_predict
import ticket_ocr
from explain import explain
from risk import NOT_ENOUGH_DATA, hhmm_to_min, live_margin, risk_pct, status

CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "content-type",
    "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
    "Content-Type": "application/json",
}
DEFAULT_STATION = "CNB"
HISTORY_TRANSFER_MIN = 15  # transfer time used when last winter's records were scored


class BadRequest(Exception):
    def __init__(self, message, code=400):
        super().__init__(message)
        self.code = code


def reply(code, body):
    return {"statusCode": code, "headers": CORS, "body": json.dumps(body, ensure_ascii=False)}


def _fmt(minutes):
    minutes %= 1440
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _int_field(req, name, default=None, lo=None, hi=None):
    value = req.get(name)
    if value in (None, ""):
        return default
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise BadRequest(f"{name} must be a whole number of minutes")
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise BadRequest(f"{name} must be between {lo} and {hi}")
    return value


def _pick(row, fog_likely, fog_key, clear_key, all_key=None):
    """Value for tonight's weather: fog stats if fog is forecast, clear stats if not."""
    if not row:
        return None
    if fog_likely is True and row.get(fog_key) is not None:
        return row[fog_key]
    if fog_likely is False and row.get(clear_key) is not None:
        return row[clear_key]
    if all_key and row.get(all_key) is not None:
        return row[all_key]
    return row.get(clear_key) if row.get(clear_key) is not None else row.get(fog_key)


def history_for(conn, fog_likely):
    if not conn:
        return None
    basis = "fog" if fog_likely is True else "clear" if fog_likely is False else "all"
    if not conn.get(f"{basis}Days"):
        basis = "all"
    return {
        "basis": basis,
        "days": conn.get(f"{basis}Days") or 0,
        "failed": conn.get(f"{basis}Failed") or 0,
        "fogDays": conn.get("fogDays"), "fogFailed": conn.get("fogFailed"),
        "clearDays": conn.get("clearDays"), "clearFailed": conn.get("clearFailed"),
        "allDays": conn.get("allDays"), "allFailed": conn.get("allFailed"),
        "period": conn.get("period"),
        "transferMinAssumed": HISTORY_TRANSFER_MIN,
        "label": conn.get("label") or "OBSERVED",
    }


def alternatives(station, train_b, destination, ready_min, limit=3):
    """Next trains (within 12 h) leaving the station after you can reach the platform,
    that call at your destination. From last winter's timetable: seats not checked."""
    if not destination:
        return []
    found = []
    for t in data.all_trains():
        if t.get("station") != station or t.get("train") == train_b or not t.get("schedDep"):
            continue
        if destination not in (t.get("downstream") or "").split():
            continue
        dep = hhmm_to_min(t["schedDep"])
        wait = (dep - ready_min) % 1440
        if wait > 12 * 60:
            continue
        found.append({
            "train": t["train"],
            "name": t.get("name"),
            "departs": t["schedDep"],
            "waitMin": wait,
            "typicalDelayMin": t.get("depDelayAllMed"),
            "label": t.get("label") or "OBSERVED",
        })
    found.sort(key=lambda x: x["waitMin"])
    return found[:limit]


def assess(req):
    missing = [k for k in ("trainA", "trainB", "date") if not str(req.get(k) or "").strip()]
    if missing:
        raise BadRequest("Missing fields: " + ", ".join(missing))
    station = str(req.get("station") or DEFAULT_STATION).strip().upper()
    a, b = str(req["trainA"]).strip(), str(req["trainB"]).strip()
    if a == b:
        raise BadRequest("Train A and Train B must be different trains")
    try:
        date.fromisoformat(str(req["date"]))
    except ValueError:
        raise BadRequest("date must look like 2026-12-18")
    transfer = _int_field(req, "transferMin", 15, 0, 120)
    delay_a = _int_field(req, "currentDelayA", None, 0, 1440)
    current_station = str(req.get("currentStation") or "").strip().upper() or None

    conn = data.get_connection(station, a, b)
    ta, tb = data.get_train(station, a), data.get_train(station, b)
    arr_a = (conn or {}).get("arrA") or (ta or {}).get("schedArr")
    dep_b = (conn or {}).get("depB") or (tb or {}).get("schedDep")
    if not arr_a:
        raise BadRequest(f"Train {a} doesn't arrive at {station} in our records", 404)
    if not dep_b:
        raise BadRequest(f"Train {b} doesn't depart from {station} in our records", 404)

    fog = fog_forecast.tonight(station, str(req["date"]))
    fog_likely = fog.get("fogLikely")
    history = history_for(conn, fog_likely)
    risk = risk_pct(history["failed"], history["days"]) if history else None

    typical_b = (conn or {}).get("typicalDelayB")
    if typical_b is None:
        typical_b = _pick(tb, fog_likely, "depDelayFogMed", "depDelayClearMed", "depDelayAllMed") or 0
    expected_a = _pick(ta, fog_likely, "arrDelayFogMed", "arrDelayClearMed", "arrDelayAllMed")
    route_pred = route_predict.rollout_route(
        a, station, str(req["date"]),
        current_station=current_station,
        start_delay_min=(delay_a if (current_station and delay_a is not None) else 0),
    )

    arr_min, dep_min = hhmm_to_min(arr_a), hhmm_to_min(dep_b)
    schedule_margin = live_margin(dep_min, 0, arr_min, 0, transfer)
    if current_station and route_pred:
        used_delay = route_pred["predictedDelayP50Min"]
        margin_label = route_pred["label"]
        basis_en = f"route weather rollout from {route_pred['fromStation']} ({route_pred['stopsAhead']} stops)"
        basis_hi = f"{route_pred['fromStation']} से मार्ग-मौसम पूर्वानुमान ({route_pred['stopsAhead']} स्टेशन)"
    elif delay_a is not None:
        used_delay, margin_label = delay_a, "OBSERVED"
        basis_en, basis_hi = "your reported delay of Train A", "ट्रेन A की आपकी बताई देरी"
    elif route_pred:
        used_delay = route_pred["predictedDelayP50Min"]
        margin_label = route_pred["label"]
        basis_en = f"route weather rollout from {route_pred['fromStation']} ({route_pred['stopsAhead']} stops)"
        basis_hi = f"{route_pred['fromStation']} से मार्ग-मौसम पूर्वानुमान ({route_pred['stopsAhead']} स्टेशन)"
    elif expected_a is not None:
        used_delay, margin_label = expected_a, "ESTIMATE"
        basis_en, basis_hi = "Train A's typical delay last winter", "पिछली सर्दियों में ट्रेन A की आम देरी"
    else:
        used_delay, margin_label, basis_en, basis_hi = None, None, None, None
    if basis_en and typical_b:
        basis_en += f", and Train B's usual {typical_b} min delay"
        basis_hi += f" और ट्रेन B की आम {typical_b} मिनट देरी"
    margin = None if used_delay is None else live_margin(dep_min, typical_b, arr_min, used_delay, transfer)
    margin_p85 = None if not route_pred else live_margin(dep_min, typical_b, arr_min, route_pred["predictedDelayP85Min"], transfer)

    # Live input always counts; an estimated margin only decides when there's no history.
    leaves_before_arrival = dep_min != arr_min and (dep_min - arr_min) % 1440 > 720
    if leaves_before_arrival:
        result_status = "LIKELY_MISS"
    elif delay_a is not None or route_pred is not None:
        result_status = status(risk, margin)
    elif risk is None and margin is not None:
        result_status = status(None, margin)
    else:
        result_status = status(risk, None)

    destination = str(req.get("destination") or (tb or {}).get("finalStation") or "").strip().upper()
    ready = arr_min + (used_delay or 0) + transfer
    alts = alternatives(station, b, destination, ready)

    facts = {
        "status": result_status, "riskPct": risk, "history": history,
        "fogLikely": fog_likely, "marginMin": margin,
        "firstAlternative": alts[0] if alts else None,
        "leavesBeforeArrival": leaves_before_arrival,
    }
    row_label = (conn or ta or {}).get("label") or "OBSERVED"
    return {
        "status": result_status,
        "riskPct": risk,
        "marginMin": margin,
        "margin": {"minutes": margin, "p85Minutes": margin_p85, "label": margin_label, "basis": basis_en, "basisHi": basis_hi,
                   "readyAt": _fmt(ready) if used_delay is not None else None},
        "routePrediction": route_pred,
        "scheduleMarginMin": schedule_margin,
        "leavesBeforeArrival": leaves_before_arrival,
        "station": station,
        "trains": {
            "a": {"number": a, "name": (conn or {}).get("nameA") or (ta or {}).get("name"),
                  "schedArr": arr_a, "expectedDelayMin": expected_a, "label": row_label},
            "b": {"number": b, "name": (conn or {}).get("nameB") or (tb or {}).get("name"),
                  "schedDep": dep_b, "typicalDelayMin": typical_b,
                  "finalStation": (tb or {}).get("finalStation"), "label": row_label},
        },
        "history": history,
        "fogTonight": fog,
        "transfer": {"minutes": transfer, "label": "ESTIMATE"},
        "destination": destination or None,
        "alternatives": alts,
        "explanation": explain(facts),
        "dataSource": data.source_name(),
    }


def list_connections(station):
    rows = [c for c in data.all_connections() if not station or c.get("station") == station]
    rows.sort(key=lambda c: (c.get("trainA") or "", c.get("depB") or ""))
    return {
        "station": station,
        "dataSource": data.source_name(),
        "connections": [
            {k: c.get(k) for k in ("trainA", "nameA", "trainB", "nameB", "arrA", "depB", "allDays", "label")}
            for c in rows
        ],
    }


def _route(event):
    method = (
        event.get("httpMethod")
        or event.get("requestContext", {}).get("http", {}).get("method")
        or "POST"
    ).upper()
    path = event.get("rawPath") or event.get("path") or ""
    if not path and event.get("routeKey", "").count(" "):
        path = event["routeKey"].split(" ", 1)[1]
    return method, path.rstrip("/") or "/assess"


def lambda_handler(event, context):
    method, path = _route(event)
    if method == "OPTIONS":
        return reply(204, {})
    try:
        if method == "GET" and path.endswith("/health"):
            return reply(200, {
                "ok": True,
                "dataSource": data.source_name(),
                "ensembleLoaded": ensemble_infer.is_loaded(),
                "ocr": ticket_ocr.capabilities(),
            })
        if method == "GET" and path.endswith("/models"):
            out = dict(data.get_model_metrics())
            out["ensembleLoaded"] = ensemble_infer.is_loaded()
            return reply(200, out)
        if method == "GET" and path.endswith("/replay/scenarios"):
            return reply(200, {"scenarios": replay.list_scenarios()})
        if method == "GET" and path.endswith("/stations"):
            qs = event.get("queryStringParameters") or {}
            return reply(200, {"stations": data.list_stations(qs.get("q") or ""), "dataSource": data.source_name()})
        if method == "GET" and path.endswith("/connections"):
            qs = event.get("queryStringParameters") or {}
            return reply(200, list_connections((qs.get("station") or DEFAULT_STATION).upper()))
        if method == "GET" and path.endswith("/route"):
            qs = event.get("queryStringParameters") or {}
            tr = (qs.get("trainA") or "").strip()
            st = (qs.get("station") or "").strip().upper()
            stops = route_predict.upstream_stops(tr, st)[:-1] if st else data.get_route(tr)
            return reply(200, {
                "train": tr,
                "station": st or None,
                "stops": [
                    {k: s.get(k) for k in ("seq", "station", "name", "schedArr", "schedDep", "segKm")}
                    for s in stops
                ],
            })
        if method == "POST" and path.endswith("/tickets/parse"):
            try:
                req = json.loads(event.get("body") or "{}")
            except json.JSONDecodeError:
                raise BadRequest("Body must be JSON")
            if not isinstance(req, dict):
                raise BadRequest("Body must be a JSON object")
            return reply(200, ticket_ocr.parse_ticket(req))
        if method == "POST" and path.endswith("/replay/start"):
            try:
                req = json.loads(event.get("body") or "{}")
            except json.JSONDecodeError:
                raise BadRequest("Body must be JSON")
            out = replay.start_replay((req or {}).get("scenarioId"))
            if "error" in out:
                raise BadRequest(out["error"], 404)
            return reply(200, out)
        if method == "POST" and path.endswith("/replay/step"):
            try:
                req = json.loads(event.get("body") or "{}")
            except json.JSONDecodeError:
                raise BadRequest("Body must be JSON")
            sid = (req or {}).get("sessionId")
            if not sid:
                raise BadRequest("Missing sessionId")
            out = replay.step_replay(sid)
            if "error" in out:
                raise BadRequest(out["error"], 404)
            return reply(200, out)
        if method == "POST" and path.endswith("/rescue"):
            try:
                req = json.loads(event.get("body") or "{}")
            except json.JSONDecodeError:
                raise BadRequest("Body must be JSON")
            if not isinstance(req, dict):
                raise BadRequest("Body must be a JSON object")
            tr = str(req.get("trainA") or "").strip()
            dst = str(req.get("destination") or "").strip().upper()
            dt = str(req.get("date") or "").strip()
            if not tr or not dst or not dt:
                raise BadRequest("Missing fields: trainA, destination, date")
            try:
                date.fromisoformat(dt)
            except ValueError:
                raise BadRequest("date must look like 2026-12-18")
            delay = _int_field(req, "currentDelayMin", 0, 0, 1440)
            transfer = _int_field(req, "transferMin", 15, 0, 120)
            cs = str(req.get("currentStation") or "").strip().upper() or None
            out = route_predict.rescue_journey(tr, dst, dt, current_station=cs, current_delay_min=delay, transfer_min=transfer)
            if "error" in out:
                raise BadRequest(out["error"], 404)
            return reply(200, out)
        if method == "POST" and path.endswith("/plan"):
            try:
                req = json.loads(event.get("body") or "{}")
            except json.JSONDecodeError:
                raise BadRequest("Body must be JSON")
            if not isinstance(req, dict):
                raise BadRequest("Body must be a JSON object")
            src = str(req.get("source") or "").strip().upper()
            dst = str(req.get("destination") or "").strip().upper()
            dt = str(req.get("date") or "").strip()
            if not src or not dst or not dt:
                raise BadRequest("Missing fields: source, destination, date")
            if src == dst:
                raise BadRequest("Source and destination must be different stations")
            try:
                date.fromisoformat(dt)
            except ValueError:
                raise BadRequest("date must look like 2026-12-18")
            transfer = _int_field(req, "transferMin", 15, 0, 120)
            return reply(200, route_predict.plan_journeys(src, dst, dt, transfer))
        if method == "POST" and path.endswith("/assess"):
            try:
                req = json.loads(event.get("body") or "{}")
            except json.JSONDecodeError:
                raise BadRequest("Body must be JSON")
            if not isinstance(req, dict):
                raise BadRequest("Body must be a JSON object")
            return reply(200, assess(req))
        return reply(404, {"error": f"No route for {method} {path}"})
    except BadRequest as e:
        return reply(e.code, {"error": str(e)})
