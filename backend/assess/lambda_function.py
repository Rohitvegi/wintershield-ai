"""WinterShield AI - POST /assess (hello-world version for Thursday).

Returns SAMPLE data so the frontend can be built today.
Friday: replace SAMPLE_HISTORY with a DynamoDB lookup.
"""
import json

from risk import hhmm_to_min, live_margin, risk_pct, status

CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "content-type",
    "Access-Control-Allow-Methods": "POST,OPTIONS",
    "Content-Type": "application/json",
}

# SAMPLE values for testing only - NOT real railway data.
SAMPLE_SCHEDULE = {"arrA": "10:00", "depB": "10:40", "typicalDelayB": 0}
SAMPLE_HISTORY = {"fogDays": 20, "fogFailed": 8, "clearDays": 40, "clearFailed": 2}
SAMPLE_FOG_LIKELY = True


def reply(code, body):
    return {"statusCode": code, "headers": CORS, "body": json.dumps(body)}


def lambda_handler(event, context):
    # HTTP API (payload v2) puts the method under requestContext.http;
    # REST API (payload v1) puts it in httpMethod. Accept both.
    method = (
        event.get("httpMethod")
        or event.get("requestContext", {}).get("http", {}).get("method")
        or "POST"
    )
    if method == "OPTIONS":
        return reply(204, {})

    try:
        req = json.loads(event.get("body") or "{}")
    except json.JSONDecodeError:
        return reply(400, {"error": "Body must be JSON"})

    missing = [k for k in ("trainA", "trainB", "station", "date") if not req.get(k)]
    if missing:
        return reply(400, {"error": "Missing fields: " + ", ".join(missing)})

    try:
        transfer = int(req.get("transferMin", 15))
        delay_a = None if req.get("currentDelayA") in (None, "") else int(req["currentDelayA"])
    except (TypeError, ValueError):
        return reply(400, {"error": "transferMin and currentDelayA must be whole minutes"})
    if not 0 <= transfer <= 120:
        return reply(400, {"error": "transferMin must be between 0 and 120"})
    h = SAMPLE_HISTORY
    risk = risk_pct(h["fogFailed"], h["fogDays"]) if SAMPLE_FOG_LIKELY else risk_pct(h["clearFailed"], h["clearDays"])

    margin = None
    if delay_a is not None:
        margin = live_margin(
            hhmm_to_min(SAMPLE_SCHEDULE["depB"]),
            SAMPLE_SCHEDULE["typicalDelayB"],
            hhmm_to_min(SAMPLE_SCHEDULE["arrA"]),
            delay_a,
            transfer,
        )

    return reply(200, {
        "status": status(risk, margin),
        "riskPct": risk,
        "marginMin": margin,
        "history": {**h, "label": "SIMULATED"},
        "fogTonight": {"fogLikely": SAMPLE_FOG_LIKELY, "label": "SIMULATED"},
        "transfer": {"minutes": transfer, "label": "ESTIMATE"},
        "alternatives": [{"train": "SAMPLE", "departs": "12:00", "label": "SIMULATED"}],
        "explanation": {
            "en": "Sample answer: real numbers arrive on Friday.",
            "hi": "Sample answer: asli aankde Shukravar ko aayenge.",
        },
        "request": req,
    })
