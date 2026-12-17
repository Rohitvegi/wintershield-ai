"""Quick checks for the assess Lambda. Run: python3 test_assess.py"""
import json

from lambda_function import lambda_handler
from risk import NOT_ENOUGH_DATA, hhmm_to_min, live_margin, status


def call(body, v1=False, method="POST"):
    event = {"httpMethod": method} if v1 else {"requestContext": {"http": {"method": method}}}
    event["body"] = json.dumps(body) if body is not None else None
    out = lambda_handler(event, None)
    return out["statusCode"], json.loads(out["body"])


BASE = {"trainA": "12303", "trainB": "12301", "station": "CNB", "date": "2026-12-18"}

code, body = call(BASE)
assert code == 200 and body["status"] == "HIGH_RISK" and body["riskPct"] == 40, body
code, body = call({**BASE, "currentDelayA": 45})
assert body["status"] == "LIKELY_MISS" and body["marginMin"] == -20, body
assert call({"trainA": "1"})[0] == 400
assert call({**BASE, "transferMin": "abc"})[0] == 400
assert call({**BASE, "currentDelayA": "late"})[0] == 400
assert call(None, method="OPTIONS")[0] == 204
assert call(None, v1=True, method="OPTIONS")[0] == 204          # REST API style
assert live_margin(hhmm_to_min("00:30"), 0, hhmm_to_min("23:50"), 0, 15) == 25   # across midnight
assert live_margin(hhmm_to_min("10:40"), 0, hhmm_to_min("10:00"), 0, 15) == 25
assert status(None, None) == NOT_ENOUGH_DATA
assert status(None, 5) == "TIGHT" and status(None, -1) == "LIKELY_MISS"
for bad in ("25:00", "10-40", "ab:cd"):
    try:
        hhmm_to_min(bad)
        raise AssertionError(bad)
    except ValueError:
        pass
print("All checks passed")
