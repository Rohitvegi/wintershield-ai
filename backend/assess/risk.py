"""WinterShield AI - connection risk rules.

No machine learning: the risk comes from last winter's real records.
Thresholds are our documented rule and are shown in the app.
"""

COMFORTABLE = "COMFORTABLE"
TIGHT = "TIGHT"
HIGH_RISK = "HIGH_RISK"
LIKELY_MISS = "LIKELY_MISS"
NOT_ENOUGH_DATA = "NOT_ENOUGH_DATA"


def risk_pct(days_failed, days_observed):
    """Share of past days on which the connection failed, in percent.

    Returns None when there is no history, so the app can say
    "not enough data" instead of showing a made-up number.
    """
    if not days_observed:
        return None
    return round(100 * days_failed / days_observed)


def live_margin(dep_b_min, typical_delay_b_min, arr_a_min, current_delay_a_min, transfer_min):
    """Minutes to spare at the junction, using the passenger's live input.

    All times are minutes after midnight (e.g. 10:40 -> 640).
    Margin = (Train B departure + its typical delay)
             - (Train A arrival + its current delay)
             - transfer time

    Handles connections across midnight: A arrives 23:50, B leaves 00:30
    is a 40-minute gap, not -1400. Connections are assumed to be within
    12 hours of each other.
    """
    margin = (dep_b_min + typical_delay_b_min) - (arr_a_min + current_delay_a_min) - transfer_min
    if margin < -720:
        margin += 1440
    elif margin > 720:
        margin -= 1440
    return margin


def status(risk, margin=None):
    """Turn a risk % (and optional live margin) into one of 4 statuses.

    <10% Comfortable, 10-30% Tight, 30-60% High risk,
    >60% or a negative live margin = Likely to miss.
    No history and no live delay = Not enough data (never a made-up answer).
    """
    if margin is not None and margin < 0:
        return LIKELY_MISS
    if risk is None:
        if margin is None:
            return NOT_ENOUGH_DATA
        return TIGHT if margin is not None and margin < 10 else COMFORTABLE
    if risk > 60:
        return LIKELY_MISS
    if risk >= 30:
        return HIGH_RISK
    if risk >= 10:
        return TIGHT
    return COMFORTABLE


def hhmm_to_min(text):
    """'10:40' -> 640. Raises ValueError for anything that isn't HH:MM."""
    h, m = str(text).strip().split(":")
    h, m = int(h), int(m)
    if not (0 <= h < 24 and 0 <= m < 60):
        raise ValueError("time must be HH:MM, got " + repr(text))
    return h * 60 + m
