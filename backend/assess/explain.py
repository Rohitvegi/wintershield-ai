"""WinterShield AI - the plain-language answer, in English and Hindi.

A fixed template always works. If BEDROCK_MODEL_ID is set (on AWS), Amazon Bedrock
rewrites the same facts more naturally; any error falls back to the template.
Bedrock is told to add no numbers of its own, and its answer is rejected if it does.
"""
import json
import os
import re

STATUS_EN = {
    "COMFORTABLE": "You should make this connection comfortably.",
    "TIGHT": "This connection is tight.",
    "HIGH_RISK": "There is a high risk of missing this connection.",
    "LIKELY_MISS": "You are likely to miss this connection.",
    "NOT_ENOUGH_DATA": "We don't have enough records to judge this connection.",
}
STATUS_HI = {
    "COMFORTABLE": "आप यह कनेक्शन आराम से पकड़ लेंगे।",
    "TIGHT": "इस कनेक्शन में समय कम है।",
    "HIGH_RISK": "यह कनेक्शन छूटने का खतरा ज़्यादा है।",
    "LIKELY_MISS": "यह कनेक्शन शायद छूट जाएगा।",
    "NOT_ENOUGH_DATA": "इस कनेक्शन को परखने के लिए पर्याप्त रिकॉर्ड नहीं हैं।",
}


def template(facts):
    s, h = facts["status"], facts.get("history") or {}
    en, hi = [STATUS_EN[s]], [STATUS_HI[s]]

    basis = h.get("basis")
    if basis and h.get("days"):
        kind_en = {"fog": "foggy", "clear": "clear", "all": "winter"}[basis]
        kind_hi = {"fog": "कोहरे वाले ", "clear": "साफ़ मौसम वाले ", "all": ""}[basis]
        en.append(f"Last winter it failed on {h['failed']} of {h['days']} {kind_en} days ({facts['riskPct']}%).")
        hi.append(f"पिछली सर्दियों में यह {h['days']} {kind_hi}दिनों में से {h['failed']} दिन छूटा ({facts['riskPct']}%)।")

    fog = facts.get("fogLikely")
    if fog is True:
        en.append("Fog is forecast for your journey night.")
        hi.append("आपकी यात्रा की रात कोहरे का पूर्वानुमान है।")
    elif fog is False:
        en.append("No fog is forecast for your journey night.")
        hi.append("आपकी यात्रा की रात कोहरे का पूर्वानुमान नहीं है।")

    m = facts.get("marginMin")
    if facts.get("leavesBeforeArrival"):
        en.append("On the timetable, Train B leaves before Train A arrives, so this is not a workable change.")
        hi.append("समय-सारणी के अनुसार ट्रेन B, ट्रेन A के पहुँचने से पहले ही निकल जाती है, इसलिए यह कनेक्शन संभव नहीं है।")
    elif m is not None:
        if m >= 0:
            en.append(f"You would have about {m} minutes to spare after the platform change.")
            hi.append(f"प्लेटफ़ॉर्म बदलने के बाद आपके पास लगभग {m} मिनट बचेंगे।")
        else:
            en.append(f"You would be about {-m} minutes short after the platform change.")
            hi.append(f"प्लेटफ़ॉर्म बदलने के बाद आप लगभग {-m} मिनट पीछे रहेंगे।")

    alt = facts.get("firstAlternative")
    if alt and s in ("HIGH_RISK", "LIKELY_MISS"):
        en.append(f"Back-up: train {alt['train']} leaves at {alt['departs']}.")
        hi.append(f"विकल्प: ट्रेन {alt['train']} {alt['departs']} बजे निकलती है।")
    return {"en": " ".join(en), "hi": " ".join(hi), "source": "template"}


def _numbers(text):
    return set(re.findall(r"\d+", text))


def explain(facts):
    base = template(facts)
    model = os.environ.get("BEDROCK_MODEL_ID")
    if not model:
        return base
    try:
        import boto3

        prompt = (
            "Rewrite these two short passenger messages so they read naturally. "
            "Keep every number exactly as given and add no new numbers or facts. "
            "Reply with JSON only: {\"en\": \"...\", \"hi\": \"...\"} (hi in Devanagari Hindi).\n\n"
            f"EN: {base['en']}\nHI: {base['hi']}"
        )
        client = boto3.client("bedrock-runtime")
        resp = client.converse(
            modelId=model,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": 400, "temperature": 0.2},
        )
        text = resp["output"]["message"]["content"][0]["text"]
        out = json.loads(text[text.index("{"): text.rindex("}") + 1])
        allowed = _numbers(base["en"]) | _numbers(base["hi"])
        if _numbers(out["en"]) - allowed or _numbers(out["hi"]) - allowed:
            return base  # Bedrock invented a number: never show it
        return {"en": out["en"], "hi": out["hi"], "source": "bedrock"}
    except Exception:
        return base
