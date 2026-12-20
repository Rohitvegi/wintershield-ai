"""Write SIMULATED sample tables to datasets/sample/ so the app runs before the real
data is built. Train numbers 9xxxx and names ending "(SAMPLE)" make them obvious;
every row is labelled SIMULATED and the app shows that label.

    python datasets/scripts/make_sample.py
"""
import csv
import random
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "sample"
STATION = "CNB"
random.seed(2026)

ROUTES = {  # final station -> downstream stops after CNB
    "NDLS": "ETW TDL ALJN GZB NDLS",
    "HWH": "FTP PRYJ MZP DDU GAYA ASN HWH",
    "LKO": "ON LKO",
    "BSB": "PRYJ JNH BSB",
    "LTT": "JHS BPL ET BSL NK LTT",
}

TRAINS = [  # number, name, arr, dep, final station
    ("90101", "Hill Mail (SAMPLE)", "05:10", "05:20", "LKO"),
    ("90102", "Ganga Express (SAMPLE)", "05:40", "05:50", "HWH"),
    ("90103", "Capital Express (SAMPLE)", "06:05", "06:15", "NDLS"),
    ("90104", "Doab Express (SAMPLE)", "06:40", "06:50", "NDLS"),
    ("90105", "Kashi Link (SAMPLE)", "07:10", "07:20", "BSB"),
    ("90106", "Sahyadri Express (SAMPLE)", "07:30", "07:45", "LTT"),
    ("90107", "Purvanchal Mail (SAMPLE)", "08:05", "08:15", "HWH"),
    ("90108", "Awadh Intercity (SAMPLE)", "08:30", "08:40", "LKO"),
    ("90109", "Yamuna Superfast (SAMPLE)", "09:10", "09:20", "NDLS"),
    ("90110", "Bundelkhand Express (SAMPLE)", "10:00", "10:10", "LTT"),
    ("90111", "Night Rider (SAMPLE)", "23:35", "23:45", "NDLS"),
    ("90112", "Midnight Mail (SAMPLE)", "00:20", "00:30", "HWH"),
]


def tmin(t):
    h, m = t.split(":")
    return int(h) * 60 + int(m)


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT / name}.csv")


timetable, delay = [], {}
for num, name, arr, dep, final in TRAINS:
    fog_med = random.choice([35, 50, 70, 95, 130])
    clear_med = random.choice([5, 10, 15, 25])
    delay[num] = (fog_med, clear_med)
    timetable.append({
        "pk": f"{STATION}#{num}", "station": STATION, "train": num, "name": name,
        "schedArr": arr, "schedDep": dep, "runs": 69,
        "arrDelayFogMed": fog_med, "arrDelayClearMed": clear_med,
        "arrDelayAllMed": round((fog_med + 2 * clear_med) / 3),
        "arrDelayFogP80": fog_med * 2, "arrDelayClearP80": clear_med * 3,
        "depDelayFogMed": fog_med, "depDelayClearMed": clear_med,
        "depDelayAllMed": round((fog_med + 2 * clear_med) / 3),
        "downstream": ROUTES[final], "finalStation": final, "label": "SIMULATED",
    })

connections = []
for a_num, a_name, a_arr, _, a_final in TRAINS:
    for b_num, b_name, _, b_dep, b_final in TRAINS:
        gap = (tmin(b_dep) - tmin(a_arr)) % 1440
        if a_num == b_num or a_final == b_final or not 30 <= gap <= 240:
            continue
        fog_days, clear_days = random.randint(18, 26), random.randint(35, 45)
        slack = gap - 15
        clear_p = min(0.3, max(0.0, delay[a_num][1] / max(slack, 1) * 0.3))
        fog_p = min(0.9, max(clear_p + 0.03, (delay[a_num][0] - 0.3 * delay[b_num][0]) / max(slack, 1) * 0.6))
        fog_failed = round(fog_days * fog_p)
        clear_failed = round(clear_days * clear_p)
        connections.append({
            "pk": f"{STATION}#{a_num}#{b_num}", "station": STATION,
            "trainA": a_num, "nameA": a_name, "trainB": b_num, "nameB": b_name,
            "arrA": a_arr, "depB": b_dep, "gapMin": gap,
            "fogDays": fog_days, "fogFailed": fog_failed,
            "clearDays": clear_days, "clearFailed": clear_failed,
            "allDays": fog_days + clear_days, "allFailed": fog_failed + clear_failed,
            "typicalDelayB": round((delay[b_num][0] + 2 * delay[b_num][1]) / 3),
            "medianMarginMin": slack - delay[a_num][1],
            "period": "SAMPLE (not real data)", "label": "SIMULATED",
        })

write("timetable", timetable)
write("connections", connections)
