"""Train and evaluate WinterShield's route segment speed & delay-recovery models.

Trains on winter 2025-26 segment runs (split == 'train') using telescoping
station-to-station net delay change (`net_arr_delta_min`), which captures both:
  1. Weather-driven track speed drops (visibility, humidity, wind, precip)
  2. Schedule slack & halt-time delay recovery later on the route

Evaluates out-of-time on Dec 2026 (split == 'test') for both single segments and
multi-stop route rollouts to CNB (4-6 stops upstream), comparing against Timetable,
Carry-Forward Delay, and Single-Station CNB baselines.

Exports:
  - code/ml/models/delay_prediction/segment_models.joblib (sklearn P50 + P85 GBDT)
  - datasets/processed/route_model.json (compact pure-Python lookup + recovery table)
  - code/ml/evaluation/eval_report.json
"""
import json
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "datasets" / "processed"
MODEL_DIR = ROOT / "code" / "ml" / "models" / "delay_prediction"
EVAL_DIR = ROOT / "code" / "ml" / "evaluation"

TIER_NUM = {"LOCAL": 0, "OTHER": 1, "EXPRESS": 2, "PREMIUM": 3}

FEATURES = [
    "dist_km",
    "sched_run_min",
    "sched_speed_kmh",
    "halt_sched_min",
    "entry_delay_min",
    "route_progress",
    "dep_hour",
    "tier_num",
    "visibility_m",
    "rel_humidity",
    "dew_spread_c",
    "temp_c",
    "wind_kmh",
    "precip_mm",
    "seg_med_delta",
    "seg_p20_delta",
    "train_seg_med_delta",
]


def add_segment_priors(train_df, test_df):
    """Compute per-(from, to) and per-(train, from, to) priors strictly from train_df."""
    pair_stats = (
        train_df.groupby(["from_station", "to_station"])["net_arr_delta_min"]
        .agg(
            seg_runs="count",
            seg_med_delta="median",
            seg_mean_delta=lambda s: float(s.clip(-30, 90).mean()),
            seg_p20_delta=lambda s: float(np.quantile(s, 0.2)),
            seg_p80_delta=lambda s: float(np.quantile(s, 0.8)),
        )
        .reset_index()
    )
    train_pair_stats = (
        train_df.groupby(["train_number", "from_station", "to_station"])["net_arr_delta_min"]
        .agg(
            train_seg_runs="count",
            train_seg_med_delta="median",
            train_seg_mean_delta=lambda s: float(s.clip(-30, 90).mean()),
        )
        .reset_index()
    )
    train_pair_stats = train_pair_stats[train_pair_stats["train_seg_runs"] >= 5].drop(columns=["train_seg_runs"])

    global_med = float(train_df["net_arr_delta_min"].median())
    global_mean = float(train_df["net_arr_delta_min"].clip(-30, 90).mean())
    global_p20 = float(np.quantile(train_df["net_arr_delta_min"], 0.2))
    global_p80 = float(np.quantile(train_df["net_arr_delta_min"], 0.8))

    def attach(df):
        out = df.merge(pair_stats, on=["from_station", "to_station"], how="left")
        out = out.merge(train_pair_stats, on=["train_number", "from_station", "to_station"], how="left")
        out["seg_med_delta"] = out["seg_med_delta"].fillna(global_med)
        out["seg_mean_delta"] = out["seg_mean_delta"].fillna(global_mean)
        out["seg_p20_delta"] = out["seg_p20_delta"].fillna(global_p20)
        out["seg_p80_delta"] = out["seg_p80_delta"].fillna(global_p80)
        out["train_seg_med_delta"] = out["train_seg_med_delta"].fillna(out["seg_med_delta"])
        out["train_seg_mean_delta"] = out["train_seg_mean_delta"].fillna(out["seg_mean_delta"])
        out["seg_runs"] = out["seg_runs"].fillna(0)
        out["halt_sched_min"] = out["halt_sched_min"].fillna(0.0).clip(0.0, 120.0)
        out["entry_delay_min"] = out["prev_arr_delay_min"]
        return out

    return attach(train_df), attach(test_df), pair_stats, train_pair_stats, (global_med, global_mean, global_p20, global_p80)


def fit_models(train_df):
    valid = train_df["net_arr_delta_min"].notna()
    X = train_df.loc[valid, FEATURES]
    y = train_df.loc[valid, "net_arr_delta_min"].clip(-90, 180)
    m50 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.5, max_depth=6, max_iter=250, learning_rate=0.05, random_state=42
    )
    m85 = HistGradientBoostingRegressor(
        loss="quantile", quantile=0.85, max_depth=6, max_iter=250, learning_rate=0.05, random_state=42
    )
    m50.fit(X, y)
    m85.fit(X, y)
    return m50, m85


def build_compact_route_model(train_df, pair_stats, train_pair_stats, global_stats):
    """Build a lightweight pure-Python calibrated lookup + weather/recovery table for Lambda."""
    df = train_df[train_df["net_arr_delta_min"].notna()].copy()
    df["vis_bucket"] = pd.cut(
        df["visibility_m"].fillna(5000),
        [-1, 200, 500, 1000, 5000, 1e9],
        labels=["dense_fog", "fog", "mist", "haze", "clear"],
    ).astype(str)
    df["late_bucket"] = np.where(df["entry_delay_min"] >= 30, "late", np.where(df["entry_delay_min"] >= 10, "moderate", "ontime"))
    df["stage"] = pd.cut(df["route_progress"], [-0.01, 0.4, 0.75, 1.01], labels=["early", "mid", "late_stage"]).astype(str)

    df["residual_min"] = df["net_arr_delta_min"] - df["train_seg_med_delta"]
    df["residual_mean_min"] = (df["net_arr_delta_min"] - df["train_seg_mean_delta"]).clip(-25, 60)
    df["speed_ratio"] = (df["actual_speed_kmh"] / df["sched_speed_kmh"].clip(lower=5.0)).clip(0.2, 1.8)

    wx_table = {}
    for (vb, lb, st), g in df.groupby(["vis_bucket", "late_bucket", "stage"]):
        if len(g) < 15:
            continue
        wx_table[f"{vb}|{lb}|{st}"] = {
            "n": int(len(g)),
            "extraMedMin": round(float(g["residual_min"].median()), 2),
            "extraMeanMin": round(float(g["residual_mean_min"].mean()), 2),
            "extraP85Min": round(float(np.quantile(g["residual_min"], 0.85)), 2),
            "speedRatioMed": round(float(g["speed_ratio"].median()), 3),
        }

    vis_only = {}
    for vb, g in df.groupby("vis_bucket"):
        vis_only[vb] = {
            "n": int(len(g)),
            "extraMedMin": round(float(g["residual_min"].median()), 2),
            "extraMeanMin": round(float(g["residual_mean_min"].mean()), 2),
            "extraP85Min": round(float(np.quantile(g["residual_min"], 0.85)), 2),
            "speedRatioMed": round(float(g["speed_ratio"].median()), 3),
        }

    pair_map = {}
    for _, r in pair_stats[pair_stats["seg_runs"] >= 5].iterrows():
        pair_map[f"{r['from_station']}->{r['to_station']}"] = {
            "medDelta": round(float(r["seg_med_delta"]), 1),
            "meanDelta": round(float(r["seg_mean_delta"]), 1),
            "p20Delta": round(float(r["seg_p20_delta"]), 1),
            "p80Delta": round(float(r["seg_p80_delta"]), 1),
            "runs": int(r["seg_runs"]),
        }

    train_pair_map = {}
    for _, r in train_pair_stats.iterrows():
        train_pair_map[f"{r['train_number']}#{r['from_station']}->{r['to_station']}"] = round(float(r["train_seg_med_delta"]), 1)

    train_pair_mean_map = {}
    for _, r in train_pair_stats.iterrows():
        train_pair_mean_map[f"{r['train_number']}#{r['from_station']}->{r['to_station']}"] = round(float(r["train_seg_mean_delta"]), 1)

    wx_only_tier = {}
    for (tier, vb, lb), g in df.groupby(["tier", "vis_bucket", "late_bucket"]):
        if len(g) >= 20:
            wx_only_tier[f"{tier}|{vb}|{lb}"] = {
                "n": int(len(g)),
                "extraMedMin": round(float(g["residual_min"].median()), 2),
                "extraMeanMin": round(float(g["residual_mean_min"].mean()), 2),
                "extraP85Min": round(float(np.quantile(g["residual_min"], 0.85)), 2),
            }

    return {
        "version": 4,
        "global": {
            "medDelta": round(global_stats[0], 2),
            "meanDelta": round(global_stats[1], 2),
            "p20Delta": round(global_stats[2], 2),
            "p80Delta": round(global_stats[3], 2),
        },
        "weatherBuckets": wx_table,
        "tierWeatherBuckets": wx_only_tier,
        "visFallback": vis_only,
        "segmentPriors": pair_map,
        "trainSegmentPriors": train_pair_map,
        "trainSegmentMeanPriors": train_pair_mean_map,
    }


def predict_compact_delta(row, route_model):
    tkey = f"{row.get('train_number', '')}#{row['from_station']}->{row['to_station']}"
    skey = f"{row['from_station']}->{row['to_station']}"
    pair = route_model["segmentPriors"].get(skey)
    base = route_model["trainSegmentPriors"].get(tkey)
    if base is None:
        base = pair["medDelta"] if pair else route_model["global"]["medDelta"]

    vis = row.get("visibility_m")
    if vis is None or pd.isna(vis):
        vb = "clear"
    elif vis < 200:
        vb = "dense_fog"
    elif vis < 500:
        vb = "fog"
    elif vis < 1000:
        vb = "mist"
    elif vis < 5000:
        vb = "haze"
    else:
        vb = "clear"
    ed = row["entry_delay_min"]
    lb = "late" if ed >= 30 else "moderate" if ed >= 10 else "ontime"
    rp = row["route_progress"]
    st = "early" if rp <= 0.4 else "mid" if rp <= 0.75 else "late_stage"
    tier = row.get("tier") or "EXPRESS"
    adj = (
        route_model.get("tierWeatherBuckets", {}).get(f"{tier}|{vb}|{lb}")
        or route_model["weatherBuckets"].get(f"{vb}|{lb}|{st}")
        or route_model["visFallback"].get(vb)
        or {"extraMedMin": 0.0, "extraP85Min": 6.0}
    )
    p50 = base + adj["extraMedMin"]
    p85 = max(p50 + 2.0, base + adj["extraP85Min"])
    return p50, p85


def evaluate_rollouts(test_df, m50, route_model, cnb_med_by_train):
    """Simulate real Dec 2026 journeys arriving at CNB from 4-6 stops upstream."""
    wx_cols = ["visibility_m", "rel_humidity", "dew_spread_c", "temp_c", "wind_kmh", "precip_mm"]
    wx_lookup = (
        test_df.dropna(subset=["visibility_m"])
        .drop_duplicates(["to_station", "arr_hour"])
        .set_index(["to_station", "arr_hour"])[wx_cols]
        .to_dict("index")
    )

    actual_errs_tt, actual_errs_cf, actual_errs_cnb, actual_errs_ml, actual_errs_compact = [], [], [], [], []
    within15_cf, within15_cnb, within15_ml, within15_compact = [], [], [], []

    for (train, sdate), g in test_df.groupby(["train_number", "start_date"]):
        g = g.sort_values("seq_from").reset_index(drop=True)
        cnb_rows = g.index[g["to_station"] == "CNB"].tolist()
        if not cnb_rows:
            continue
        end_idx = cnb_rows[0]
        start_idx = max(0, end_idx - 5)
        if end_idx - start_idx < 2:
            continue
        sub = g.iloc[start_idx : end_idx + 1].copy()

        d0 = float(sub.iloc[0]["prev_arr_delay_min"])
        actual_cnb_delay = float(sub.iloc[-1]["next_arr_delay_min"])
        if pd.isna(d0) or pd.isna(actual_cnb_delay):
            continue

        cur_delay_ml = d0
        cur_delay_cmp = d0

        # Batch feature frames for speed? No, iterative because ETA depends on cur_delay!
        for _, row in sub.iterrows():
            eta_ml = row["sched_arr_next"] + pd.Timedelta(minutes=cur_delay_ml)
            wx = wx_lookup.get((row["to_station"], eta_ml.floor("h"))) or {c: row.get(c) for c in wx_cols}
            feat = {
                "dist_km": row["dist_km"],
                "sched_run_min": row["sched_run_min"],
                "sched_speed_kmh": row["sched_speed_kmh"],
                "halt_sched_min": row["halt_sched_min"],
                "entry_delay_min": cur_delay_ml,
                "route_progress": row["route_progress"],
                "dep_hour": (row["sched_dep"] + pd.Timedelta(minutes=cur_delay_ml)).hour,
                "tier_num": row["tier_num"],
                "visibility_m": wx.get("visibility_m"),
                "rel_humidity": wx.get("rel_humidity"),
                "dew_spread_c": wx.get("dew_spread_c"),
                "temp_c": wx.get("temp_c"),
                "wind_kmh": wx.get("wind_kmh"),
                "precip_mm": wx.get("precip_mm"),
                "seg_med_delta": row["seg_med_delta"],
                "seg_p20_delta": row["seg_p20_delta"],
                "train_seg_med_delta": row["train_seg_med_delta"],
            }
            delta_ml = float(m50.predict(pd.DataFrame([feat]))[0])
            cur_delay_ml = max(-15.0, cur_delay_ml + delta_ml)

            eta_cmp = row["sched_arr_next"] + pd.Timedelta(minutes=cur_delay_cmp)
            wx_c = wx_lookup.get((row["to_station"], eta_cmp.floor("h"))) or {c: row.get(c) for c in wx_cols}
            cmp_row = {
                "train_number": train,
                "from_station": row["from_station"],
                "to_station": row["to_station"],
                "entry_delay_min": cur_delay_cmp,
                "route_progress": row["route_progress"],
                "tier": row["tier"],
                "visibility_m": wx_c.get("visibility_m"),
            }
            delta_cmp, _ = predict_compact_delta(cmp_row, route_model)
            cur_delay_cmp = max(-15.0, cur_delay_cmp + delta_cmp)

        cnb_static = float(cnb_med_by_train.get(train, 25.0))
        actual_errs_tt.append(abs(0.0 - actual_cnb_delay))
        actual_errs_cf.append(abs(d0 - actual_cnb_delay))
        actual_errs_cnb.append(abs(cnb_static - actual_cnb_delay))
        actual_errs_ml.append(abs(cur_delay_ml - actual_cnb_delay))
        actual_errs_compact.append(abs(cur_delay_cmp - actual_cnb_delay))

        within15_cf.append(abs(d0 - actual_cnb_delay) <= 15)
        within15_cnb.append(abs(cnb_static - actual_cnb_delay) <= 15)
        within15_ml.append(abs(cur_delay_ml - actual_cnb_delay) <= 15)
        within15_compact.append(abs(cur_delay_cmp - actual_cnb_delay) <= 15)

    return {
        "journeysEvaluated": len(actual_errs_ml),
        "maeMin": {
            "timetableBaseline": round(float(np.mean(actual_errs_tt)), 2),
            "carryForwardCurrentDelay": round(float(np.mean(actual_errs_cf)), 2),
            "singleStationCNBMedian": round(float(np.mean(actual_errs_cnb)), 2),
            "routeRolloutCompact": round(float(np.mean(actual_errs_compact)), 2),
            "routeRolloutGBDT": round(float(np.mean(actual_errs_ml)), 2),
        },
        "within15MinPct": {
            "carryForwardCurrentDelay": round(100 * float(np.mean(within15_cf)), 1),
            "singleStationCNBMedian": round(100 * float(np.mean(within15_cnb)), 1),
            "routeRolloutCompact": round(100 * float(np.mean(within15_compact)), 1),
            "routeRolloutGBDT": round(100 * float(np.mean(within15_ml)), 1),
        },
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    segs = pd.read_parquet(DATA / "segments.parquet")
    if (DATA / "network.db").exists():
        con = sqlite3.connect(DATA / "network.db")
        tiers = pd.read_sql("SELECT train, tier FROM trains", con).set_index("train")["tier"].to_dict()
        con.close()
        segs["tier"] = segs["train_number"].map(tiers).fillna("OTHER")
    else:
        segs["tier"] = "OTHER"
    segs["tier_num"] = segs["tier"].map(TIER_NUM).fillna(1).astype(int)
    # Preprocessing quality filters on training set: exclude reversed timestamps & |delay jump| >= 120m (DELAY_JUMP_MIN)
    segs = segs[
        segs["net_arr_delta_min"].between(-90, 119.9)
        & (segs["from_station"] != segs["to_station"])
    ].copy()

    train_df = segs[segs["split"] == "train"].copy()
    test_df = segs[segs["split"] == "test"].copy()
    train_df, test_df, pair_stats, train_pair_stats, global_stats = add_segment_priors(train_df, test_df)

    print(f"Training telescoping GBDT quantile models on {len(train_df):,} winter segments...", flush=True)
    m50, m85 = fit_models(train_df)

    valid_test = test_df["net_arr_delta_min"].notna()
    y_test = test_df.loc[valid_test, "net_arr_delta_min"].clip(-90, 180)
    pred50 = m50.predict(test_df.loc[valid_test, FEATURES])
    pred85 = m85.predict(test_df.loc[valid_test, FEATURES])
    seg_mae = mean_absolute_error(y_test, pred50)
    seg_base_mae = mean_absolute_error(y_test, test_df.loc[valid_test, "seg_med_delta"])
    cov85 = float((y_test <= pred85).mean())
    print(f"Segment-level Dec 2026 MAE: GBDT={seg_mae:.2f} min vs Prior-only={seg_base_mae:.2f} min | P85 coverage={100*cov85:.1f}%")

    route_model = build_compact_route_model(train_df, pair_stats, train_pair_stats, global_stats)
    (DATA / "route_model.json").write_text(json.dumps(route_model, indent=2))
    joblib.dump({"m50": m50, "m85": m85, "features": FEATURES}, MODEL_DIR / "segment_models.joblib")

    tt = pd.read_csv(DATA / "timetable.csv", dtype={"train": str})
    cnb_med = dict(zip(tt["train"], tt["arrDelayAllMed"].fillna(20)))
    rollout = evaluate_rollouts(test_df, m50, route_model, cnb_med)
    print("Multi-stop route rollout to CNB (Dec 2026 out-of-time):", json.dumps(rollout, indent=2))

    report = {
        "trainSegments": len(train_df),
        "testSegments": int(valid_test.sum()),
        "segmentLevel": {
            "gbdtMaeMin": round(float(seg_mae), 2),
            "priorOnlyMaeMin": round(float(seg_base_mae), 2),
            "p85CoveragePct": round(100 * cov85, 1),
        },
        "routeRolloutCNB": rollout,
    }
    (EVAL_DIR / "eval_report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved model artifacts -> {MODEL_DIR}, {DATA / 'route_model.json'}, {EVAL_DIR / 'eval_report.json'}")


if __name__ == "__main__":
    main()
