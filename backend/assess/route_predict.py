"""WinterShield AI - pan-India spatio-temporal route weather, interchange & rescue engine.

Capabilities across all 11,002 trains in network.db (or route_stops.csv fallback):
  1. `rollout_route(...)`: segment-by-segment weather & recovery rollout to a junction.
  2. `plan_journeys(src, dst, date)`: all direct trains + multi-train 1-hop interchanges
     via ANY hub station across India, ranked by live weather-predicted arrival.
  3. `rescue_journey(trainA, dst, date, current_station, current_delay)`: for a delayed
     train you are already taking, finds intermediate stations where switching to another
     train gets you to `dst` earlier than staying on board.
"""
from datetime import date, datetime, time as dt_time, timedelta

import data
import ensemble_infer
import fog as fog_forecast
from risk import hhmm_to_min, live_margin, risk_pct, status


def _vis_bucket(vis_m):
    if vis_m is None:
        return "clear"
    if vis_m < 200:
        return "dense_fog"
    if vis_m < 500:
        return "fog"
    if vis_m < 1000:
        return "mist"
    if vis_m < 5000:
        return "haze"
    return "clear"


def _safe_hhmm(t_str, default="06:00"):
    try:
        return hhmm_to_min(t_str)
    except Exception:
        return hhmm_to_min(default)


def upstream_stops(train, junction="CNB"):
    stops = data.get_route(train)
    if not stops:
        return []
    codes = [s["station"] for s in stops]
    if junction not in codes:
        return []
    return stops[: codes.index(junction) + 1]


def _anchor_datetimes(stops, anchor_idx, anchor_date_str, use_dep=False):
    day = date.fromisoformat(anchor_date_str)
    n = len(stops)
    arr_dts = [None] * n
    dep_dts = [None] * n

    anchor = stops[anchor_idx]
    t_str = (anchor.get("schedDep") or anchor.get("schedArr")) if use_dep else (anchor.get("schedArr") or anchor.get("schedDep"))
    t_min = _safe_hhmm(t_str)
    halt0 = float(anchor.get("haltMin") or 2.0)
    if use_dep:
        dep_dts[anchor_idx] = datetime.combine(day, dt_time(t_min // 60, t_min % 60))
        arr_dts[anchor_idx] = dep_dts[anchor_idx] - timedelta(minutes=halt0)
    else:
        arr_dts[anchor_idx] = datetime.combine(day, dt_time(t_min // 60, t_min % 60))
        dep_dts[anchor_idx] = arr_dts[anchor_idx] + timedelta(minutes=halt0)

    for i in range(anchor_idx - 1, -1, -1):
        run_min = float(stops[i].get("schedRunMin") or 30.0)
        halt_min = float(stops[i].get("haltMin") or 2.0)
        dep_dts[i] = arr_dts[i + 1] - timedelta(minutes=run_min)
        arr_dts[i] = dep_dts[i] - timedelta(minutes=halt_min)

    for i in range(anchor_idx + 1, n):
        run_min = float(stops[i - 1].get("schedRunMin") or 30.0)
        halt_min = float(stops[i].get("haltMin") or 2.0)
        arr_dts[i] = dep_dts[i - 1] + timedelta(minutes=run_min)
        dep_dts[i] = arr_dts[i] + timedelta(minutes=halt_min)

    return arr_dts, dep_dts


def _rollout_slice(train, stops, roll_start_idx, report_start_idx, end_idx, arr_dts, start_delay_min, model, wx_by_station, tier="EXPRESS", category="SUF"):
    total_route_stops = len(stops)
    cur_p50 = float(start_delay_min)
    cur_p85 = float(start_delay_min)
    prev_1 = float(start_delay_min)
    prev_2 = float(start_delay_min)
    cum_fog_exp = 0.0
    use_lgb = bool(data._db() is not None and ensemble_infer.is_loaded())
    delay_at_report_start = None
    total_recovery = 0.0
    total_loss = 0.0
    wx_hits = 0
    foggy_stops = 0
    min_vis = None
    timeline = []

    for idx in range(roll_start_idx, end_idx):
        if idx == report_start_idx:
            delay_at_report_start = cur_p50
        s_from = stops[idx]
        s_to = stops[idx + 1]
        sched_arr_next = arr_dts[idx + 1]
        eta_p50 = sched_arr_next + timedelta(minutes=cur_p50)

        wx = fog_forecast.weather_at_hour(wx_by_station.get(s_to["station"]), eta_p50)
        vis_m = wx.get("visibilityM") if wx else None
        vb = _vis_bucket(vis_m)
        lb = "late" if cur_p50 >= 30 else "moderate" if cur_p50 >= 10 else "ontime"
        rp = (s_to.get("seq") or (idx + 2)) / max(total_route_stops, 1)
        st = "early" if rp <= 0.4 else "mid" if rp <= 0.75 else "late_stage"

        lgb_res = None
        if use_lgb:
            dep_dt_cur = (arr_dts[idx] + timedelta(minutes=float(s_from.get("haltMin") or 2.0) + cur_p50))
            lgb_res = ensemble_infer.predict_next_stop(
                train_number=train,
                category=category,
                from_station=s_from["station"],
                to_station=s_to["station"],
                seq=int(s_from.get("seq") or (idx + 1)),
                dep_dt=dep_dt_cur,
                scheduled_run_min=float(s_from.get("schedRunMin") or 30.0),
                current_delay_min=cur_p50,
                prev_1_delay_min=prev_1,
                prev_2_delay_min=prev_2,
                wx=wx,
                cum_prev_fog_exposure_min=cum_fog_exp,
            )

        if lgb_res is not None:
            nxt_p50, nxt_p90, f_exp = lgb_res
            nxt_p50 = max(-5.0, float(nxt_p50))
            delta_p50 = nxt_p50 - cur_p50
            delta_p85 = max(delta_p50 + 2.0, float(nxt_p90) - cur_p85)
            prev_2, prev_1 = prev_1, cur_p50
            cur_p50 = nxt_p50
            cur_p85 = max(cur_p50, float(nxt_p90))
            cum_fog_exp += f_exp
        else:
            # Fallback pure-Python route prior + weather-bucket model
            base = data.get_segment_prior(train, s_from["station"], s_to["station"])
            if base is None:
                tkey = f"{train}#{s_from['station']}->{s_to['station']}"
                skey = f"{s_from['station']}->{s_to['station']}"
                pair = model["segmentPriors"].get(skey)
                base = model.get("trainSegmentMeanPriors", {}).get(tkey)
                if base is None:
                    base = model["trainSegmentPriors"].get(tkey)
                if base is None:
                    base = pair.get("meanDelta", pair["medDelta"]) if pair else model["global"].get("meanDelta", model["global"]["medDelta"])

            adj = (
                model.get("tierWeatherBuckets", {}).get(f"{tier}|{vb}|{lb}")
                or model["weatherBuckets"].get(f"{vb}|{lb}|{st}")
                or model["visFallback"].get(vb)
                or {"extraMeanMin": 0.0, "extraMedMin": 0.0, "extraP85Min": 6.0}
            )
            delta_p50 = float(base) + float(adj.get("extraMeanMin", adj.get("extraMedMin", 0.0)))
            delta_p85 = max(delta_p50 + 2.0, float(base) + float(adj["extraP85Min"]))
            prev_2, prev_1 = prev_1, cur_p50
            cur_p50 = max(-5.0, cur_p50 + delta_p50)
            cur_p85 = max(cur_p50, cur_p85 + delta_p85)

        if idx >= report_start_idx:
            if vis_m is not None:
                wx_hits += 1
                min_vis = vis_m if min_vis is None else min(min_vis, vis_m)
                if vis_m < 1000:
                    foggy_stops += 1
            if delta_p50 < 0:
                total_recovery += -delta_p50
            else:
                total_loss += delta_p50

            dist_km = float(s_from.get("segKm") or 0.0)
            sched_run = float(s_from.get("schedRunMin") or 30.0)
            sched_speed = round(dist_km / max(sched_run / 60.0, 0.05), 1) if dist_km > 0 else None
            eff_run = max(5.0, sched_run + delta_p50)
            pred_speed = round(min(130.0, dist_km / (eff_run / 60.0)), 1) if dist_km > 0 else None
            eta_dt = sched_arr_next + timedelta(minutes=cur_p50)

            timeline.append({
                "from": s_from["station"],
                "fromName": s_from.get("name") or s_from["station"],
                "fromLat": s_from.get("lat"),
                "fromLon": s_from.get("lon"),
                "to": s_to["station"],
                "toName": s_to.get("name") or s_to["station"],
                "toLat": s_to.get("lat"),
                "toLon": s_to.get("lon"),
                "distKm": round(dist_km, 1),
                "schedArr": sched_arr_next.strftime("%H:%M"),
                "projectedEta": eta_dt.strftime("%H:%M"),
                "projectedEtaIso": eta_dt.isoformat(timespec="minutes"),
                "weatherHour": wx["hour"][11:16] if wx else sched_arr_next.strftime("%H:00"),
                "visibilityM": vis_m,
                "visBucket": vb,
                "humidity": wx.get("humidity") if wx else None,
                "tempC": wx.get("tempC") if wx else None,
                "windKmh": wx.get("windKmh") if wx else None,
                "schedSpeedKmh": sched_speed,
                "predSpeedKmh": pred_speed,
                "deltaMin": round(delta_p50, 1),
                "cumDelayMin": round(cur_p50),
                "weatherLabel": "FORECAST" if wx else "ESTIMATE",
            })

    if delay_at_report_start is None:
        delay_at_report_start = float(start_delay_min)

    return {
        "train": str(train),
        "tier": tier,
        "fromStation": stops[report_start_idx]["station"],
        "fromName": stops[report_start_idx].get("name") or stops[report_start_idx]["station"],
        "toStation": stops[end_idx]["station"],
        "toName": stops[end_idx].get("name") or stops[end_idx]["station"],
        "stopsAhead": len(timeline),
        "startDelayMin": round(delay_at_report_start),
        "predictedDelayP50Min": round(cur_p50),
        "predictedDelayP85Min": round(cur_p85),
        "recoveredMin": round(total_recovery, 1),
        "weatherLossMin": round(total_loss, 1),
        "foggyStops": foggy_stops,
        "minVisibilityM": min_vis,
        "weatherCoveragePct": round(100 * wx_hits / max(len(timeline), 1)),
        "modelUsed": "LightGBM Ensemble v1" if use_lgb else "Route Prior Model",
        "label": "FORECAST" if wx_hits > 0 else "ESTIMATE",
        "segments": timeline,
    }


def rollout_route(train, junction, journey_date, current_station=None, start_delay_min=0):
    stops = upstream_stops(train, junction)
    model = data.get_route_model()
    if len(stops) < 2 or not model:
        return None
    meta = data.get_train_meta(train)
    arr_dts, _ = _anchor_datetimes(stops, len(stops) - 1, journey_date, use_dep=False)
    if current_station:
        cs = current_station.strip().upper()
        codes = [s["station"] for s in stops[:-1]]
        start_idx = codes.index(cs) if cs in codes else max(0, len(stops) - 7)
    else:
        start_idx = max(0, len(stops) - 7)
    wx_by_station = fog_forecast.batch_route_weather(stops[start_idx + 1 :])
    return _rollout_slice(
        train, stops, start_idx, start_idx, len(stops) - 1, arr_dts,
        start_delay_min, model, wx_by_station,
        tier=meta.get("tier") or "EXPRESS",
        category=meta.get("category") or "SUF",
    )


def plan_journeys(source, destination, journey_date, transfer_min=15):
    """Find all direct trains and pan-India 1-hop interchange trains from `source` to `destination`."""
    src = source.strip().upper()
    dst = destination.strip().upper()
    model = data.get_route_model()
    conns_meta = {(c.get("trainA"), c.get("trainB")): c for c in data.all_connections() if c.get("station") == "CNB"}

    # 1. Direct trains across all 11,002 trains (cap weather calls at top 35 trains by schedule)
    direct_trains = data.find_direct_trains(src, dst)[:35]
    direct_candidates = []
    station_pool = []
    for train in direct_trains:
        stops = data.get_route(train)
        codes = [s["station"] for s in stops]
        if src in codes and dst in codes:
            i_src, i_dst = codes.index(src), codes.index(dst)
            if i_src < i_dst:
                roll_start = 0 if i_src <= 12 else i_src - 12
                direct_candidates.append((train, stops, roll_start, i_src, i_dst))
                station_pool.extend(stops[roll_start + 1 : i_dst + 1])

    # 2. Pan-India 1-hop interchange candidates via ANY shared hub station
    from_legs, to_legs = data.find_trains_from_to_hubs(src, dst)
    by_hub_a, by_hub_b = {}, {}
    for r in from_legs:
        by_hub_a.setdefault(r["hub"], []).append(r)
    for r in to_legs:
        by_hub_b.setdefault(r["hub"], []).append(r)

    raw_pairs = []
    for hub in set(by_hub_a) & set(by_hub_b):
        if hub in (src, dst):
            continue
        for la in by_hub_a[hub]:
            if not la.get("hub_arr") or not la.get("src_dep"):
                continue
            arr_h = _safe_hhmm(la["hub_arr"])
            dep_s = _safe_hhmm(la["src_dep"])
            leg1_min = (arr_h - dep_s) % 1440 or 60
            for lb in by_hub_b[hub]:
                if la["train"] == lb["train"] or not lb.get("hub_dep") or not lb.get("dst_arr"):
                    continue
                dep_h = _safe_hhmm(lb["hub_dep"])
                arr_d = _safe_hhmm(lb["dst_arr"])
                gap = (dep_h - arr_h) % 1440
                if not (transfer_min <= gap <= 240):
                    continue
                leg2_min = (arr_d - dep_h) % 1440 or 60
                total_est = leg1_min + gap + leg2_min
                raw_pairs.append((total_est, gap, hub, la["train"], lb["train"]))

    # Rank fastest scheduled interchanges, keeping diverse hubs & trains (up to 15)
    raw_pairs.sort(key=lambda x: x[0])
    chosen_pairs = []
    seen_pair = set()
    hub_counts = {}
    for total_est, gap, hub, ta, tb in raw_pairs:
        if (ta, tb) in seen_pair:
            continue
        if hub_counts.get(hub, 0) >= 3:
            continue
        seen_pair.add((ta, tb))
        hub_counts[hub] = hub_counts.get(hub, 0) + 1
        chosen_pairs.append((gap, hub, ta, tb))
        if len(chosen_pairs) >= 15:
            break

    interchange_legs_a = {}
    interchange_legs_b = {}
    for _, hub, ta, tb in chosen_pairs:
        if (ta, hub) not in interchange_legs_a:
            stops_a = data.get_route(ta)
            ca = [s["station"] for s in stops_a]
            if src in ca and hub in ca and ca.index(src) < ca.index(hub):
                ia_s, ia_h = ca.index(src), ca.index(hub)
                rs = max(0, ia_s - 5)
                interchange_legs_a[(ta, hub)] = (stops_a, rs, ia_s, ia_h)
                station_pool.extend(stops_a[rs + 1 : ia_h + 1])
        if (tb, hub) not in interchange_legs_b:
            stops_b = data.get_route(tb)
            cb = [s["station"] for s in stops_b]
            if hub in cb and dst in cb and cb.index(hub) < cb.index(dst):
                ib_h, ib_d = cb.index(hub), cb.index(dst)
                rs = max(0, ib_h - 4)
                interchange_legs_b[(tb, hub)] = (stops_b, rs, ib_h, ib_d)
                station_pool.extend(stops_b[rs + 1 : ib_d + 1])

    wx_by_station = fog_forecast.batch_route_weather(station_pool) if (model and station_pool) else {}

    # Roll out direct trains
    direct_out = []
    for train, stops, roll_start, i_src, i_dst in direct_candidates:
        meta = data.get_train_meta(train)
        arr_dts, dep_dts = _anchor_datetimes(stops, i_src, journey_date, use_dep=True)
        seed_delay = round(float(meta.get("mean_arr_delay") or 0) * 0.45) if roll_start > 0 else 0
        rp = (
            _rollout_slice(
                train, stops, roll_start, i_src, i_dst, arr_dts, seed_delay, model, wx_by_station,
                tier=meta.get("tier") or "EXPRESS",
                category=meta.get("category") or "SUF",
            )
            if model else None
        )
        dep_delay = rp["startDelayMin"] if rp else 0
        arr_delay = rp["predictedDelayP50Min"] if rp else int(meta.get("med_arr_delay") or 0)
        arr_p85 = rp["predictedDelayP85Min"] if rp else arr_delay
        sched_dep_dt = dep_dts[i_src]
        sched_arr_dt = arr_dts[i_dst]
        pred_arr_dt = sched_arr_dt + timedelta(minutes=arr_delay)
        direct_out.append({
            "train": train,
            "name": meta.get("name") or "",
            "category": meta.get("category") or "EXPRESS",
            "tier": meta.get("tier") or "EXPRESS",
            "schedDep": sched_dep_dt.strftime("%H:%M"),
            "schedArr": sched_arr_dt.strftime("%H:%M"),
            "predDep": (sched_dep_dt + timedelta(minutes=dep_delay)).strftime("%H:%M"),
            "predArr": pred_arr_dt.strftime("%H:%M"),
            "schedDurationMin": round((sched_arr_dt - sched_dep_dt).total_seconds() / 60),
            "predDurationMin": round((pred_arr_dt - (sched_dep_dt + timedelta(minutes=dep_delay))).total_seconds() / 60),
            "depDelayP50Min": dep_delay,
            "arrDelayP50Min": arr_delay,
            "arrDelayP85Min": arr_p85,
            "stopsCount": i_dst - i_src,
            "distKm": round(sum(float(stops[k].get("segKm") or 0) for k in range(i_src, i_dst)), 1),
            "routePrediction": rp,
        })
    direct_out.sort(key=lambda x: (x["arrDelayP50Min"], x["schedDep"]))

    # Roll out 1-hop interchanges
    rolled_a = {}
    for (ta, hub), (sa, rs, ia_s, ia_h) in interchange_legs_a.items():
        ma = data.get_train_meta(ta)
        arr_a, dep_a = _anchor_datetimes(sa, ia_s, journey_date, use_dep=True)
        rpa = _rollout_slice(ta, sa, rs, ia_s, ia_h, arr_a, 0, model, wx_by_station, tier=ma.get("tier") or "EXPRESS", category=ma.get("category") or "SUF") if model else None
        rolled_a[(ta, hub)] = (ma, sa, ia_s, ia_h, arr_a, dep_a, rpa)

    rolled_b = {}
    for (tb, hub), (sb, rs, ib_h, ib_d) in interchange_legs_b.items():
        mb = data.get_train_meta(tb)
        arr_b, dep_b = _anchor_datetimes(sb, ib_h, journey_date, use_dep=True)
        rpb = _rollout_slice(tb, sb, rs, ib_h, ib_d, arr_b, 0, model, wx_by_station, tier=mb.get("tier") or "EXPRESS", category=mb.get("category") or "SUF") if model else None
        rolled_b[(tb, hub)] = (mb, sb, ib_h, ib_d, arr_b, dep_b, rpb)

    conn_out = []
    for gap, hub, ta, tb in chosen_pairs:
        if (ta, hub) not in rolled_a or (tb, hub) not in rolled_b:
            continue
        ma, sa, ia_s, ia_h, arr_a, dep_a, rpa = rolled_a[(ta, hub)]
        mb, sb, ib_h, ib_d, arr_b, dep_b, rpb = rolled_b[(tb, hub)]
        hub_arr_min = _safe_hhmm(sa[ia_h].get("schedArr") or sa[ia_h].get("schedDep"))
        hub_dep_min = _safe_hhmm(sb[ib_h].get("schedDep") or sb[ib_h].get("schedArr"))
        da = rpa["predictedDelayP50Min"] if rpa else 0
        da_p85 = rpa["predictedDelayP85Min"] if rpa else da
        db = rpb["startDelayMin"] if rpb else 0
        margin_p50 = live_margin(hub_dep_min, db, hub_arr_min, da, transfer_min)
        margin_p85 = live_margin(hub_dep_min, db, hub_arr_min, da_p85, transfer_min)
        hist = conns_meta.get((ta, tb)) if hub == "CNB" else None
        rk = risk_pct(hist["allFailed"], hist["allDays"]) if (hist and hist.get("allDays")) else None
        st = status(rk, margin_p50)
        hub_name = sa[ia_h].get("name") or hub
        dst_delay_p50 = rpb["predictedDelayP50Min"] if rpb else 0
        pred_dst_arr = (arr_b[ib_d] + timedelta(minutes=dst_delay_p50)).strftime("%H:%M")

        conn_out.append({
            "junction": hub,
            "junctionName": hub_name,
            "trainA": ta,
            "nameA": ma.get("name") or "",
            "categoryA": ma.get("category") or "",
            "trainB": tb,
            "nameB": mb.get("name") or "",
            "categoryB": mb.get("category") or "",
            "depSrc": dep_a[ia_s].strftime("%H:%M"),
            "schedArrHub": sa[ia_h].get("schedArr") or sa[ia_h].get("schedDep"),
            "schedDepHub": sb[ib_h].get("schedDep") or sb[ib_h].get("schedArr"),
            "schedArrDst": arr_b[ib_d].strftime("%H:%M"),
            "predArrDst": pred_dst_arr,
            "delayAHubP50": da,
            "delayAHubP85": da_p85,
            "delayBHubP50": db,
            "arrDelayDstP50": dst_delay_p50,
            "marginMin": margin_p50,
            "marginP85Min": margin_p85,
            "riskPct": rk,
            "status": st,
            "routeA": rpa,
            "routeB": rpb,
        })
    order = {"COMFORTABLE": 0, "TIGHT": 1, "HIGH_RISK": 2, "LIKELY_MISS": 3, "NOT_ENOUGH_DATA": 4}
    conn_out.sort(key=lambda x: (order.get(x["status"], 9), -x["marginMin"]))

    return {
        "source": src,
        "destination": dst,
        "date": journey_date,
        "transferMin": transfer_min,
        "directCount": len(direct_out),
        "connectionCount": len(conn_out),
        "direct": direct_out,
        "connections": conn_out,
        "dataSource": data.source_name(),
    }


def rescue_journey(train_a, destination, journey_date, current_station=None, current_delay_min=0, transfer_min=15):
    """Mid-journey rescue: if Train A is delayed, find intermediate stops where switching to Train B reaches `destination` faster."""
    ta = str(train_a).strip()
    dst = destination.strip().upper()
    stops_a = data.get_route(ta)
    model = data.get_route_model()
    if not stops_a:
        return {"error": f"Train {ta} not found in route network"}
    codes_a = [s["station"] for s in stops_a]
    if dst not in codes_a:
        return {"error": f"Train {ta} does not stop at {dst}"}
    i_dst = codes_a.index(dst)
    if current_station:
        cs = current_station.strip().upper()
        if cs not in codes_a[:i_dst]:
            return {"error": f"Station {cs} is not before {dst} on Train {ta}"}
        i_cur = codes_a.index(cs)
    else:
        i_cur = 0

    meta_a = data.get_train_meta(ta)
    arr_a, dep_a = _anchor_datetimes(stops_a, i_cur, journey_date, use_dep=True)
    wx_a = fog_forecast.batch_route_weather(stops_a[i_cur + 1 : i_dst + 1]) if model else {}
    stay_rp = (
        _rollout_slice(ta, stops_a, i_cur, i_cur, i_dst, arr_a, current_delay_min, model, wx_a, tier=meta_a.get("tier") or "EXPRESS", category=meta_a.get("category") or "SUF")
        if model else None
    )
    stay_delay = stay_rp["predictedDelayP50Min"] if stay_rp else current_delay_min
    stay_arr_dt = arr_a[i_dst] + timedelta(minutes=stay_delay)

    # Scan intermediate stops H (from current station up to i_dst - 1)
    candidates = []
    # Include switching right at current_station too (in case passenger hasn't boarded or is at station now!)
    hub_etas = [(stops_a[i_cur]["station"], stops_a[i_cur].get("name") or stops_a[i_cur]["station"], dep_a[i_cur] + timedelta(minutes=current_delay_min))]
    if stay_rp:
        for seg in stay_rp["segments"][:-1]:
            hub_etas.append((seg["to"], seg["toName"], datetime.fromisoformat(seg["projectedEtaIso"])))
    else:
        for idx in range(i_cur + 1, i_dst):
            hub_etas.append((stops_a[idx]["station"], stops_a[idx].get("name") or stops_a[idx]["station"], arr_a[idx] + timedelta(minutes=current_delay_min)))

    for hub, hub_name, eta_a_hub in hub_etas:
        ready_dt = eta_a_hub + timedelta(minutes=transfer_min)
        ready_min = ready_dt.hour * 60 + ready_dt.minute
        for row in data.find_trains_serving_pair(hub, dst):
            tb = row["train"]
            if tb == ta or not row.get("hub_dep") or not row.get("dst_arr"):
                continue
            dep_b_min = _safe_hhmm(row["hub_dep"])
            wait_min = (dep_b_min - ready_min) % 1440
            if wait_min > 240:
                continue
            dep_b_dt = ready_dt + timedelta(minutes=wait_min)
            arr_b_min = _safe_hhmm(row["dst_arr"])
            leg_b_est = (arr_b_min - dep_b_min) % 1440 or 60
            est_arr_dt = dep_b_dt + timedelta(minutes=leg_b_est)
            candidates.append((est_arr_dt, wait_min, hub, hub_name, eta_a_hub, dep_b_dt, tb))

    candidates.sort(key=lambda x: x[0])
    # Deduplicate best switch options (up to 15) and roll out Train B with live weather
    chosen = []
    seen_tb = set()
    for item in candidates:
        tb = item[6]
        if (item[2], tb) in seen_tb:
            continue
        seen_tb.add((item[2], tb))
        chosen.append(item)
        if len(chosen) >= 15:
            break

    station_pool = []
    leg_b_meta = []
    for _, wait_min, hub, hub_name, eta_a_hub, dep_b_dt, tb in chosen:
        sb = data.get_route(tb)
        cb = [s["station"] for s in sb]
        if hub in cb and dst in cb and cb.index(hub) < cb.index(dst):
            ib_h, ib_d = cb.index(hub), cb.index(dst)
            rs = max(0, ib_h - 4)
            station_pool.extend(sb[rs + 1 : ib_d + 1])
            leg_b_meta.append((wait_min, hub, hub_name, eta_a_hub, dep_b_dt, tb, sb, rs, ib_h, ib_d))

    wx_b = fog_forecast.batch_route_weather(station_pool) if (model and station_pool) else {}

    switches = []
    for wait_min, hub, hub_name, eta_a_hub, dep_b_dt, tb, sb, rs, ib_h, ib_d in leg_b_meta:
        mb = data.get_train_meta(tb)
        dep_date = dep_b_dt.strftime("%Y-%m-%d")
        arr_b, _ = _anchor_datetimes(sb, ib_h, dep_date, use_dep=True)
        rpb = _rollout_slice(tb, sb, rs, ib_h, ib_d, arr_b, 0, model, wx_b, tier=mb.get("tier") or "EXPRESS", category=mb.get("category") or "SUF") if model else None
        delay_b_dst = rpb["predictedDelayP50Min"] if rpb else 0
        delay_b_hub = rpb["startDelayMin"] if rpb else 0
        # Effective margin at hub considering Train B's own predicted delay at hub
        eff_margin = wait_min + delay_b_hub
        pred_arr_b_dt = arr_b[ib_d] + timedelta(minutes=delay_b_dst)
        saved_min = round((stay_arr_dt - pred_arr_b_dt).total_seconds() / 60)
        if saved_min < -15:
            continue
        switches.append({
            "switchStation": hub,
            "switchStationName": hub_name,
            "trainA": ta,
            "trainB": tb,
            "nameB": mb.get("name") or "",
            "categoryB": mb.get("category") or "",
            "trainAEtaAtSwitch": eta_a_hub.strftime("%H:%M"),
            "trainBDepAtSwitch": sb[ib_h].get("schedDep") or sb[ib_h].get("schedArr"),
            "effectiveMarginMin": round(eff_margin),
            "trainBPredArrDst": pred_arr_b_dt.strftime("%H:%M"),
            "trainBDelayDstP50": delay_b_dst,
            "minutesSaved": saved_min,
            "beatsCurrentTrain": saved_min > 0,
            "routeB": rpb,
        })

    switches.sort(key=lambda x: (-x["minutesSaved"], -x["effectiveMarginMin"]))
    return {
        "trainA": ta,
        "nameA": meta_a.get("name") or "",
        "currentStation": stops_a[i_cur]["station"],
        "destination": dst,
        "date": journey_date,
        "currentDelayMin": current_delay_min,
        "transferMin": transfer_min,
        "stayOnBoard": {
            "schedArrDst": arr_a[i_dst].strftime("%H:%M"),
            "predArrDst": stay_arr_dt.strftime("%H:%M"),
            "arrDelayP50Min": stay_delay,
            "arrDelayP85Min": stay_rp["predictedDelayP85Min"] if stay_rp else stay_delay,
            "routePrediction": stay_rp,
        },
        "switchCount": len(switches),
        "switches": switches[:12],
        "dataSource": data.source_name(),
    }
