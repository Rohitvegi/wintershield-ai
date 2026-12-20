"""
01_build_segment_ml_dataset.py
==============================
Aggregates 30.68M 20-minute weather-enriched GPS points (`railway_dataset_with_weather.parquet`)
onto 8.56M railway segments (`segments_with_gps_estimates.parquet`) using out-of-core DuckDB
and engineers leak-free spatio-temporal & upstream-delay features for fog-delay ML / DL training.

Works identically on Kaggle Notebooks (/kaggle/input/...) and local Windows laptops.

Usage:
  python 01_build_segment_ml_dataset.py \
      --segments /kaggle/input/indian-railways-fog-weather/segments_with_gps_estimates.parquet \
      --weather  /kaggle/input/indian-railways-fog-weather/railway_dataset_with_weather.parquet \
      --output   /kaggle/working/segment_ml_dataset.parquet
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import duckdb
import pyarrow.parquet as pq


DEFAULT_SEGMENTS = (
    r"C:\Users\k.Namruth\Downloads\hackathon_amazon_organized\datasets\gps_estimated"
    r"\segments_with_gps_estimates.parquet"
)
DEFAULT_WEATHER = (
    r"C:\Users\k.Namruth\Downloads\hackathon_amazon_organized\datasets\gps_estimated"
    r"\railway_dataset_with_weather.parquet"
)
DEFAULT_OUTPUT = (
    r"C:\Users\k.Namruth\Downloads\hackathon_amazon_organized\datasets\gps_estimated"
    r"\segment_ml_dataset.parquet"
)


def build_segment_ml_dataset(
    segments_path: str | Path,
    weather_path: str | Path,
    output_path: str | Path,
    memory_limit: str = "12GB",
    threads: int = 4,
) -> dict:
    t0 = time.time()
    seg_p = Path(segments_path).resolve()
    wx_p = Path(weather_path).resolve()
    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".parquet.tmp")
    if tmp_p.exists():
        tmp_p.unlink()

    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={int(threads)}")
    tmp_dir = out_p.parent / "_duckdb_ml_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory='{tmp_dir.as_posix()}'")

    print(f"[1/3] Reading segments : {seg_p}")
    print(f"[1/3] Reading weather  : {wx_p}")

    sql = f"""
    WITH wx_agg AS (
        SELECT
            CAST(train_id AS VARCHAR) AS train_number,
            CAST(start_date AS DATE) AS start_date,
            UPPER(TRIM(CAST(starting_station AS VARCHAR))) AS station_code,
            UPPER(TRIM(CAST(next_station AS VARCHAR))) AS next_station,
            COUNT(*) AS wx_point_count,
            AVG(temperature) AS temp_mean,
            MIN(temperature) AS temp_min,
            AVG(humidity) AS humidity_mean,
            MAX(humidity) AS humidity_max,
            AVG(dew_point) AS dew_point_mean,
            MIN(temperature - dew_point) AS dew_depression_min,
            AVG(temperature - dew_point) AS dew_depression_mean,
            AVG(pressure) AS pressure_mean,
            AVG(wind_speed) AS wind_speed_mean,
            MIN(wind_speed) AS wind_speed_min,
            SUM((fog_risk = 'HIGH')::INT) AS fog_high_count,
            SUM((fog_risk = 'MEDIUM')::INT) AS fog_medium_count,
            AVG((fog_risk = 'HIGH')::DOUBLE) AS fog_high_pct,
            AVG((fog_risk IN ('HIGH', 'MEDIUM'))::DOUBLE) AS fog_med_high_pct,
            MAX((fog_risk = 'HIGH')::INT) AS has_high_fog
        FROM read_parquet('{wx_p.as_posix()}')
        GROUP BY 1, 2, 3, 4
    ),
    seg_base AS (
        SELECT
            CAST(train_number AS VARCHAR) AS train_number,
            CAST(category AS VARCHAR) AS category,
            CAST(start_date AS DATE) AS start_date,
            CAST(seq AS INTEGER) AS seq,
            UPPER(TRIM(CAST(station_code AS VARCHAR))) AS station_code,
            UPPER(TRIM(CAST(next_station AS VARCHAR))) AS next_station,
            departure_time,
            arrival_time,
            scheduled_departure,
            CAST(segment_duration_min AS DOUBLE) AS segment_duration_min,
            CAST(time_basis AS VARCHAR) AS time_basis,
            CAST(seq_gap AS BOOLEAN) AS seq_gap,
            CAST(segment_status AS VARCHAR) AS segment_status,
            CAST(position_method AS VARCHAR) AS position_method,
            -- Delay entering station A (arrival delay at A, or departure delay at origin A)
            COALESCE(CAST(arrival_delay_min AS DOUBLE), CAST(departure_delay_min AS DOUBLE), 0.0) AS current_delay_min,
            -- Target: actual arrival delay at destination station B (next row in same journey)
            LEAD(CAST(arrival_delay_min AS DOUBLE)) OVER (
                PARTITION BY train_number, start_date ORDER BY seq
            ) AS target_next_arrival_delay_min,
            -- Scheduled run time A -> B (leak-free operational baseline)
            DATE_DIFF(
                'minute',
                scheduled_departure,
                LEAD(scheduled_arrival) OVER (PARTITION BY train_number, start_date ORDER BY seq)
            )::DOUBLE AS scheduled_run_min,
            -- Upstream lag delays along the same journey
            LAG(COALESCE(CAST(arrival_delay_min AS DOUBLE), CAST(departure_delay_min AS DOUBLE), 0.0), 1, 0.0) OVER (
                PARTITION BY train_number, start_date ORDER BY seq
            ) AS prev_1_delay_min,
            LAG(COALESCE(CAST(arrival_delay_min AS DOUBLE), CAST(departure_delay_min AS DOUBLE), 0.0), 2, 0.0) OVER (
                PARTITION BY train_number, start_date ORDER BY seq
            ) AS prev_2_delay_min
        FROM read_parquet('{seg_p.as_posix()}')
    ),
    joined AS (
        SELECT
            s.*,
            w.wx_point_count,
            w.temp_mean,
            w.temp_min,
            w.humidity_mean,
            w.humidity_max,
            w.dew_point_mean,
            w.dew_depression_min,
            w.dew_depression_mean,
            w.pressure_mean,
            w.wind_speed_mean,
            w.wind_speed_min,
            w.fog_high_count,
            w.fog_medium_count,
            w.fog_high_pct,
            w.fog_med_high_pct,
            w.has_high_fog,
            (w.fog_high_pct * GREATEST(COALESCE(s.scheduled_run_min, 0.0), 0.0)) AS fog_exposure_min,
            -- Cumulative high-fog exposure earlier in the same train run (leak-free: uses scheduled_run_min)
            COALESCE(
                SUM(w.fog_high_pct * GREATEST(COALESCE(s.scheduled_run_min, 0.0), 0.0)) OVER (
                    PARTITION BY s.train_number, s.start_date
                    ORDER BY s.seq
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ),
                0.0
            ) AS cum_prev_fog_exposure_min
        FROM seg_base s
        INNER JOIN wx_agg w
          ON s.train_number = w.train_number
         AND s.start_date = w.start_date
         AND s.station_code = w.station_code
         AND s.next_station = w.next_station
        WHERE s.segment_status IN ('ok', 'ok_seq_gap')
          AND s.target_next_arrival_delay_min IS NOT NULL
          AND s.departure_time IS NOT NULL
    )
    SELECT
        train_number,
        COALESCE(NULLIF(TRIM(category), ''), 'UNKNOWN') AS category,
        start_date,
        seq,
        station_code,
        next_station,
        position_method,
        time_basis,
        seq_gap::INT AS seq_gap,
        -- Temporal features (IST wall-clock from departure_time)
        EXTRACT(HOUR FROM departure_time)::INT AS dep_hour,
        SIN(2.0 * PI() * EXTRACT(HOUR FROM departure_time) / 24.0) AS dep_hour_sin,
        COS(2.0 * PI() * EXTRACT(HOUR FROM departure_time) / 24.0) AS dep_hour_cos,
        EXTRACT(DOW FROM start_date)::INT AS dep_dayofweek,
        EXTRACT(MONTH FROM start_date)::INT AS dep_month,
        (EXTRACT(HOUR FROM departure_time) >= 22 OR EXTRACT(HOUR FROM departure_time) <= 9)::INT AS is_night_fog_window,
        (EXTRACT(DOW FROM start_date) IN (0, 6))::INT AS is_weekend,
        -- Operational & upstream propagation features
        scheduled_run_min,
        segment_duration_min,
        current_delay_min,
        prev_1_delay_min,
        prev_2_delay_min,
        (current_delay_min - prev_1_delay_min) AS recent_delay_trend_min,
        -- Weather & fog features along A -> B
        wx_point_count,
        temp_mean,
        temp_min,
        humidity_mean,
        humidity_max,
        dew_point_mean,
        dew_depression_min,
        dew_depression_mean,
        pressure_mean,
        wind_speed_mean,
        wind_speed_min,
        fog_high_count,
        fog_medium_count,
        fog_high_pct,
        fog_med_high_pct,
        has_high_fog,
        fog_exposure_min,
        cum_prev_fog_exposure_min,
        -- Targets
        target_next_arrival_delay_min,
        (target_next_arrival_delay_min - current_delay_min) AS target_delay_gain_min
    FROM joined
    ORDER BY start_date, train_number, seq
    """

    print("[2/3] Aggregating 30.68M weather points & joining onto segments in DuckDB...")
    con.execute(
        f"COPY ({sql}) TO '{tmp_p.as_posix()}' (FORMAT PARQUET, COMPRESSION 'zstd', ROW_GROUP_SIZE 200000)"
    )
    os.replace(tmp_p, out_p)

    pf = pq.ParquetFile(out_p)
    stats = con.execute(
        f"""
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT train_number) AS trains,
            MIN(start_date) AS min_d,
            MAX(start_date) AS max_d,
            AVG(target_next_arrival_delay_min) AS mean_delay,
            AVG(CASE WHEN has_high_fog = 1 THEN target_next_arrival_delay_min END) AS mean_delay_high_fog,
            AVG(CASE WHEN has_high_fog = 0 THEN target_next_arrival_delay_min END) AS mean_delay_no_high_fog
        FROM read_parquet('{out_p.as_posix()}')
        """
    ).fetchone()
    con.close()

    print(f"[3/3] Saved {out_p} in {time.time() - t0:.2f}s")
    print(f"      Rows={stats[0]:,} | Cols={len(pf.schema_arrow.names)} | Trains={stats[1]:,}")
    print(f"      Date range: {stats[2]} -> {stats[3]}")
    print(f"      Mean arrival delay (overall)  : {stats[4]:.2f} min")
    print(f"      Mean arrival delay (HIGH fog) : {stats[5]:.2f} min")
    print(f"      Mean arrival delay (No H-fog) : {stats[6]:.2f} min")
    return {"rows": stats[0], "cols": len(pf.schema_arrow.names), "output": str(out_p)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build segment-level ML dataset for fog-delay prediction.")
    ap.add_argument("--segments", default=DEFAULT_SEGMENTS)
    ap.add_argument("--weather", default=DEFAULT_WEATHER)
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--memory-limit", default="12GB")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    build_segment_ml_dataset(args.segments, args.weather, args.output, args.memory_limit, args.threads)


if __name__ == "__main__":
    main()
