"""Historical computational-load SQL; candidate until frozen comparison passes."""
from __future__ import annotations
from pathlib import Path
from .common import qident, sql_string
from .itemids import VITALS
from .settings import RASS_HOURLY

def _ids(name: str) -> str:
    return ", ".join(str(value) for value in VITALS[name])

def rass_hourly_query(
    *,
    base_cohort_path: Path,
    window_start_sec: int,
    window_end_sec: int,
    lookback_hours: int,
) -> str:
    start_hour = int(window_start_sec // 3600)
    end_hour_exclusive = int(window_end_sec // 3600)
    # Lower RASS values represent deeper sedation/agitation impairment here;
    # the hourly and rolling fields therefore use MIN as the worst value.
    low, high = RASS_HOURLY["physiology"]["rass"]
    return f"""
    WITH hours AS (
        SELECT
            b."stay_id",
            b."CaseID",
            h.hour_idx AS "time_hour"
        FROM read_parquet({sql_string(base_cohort_path)}) b
        CROSS JOIN range({start_hour}, {end_hour_exclusive}) AS h(hour_idx)
    ),
    events AS (
        SELECT
            b."stay_id",
            CAST(FLOOR((d.{qident("Offset")} - b."analysis_offset_shift_sec") / 3600.0) AS INTEGER) AS "time_hour",
            d.{qident("Val")} AS "rass_raw",
            CASE
                WHEN d.{qident("Val")} BETWEEN {float(low)} AND {float(high)}
                THEN d.{qident("Val")}
                ELSE NULL
            END AS "rass_clean",
            CASE
                WHEN d.{qident("Val")} IS NOT NULL
                 AND NOT (d.{qident("Val")} BETWEEN {float(low)} AND {float(high)})
                THEN 1 ELSE 0
            END AS "rass_outlier_flag"
        FROM {qident("data_float_h")} d
        JOIN read_parquet({sql_string(base_cohort_path)}) b
          ON d.{qident("CaseID")} = b."CaseID"
        WHERE d.{qident("DataID")} IN ({_ids("rass")})
          AND d.{qident("Offset")} - b."analysis_offset_shift_sec" >= {int(window_start_sec)}
          AND d.{qident("Offset")} - b."analysis_offset_shift_sec" < {int(window_end_sec)}
    ),
    hourly AS (
        SELECT
            h."stay_id",
            h."CaseID",
            h."time_hour",
            MIN(e."rass_raw") AS "rass_hour_worst_raw",
            MIN(e."rass_clean") AS "rass_hour_worst",
            MAX(COALESCE(e."rass_outlier_flag", 0)) AS "rass_outlier_flag"
        FROM hours h
        LEFT JOIN events e
          ON h."stay_id" = e."stay_id"
         AND h."time_hour" = e."time_hour"
        GROUP BY h."stay_id", h."CaseID", h."time_hour"
    )
    SELECT
        *,
        MIN("rass_hour_worst") OVER (
            PARTITION BY "stay_id"
            ORDER BY "time_hour"
            ROWS BETWEEN {int(lookback_hours) - 1} PRECEDING AND CURRENT ROW
        ) AS "rass_24h_worst"
    FROM hourly
    ORDER BY "stay_id", "time_hour"
    """
