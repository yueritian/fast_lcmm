"""Historical computational-load SQL; candidate until frozen comparison passes."""
from __future__ import annotations
from pathlib import Path
from .common import qident, sql_string
from .itemids import VITALS
from .settings import VITALS_HOURLY

def _ids(name: str) -> str:
    return ", ".join(str(value) for value in VITALS[name])

def _between(column: str, variable: str) -> str:
    low, high = VITALS_HOURLY["physiology"][variable]
    return f"{column} BETWEEN {float(low)} AND {float(high)}"

def vitals_hourly_query(
    *,
    base_cohort_path: Path,
    min_cnt: int,
    window_start_sec: int,
    window_end_sec: int,
) -> str:
    # Keep raw hourly aggregates and cleaned fields side by side. This makes
    # physiologic filtering auditable without losing the original SICDB value.
    signal_ids = sorted(
        {
            *VITALS["sbp_arterial"],
            *VITALS["dbp_arterial"],
            *VITALS["map_arterial"],
            *VITALS["heart_rate"],
            *VITALS["resp_rate"],
            *VITALS["temperature"],
            *VITALS["spo2"],
        }
    )
    signal_id_sql = ", ".join(str(value) for value in signal_ids)
    return f"""
    WITH base AS (
        SELECT "stay_id", "CaseID", "analysis_offset_shift_sec"
        FROM read_parquet({sql_string(base_cohort_path)})
    ),
    filtered AS (
        SELECT
            b."stay_id",
            d.{qident("CaseID")},
            CAST(FLOOR((d.{qident("Offset")} - b."analysis_offset_shift_sec") / 3600.0) AS INTEGER) AS "time_hour",
            d.{qident("DataID")},
            d.{qident("Val")},
            d.{qident("cnt")}
        FROM {qident("data_float_h")} d
        JOIN base b
          ON d.{qident("CaseID")} = b."CaseID"
        WHERE d.{qident("DataID")} IN ({signal_id_sql})
          AND d.{qident("Offset")} - b."analysis_offset_shift_sec" >= {int(window_start_sec)}
          AND d.{qident("Offset")} - b."analysis_offset_shift_sec" < {int(window_end_sec)}
          AND d.{qident("cnt")} >= {int(min_cnt)}
          AND d.{qident("Val")} IS NOT NULL
    ),
    hourly AS (
        SELECT
            "stay_id",
            "CaseID",
            "time_hour",
            MAX(CASE WHEN "DataID" IN ({_ids("sbp_arterial")}) THEN "Val" END) AS "sbp_raw",
            MAX(CASE WHEN "DataID" IN ({_ids("dbp_arterial")}) THEN "Val" END) AS "dbp_raw",
            MAX(CASE WHEN "DataID" IN ({_ids("map_arterial")}) THEN "Val" END) AS "map_raw",
            COALESCE(
                MAX(CASE WHEN "DataID" = 707 THEN "Val" END),
                MAX(CASE WHEN "DataID" = 724 THEN "Val" END),
                MAX(CASE WHEN "DataID" = 708 THEN "Val" END)
            ) AS "heart_rate_raw",
            COALESCE(
                MAX(CASE WHEN "DataID" = 719 THEN "Val" END),
                MAX(CASE WHEN "DataID" = 2274 THEN "Val" END)
            ) AS "resp_rate_raw",
            MAX(CASE WHEN "DataID" IN ({_ids("temperature")}) THEN "Val" END) AS "temperature_raw",
            MAX(CASE WHEN "DataID" IN ({_ids("spo2")}) THEN "Val" END) AS "spo2_raw",
            MAX(CASE WHEN "DataID" IN ({_ids("sbp_arterial")}) THEN "cnt" END) AS "sbp_cnt",
            MAX(CASE WHEN "DataID" IN ({_ids("dbp_arterial")}) THEN "cnt" END) AS "dbp_cnt",
            MAX(CASE WHEN "DataID" IN ({_ids("map_arterial")}) THEN "cnt" END) AS "map_cnt",
            MAX(CASE WHEN "DataID" IN ({_ids("heart_rate")}) THEN "cnt" END) AS "heart_rate_cnt",
            MAX(CASE WHEN "DataID" IN ({_ids("resp_rate")}) THEN "cnt" END) AS "resp_rate_cnt",
            MAX(CASE WHEN "DataID" IN ({_ids("temperature")}) THEN "cnt" END) AS "temperature_cnt",
            MAX(CASE WHEN "DataID" IN ({_ids("spo2")}) THEN "cnt" END) AS "spo2_cnt"
        FROM filtered
        GROUP BY "stay_id", "CaseID", "time_hour"
    ),
    -- Apply physiologic limits before the final hemodynamic consistency check.
    cleaned AS (
        SELECT
            *,
            CASE WHEN {_between('"sbp_raw"', "sbp")} THEN "sbp_raw" END AS "sbp_clean",
            CASE WHEN {_between('"dbp_raw"', "dbp")} THEN "dbp_raw" END AS "dbp_clean",
            CASE WHEN {_between('"map_raw"', "map")} THEN "map_raw" END AS "map_clean_precheck",
            CASE WHEN {_between('"heart_rate_raw"', "heart_rate")} THEN "heart_rate_raw" END AS "heart_rate_clean",
            CASE WHEN {_between('"resp_rate_raw"', "resp_rate")} THEN "resp_rate_raw" END AS "resp_rate_clean",
            CASE WHEN {_between('"temperature_raw"', "temperature")} THEN "temperature_raw" END AS "temperature_clean",
            CASE WHEN {_between('"spo2_raw"', "spo2")} THEN "spo2_raw" END AS "spo2_clean"
        FROM hourly
    )
    SELECT
        "stay_id",
        "CaseID",
        "time_hour",
        "sbp_raw",
        "dbp_raw",
        "map_raw",
        "heart_rate_raw",
        "resp_rate_raw",
        "temperature_raw",
        "spo2_raw",
        "sbp_cnt",
        "dbp_cnt",
        "map_cnt",
        "heart_rate_cnt",
        "resp_rate_cnt",
        "temperature_cnt",
        "spo2_cnt",
        "sbp_clean",
        "dbp_clean",
        CASE
            WHEN "sbp_clean" IS NOT NULL
             AND "dbp_clean" IS NOT NULL
             AND "map_clean_precheck" IS NOT NULL
             AND "map_clean_precheck" BETWEEN "dbp_clean" AND "sbp_clean"
            THEN "map_clean_precheck"
            WHEN "sbp_clean" IS NULL OR "dbp_clean" IS NULL
            THEN "map_clean_precheck"
            ELSE NULL
        END AS "map_clean",
        "heart_rate_clean",
        "resp_rate_clean",
        "temperature_clean",
        "spo2_clean",
        CASE
            WHEN "sbp_clean" IS NOT NULL
             AND "dbp_clean" IS NOT NULL
             AND "sbp_clean" > "dbp_clean"
            THEN "sbp_clean" - "dbp_clean"
            ELSE NULL
        END AS "pulse_pressure_clean",
        CASE
            WHEN "sbp_raw" IS NOT NULL AND NOT ({_between('"sbp_raw"', "sbp")}) THEN 1 ELSE 0
        END AS "sbp_outlier_flag",
        CASE
            WHEN "dbp_raw" IS NOT NULL AND NOT ({_between('"dbp_raw"', "dbp")}) THEN 1 ELSE 0
        END AS "dbp_outlier_flag",
        CASE
            WHEN "map_raw" IS NOT NULL AND NOT ({_between('"map_raw"', "map")}) THEN 1 ELSE 0
        END AS "map_outlier_flag",
        CASE
            WHEN "heart_rate_raw" IS NOT NULL AND NOT ({_between('"heart_rate_raw"', "heart_rate")}) THEN 1 ELSE 0
        END AS "heart_rate_outlier_flag",
        CASE
            WHEN "resp_rate_raw" IS NOT NULL AND NOT ({_between('"resp_rate_raw"', "resp_rate")}) THEN 1 ELSE 0
        END AS "resp_rate_outlier_flag",
        CASE
            WHEN "temperature_raw" IS NOT NULL AND NOT ({_between('"temperature_raw"', "temperature")}) THEN 1 ELSE 0
        END AS "temperature_outlier_flag",
        CASE
            WHEN "spo2_raw" IS NOT NULL AND NOT ({_between('"spo2_raw"', "spo2")}) THEN 1 ELSE 0
        END AS "spo2_outlier_flag",
        CASE
            WHEN "sbp_clean" IS NOT NULL
             AND "dbp_clean" IS NOT NULL
             AND "map_clean_precheck" IS NOT NULL
             AND (
                    "sbp_clean" <= "dbp_clean"
                 OR "map_clean_precheck" < "dbp_clean"
                 OR "map_clean_precheck" > "sbp_clean"
             )
            THEN 1 ELSE 0
        END AS "hemo_inconsistency_flag"
    FROM cleaned
    ORDER BY "stay_id", "time_hour"
    """
