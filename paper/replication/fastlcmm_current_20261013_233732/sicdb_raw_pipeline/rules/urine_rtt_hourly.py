"""Historical computational-load SQL; candidate until frozen comparison passes."""
from __future__ import annotations
from pathlib import Path
from .common import qident, sql_string
from .itemids import URINE_RRT
from .settings import URINE_RRT_HOURLY

def _ids(name: str) -> str:
    return ", ".join(str(value) for value in URINE_RRT[name])

def _crrt_signal_rows() -> str:
    rows = [
        (723, "crrt_bloodflow"),
        (730, "crrt_dialysate_flow"),
        (731, "crrt_substitute_prae"),
        (732, "crrt_substitute_post"),
        (2022, "crrt_withdrawal"),
        (3071, "crrt_calcium_substitution"),
    ]
    return ",\n        ".join(f"({data_id}, '{name}')" for data_id, name in rows)

def urine_rtt_hourly_query(
    *,
    base_cohort_path: Path,
    window_start_sec: int,
    window_end_sec: int,
    lookback_hours: int,
) -> str:
    start_hour = int(window_start_sec // 3600)
    end_hour_exclusive = int(window_end_sec // 3600)
    # The same hourly grid carries urine, CRRT signals, and catheter status so
    # renal SOFA logic can distinguish missing urine from observed zero support.
    urine_low, urine_high = URINE_RRT_HOURLY["physiology"]["urine_ml_hour"]
    urine_kg_low, urine_kg_high = URINE_RRT_HOURLY["physiology"]["urine_ml_kg_hour"]
    crrt_ids = sorted(set(URINE_RRT["crrt_float"]))
    return f"""
    WITH base AS (
        SELECT
            "stay_id",
            "CaseID",
            "weight_kg",
            "HoursOfCRRT",
            "analysis_offset_shift_sec"
        FROM read_parquet({sql_string(base_cohort_path)})
    ),
    hours AS (
        SELECT
            b."stay_id",
            b."CaseID",
            b."weight_kg",
            b."HoursOfCRRT",
            b."analysis_offset_shift_sec",
            h.hour_idx AS "time_hour",
            h.hour_idx * 3600 AS "hour_start_sec",
            (h.hour_idx + 1) * 3600 AS "hour_end_sec"
        FROM base b
        CROSS JOIN range({start_hour}, {end_hour_exclusive}) AS h(hour_idx)
    ),
    urine AS (
        SELECT
            b."stay_id",
            CAST(FLOOR((d.{qident("Offset")} - b."analysis_offset_shift_sec") / 3600.0) AS INTEGER) AS "time_hour",
            SUM(d.{qident("Val")}) AS "urine_ml_hour_raw",
            SUM(CASE
                WHEN d.{qident("Val")} BETWEEN {float(urine_low)} AND {float(urine_high)}
                THEN d.{qident("Val")}
                ELSE NULL
            END) AS "urine_ml_hour",
            SUM(CASE
                WHEN d.{qident("Val")} IS NOT NULL
                 AND NOT (d.{qident("Val")} BETWEEN {float(urine_low)} AND {float(urine_high)})
                THEN 1 ELSE 0
            END) AS "urine_outlier_count"
        FROM {qident("data_float_h")} d
        JOIN base b
          ON d.{qident("CaseID")} = b."CaseID"
        WHERE d.{qident("DataID")} IN ({_ids("urine")})
          AND d.{qident("Offset")} - b."analysis_offset_shift_sec" >= {int(window_start_sec)}
          AND d.{qident("Offset")} - b."analysis_offset_shift_sec" < {int(window_end_sec)}
        GROUP BY b."stay_id", CAST(FLOOR((d.{qident("Offset")} - b."analysis_offset_shift_sec") / 3600.0) AS INTEGER)
    ),
    crrt_map("DataID", "crrt_signal") AS (
        VALUES
        {_crrt_signal_rows()}
    ),
    crrt_events AS (
        SELECT
            b."stay_id",
            CAST(FLOOR((d.{qident("Offset")} - b."analysis_offset_shift_sec") / 3600.0) AS INTEGER) AS "time_hour",
            m."crrt_signal",
            d.{qident("Val")} AS "value"
        FROM {qident("data_float_h")} d
        JOIN base b
          ON d.{qident("CaseID")} = b."CaseID"
        JOIN crrt_map m
          ON d.{qident("DataID")} = m."DataID"
        WHERE d.{qident("DataID")} IN ({", ".join(str(value) for value in crrt_ids)})
          AND d.{qident("Offset")} - b."analysis_offset_shift_sec" >= {int(window_start_sec)}
          AND d.{qident("Offset")} - b."analysis_offset_shift_sec" < {int(window_end_sec)}
    ),
    crrt_hourly AS (
        SELECT
            "stay_id",
            "time_hour",
            MAX(CASE WHEN "crrt_signal" = 'crrt_bloodflow' THEN "value" END) AS "crrt_bloodflow_ml_min",
            MAX(CASE WHEN "crrt_signal" = 'crrt_dialysate_flow' THEN "value" END) AS "crrt_dialysate_flow_ml_h",
            MAX(CASE WHEN "crrt_signal" = 'crrt_substitute_prae' THEN "value" END) AS "crrt_substitute_prae_ml_h",
            MAX(CASE WHEN "crrt_signal" = 'crrt_substitute_post' THEN "value" END) AS "crrt_substitute_post_ml_h",
            MAX(CASE WHEN "crrt_signal" = 'crrt_withdrawal' THEN "value" END) AS "crrt_withdrawal_ml_h",
            MAX(CASE WHEN "crrt_signal" = 'crrt_calcium_substitution' THEN "value" END) AS "crrt_calcium_substitution_pct",
            MAX(CASE
                WHEN "crrt_signal" IN (
                    'crrt_bloodflow',
                    'crrt_dialysate_flow',
                    'crrt_substitute_prae',
                    'crrt_substitute_post',
                    'crrt_withdrawal'
                )
                THEN 1 ELSE 0
            END) AS "crrt_signal_flag",
            MAX(CASE
                WHEN "crrt_signal" IN (
                    'crrt_bloodflow',
                    'crrt_dialysate_flow',
                    'crrt_substitute_prae',
                    'crrt_substitute_post',
                    'crrt_withdrawal'
                )
                 AND "value" > 0
                THEN 1 ELSE 0
            END) AS "crrt_positive_value_flag"
        FROM crrt_events
        GROUP BY "stay_id", "time_hour"
    ),
    urinary_catheter AS (
        SELECT
            h."stay_id",
            h."time_hour",
            MAX(CASE WHEN r.{qident("DataID")} IS NOT NULL THEN 1 ELSE 0 END) AS "urinary_catheter_flag"
        FROM hours h
        LEFT JOIN {qident("data_range")} r
          ON r.{qident("CaseID")} = h."CaseID"
         AND r.{qident("DataID")} IN ({_ids("urinary_catheter")})
         AND r.{qident("Offset")} - h."analysis_offset_shift_sec" < h."hour_end_sec"
         AND COALESCE(r.{qident("OffsetEnd")}, r.{qident("Offset")}) - h."analysis_offset_shift_sec" > h."hour_start_sec"
        GROUP BY h."stay_id", h."time_hour"
    ),
    assembled AS (
        SELECT
            h."stay_id",
            h."CaseID",
            h."time_hour",
            h."weight_kg",
            h."HoursOfCRRT",
            CASE WHEN h."HoursOfCRRT" > 0 THEN 1 ELSE 0 END AS "crrt_ever_cases_flag",
            u."urine_ml_hour_raw",
            u."urine_ml_hour",
            CASE
                WHEN u."urine_ml_hour" IS NOT NULL
                 AND h."weight_kg" > 0
                THEN u."urine_ml_hour" / h."weight_kg"
                ELSE NULL
            END AS "urine_ml_kg_hour",
            COALESCE(u."urine_outlier_count", 0) AS "urine_outlier_count",
            COALESCE(c."crrt_signal_flag", 0) AS "crrt_signal_flag",
            COALESCE(c."crrt_positive_value_flag", 0) AS "crrt_positive_value_flag",
            c."crrt_bloodflow_ml_min",
            c."crrt_dialysate_flow_ml_h",
            c."crrt_substitute_prae_ml_h",
            c."crrt_substitute_post_ml_h",
            c."crrt_withdrawal_ml_h",
            c."crrt_calcium_substitution_pct",
            COALESCE(uc."urinary_catheter_flag", 0) AS "urinary_catheter_flag"
        FROM hours h
        LEFT JOIN urine u
          ON h."stay_id" = u."stay_id"
         AND h."time_hour" = u."time_hour"
        LEFT JOIN crrt_hourly c
          ON h."stay_id" = c."stay_id"
         AND h."time_hour" = c."time_hour"
        LEFT JOIN urinary_catheter uc
          ON h."stay_id" = uc."stay_id"
         AND h."time_hour" = uc."time_hour"
    )
    SELECT
        *,
        -- Rolling urine burden is computed after hourly cleaning; raw hourly
        -- urine remains available for validation and sensitivity checks.
        SUM("urine_ml_hour") OVER (
            PARTITION BY "stay_id"
            ORDER BY "time_hour"
            ROWS BETWEEN {int(lookback_hours) - 1} PRECEDING AND CURRENT ROW
        ) AS "urine_ml_24h_sum",
        SUM("urine_ml_hour") OVER (
            PARTITION BY "stay_id"
            ORDER BY "time_hour"
            ROWS BETWEEN {int(lookback_hours) - 1} PRECEDING AND CURRENT ROW
        ) / NULLIF("weight_kg", 0) / {float(lookback_hours)} AS "urine_ml_kg_h_24h_avg",
        CASE
            WHEN "urine_ml_kg_hour" BETWEEN {float(urine_kg_low)} AND {float(urine_kg_high)}
            THEN "urine_ml_kg_hour"
            ELSE NULL
        END AS "urine_ml_kg_hour_clean"
    FROM assembled
    ORDER BY "stay_id", "time_hour"
    """
