"""Historical computational-load SQL; candidate until frozen comparison passes."""
from __future__ import annotations
from pathlib import Path
from .common import qident, sql_string
from .itemids import LABS
from .settings import LABS_HOURLY

def _ids(name: str) -> str:
    return ", ".join(str(value) for value in LABS[name])

def _between(column: str, variable: str) -> str:
    low, high = LABS_HOURLY["physiology"][variable]
    return f"{column} BETWEEN {float(low)} AND {float(high)}"

def labs_events_query(
    *,
    base_cohort_path: Path,
    window_start_sec: int,
    window_end_sec: int,
    lookback_hours: int,
) -> str:
    # Pull an extra lookback window so hour 0 can use pre-origin labs when
    # constructing rolling worst values.
    lookback_sec = int(lookback_hours * 3600)
    all_lab_ids = sorted(
        {
            *LABS["lactate"],
            *LABS["platelets"],
            *LABS["total_bilirubin"],
            *LABS["creatinine"],
            *LABS["pf_ratio"],
            *LABS["pao2"],
            *LABS["fio2_lab"],
        }
    )
    return f"""
    WITH base AS (
        SELECT "stay_id", "CaseID", "analysis_offset_shift_sec"
        FROM read_parquet({sql_string(base_cohort_path)})
    ),
    lab AS (
        SELECT
            b."stay_id",
            l.{qident("CaseID")},
            l.{qident("LaboratoryID")},
            l.{qident("Offset")} - b."analysis_offset_shift_sec" AS "offset_sec",
            CAST(FLOOR((l.{qident("Offset")} - b."analysis_offset_shift_sec") / 3600.0) AS INTEGER) AS "event_hour",
            l.{qident("LaboratoryValue")} AS "value",
            l.{qident("LaboratoryType")}
        FROM {qident("laboratory")} l
        JOIN base b
          ON l.{qident("CaseID")} = b."CaseID"
        WHERE l.{qident("Offset")} - b."analysis_offset_shift_sec" >= {int(window_start_sec) - lookback_sec}
          AND l.{qident("Offset")} - b."analysis_offset_shift_sec" < {int(window_end_sec)}
          AND l.{qident("LaboratoryID")} IN ({", ".join(str(value) for value in all_lab_ids)})
    )
    SELECT
        *,
        CASE
            WHEN "LaboratoryID" IN ({_ids("lactate")}) THEN 'lactate'
            WHEN "LaboratoryID" IN ({_ids("platelets")}) THEN 'platelets'
            WHEN "LaboratoryID" IN ({_ids("total_bilirubin")}) THEN 'total_bilirubin'
            WHEN "LaboratoryID" IN ({_ids("creatinine")}) THEN 'creatinine'
            WHEN "LaboratoryID" IN ({_ids("pf_ratio")}) THEN 'pf_direct'
            WHEN "LaboratoryID" IN ({_ids("pao2")}) THEN 'pao2'
            WHEN "LaboratoryID" IN ({_ids("fio2_lab")}) THEN 'fio2_lab'
            ELSE NULL
        END AS "variable",
        CASE
            WHEN "LaboratoryID" IN ({_ids("lactate")}) AND {_between('"value"', "lactate")} THEN "value"
            WHEN "LaboratoryID" IN ({_ids("platelets")}) AND {_between('"value"', "platelets")} THEN "value"
            WHEN "LaboratoryID" IN ({_ids("total_bilirubin")}) AND {_between('"value"', "total_bilirubin")} THEN "value"
            WHEN "LaboratoryID" IN ({_ids("creatinine")}) AND {_between('"value"', "creatinine")} THEN "value"
            WHEN "LaboratoryID" IN ({_ids("pf_ratio")}) AND {_between('"value"', "pf_ratio")} THEN "value"
            WHEN "LaboratoryID" IN ({_ids("pao2")}) AND {_between('"value"', "pao2")} THEN "value"
            WHEN "LaboratoryID" IN ({_ids("fio2_lab")}) AND {_between('"value"', "fio2_percent")} THEN "value" / 100.0
            ELSE NULL
        END AS "value_clean",
        CASE
            WHEN "value" IS NOT NULL AND (
                ("LaboratoryID" IN ({_ids("lactate")}) AND NOT ({_between('"value"', "lactate")}))
             OR ("LaboratoryID" IN ({_ids("platelets")}) AND NOT ({_between('"value"', "platelets")}))
             OR ("LaboratoryID" IN ({_ids("total_bilirubin")}) AND NOT ({_between('"value"', "total_bilirubin")}))
             OR ("LaboratoryID" IN ({_ids("creatinine")}) AND NOT ({_between('"value"', "creatinine")}))
             OR ("LaboratoryID" IN ({_ids("pf_ratio")}) AND NOT ({_between('"value"', "pf_ratio")}))
             OR ("LaboratoryID" IN ({_ids("pao2")}) AND NOT ({_between('"value"', "pao2")}))
             OR ("LaboratoryID" IN ({_ids("fio2_lab")}) AND NOT ({_between('"value"', "fio2_percent")}))
            )
            THEN 1 ELSE 0
        END AS "outlier_flag"
    FROM lab
    WHERE "LaboratoryID" IS NOT NULL
    ORDER BY "stay_id", "offset_sec", "LaboratoryID"
    """

def labs_hourly_query(
    *,
    events_path: Path,
    base_cohort_path: Path,
    window_start_sec: int,
    window_end_sec: int,
    lookback_hours: int,
    pf_pairing_hours: int,
) -> str:
    start_hour = int(window_start_sec // 3600)
    end_hour_exclusive = int(window_end_sec // 3600)
    return f"""
    WITH hours AS (
        SELECT
            b."stay_id",
            b."CaseID",
            h.hour_idx AS "time_hour"
        FROM read_parquet({sql_string(base_cohort_path)}) b
        CROSS JOIN range({start_hour}, {end_hour_exclusive}) AS h(hour_idx)
    ),
    fio2_signal AS (
        SELECT
            b."stay_id",
            d.{qident("Offset")} - b."analysis_offset_shift_sec" AS "offset_sec",
            CAST(FLOOR((d.{qident("Offset")} - b."analysis_offset_shift_sec") / 3600.0) AS INTEGER) AS "event_hour",
            CASE
                WHEN d.{qident("Val")} BETWEEN 21 AND 100 THEN d.{qident("Val")} / 100.0
                WHEN d.{qident("Val")} BETWEEN 0.21 AND 1.0 THEN d.{qident("Val")}
                ELSE NULL
            END AS "fio2"
        FROM {qident("data_float_h")} d
        JOIN read_parquet({sql_string(base_cohort_path)}) b
          ON d.{qident("CaseID")} = b."CaseID"
        WHERE d.{qident("DataID")} IN ({_ids("fio2_vent")})
          AND d.{qident("Offset")} - b."analysis_offset_shift_sec" >= {int(window_start_sec) - int(pf_pairing_hours) * 3600}
          AND d.{qident("Offset")} - b."analysis_offset_shift_sec" < {int(window_end_sec)}
    ),
    fio2_all AS (
        SELECT "stay_id", "offset_sec", "event_hour", "value_clean" AS "fio2"
        FROM read_parquet({sql_string(events_path)})
        WHERE "variable" = 'fio2_lab' AND "value_clean" IS NOT NULL
        UNION ALL
        SELECT "stay_id", "offset_sec", "event_hour", "fio2"
        FROM fio2_signal
        WHERE "fio2" BETWEEN 0.21 AND 1.0
    ),
    -- Reconstruct PF only when a PaO2 event can be paired to the nearest FiO2
    -- within the configured window; direct PF remains preferred downstream.
    pf_reconstructed AS (
        SELECT
            p."stay_id",
            p."event_hour",
            p."value_clean" / NULLIF(f."fio2", 0) AS "pf_reconstructed",
            ROW_NUMBER() OVER (
                PARTITION BY p."stay_id", p."offset_sec", p."LaboratoryID"
                ORDER BY
                    ABS(p."offset_sec" - f."offset_sec"),
                    f."offset_sec",
                    f."fio2"
            ) AS rn
        FROM read_parquet({sql_string(events_path)}) p
        JOIN fio2_all f
          ON p."stay_id" = f."stay_id"
         AND ABS(p."offset_sec" - f."offset_sec") <= {int(pf_pairing_hours) * 3600}
        WHERE p."variable" = 'pao2'
          AND p."value_clean" IS NOT NULL
          AND f."fio2" BETWEEN 0.21 AND 1.0
    ),
    events AS (
        SELECT "stay_id", "event_hour", "variable", "value_clean" AS "value"
        FROM read_parquet({sql_string(events_path)})
        WHERE "variable" IN ('lactate', 'platelets', 'total_bilirubin', 'creatinine', 'pf_direct')
          AND "value_clean" IS NOT NULL
        UNION ALL
        SELECT "stay_id", "event_hour", 'pf_reconstructed' AS "variable", "pf_reconstructed" AS "value"
        FROM pf_reconstructed
        WHERE rn = 1 AND {_between('"pf_reconstructed"', "pf_ratio")}
    ),
    joined AS (
        SELECT
            h."stay_id",
            h."CaseID",
            h."time_hour",
            e."variable",
            e."value"
        FROM hours h
        LEFT JOIN events e
          ON h."stay_id" = e."stay_id"
         AND e."event_hour" <= h."time_hour"
         AND e."event_hour" > h."time_hour" - {int(lookback_hours)}
    )
    SELECT
        "stay_id",
        "CaseID",
        "time_hour",
        MAX(CASE WHEN "variable" = 'lactate' THEN "value" END) AS "lactate_24h_max",
        MIN(CASE WHEN "variable" = 'platelets' THEN "value" END) AS "platelets_24h_min",
        MAX(CASE WHEN "variable" = 'total_bilirubin' THEN "value" END) AS "bilirubin_24h_max",
        MAX(CASE WHEN "variable" = 'creatinine' THEN "value" END) AS "creatinine_24h_max",
        MIN(CASE WHEN "variable" = 'pf_direct' THEN "value" END) AS "pf_direct_24h_min",
        MIN(CASE WHEN "variable" = 'pf_reconstructed' THEN "value" END) AS "pf_reconstructed_24h_min",
        COALESCE(
            MIN(CASE WHEN "variable" = 'pf_direct' THEN "value" END),
            MIN(CASE WHEN "variable" = 'pf_reconstructed' THEN "value" END)
        ) AS "pf_ratio_24h_min",
        CASE
            WHEN MIN(CASE WHEN "variable" = 'pf_direct' THEN "value" END) IS NOT NULL THEN 'direct_3135'
            WHEN MIN(CASE WHEN "variable" = 'pf_reconstructed' THEN "value" END) IS NOT NULL THEN 'reconstructed_pao2_fio2'
            ELSE NULL
        END AS "pf_source"
    FROM joined
    GROUP BY "stay_id", "CaseID", "time_hour"
    ORDER BY "stay_id", "time_hour"
    """
