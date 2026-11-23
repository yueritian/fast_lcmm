"""Historical computational-load SQL; candidate until frozen comparison passes."""
from __future__ import annotations
from pathlib import Path
from .common import qident, sql_string
from .itemids import VENTILATION
from .settings import VENTILATION_HOURLY

def _ids(name: str) -> str:
    return ", ".join(str(value) for value in VENTILATION[name])

def _all_setting_ids() -> list[int]:
    ids = []
    for name in (
        "peep",
        "pressure_over_peep",
        "fio2",
        "vent_resp_rate",
        "pressure_support",
        "ie_ratio",
    ):
        ids.extend(VENTILATION[name])
    return sorted(set(ids))

def _setting_case(data_id_column: str) -> str:
    return f"""
        CASE
            WHEN {data_id_column} IN ({_ids("peep")}) THEN 'peep'
            WHEN {data_id_column} IN ({_ids("pressure_over_peep")}) THEN 'pressure_over_peep'
            WHEN {data_id_column} IN ({_ids("fio2")}) THEN 'fio2'
            WHEN {data_id_column} IN ({_ids("vent_resp_rate")}) THEN 'vent_resp_rate'
            WHEN {data_id_column} IN ({_ids("pressure_support")}) THEN 'pressure_support'
            WHEN {data_id_column} IN ({_ids("ie_ratio")}) THEN 'ie_ratio'
            ELSE NULL
        END
    """

def _clean_value_case(variable_column: str, value_column: str) -> str:
    physiology = VENTILATION_HOURLY["physiology"]
    peep_low, peep_high = physiology["peep"]
    pop_low, pop_high = physiology["pressure_over_peep"]
    fio2p_low, fio2p_high = physiology["fio2_percent"]
    fio2f_low, fio2f_high = physiology["fio2_fraction"]
    rr_low, rr_high = physiology["vent_resp_rate"]
    ps_low, ps_high = physiology["pressure_support"]
    ie_low, ie_high = physiology["ie_ratio"]
    return f"""
        CASE
            WHEN {variable_column} = 'peep'
             AND {value_column} BETWEEN {float(peep_low)} AND {float(peep_high)}
            THEN {value_column}
            WHEN {variable_column} = 'pressure_over_peep'
             AND {value_column} BETWEEN {float(pop_low)} AND {float(pop_high)}
            THEN {value_column}
            WHEN {variable_column} = 'fio2'
             AND {value_column} BETWEEN {float(fio2p_low)} AND {float(fio2p_high)}
            THEN {value_column} / 100.0
            WHEN {variable_column} = 'fio2'
             AND {value_column} BETWEEN {float(fio2f_low)} AND {float(fio2f_high)}
            THEN {value_column}
            WHEN {variable_column} = 'vent_resp_rate'
             AND {value_column} BETWEEN {float(rr_low)} AND {float(rr_high)}
            THEN {value_column}
            WHEN {variable_column} = 'pressure_support'
             AND {value_column} BETWEEN {float(ps_low)} AND {float(ps_high)}
            THEN {value_column}
            WHEN {variable_column} = 'ie_ratio'
             AND {value_column} BETWEEN {float(ie_low)} AND {float(ie_high)}
            THEN {value_column}
            ELSE NULL
        END
    """

def ventilation_hourly_query(
    *,
    base_cohort_path: Path,
    window_start_sec: int,
    window_end_sec: int,
    peep_threshold_mbar: float,
    pressure_over_peep_threshold_mbar: float,
) -> str:
    start_hour = int(window_start_sec // 3600)
    end_hour_exclusive = int(window_end_sec // 3600)
    # The primary proxy combines airway ranges and pressure evidence. Any
    # ventilator setting is retained separately as a sensitivity flag.
    setting_ids = ", ".join(str(value) for value in _all_setting_ids())
    variable_case = _setting_case(f'd.{qident("DataID")}')
    clean_case = _clean_value_case('"variable"', '"value"')
    return f"""
    WITH hours AS (
        SELECT
            b."stay_id",
            b."CaseID",
            h.hour_idx AS "time_hour",
            h.hour_idx * 3600 AS "hour_start_sec",
            (h.hour_idx + 1) * 3600 AS "hour_end_sec"
        FROM read_parquet({sql_string(base_cohort_path)}) b
        CROSS JOIN range({start_hour}, {end_hour_exclusive}) AS h(hour_idx)
    ),
    airway_ranges AS (
        SELECT
            b."stay_id",
            r.{qident("CaseID")},
            r.{qident("DataID")},
            r.{qident("Offset")} - b."analysis_offset_shift_sec" AS "start_offset_sec",
            COALESCE(r.{qident("OffsetEnd")}, r.{qident("Offset")}) - b."analysis_offset_shift_sec" AS "end_offset_sec"
        FROM {qident("data_range")} r
        JOIN read_parquet({sql_string(base_cohort_path)}) b
          ON r.{qident("CaseID")} = b."CaseID"
        WHERE r.{qident("DataID")} IN ({_ids("endotracheal_tube")}, {_ids("tracheal_cannula")})
          AND r.{qident("Offset")} - b."analysis_offset_shift_sec" < {int(window_end_sec)}
          AND COALESCE(r.{qident("OffsetEnd")}, r.{qident("Offset")}) - b."analysis_offset_shift_sec" > {int(window_start_sec)}
    ),
    airway_hourly AS (
        SELECT
            h."stay_id",
            h."time_hour",
            MAX(CASE WHEN a.{qident("DataID")} IN ({_ids("endotracheal_tube")}) THEN 1 ELSE 0 END) AS "endotracheal_tube_flag",
            MAX(CASE WHEN a.{qident("DataID")} IN ({_ids("tracheal_cannula")}) THEN 1 ELSE 0 END) AS "tracheal_cannula_flag"
        FROM hours h
        LEFT JOIN airway_ranges a
          ON h."stay_id" = a."stay_id"
         AND a."start_offset_sec" < h."hour_end_sec"
         AND a."end_offset_sec" > h."hour_start_sec"
        GROUP BY h."stay_id", h."time_hour"
    ),
    setting_events AS (
        SELECT
            b."stay_id",
            d.{qident("CaseID")},
            d.{qident("DataID")},
            CAST(FLOOR((d.{qident("Offset")} - b."analysis_offset_shift_sec") / 3600.0) AS INTEGER) AS "time_hour",
            {variable_case} AS "variable",
            d.{qident("Val")} AS "value"
        FROM {qident("data_float_h")} d
        JOIN read_parquet({sql_string(base_cohort_path)}) b
          ON d.{qident("CaseID")} = b."CaseID"
        WHERE d.{qident("DataID")} IN ({setting_ids})
          AND d.{qident("Offset")} - b."analysis_offset_shift_sec" >= {int(window_start_sec)}
          AND d.{qident("Offset")} - b."analysis_offset_shift_sec" < {int(window_end_sec)}
    ),
    setting_clean AS (
        SELECT
            *,
            {clean_case} AS "value_clean"
        FROM setting_events
    ),
    setting_hourly AS (
        SELECT
            "stay_id",
            "time_hour",
            MAX(CASE WHEN "variable" = 'peep' THEN "value_clean" END) AS "peep_mbar",
            MAX(CASE WHEN "variable" = 'pressure_over_peep' THEN "value_clean" END) AS "pressure_over_peep_mbar",
            MAX(CASE WHEN "variable" = 'fio2' THEN "value_clean" END) AS "fio2_fraction",
            MAX(CASE WHEN "variable" = 'vent_resp_rate' THEN "value_clean" END) AS "vent_resp_rate",
            MAX(CASE WHEN "variable" = 'pressure_support' THEN "value_clean" END) AS "pressure_support_mbar",
            MAX(CASE WHEN "variable" = 'ie_ratio' THEN "value_clean" END) AS "ie_ratio",
            MAX(CASE WHEN "value" IS NOT NULL THEN 1 ELSE 0 END) AS "any_vent_setting_flag",
            MAX(CASE WHEN "variable" = 'peep' AND "value_clean" >= {float(peep_threshold_mbar)} THEN 1 ELSE 0 END) AS "peep_ge_threshold_flag",
            MAX(CASE WHEN "variable" = 'pressure_over_peep' AND "value_clean" > {float(pressure_over_peep_threshold_mbar)} THEN 1 ELSE 0 END) AS "pressure_over_peep_positive_flag",
            SUM(CASE WHEN "value" IS NOT NULL AND "value_clean" IS NULL THEN 1 ELSE 0 END) AS "setting_outlier_count"
        FROM setting_clean
        GROUP BY "stay_id", "time_hour"
    )
    SELECT
        h."stay_id",
        h."CaseID",
        h."time_hour",
        COALESCE(a."endotracheal_tube_flag", 0) AS "endotracheal_tube_flag",
        COALESCE(a."tracheal_cannula_flag", 0) AS "tracheal_cannula_flag",
        CASE
            WHEN COALESCE(a."endotracheal_tube_flag", 0) = 1
              OR COALESCE(a."tracheal_cannula_flag", 0) = 1
            THEN 1 ELSE 0
        END AS "airway_range_flag",
        COALESCE(s."peep_ge_threshold_flag", 0) AS "peep_ge_threshold_flag",
        COALESCE(s."pressure_over_peep_positive_flag", 0) AS "pressure_over_peep_positive_flag",
        COALESCE(s."any_vent_setting_flag", 0) AS "any_vent_setting_flag",
        CASE
            WHEN COALESCE(a."endotracheal_tube_flag", 0) = 1
              OR COALESCE(a."tracheal_cannula_flag", 0) = 1
              OR COALESCE(s."peep_ge_threshold_flag", 0) = 1
              OR COALESCE(s."pressure_over_peep_positive_flag", 0) = 1
            THEN 1 ELSE 0
        END AS "mech_vent_flag",
        s."peep_mbar",
        s."pressure_over_peep_mbar",
        s."fio2_fraction",
        s."vent_resp_rate",
        s."pressure_support_mbar",
        s."ie_ratio",
        COALESCE(s."setting_outlier_count", 0) AS "setting_outlier_count"
    FROM hours h
    LEFT JOIN airway_hourly a
      ON h."stay_id" = a."stay_id"
     AND h."time_hour" = a."time_hour"
    LEFT JOIN setting_hourly s
      ON h."stay_id" = s."stay_id"
     AND h."time_hour" = s."time_hour"
    ORDER BY h."stay_id", h."time_hour"
    """
