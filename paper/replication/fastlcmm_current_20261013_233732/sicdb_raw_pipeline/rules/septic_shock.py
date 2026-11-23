"""Historical computational-load SQL; candidate until frozen comparison passes."""
from __future__ import annotations
from pathlib import Path
from .common import qident, sql_string
from .settings import SEPSIS3_PROXY

def _lactate_condition(column: str, operator: str, threshold: float) -> str:
    if operator not in {">", ">="}:
        raise ValueError("lactate_operator must be '>' or '>='")
    return f"{column} {operator} {float(threshold)}"

def septic_shock_proxy_query(
    *,
    sepsis_proxy_path: Path,
    sofa_hourly_path: Path,
    labs_events_path: Path,
    vasopressor_window_start_sec: int,
    vasopressor_window_end_sec: int,
    lactate_window_start_sec: int,
    lactate_window_end_sec: int,
    lactate_threshold_mmol_l: float,
    lactate_operator: str,
    map_target_mmHg: float,
    require_map_target_during_vasopressor: bool,
) -> str:
    # Shock is layered on the sepsis proxy: sepsis first, then vasopressor and
    # lactate evidence in windows relative to the same antibiotic-derived T0.
    lactate_main = _lactate_condition('"max_lactate"', lactate_operator, lactate_threshold_mmol_l)
    map_requirement = (
        'AND COALESCE(v."vasopressor_with_map_ge_target", 0) = 1'
        if require_map_target_during_vasopressor
        else ""
    )
    return f"""
    WITH sepsis AS (
        SELECT *
        FROM read_parquet({sql_string(sepsis_proxy_path)})
    ),
    hourly AS (
        SELECT
            *,
            "time_hour" * 3600 AS "hour_start_sec",
            CASE
                WHEN COALESCE("norepinephrine_clean", 0) > 0
                  OR COALESCE("epinephrine_clean", 0) > 0
                  OR COALESCE("dopamine_clean", 0) > 0
                  OR COALESCE("vasopressin_clean", 0) > 0
                THEN 1 ELSE 0
            END AS "shock_vasopressor_hour"
        FROM read_parquet({sql_string(sofa_hourly_path)})
    ),
    vasopressor AS (
    -- MAP-on-vasopressor summaries support the main definition and sensitivity
    -- review; they are not used to infer fluid resuscitation.
        SELECT
            s."stay_id",
            MAX(h."shock_vasopressor_hour") AS "shock_vasopressor",
            MAX(CASE
                WHEN h."shock_vasopressor_hour" = 1
                 AND h."map_clean" >= {float(map_target_mmHg)}
                THEN 1 ELSE 0
            END) AS "vasopressor_with_map_ge_target",
            MIN(CASE WHEN h."shock_vasopressor_hour" = 1 THEN h."map_clean" END) AS "map_on_vasopressor_min",
            MEDIAN(CASE WHEN h."shock_vasopressor_hour" = 1 THEN h."map_clean" END) AS "map_on_vasopressor_median",
            MAX(CASE WHEN h."shock_vasopressor_hour" = 1 THEN h."vis_clean" END) AS "vis_on_vasopressor_max",
            COUNT(CASE WHEN h."shock_vasopressor_hour" = 1 THEN 1 END) AS "vasopressor_hours"
        FROM sepsis s
        LEFT JOIN hourly h
          ON s."stay_id" = h."stay_id"
         AND s."suspected_infection_time_proxy_sec" IS NOT NULL
         AND h."hour_start_sec" >= s."suspected_infection_time_proxy_sec" + {int(vasopressor_window_start_sec)}
         AND h."hour_start_sec" < s."suspected_infection_time_proxy_sec" + {int(vasopressor_window_end_sec)}
        GROUP BY s."stay_id"
    ),
    lactate AS (
        SELECT
            s."stay_id",
            MAX(e."value_clean") AS "max_lactate",
            COUNT(e.*) AS "lactate_events"
        FROM sepsis s
        LEFT JOIN read_parquet({sql_string(labs_events_path)}) e
          ON s."stay_id" = e."stay_id"
         AND e."variable" = 'lactate'
         AND e."value_clean" IS NOT NULL
         AND s."suspected_infection_time_proxy_sec" IS NOT NULL
         AND e."offset_sec" >= s."suspected_infection_time_proxy_sec" + {int(lactate_window_start_sec)}
         AND e."offset_sec" < s."suspected_infection_time_proxy_sec" + {int(lactate_window_end_sec)}
        GROUP BY s."stay_id"
    )
    SELECT
        s."stay_id",
        s."CaseID",
        s."PatientID",
        s."suspected_infection_time_proxy_sec",
        s."suspected_infection_antibiotic_proxy",
        s."organ_dysfunction_sofa_ge2",
        s."sepsis3_antibiotic_rass_proxy",
        s."max_sofa_total_rass_surrogate",
        s."max_sofa_total_without_cv_neuro",
        COALESCE(v."shock_vasopressor", 0) AS "shock_vasopressor",
        COALESCE(v."vasopressor_with_map_ge_target", 0) AS "vasopressor_with_map_ge_target",
        v."map_on_vasopressor_min",
        v."map_on_vasopressor_median",
        v."vis_on_vasopressor_max",
        COALESCE(v."vasopressor_hours", 0) AS "vasopressor_hours",
        l."max_lactate",
        COALESCE(l."lactate_events", 0) AS "lactate_events",
        CASE WHEN l."max_lactate" > {float(lactate_threshold_mmol_l)} THEN 1 ELSE 0 END AS "lactate_gt_threshold",
        CASE WHEN l."max_lactate" >= {float(lactate_threshold_mmol_l)} THEN 1 ELSE 0 END AS "lactate_ge_threshold",
        CASE
            WHEN s."sepsis3_antibiotic_rass_proxy" = 1
             AND COALESCE(v."shock_vasopressor", 0) = 1
             AND {lactate_main}
             {map_requirement}
            THEN 1 ELSE 0
        END AS "septic_shock_proxy_main",
        CASE
            WHEN s."sepsis3_antibiotic_rass_proxy" = 1
             AND COALESCE(v."shock_vasopressor", 0) = 1
             AND l."max_lactate" >= {float(lactate_threshold_mmol_l)}
            THEN 1 ELSE 0
        END AS "septic_shock_proxy_lactate_ge",
        CASE
            WHEN s."sepsis3_antibiotic_rass_proxy" = 1
             AND COALESCE(v."shock_vasopressor", 0) = 1
             AND {lactate_main}
            THEN 1 ELSE 0
        END AS "septic_shock_proxy_no_map_requirement",
        'sepsis_proxy_plus_vasopressor_plus_lactate_no_fluid_confirmation' AS "shock_proxy_definition"
    FROM sepsis s
    LEFT JOIN vasopressor v
      ON s."stay_id" = v."stay_id"
    LEFT JOIN lactate l
      ON s."stay_id" = l."stay_id"
    ORDER BY s."stay_id"
    """
