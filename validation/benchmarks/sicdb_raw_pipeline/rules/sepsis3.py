"""Historical computational-load SQL; candidate until frozen comparison passes."""
from __future__ import annotations
from pathlib import Path
from .common import qident, sql_string
from .settings import SEPSIS3_PROXY

def sepsis3_proxy_query(
    # T0 is the first systemic antibacterial event. SOFA evidence is searched in
    # a configurable window relative to that proxy T0, not relative to admission.
    *,
    antibiotic_proxy_path: Path,
    sofa_hourly_path: Path,
    sofa_window_start_sec: int,
    sofa_window_end_sec: int,
    sofa_threshold: int,
) -> str:
    return f"""
    WITH abx AS (
        SELECT *
        FROM read_parquet({sql_string(antibiotic_proxy_path)})
    ),
    sofa AS (
        SELECT
            *,
            "time_hour" * 3600 AS "hour_start_sec"
        FROM read_parquet({sql_string(sofa_hourly_path)})
    ),
    windowed AS (
        SELECT
            a."stay_id",
            s."time_hour",
            s."sofa_total_rass_surrogate",
            s."sofa_total_without_cv_neuro",
            s."sofa_respiration",
            s."sofa_coagulation",
            s."sofa_liver",
            s."sofa_cardiovascular",
            s."sofa_neuro_rass_surrogate",
            s."sofa_renal",
            s."sofa_missing_components"
        FROM abx a
        LEFT JOIN sofa s
          ON a."stay_id" = s."stay_id"
         AND a."suspected_infection_antibiotic_proxy" = 1
         AND a."first_antibacterial_offset_sec" IS NOT NULL
         AND s."hour_start_sec" >= a."first_antibacterial_offset_sec" + {int(sofa_window_start_sec)}
         AND s."hour_start_sec" < a."first_antibacterial_offset_sec" + {int(sofa_window_end_sec)}
    ),
    sofa_agg AS (
    -- Aggregate SOFA inside the T0-relative window before applying the threshold;
    -- this keeps suspected infection and organ dysfunction as auditable steps.
        SELECT
            "stay_id",
            COUNT("time_hour") AS "sofa_window_hours",
            MAX("sofa_total_rass_surrogate") AS "max_sofa_total_rass_surrogate",
            MAX("sofa_total_without_cv_neuro") AS "max_sofa_total_without_cv_neuro",
            MAX("sofa_respiration") AS "max_sofa_respiration",
            MAX("sofa_coagulation") AS "max_sofa_coagulation",
            MAX("sofa_liver") AS "max_sofa_liver",
            MAX("sofa_cardiovascular") AS "max_sofa_cardiovascular",
            MAX("sofa_neuro_rass_surrogate") AS "max_sofa_neuro_rass_surrogate",
            MAX("sofa_renal") AS "max_sofa_renal",
            MIN("sofa_missing_components") AS "min_sofa_missing_components",
            MEDIAN("sofa_missing_components") AS "median_sofa_missing_components"
        FROM windowed
        GROUP BY "stay_id"
    )
    SELECT
        a."stay_id",
        a."CaseID",
        a."PatientID",
        a."first_antibacterial_offset_sec" AS "suspected_infection_time_proxy_sec",
        a."suspected_infection_antibiotic_proxy",
        a."suspected_infection_method",
        a."proxy_bias_note",
        {int(sofa_window_start_sec)} AS "sofa_window_start_sec_relative_to_t0",
        {int(sofa_window_end_sec)} AS "sofa_window_end_sec_relative_to_t0",
        COALESCE(sa."sofa_window_hours", 0) AS "sofa_window_hours",
        sa."max_sofa_total_rass_surrogate",
        sa."max_sofa_total_without_cv_neuro",
        sa."max_sofa_respiration",
        sa."max_sofa_coagulation",
        sa."max_sofa_liver",
        sa."max_sofa_cardiovascular",
        sa."max_sofa_neuro_rass_surrogate",
        sa."max_sofa_renal",
        sa."min_sofa_missing_components",
        sa."median_sofa_missing_components",
        CASE
            WHEN sa."max_sofa_total_rass_surrogate" >= {int(sofa_threshold)}
            THEN 1 ELSE 0
        END AS "organ_dysfunction_sofa_ge2",
        CASE
            WHEN a."suspected_infection_antibiotic_proxy" = 1
             AND sa."max_sofa_total_rass_surrogate" >= {int(sofa_threshold)}
            THEN 1 ELSE 0
        END AS "sepsis3_antibiotic_rass_proxy",
        'antibiotic_time_no_culture_plus_sofa_rass_surrogate' AS "sepsis3_proxy_definition"
    FROM abx a
    LEFT JOIN sofa_agg sa
      ON a."stay_id" = sa."stay_id"
    ORDER BY a."stay_id"
    """
