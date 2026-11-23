"""Historical computational-load SQL; candidate until frozen comparison passes."""
from __future__ import annotations
from pathlib import Path
from .common import qident, sql_string
from .settings import SOFA_HOURLY

def sofa_hourly_query(
    *,
    base_cohort_path: Path,
    vitals_path: Path,
    vis_path: Path,
    labs_path: Path,
    ventilation_path: Path,
    urine_rtt_path: Path,
    rass_path: Path,
    window_start_sec: int,
    window_end_sec: int,
    use_crrt_as_score4: bool,
    urine_threshold_requires_full_24h: bool,
) -> str:
    # This module builds a SOFA-like scoring surface only. Outcomes and
    # disease labels are joined later in explicit study scripts to avoid leakage.
    crrt_score4_condition = 'OR COALESCE("crrt_signal_flag", 0) = 1' if use_crrt_as_score4 else ""
    crrt_missing_exception = 'AND COALESCE("crrt_signal_flag", 0) = 0' if use_crrt_as_score4 else ""
    urine_hour_condition = '"time_hour" >= 23 AND ' if urine_threshold_requires_full_24h else ""
    start_hour = int(window_start_sec // 3600)
    end_hour_exclusive = int(window_end_sec // 3600)
    return f"""
    WITH hours AS (
        SELECT
            b."stay_id",
            b."CaseID",
            b."age",
            b."sex",
            b."weight_kg",
            b."bmi",
            b."saps3",
            h.hour_idx AS "time_hour"
        FROM read_parquet({sql_string(base_cohort_path)}) b
        CROSS JOIN range({start_hour}, {end_hour_exclusive}) AS h(hour_idx)
    ),
    joined AS (
        SELECT
            h."stay_id",
            h."CaseID",
            h."age",
            h."sex",
            h."weight_kg",
            h."bmi",
            h."saps3",
            h."time_hour",
            v."map_clean",
            l."lactate_24h_max",
            l."platelets_24h_min",
            l."bilirubin_24h_max",
            l."creatinine_24h_max",
            l."pf_ratio_24h_min",
            l."pf_source",
            vent."mech_vent_flag",
            vent."any_vent_setting_flag",
            vent."airway_range_flag",
            vis."dopamine_clean",
            vis."dobutamine_clean",
            vis."epinephrine_clean",
            vis."norepinephrine_clean",
            vis."milrinone_clean",
            vis."vasopressin_clean",
            vis."vis_clean",
            vis."any_vis_clean",
            u."urine_ml_hour",
            u."urine_ml_24h_sum",
            u."urine_ml_kg_h_24h_avg",
            u."crrt_ever_cases_flag",
            u."crrt_signal_flag",
            r."rass_hour_worst",
            r."rass_24h_worst"
        FROM hours h
        LEFT JOIN read_parquet({sql_string(vitals_path)}) v
          ON h."stay_id" = v."stay_id"
         AND h."time_hour" = v."time_hour"
        LEFT JOIN read_parquet({sql_string(labs_path)}) l
          ON h."stay_id" = l."stay_id"
         AND h."time_hour" = l."time_hour"
        LEFT JOIN read_parquet({sql_string(ventilation_path)}) vent
          ON h."stay_id" = vent."stay_id"
         AND h."time_hour" = vent."time_hour"
        LEFT JOIN read_parquet({sql_string(vis_path)}) vis
          ON h."stay_id" = vis."stay_id"
         AND h."time_hour" = vis."time_hour"
        LEFT JOIN read_parquet({sql_string(urine_rtt_path)}) u
          ON h."stay_id" = u."stay_id"
         AND h."time_hour" = u."time_hour"
        LEFT JOIN read_parquet({sql_string(rass_path)}) r
          ON h."stay_id" = r."stay_id"
         AND h."time_hour" = r."time_hour"
    ),
    -- Component scores preserve NULL when the required source evidence is absent;
    -- totals coalesce NULL to zero but expose sofa_missing_components.
    scored AS (
        SELECT
            *,
            CASE
                WHEN "pf_ratio_24h_min" IS NULL THEN NULL
                WHEN "pf_ratio_24h_min" < 100 AND COALESCE("mech_vent_flag", 0) = 1 THEN 4
                WHEN "pf_ratio_24h_min" < 200 AND COALESCE("mech_vent_flag", 0) = 1 THEN 3
                WHEN "pf_ratio_24h_min" < 300 THEN 2
                WHEN "pf_ratio_24h_min" < 400 THEN 1
                ELSE 0
            END AS "sofa_respiration",
            CASE
                WHEN "platelets_24h_min" IS NULL THEN NULL
                WHEN "platelets_24h_min" < 20 THEN 4
                WHEN "platelets_24h_min" < 50 THEN 3
                WHEN "platelets_24h_min" < 100 THEN 2
                WHEN "platelets_24h_min" < 150 THEN 1
                ELSE 0
            END AS "sofa_coagulation",
            CASE
                WHEN "bilirubin_24h_max" IS NULL THEN NULL
                WHEN "bilirubin_24h_max" >= 12.0 THEN 4
                WHEN "bilirubin_24h_max" >= 6.0 THEN 3
                WHEN "bilirubin_24h_max" >= 2.0 THEN 2
                WHEN "bilirubin_24h_max" >= 1.2 THEN 1
                ELSE 0
            END AS "sofa_liver",
            CASE
                WHEN "map_clean" IS NULL
                 AND COALESCE("dopamine_clean", 0)
                   + COALESCE("dobutamine_clean", 0)
                   + COALESCE("epinephrine_clean", 0)
                   + COALESCE("norepinephrine_clean", 0) = 0
                THEN NULL
                WHEN "dopamine_clean" > 15
                  OR "epinephrine_clean" > 0.1
                  OR "norepinephrine_clean" > 0.1 THEN 4
                WHEN "dopamine_clean" > 5
                  OR "epinephrine_clean" > 0
                  OR "norepinephrine_clean" > 0 THEN 3
                WHEN "dopamine_clean" > 0
                  OR "dobutamine_clean" > 0 THEN 2
                WHEN "map_clean" < 70 THEN 1
                ELSE 0
            END AS "sofa_cardiovascular",
            CASE
                WHEN "rass_24h_worst" IS NULL THEN NULL
                WHEN "rass_24h_worst" <= -4 THEN 4
                WHEN "rass_24h_worst" = -3 THEN 3
                WHEN "rass_24h_worst" = -2 THEN 2
                WHEN "rass_24h_worst" = -1 THEN 1
                ELSE 0
            END AS "sofa_neuro_rass_surrogate",
            CASE
                WHEN "creatinine_24h_max" IS NULL
                 AND "urine_ml_24h_sum" IS NULL
                 {crrt_missing_exception}
                THEN NULL
                WHEN "creatinine_24h_max" >= 5.0
                  OR ({urine_hour_condition}"urine_ml_24h_sum" < 200)
                  {crrt_score4_condition}
                THEN 4
                WHEN "creatinine_24h_max" >= 3.5
                  OR ({urine_hour_condition}"urine_ml_24h_sum" < 500)
                THEN 3
                WHEN "creatinine_24h_max" >= 2.0 THEN 2
                WHEN "creatinine_24h_max" >= 1.2 THEN 1
                ELSE 0
            END AS "sofa_renal"
        FROM joined
    )
    SELECT
        *,
        COALESCE("sofa_respiration", 0)
          + COALESCE("sofa_coagulation", 0)
          + COALESCE("sofa_liver", 0)
          + COALESCE("sofa_cardiovascular", 0)
          + COALESCE("sofa_neuro_rass_surrogate", 0)
          + COALESCE("sofa_renal", 0) AS "sofa_total_rass_surrogate",
        COALESCE("sofa_respiration", 0)
          + COALESCE("sofa_coagulation", 0)
          + COALESCE("sofa_liver", 0)
          + COALESCE("sofa_renal", 0) AS "sofa_total_without_cv_neuro",
        (CASE WHEN "sofa_respiration" IS NULL THEN 1 ELSE 0 END
         + CASE WHEN "sofa_coagulation" IS NULL THEN 1 ELSE 0 END
         + CASE WHEN "sofa_liver" IS NULL THEN 1 ELSE 0 END
         + CASE WHEN "sofa_cardiovascular" IS NULL THEN 1 ELSE 0 END
         + CASE WHEN "sofa_neuro_rass_surrogate" IS NULL THEN 1 ELSE 0 END
         + CASE WHEN "sofa_renal" IS NULL THEN 1 ELSE 0 END) AS "sofa_missing_components"
    FROM scored
    ORDER BY "stay_id", "time_hour"
    """
