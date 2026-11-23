"""Historical computational-load SQL; candidate until frozen comparison passes."""
from __future__ import annotations
from pathlib import Path
from .common import qident, sql_string
from .itemids import VIS_DRUGS
from .settings import VIS_HOURLY

def _drug_values_sql() -> str:
    rows = []
    for drug_name, spec in VIS_DRUGS.items():
        for drug_id in spec["ids"]:
            rows.append(
                "("
                f"{int(drug_id)}, "
                f"'{drug_name}', "
                f"{float(spec['coef'])}, "
                f"'{spec['conversion']}'"
                ")"
            )
    return ",\n        ".join(rows)

def _clean_case(drug_name_column: str, dose_column: str) -> str:
    pieces = []
    for drug_name, (low, high) in VIS_HOURLY["physiology"].items():
        pieces.append(
            f"WHEN {drug_name_column} = '{drug_name}' "
            f"AND {dose_column} BETWEEN {float(low)} AND {float(high)} THEN {dose_column}"
        )
    return "CASE\n            " + "\n            ".join(pieces) + "\n            ELSE NULL\n        END"

def vis_events_query(
    *,
    base_cohort_path: Path,
    window_start_sec: int,
    window_end_sec: int,
) -> str:
    # Medication intervals are clipped to the analysis window before hourly
    # expansion so a long infusion contributes only to overlapping hours.
    return f"""
    WITH drug_map("DrugID", "drug_name", "vis_coef", "conversion") AS (
        VALUES
        {_drug_values_sql()}
    ),
    base AS (
        SELECT
            "stay_id",
            "CaseID",
            "PatientID",
            "analysis_offset_shift_sec",
            "weight_kg"
        FROM read_parquet({sql_string(base_cohort_path)})
    ),
    events AS (
        SELECT
            b."stay_id",
            m.{qident("CaseID")},
            m.{qident("PatientID")},
            m.{qident("DrugID")},
            d."drug_name",
            d."vis_coef",
            d."conversion",
            m.{qident("Offset")} - b."analysis_offset_shift_sec" AS "start_offset_sec",
            m.{qident("OffsetDrugEnd")} - b."analysis_offset_shift_sec" AS "end_offset_sec",
            GREATEST(m.{qident("Offset")} - b."analysis_offset_shift_sec", {int(window_start_sec)}) AS "clipped_start_sec",
            LEAST(COALESCE(m.{qident("OffsetDrugEnd")}, m.{qident("Offset")}) - b."analysis_offset_shift_sec", {int(window_end_sec)}) AS "clipped_end_sec",
            m.{qident("Amount")},
            m.{qident("AmountPerMinute")},
            m.{qident("GivenState")},
            b."weight_kg",
            -- Standardize doses first; VIS coefficients are applied only after
            -- raw and physiologically cleaned dose columns are both available.
            CASE
                WHEN d."conversion" = 'g_per_min_to_ug_kg_min'
                 AND b."weight_kg" > 0
                THEN m.{qident("AmountPerMinute")} * 1000000.0 / b."weight_kg"
                WHEN d."conversion" = 'raw_units_per_min'
                THEN m.{qident("AmountPerMinute")}
                ELSE NULL
            END AS "dose_standard",
            CASE
                WHEN d."conversion" = 'g_per_min_to_ug_kg_min' THEN 'ug/kg/min'
                WHEN d."conversion" = 'raw_units_per_min' THEN 'IE/min'
                ELSE NULL
            END AS "dose_standard_unit"
        FROM {qident("medication")} m
        JOIN base b
          ON m.{qident("CaseID")} = b."CaseID"
        JOIN drug_map d
          ON m.{qident("DrugID")} = d."DrugID"
        WHERE m.{qident("Offset")} - b."analysis_offset_shift_sec" < {int(window_end_sec)}
          AND COALESCE(m.{qident("OffsetDrugEnd")}, m.{qident("Offset")}) - b."analysis_offset_shift_sec" > {int(window_start_sec)}
          AND m.{qident("AmountPerMinute")} IS NOT NULL
    )
    SELECT
        *,
        {_clean_case('"drug_name"', '"dose_standard"')} AS "dose_standard_clean",
        CASE
            WHEN "dose_standard" IS NOT NULL
             AND {_clean_case('"drug_name"', '"dose_standard"')} IS NULL
            THEN 1 ELSE 0
        END AS "dose_outlier_flag"
    FROM events
    WHERE "clipped_end_sec" > "clipped_start_sec"
    ORDER BY "stay_id", "start_offset_sec", "DrugID"
    """

def vis_hourly_query(
    *,
    events_path: Path,
    base_cohort_path: Path,
    window_start_sec: int,
    window_end_sec: int,
) -> str:
    start_hour = int(window_start_sec // 3600)
    end_hour_exclusive = int(window_end_sec // 3600)
    return f"""
    WITH base_hours AS (
        SELECT
            b."stay_id",
            b."CaseID",
            h.hour_idx AS "time_hour",
            h.hour_idx * 3600 AS "hour_start_sec",
            (h.hour_idx + 1) * 3600 AS "hour_end_sec"
        FROM read_parquet({sql_string(base_cohort_path)}) b
        CROSS JOIN range({start_hour}, {end_hour_exclusive}) AS h(hour_idx)
    ),
    expanded AS (
        SELECT
            h."stay_id",
            h."CaseID",
            h."time_hour",
            e."drug_name",
            e."dose_standard",
            e."dose_standard_clean",
            e."vis_coef",
            e."dose_outlier_flag"
        FROM base_hours h
        LEFT JOIN read_parquet({sql_string(events_path)}) e
          ON h."stay_id" = e."stay_id"
         AND e."clipped_start_sec" < h."hour_end_sec"
         AND e."clipped_end_sec" > h."hour_start_sec"
    ),
    hourly AS (
        SELECT
            "stay_id",
            "CaseID",
            "time_hour",
            MAX(CASE WHEN "drug_name" = 'epinephrine' THEN "dose_standard" END) AS "epinephrine_raw",
            MAX(CASE WHEN "drug_name" = 'norepinephrine' THEN "dose_standard" END) AS "norepinephrine_raw",
            MAX(CASE WHEN "drug_name" = 'dopamine' THEN "dose_standard" END) AS "dopamine_raw",
            MAX(CASE WHEN "drug_name" = 'dobutamine' THEN "dose_standard" END) AS "dobutamine_raw",
            MAX(CASE WHEN "drug_name" = 'milrinone' THEN "dose_standard" END) AS "milrinone_raw",
            MAX(CASE WHEN "drug_name" = 'vasopressin' THEN "dose_standard" END) AS "vasopressin_raw",
            MAX(CASE WHEN "drug_name" = 'epinephrine' THEN "dose_standard_clean" END) AS "epinephrine_clean",
            MAX(CASE WHEN "drug_name" = 'norepinephrine' THEN "dose_standard_clean" END) AS "norepinephrine_clean",
            MAX(CASE WHEN "drug_name" = 'dopamine' THEN "dose_standard_clean" END) AS "dopamine_clean",
            MAX(CASE WHEN "drug_name" = 'dobutamine' THEN "dose_standard_clean" END) AS "dobutamine_clean",
            MAX(CASE WHEN "drug_name" = 'milrinone' THEN "dose_standard_clean" END) AS "milrinone_clean",
            MAX(CASE WHEN "drug_name" = 'vasopressin' THEN "dose_standard_clean" END) AS "vasopressin_clean",
            MAX(COALESCE("dose_outlier_flag", 0)) AS "vis_dose_outlier_flag"
        FROM expanded
        GROUP BY "stay_id", "CaseID", "time_hour"
    )
    SELECT
        *,
        COALESCE("dopamine_raw", 0)
          + COALESCE("dobutamine_raw", 0)
          + 100.0 * COALESCE("epinephrine_raw", 0)
          + 100.0 * COALESCE("norepinephrine_raw", 0)
          + 10.0 * COALESCE("milrinone_raw", 0)
          + 10000.0 * COALESCE("vasopressin_raw", 0)
          AS "vis_raw",
        COALESCE("dopamine_clean", 0)
          + COALESCE("dobutamine_clean", 0)
          + 100.0 * COALESCE("epinephrine_clean", 0)
          + 100.0 * COALESCE("norepinephrine_clean", 0)
          + 10.0 * COALESCE("milrinone_clean", 0)
          + 10000.0 * COALESCE("vasopressin_clean", 0)
          AS "vis_clean",
        CASE
            WHEN COALESCE("dopamine_clean", 0)
              + COALESCE("dobutamine_clean", 0)
              + COALESCE("epinephrine_clean", 0)
              + COALESCE("norepinephrine_clean", 0)
              + COALESCE("milrinone_clean", 0)
              + COALESCE("vasopressin_clean", 0) > 0
            THEN 1 ELSE 0
        END AS "any_vis_clean"
    FROM hourly
    ORDER BY "stay_id", "time_hour"
    """
