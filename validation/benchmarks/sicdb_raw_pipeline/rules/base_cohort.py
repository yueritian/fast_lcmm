"""Historical computational-load SQL; candidate until frozen comparison passes."""
from __future__ import annotations
from pathlib import Path
from .common import qident, sql_string
from .settings import BASE_COHORT

def base_cohort_query(*, min_age: int, min_icu_los_seconds: int) -> str:
    # SICDB offsets are anchored at the MetaVision case start. ICUOffset shifts all
    # downstream time variables to the ICU/IMC transfer origin used by this project.
    offset_shift = qident("ICUOffset")
    return f"""
    SELECT
        {qident("CaseID")} AS "stay_id",
        {qident("PatientID")} AS "patient_id",
        {qident("CaseID")},
        {qident("PatientID")},
        'SICdb' AS "database",
        {qident("AdmissionYear")},
        {qident("AgeOnAdmission")} AS "age",
        {qident("Sex")} AS "sex_reference_id",
        CASE
            WHEN {qident("Sex")} = 735 THEN 'M'
            WHEN {qident("Sex")} = 736 THEN 'F'
            ELSE NULL
        END AS "sex",
        {qident("WeightOnAdmission")} AS "weight_raw_g",
        CASE
            WHEN {qident("WeightOnAdmission")} > 0
            THEN {qident("WeightOnAdmission")} / 1000.0
            ELSE NULL
        END AS "weight_kg",
        {qident("HeightOnAdmission")} AS "height_raw_cm",
        CASE
            WHEN {qident("HeightOnAdmission")} > 0
            THEN {qident("HeightOnAdmission")}::DOUBLE
            ELSE NULL
        END AS "height_cm",
        CASE
            WHEN {qident("WeightOnAdmission")} > 0
             AND {qident("HeightOnAdmission")} BETWEEN 100 AND 230
            THEN ({qident("WeightOnAdmission")} / 1000.0)
                 / POWER({qident("HeightOnAdmission")} / 100.0, 2)
            ELSE NULL
        END AS "bmi",
        {qident("ICUOffset")} AS "icu_offset_sec",
        {offset_shift} AS "analysis_offset_shift_sec",
        'icu_imc_transfer' AS "analysis_time_origin",
        {qident("TimeOfStay")} AS "metavision_case_los_seconds",
        {qident("TimeOfStay")} - {offset_shift} AS "icu_los_seconds",
        ({qident("TimeOfStay")} - {offset_shift}) / 3600.0 AS "icu_los_hours",
        ({qident("TimeOfStay")} - {offset_shift}) / 86400.0 AS "icu_los_days",
        {qident("HospitalStayDays")} AS "hospital_los_days",
        {qident("saps3")},
        {qident("AdmissionFormHasSepsis")},
        {qident("AdmissionUrgency")},
        {qident("SurgicalAdmissionType")},
        {qident("ICD10Main")},
        {qident("ICD10MainText")},
        {qident("DiagnosisT2")},
        {qident("HoursOfCRRT")},
        {qident("OffsetOfDeath")} AS "OffsetOfDeath",
        {qident("OffsetOfDeath")} - {offset_shift} AS "death_offset_from_analysis_origin_sec",
        CASE
            WHEN {qident("OffsetOfDeath")} IS NOT NULL
             AND {qident("OffsetOfDeath")} - {offset_shift} >= 0
             AND {qident("OffsetOfDeath")} - {offset_shift} <= 28 * 86400
            THEN 1 ELSE 0
        END AS "death_28d_proxy",
        CASE
            WHEN {qident("OffsetOfDeath")} IS NOT NULL
            THEN 1 ELSE 0
        END AS "death_observed_proxy",
        CASE
            WHEN {qident("OffsetOfDeath")} IS NOT NULL
            THEN LEAST(({qident("OffsetOfDeath")} - {offset_shift}) / 86400.0, 28.0)
            ELSE LEAST(({qident("TimeOfStay")} - {offset_shift}) / 86400.0, 28.0)
        END AS "time_to_death_or_censor_28d_proxy",
        {qident("OffsetAfterFirstAdmission")},
        CASE
            WHEN {qident("OffsetAfterFirstAdmission")} = 0 THEN 1
            ELSE 0
        END AS "is_first_icu_stay"
    FROM {qident("cases")}
    WHERE {qident("AgeOnAdmission")} >= {int(min_age)}
      AND {qident("TimeOfStay")} - {offset_shift} >= {int(min_icu_los_seconds)}
    """
