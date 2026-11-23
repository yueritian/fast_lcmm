"""Historical computational-load SQL; candidate until frozen comparison passes."""
from __future__ import annotations
from pathlib import Path
from .common import qident, sql_string
from .itemids import ANTIINFECTIVES
from .settings import SEPSIS3_PROXY

def _antiinfective_rows_sql() -> str:
    rows = []
    for drug_id, spec in ANTIINFECTIVES.items():
        name = spec["name"].replace("'", "''")
        category = spec["category"].replace("'", "''")
        rows.append(
            "("
            f"{int(drug_id)}, "
            f"'{name}', "
            f"'{category}'"
            ")"
        )
    return ",\n        ".join(rows)

def antibiotic_events_query(*, base_cohort_path: Path) -> str:
    # The drug map comes from config.itemids so reviewed anti-infective categories
    # remain visible and versioned instead of being hidden inside SQL literals.
    return f"""
    WITH antiinfective_drugs("DrugID", "drug_name", "antiinfective_category") AS (
        VALUES
        {_antiinfective_rows_sql()}
    ),
    base AS (
        SELECT "stay_id", "CaseID", "PatientID", "analysis_offset_shift_sec"
        FROM read_parquet({sql_string(base_cohort_path)})
    )
    SELECT
        b."stay_id",
        m.{qident("CaseID")},
        m.{qident("PatientID")},
        m.{qident("DrugID")},
        a."drug_name",
        a."antiinfective_category",
        CASE WHEN a."antiinfective_category" = 'antibacterial' THEN 1 ELSE 0 END AS "is_systemic_antibacterial",
        CASE WHEN a."antiinfective_category" <> 'antibacterial' THEN 1 ELSE 0 END AS "excluded_from_antibiotic_proxy",
        m.{qident("Offset")} - b."analysis_offset_shift_sec" AS "start_offset_sec",
        m.{qident("OffsetDrugEnd")} - b."analysis_offset_shift_sec" AS "end_offset_sec",
        (m.{qident("OffsetDrugEnd")} - m.{qident("Offset")}) / 60.0 AS "duration_min",
        m.{qident("IsSingleDose")},
        m.{qident("Amount")},
        m.{qident("AmountPerMinute")},
        m.{qident("GivenState")}
    FROM {qident("medication")} m
    JOIN base b
      ON m.{qident("CaseID")} = b."CaseID"
    JOIN antiinfective_drugs a
      ON m.{qident("DrugID")} = a."DrugID"
    ORDER BY b."stay_id", m.{qident("Offset")}, m.{qident("DrugID")}
    """

def antibiotic_proxy_query(
    # This is deliberately an antibiotics-only T0 proxy. Culture timestamps are
    # not available in the reviewed SICDB fields, so specificity is documented.
    *,
    base_cohort_path: Path,
    events_path: Path,
    window_start_sec: int,
    window_end_sec: int,
) -> str:
    return f"""
    WITH base AS (
        SELECT "stay_id", "CaseID", "PatientID"
        FROM read_parquet({sql_string(base_cohort_path)})
    ),
    events AS (
        SELECT *
        FROM read_parquet({sql_string(events_path)})
    ),
    agg AS (
        SELECT
            b."stay_id",
            b."CaseID",
            b."PatientID",
            MIN(CASE WHEN e."is_systemic_antibacterial" = 1 THEN e."start_offset_sec" END) AS "first_antibacterial_offset_sec_any_time",
            MIN(CASE
                WHEN e."is_systemic_antibacterial" = 1
                 AND e."start_offset_sec" >= {int(window_start_sec)}
                 AND e."start_offset_sec" < {int(window_end_sec)}
                THEN e."start_offset_sec"
            END) AS "first_antibacterial_offset_sec",
            MIN(e."start_offset_sec") AS "first_antiinfective_offset_sec",
            COUNT(e.*) AS "antiinfective_event_rows",
            COUNT(CASE WHEN e."antiinfective_category" = 'antibacterial' THEN 1 END) AS "antibacterial_event_rows",
            MAX(CASE WHEN e."antiinfective_category" = 'antibacterial' THEN 1 ELSE 0 END) AS "has_antibacterial",
            MAX(CASE WHEN e."antiinfective_category" = 'antifungal' THEN 1 ELSE 0 END) AS "has_antifungal",
            MAX(CASE WHEN e."antiinfective_category" = 'antiviral' THEN 1 ELSE 0 END) AS "has_antiviral",
            MAX(CASE WHEN e."antiinfective_category" = 'gut_local' THEN 1 ELSE 0 END) AS "has_gut_local"
        FROM base b
        LEFT JOIN events e
          ON b."stay_id" = e."stay_id"
        GROUP BY b."stay_id", b."CaseID", b."PatientID"
    )
    SELECT
        *,
        CASE
            WHEN "first_antibacterial_offset_sec" IS NOT NULL
            THEN 1 ELSE 0
        END AS "suspected_infection_antibiotic_proxy",
        CASE
            WHEN "first_antibacterial_offset_sec" >= 0
             AND "first_antibacterial_offset_sec" < 21600
            THEN 1 ELSE 0
        END AS "first_antibacterial_0_6h",
        CASE
            WHEN "first_antibacterial_offset_sec" >= 0
             AND "first_antibacterial_offset_sec" < 86400
            THEN 1 ELSE 0
        END AS "first_antibacterial_0_24h",
        CASE
            WHEN "first_antibacterial_offset_sec" >= 0
             AND "first_antibacterial_offset_sec" < 259200
            THEN 1 ELSE 0
        END AS "first_antibacterial_0_72h",
        'antibiotics_only_no_culture' AS "suspected_infection_method",
        'Proxy: culture timestamp unavailable; likely higher sensitivity and lower specificity than antibiotics+culture.' AS "proxy_bias_note"
    FROM agg
    ORDER BY "stay_id"
    """
