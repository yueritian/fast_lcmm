"""Frozen computational-load constants (historical revision)."""
MIN_HOURLY_SIGNAL_COUNT = 10

DEFAULT_MEMORY_LIMIT = "4GB"

DEFAULT_THREADS = 2

FLASK_EXPLORER = {
    # Browser-facing aggregate cells below this threshold are displayed as
    # "<10". This does not alter local parquet outputs or research analysis.
    "small_cell_threshold": 10,
}

RAWDATA = {
    "expected_points_per_hour": 60,
    "float_byte_order": "<",
    "zeros_as_null": True,
}

MINUTE_SIGNAL_INVENTORY = {
    "development_max_rows": 1_000_000,
    "full_max_rows": None,
    "min_rows": 1,
    # `rawdata` means hour-internal detail is available. Sampling density is
    # reported separately so sparse events are not mislabeled as continuous.
    "near_minute_min_avg_points_per_hour": 45.0,
    "intermittent_min_avg_points_per_hour": 3.0,
}

MINUTE_SIGNAL_CATALOG_GROUPS = {'vitals_hemodynamics': {'title': '\u751f\u547d\u4f53\u5f81\u4e0e\u8840\u6d41\u52a8\u529b\u5b66',
                         'title_en': 'Vital signs and hemodynamics',
                         'description': '\u5e8a\u65c1\u76d1\u62a4\u751f\u547d\u4f53\u5f81\u3001\u8840\u538b\u3001\u5fc3\u7387\u53ca\u5faa\u73af\u76f8\u5173\u4fe1\u53f7\u3002',
                         'description_en': 'Bedside vital signs, blood pressure, heart rate, and '
                                           'circulation-related signals.',
                         'data_ids': [701,
                                      702,
                                      703,
                                      704,
                                      705,
                                      706,
                                      707,
                                      708,
                                      709,
                                      710,
                                      724,
                                      2018,
                                      2274,
                                      2275,
                                      2276,
                                      2277,
                                      2288,
                                      2289]},
 'respiratory_ventilation': {'title': '\u547c\u5438\u4e0e\u901a\u6c14',
                             'title_en': 'Respiratory and ventilation',
                             'description': '\u547c\u5438\u9891\u7387\u3001\u6c14\u9053\u538b\u529b\u3001\u6f6e\u6c14\u91cf\u3001\u5206\u949f\u901a\u6c14\u91cf\u53ca\u547c\u5438\u673a\u53c2\u6570\u3002',
                             'description_en': 'Respiratory rate, airway pressure, tidal volume, minute '
                                               'ventilation, and ventilator settings.',
                             'data_ids': [712,
                                          713,
                                          715,
                                          716,
                                          717,
                                          718,
                                          719,
                                          2019,
                                          2278,
                                          2279,
                                          2280,
                                          2281,
                                          2282,
                                          2283,
                                          2284,
                                          2285,
                                          3036,
                                          3040,
                                          3120,
                                          3121]},
 'anesthesia_neuro': {'title': '\u9ebb\u9189\u3001\u9547\u9759\u4e0e\u795e\u7ecf\u8bc4\u4f30',
                      'title_en': 'Anesthesia, sedation, and neurologic assessment',
                      'description': '\u9ebb\u9189\u6c14\u4f53\u3001\u9547\u9759\u6df1\u5ea6\u53ca\u5e8a\u65c1\u8bc4\u5206\u4fe1\u53f7\u3002',
                      'description_en': 'Anesthetic gases, sedation depth, and bedside neurologic assessment '
                                        'signals.',
                      'data_ids': [728, 729, 2290, 3037, 3038, 3039, 3122, 3123]},
 'crrt': {'title': 'CRRT',
          'title_en': 'CRRT',
          'description': '\u8fde\u7eed\u80be\u810f\u66ff\u4ee3\u6cbb\u7597\u6d41\u91cf\u4e0e\u9499\u66ff\u4ee3\u76f8\u5173\u4fe1\u53f7\u3002',
          'description_en': 'Continuous renal replacement therapy flow and calcium-substitution signals.',
          'data_ids': [723, 730, 731, 732, 2022, 3071]},
 'outputs_drains': {'title': '\u51fa\u5165\u91cf\u4e0e\u5f15\u6d41',
                    'title_en': 'Outputs and drains',
                    'description': '\u5c3f\u91cf\u3001\u80c3\u7ba1\u548c\u80f8\u8154\u6216\u5176\u4ed6\u5f15\u6d41\u8bb0\u5f55\u3002',
                    'description_en': 'Urine output, gastric tube, thoracic, and other drainage records.',
                    'data_ids': [725, 726, 2309, 2310, 2311, 2312, 2313, 2314, 2315]},
 'oxygen_extracorporeal': {'title': '\u6c27\u7597\u4e0e\u4f53\u5916\u652f\u6301',
                           'title_en': 'Oxygen therapy and extracorporeal support',
                           'description': '\u6c27\u6d41\u91cf\u3001Optiflow / Oxyflow \u53ca ECMO \u76f8\u5173\u4fe1\u53f7\u3002',
                           'description_en': 'Oxygen flow, Optiflow / Oxyflow, and ECMO-related signals.',
                           'data_ids': [2025, 3140, 3141, 3142, 3143, 3144]}}

BASE_COHORT = {
    "min_age": 18,
    "min_icu_los_seconds": 24 * 60 * 60,
    # SICDB raw offsets use the MetaVision case start as zero. The default
    # analytical origin uses the SICDB ICUOffset field: first transfer to ICU
    # or IMC. This is a project-level invariant, not a user option.
    "time_origin": "icu_imc_transfer",
}

VITALS_HOURLY = {
    "min_cnt": MIN_HOURLY_SIGNAL_COUNT,
    "window_sec": (0, 24 * 60 * 60),
    "physiology": {
        "sbp": (40, 240),
        "dbp": (20, 140),
        "map": (30, 180),
        "heart_rate": (30, 180),
        "resp_rate": (4, 80),
        "temperature": (30, 43),
        "spo2": (50, 100),
    },
}

MINUTE_MAP_BURDEN = {
    "data_id": 703,
    "threshold_mmHg": 65.0,
    "physiology": (30.0, 180.0),
    "window_sec": (0, 24 * 60 * 60),
    "zeros_as_null": True,
}

VIS_HOURLY = {
    "window_sec": (0, 24 * 60 * 60),
    "physiology": {
        "epinephrine": (0.0, 5.0),
        "norepinephrine": (0.0, 5.0),
        "dopamine": (0.0, 100.0),
        "dobutamine": (0.0, 100.0),
        "milrinone": (0.0, 5.0),
        "vasopressin": (0.0, 0.2),
    },
    "extreme_vis_flags": [100, 500, 1000],
}

LABS_HOURLY = {
    "window_sec": (0, 24 * 60 * 60),
    "lookback_hours": 24,
    "pf_pairing_hours": 1,
    "physiology": {
        "lactate": (0.1, 30.0),
        "platelets": (1.0, 2000.0),
        "total_bilirubin": (0.1, 60.0),
        "creatinine": (0.1, 30.0),
        "pf_ratio": (50.0, 700.0),
        "pao2": (20.0, 700.0),
        "fio2_percent": (21.0, 100.0),
        "fio2_fraction": (0.21, 1.0),
    },
}

VENTILATION_HOURLY = {
    "window_sec": (0, 24 * 60 * 60),
    "mechanical_ventilation": {
        "peep_threshold_mbar": 3.0,
        "pressure_over_peep_threshold_mbar": 0.0,
    },
    "physiology": {
        "peep": (0.0, 30.0),
        "pressure_over_peep": (0.0, 60.0),
        "fio2_percent": (21.0, 100.0),
        "fio2_fraction": (0.21, 1.0),
        "vent_resp_rate": (0.0, 80.0),
        "pressure_support": (0.0, 80.0),
        "ie_ratio": (0.1, 10.0),
    },
}

URINE_RRT_HOURLY = {
    "window_sec": (0, 24 * 60 * 60),
    "lookback_hours": 24,
    "physiology": {
        "urine_ml_hour": (0.0, 2000.0),
        "urine_ml_kg_hour": (0.0, 50.0),
    },
    "crrt_primary_signal_names": [
        "crrt_bloodflow",
        "crrt_dialysate_flow",
        "crrt_substitute_prae",
        "crrt_substitute_post",
        "crrt_withdrawal",
    ],
}

RASS_HOURLY = {
    "window_sec": (0, 24 * 60 * 60),
    "lookback_hours": 24,
    "physiology": {
        "rass": (-5.0, 4.0),
    },
}

SOFA_HOURLY = {
    "window_sec": (0, 24 * 60 * 60),
    "renal": {
        "use_crrt_as_score4": False,
        "urine_threshold_requires_full_24h": True,
    },
    "neurologic": {
        "component": "rass_surrogate",
    },
}

TIME_WINDOWS = {
    "first_6h": (0, 6 * 60 * 60),
    "first_24h": (0, 24 * 60 * 60),
    "first_28d": (0, 28 * 24 * 60 * 60),
}

SEPSIS3_PROXY = {
    "t0_mode": "antibiotic_proxy_time",
    "suspected_infection": {
        "method": "antibiotic_only",
        # Candidate T0 window for first systemic antibacterial exposure,
        # relative to SICDB first ICU / IMC transfer. The default limits
        # computation to the first 120 hours; users can expand this window.
        "antibiotic_window_sec": (0, 120 * 60 * 60),
        "culture_required": False,
    },
    "organ_dysfunction": {
        "sofa_threshold": 2,
        "sofa_window_sec_relative_to_t0": (-48 * 60 * 60, 24 * 60 * 60),
        # Derived from the default candidate T0 window [0h, 120h) plus SOFA
        # evaluation window [T0-48h, T0+24h): [-48h, 144h).
        "sofa_build_window_sec": (-48 * 60 * 60, 144 * 60 * 60),
        "sofa_build_window_rationale": "covers_default_first_120h_antibacterial_t0_window",
        "neurologic_component": "rass_surrogate",
        "gcs_available": False,
    },
    "septic_shock": {
        "vasopressor_window_sec_relative_to_t0": (-48 * 60 * 60, 24 * 60 * 60),
        "lactate_window_sec_relative_to_t0": (-48 * 60 * 60, 24 * 60 * 60),
        "lactate_threshold_mmol_l": 2.0,
        "lactate_operator": ">",
        "map_target_mmHg": 65,
        "require_map_target_during_vasopressor": False,
    },
}
