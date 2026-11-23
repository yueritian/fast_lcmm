"""Frozen computational-load constants (historical revision)."""
VITALS = {
    "sbp_arterial": [701],
    "dbp_arterial": [702],
    "map_arterial": [703],
    "heart_rate": [707, 724, 708],
    "resp_rate": [719, 2274],
    "temperature": [709],
    "spo2": [710],
    "rass": [3123],
}

LABS = {
    "lactate": [657, 454, 465],
    "platelets": [314, 315],
    "total_bilirubin": [333],
    "creatinine": [367, 339, 368],
    "pf_ratio": [3135],
    "pao2": [689, 664, 444],
    "fio2_lab": [684],
    "fio2_vent": [2283, 727],
}

VIS_DRUGS = {
    "epinephrine": {"ids": [1502], "coef": 100.0, "conversion": "g_per_min_to_ug_kg_min"},
    "vasopressin": {"ids": [1550], "coef": 10000.0, "conversion": "raw_units_per_min"},
    "dobutamine": {"ids": [1559], "coef": 1.0, "conversion": "g_per_min_to_ug_kg_min"},
    "milrinone": {"ids": [1560], "coef": 10.0, "conversion": "g_per_min_to_ug_kg_min"},
    "norepinephrine": {"ids": [1562], "coef": 100.0, "conversion": "g_per_min_to_ug_kg_min"},
    "dopamine": {"ids": [1618], "coef": 1.0, "conversion": "g_per_min_to_ug_kg_min"},
}

ANTIBIOTICS_BROAD = [
    1401, 1406, 1408, 1418, 1421, 1422, 1423, 1428, 1436, 1439,
    1446, 1451, 1454, 1456, 1457, 1458, 1459, 1460, 1461, 1462,
    1463, 1577, 1603, 1693, 1781, 1803, 1809, 1813, 1819, 1856,
    1913, 1921, 1924, 1942, 1948, 1997,
]

ANTIINFECTIVES = {
    1401: {"name": "Metronidazol", "category": "antibacterial"},
    1406: {"name": "Amoxicillin/Clavulans", "category": "antibacterial"},
    1408: {"name": "Moxifloxacin", "category": "antibacterial"},
    1418: {"name": "Cefazolin", "category": "antibacterial"},
    1421: {"name": "Cefepim", "category": "antibacterial"},
    1422: {"name": "Ciprofloxacin", "category": "antibacterial"},
    1423: {"name": "Cefotaxim", "category": "antibacterial"},
    1428: {"name": "Clindamycin", "category": "antibacterial"},
    1436: {"name": "Flucloxacillin", "category": "antibacterial"},
    1439: {"name": "Ceftazidim", "category": "antibacterial"},
    1446: {"name": "Imipenem/Cilastin", "category": "antibacterial"},
    1451: {"name": "Meropenem", "category": "antibacterial"},
    1454: {"name": "Penicillin G", "category": "antibacterial"},
    1456: {"name": "Ceftriaxon", "category": "antibacterial"},
    1457: {"name": "Ampicillin", "category": "antibacterial"},
    1458: {"name": "Levofloxacin", "category": "antibacterial"},
    1459: {"name": "Piperacillin/Tazobactam", "category": "antibacterial"},
    1460: {"name": "Ampicillin/Sulbactam", "category": "antibacterial"},
    1461: {"name": "Vancomycin", "category": "antibacterial"},
    1462: {"name": "Linezolid", "category": "antibacterial"},
    1463: {"name": "Liposomales Amphotericin B", "category": "antifungal"},
    1577: {"name": "Cefuroxim", "category": "antibacterial"},
    1603: {"name": "Amikacin", "category": "antibacterial"},
    1693: {"name": "Tigecyclin", "category": "antibacterial"},
    1781: {"name": "Amphotericin B", "category": "antifungal"},
    1803: {"name": "Cefpirom sulfat", "category": "antibacterial"},
    1809: {"name": "Rifaximin", "category": "gut_local"},
    1813: {"name": "Daptomycin", "category": "antibacterial"},
    1819: {"name": "Doxycyclin monohydrat", "category": "antibacterial"},
    1856: {"name": "Micafungin", "category": "antifungal"},
    1913: {"name": "Azithromycin", "category": "antibacterial"},
    1921: {"name": "Oseltamivir", "category": "antiviral"},
    1924: {"name": "ZzColistin", "category": "antibacterial"},
    1942: {"name": "Colistin", "category": "antibacterial"},
    1948: {"name": "Ertapenem", "category": "antibacterial"},
    1997: {"name": "Doxycyclin", "category": "antibacterial"},
}

VENTILATION = {
    "endotracheal_tube": [720],
    "tracheal_cannula": [3041],
    "fio2": [2283, 727],
    "peep": [2278],
    "vent_resp_rate": [2282],
    "pressure_support": [2284],
    "ie_ratio": [2285],
    "pressure_over_peep": [3040],
}

URINE_RRT = {
    "urine": [725],
    "urinary_catheter": [3053],
    "crrt_float": [723, 730, 731, 732, 2022, 3071],
}
