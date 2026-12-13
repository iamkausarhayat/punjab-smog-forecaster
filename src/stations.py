"""Station configuration shared by all scripts.

Keys are city -> station name -> WAQI feed id.
A negative uid such as -576556 becomes "A576556" in the feed API.
"""

STATIONS = {
    "lahore": {
        "punjab_university": "A576556",
        "safari_park": "A576550",
        "gt_road": "A576559",
        "multan_road": "A576547",
        "shahdara": "A576544",
        "barki_road": "A576568",
        "dha_phase_6": "A576565",
        "kahna_nau": "A576562",
        "naila_road": "A538468",
    },
    "rawalpindi": {
        "dc_office": "A576574",
        "arid_university": "A576613",
        "drug_testing_lab": "A576592",
    },
    "islamabad": {
        "faisal_avenue": "A521242",
        "street_76": "A520123",
    },
    "faisalabad": {
        "gcu": "A576601",
        "ntu": "A576625",
    },
}