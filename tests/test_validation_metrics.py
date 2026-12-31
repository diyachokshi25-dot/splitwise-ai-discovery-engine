import pandas as pd

from src.validation_metrics import (
    canonical_theme,
    compare_sets,
)


def test_theme_aliases_treat_equivalent_labels_as_same():
    assert canonical_theme(
        "Automated Reminders and Repayment Behaviour"
    ) == "Reminders and trust"


def test_theme_comparison_reports_exact_partial_and_disagreement():
    manual = pd.DataFrame(
        [
            {"record_id": 1, "human_theme_label": "Settlement discomfort"},
            {
                "record_id": 2,
                "human_theme_label": "Feature restrictions; Reminders and trust",
            },
            {
                "record_id": 3,
                "human_theme_label": "Complex transactions",
            },
        ]
    )
    ai = {
        1: {"Settlement discomfort"},
        2: {"Reminders and trust"},
        3: {"Settlement discomfort; Complex transactions"},
    }
    ai = {
        1: {"Settlement discomfort"},
        2: {"Reminders and trust"},
        3: {"Complex transactions", "Settlement discomfort"},
    }

    result = compare_sets(manual, ai)

    assert result.compared_records == 3
    assert result.exact_matches == 2
    assert result.partial_matches == 1
    assert result.disagreements == 0
