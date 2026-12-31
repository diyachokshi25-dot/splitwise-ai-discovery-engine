import pandas as pd

from src.validation_metrics import compare_scalar_labels, compare_sets


def test_theme_comparison_only_uses_intersection_with_golden_set():
    golden = pd.DataFrame(
        [
            {"record_id": 1, "human_theme_label": "Settlement discomfort"},
            {"record_id": 22, "human_theme_label": "Reminders and trust"},
        ]
    )
    ai = {
        1: {"Settlement discomfort"},
        22: {"Reminders and trust"},
        1022: {"Complex transactions"},
        1044: {"Settlement discomfort"},
    }

    result = compare_sets(golden, ai)

    assert result.compared_records == 2
    assert result.exact_matches == 2
    assert result.partial_matches == 0
    assert result.disagreements == 0


def test_relevance_and_strength_compare_only_ai_overlap():
    golden = pd.DataFrame(
        [
            {
                "record_id": 1,
                "human_relevance_label": "Relevant",
                "evidence_strength": "Strong",
            },
            {
                "record_id": 22,
                "human_relevance_label": "Relevant",
                "evidence_strength": "Weak",
            },
        ]
    )
    ai_relevance = {1: "Relevant"}
    ai_strength = {22: "Weak"}

    relevance = compare_scalar_labels(
        golden,
        ai_relevance,
        "human_relevance_label",
    )
    strength = compare_scalar_labels(
        golden,
        ai_strength,
        "evidence_strength",
    )

    assert relevance.compared_records == 1
    assert strength.compared_records == 1
