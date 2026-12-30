import pandas as pd

from src.report_builder import build_research_report


def test_final_report_contains_real_counts_and_limitation():
    source_df = pd.DataFrame(
        [
            {"Research source": "Google Play Store", "Records": 1011},
            {"Research source": "YouTube", "Records": 428},
        ]
    )
    report = {
        "total_records": 1475,
        "usable_records": 1474,
        "missing_feedback_text": 1,
        "duplicate_feedback": 140,
        "exact_duplicate_rows": 0,
        "unusable_records": 1,
        "total_columns": 125,
    }
    analysis = {
        "themes": [
            {
                "title": "Social friction",
                "description": "Evidence-backed description.",
                "evidence_type": "mixed",
                "confidence": "high",
                "direct_evidence": [],
                "inferences": [],
                "hypotheses": [],
                "contradictions": [],
            }
        ]
    }
    decisions = pd.DataFrame()
    opportunities = pd.DataFrame()

    markdown = build_research_report(
        "test.csv",
        report,
        source_df,
        analysis,
        decisions,
        opportunities,
    )

    assert "# Splitwise AI Discovery Engine" in markdown
    assert "Total records: 1475" in markdown
    assert "Google Play Store: 1011 records" in markdown
    assert "Social friction" in markdown
    assert "Public-feedback frequency is not market prevalence." in markdown
