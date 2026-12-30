import pandas as pd

from src.ai_analysis import usable_records
from src.data_processor import process_dataframe


def test_missing_source_url_marks_record_unusable():
    df = pd.DataFrame(
        {
            "research_text": ["A settlement concern"],
            "source_platform": ["Apple App Store"],
            "source_url": [None],
            "recordType": ["review"],
        }
    )
    result = process_dataframe(df)
    assert bool(result.canonical.iloc[0]["unusable_record"])
    assert usable_records(result.canonical).empty


def test_duplicate_feedback_is_removed_from_ai_analysis():
    df = pd.DataFrame(
        {
            "research_text": ["Same concern", "Same concern", "Different concern"],
            "source_platform": ["Google Play Store", "Google Play Store", "Reddit"],
            "source_url": [
                "https://example.com/1",
                "https://example.com/2",
                "https://example.com/3",
            ],
            "recordType": ["review", "review", "review"],
        }
    )
    result = process_dataframe(df)
    records = usable_records(result.canonical)
    assert len(records) == 2


def test_actual_dataset_duplicate_exact_and_source_profile():
    df = pd.read_csv("Splitwise_Consolidated_Research_Cleaned.csv")
    result = process_dataframe(df)
    assert len(df) == 1475
    assert len(df.columns) == 125
    assert result.report["exact_duplicate_rows"] == 0
    assert result.report["source_counts"]["Google Play Store"] == 1011
    assert result.report["source_counts"]["YouTube"] == 428
