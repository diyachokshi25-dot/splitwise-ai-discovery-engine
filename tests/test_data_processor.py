from pathlib import Path

import pandas as pd

from src.data_processor import process_dataframe


CSV_PATH = Path(__file__).resolve().parents[1] / "Splitwise_Consolidated_Research_Cleaned.csv"


def test_actual_dataset_profile():
    df = pd.read_csv(CSV_PATH)
    result = process_dataframe(df)

    assert result.report["total_records"] == 1475
    assert result.report["total_columns"] == 125
    assert result.report["source_counts"]["Google Play Store"] == 1011
    assert result.report["source_counts"]["YouTube"] == 428
    assert result.report["source_counts"]["Apple App Store"] == 20
    assert result.report["source_counts"]["Reddit"] == 12
    assert result.report["source_counts"]["Blog"] == 4
    assert result.report["exact_duplicate_rows"] == 0
    assert result.report["missing_feedback_text"] == 1


def test_processing_preserves_original_shape_and_text():
    df = pd.read_csv(CSV_PATH)
    original_text = df["research_text"].copy(deep=True)
    original_urls = df["source_url"].copy(deep=True)
    result = process_dataframe(df)

    pd.testing.assert_frame_equal(result.original, df)
    pd.testing.assert_series_equal(df["research_text"], original_text)
    pd.testing.assert_series_equal(df["source_url"], original_urls)
    assert "Worst app" in set(result.canonical["feedback_text"].dropna())
