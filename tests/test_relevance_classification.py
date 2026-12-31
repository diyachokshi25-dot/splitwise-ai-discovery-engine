import pandas as pd

from src.data_processor import process_dataframe
from src.relevance_classification import (
    classify_relevance_record,
    relevant_for_main_analysis,
)


def test_original_dataframe_is_not_modified():
    df = pd.DataFrame(
        {
            "research_text": ["I settled with my roommate", "Worst app"],
            "source_platform": ["Reddit", "Apple App Store"],
            "source_url": ["https://example.com/1", "https://example.com/2"],
            "recordType": ["review", "review"],
        }
    )
    result = process_dataframe(df)
    assert len(result.original) == 2
    assert "relevance_category" not in result.original.columns
    assert len(result.canonical) == 2


def test_relevant_and_partial_records_feed_main_analysis():
    records = pd.DataFrame(
        {
            "record_id": [1, 2, 3, 4],
            "relevance_category": [
                "Relevant",
                "Partially relevant",
                "Irrelevant",
                "Cannot determine",
            ],
        }
    )
    filtered = relevant_for_main_analysis(records)
    assert set(filtered["record_id"]) == {1, 2}


def test_relevance_classifier_distinguishes_direct_settlement():
    settled = pd.Series(
        {"feedback_text": "We settled the balance and paid the outstanding amount"}
    )
    advice = pd.Series(
        {"feedback_text": "The article recommends settling expenses within 48 hours"}
    )
    irrelevant = pd.Series({"feedback_text": "Worst app"})
    unknown = pd.Series({"feedback_text": "."})

    assert classify_relevance_record(settled) == "Relevant"
    assert classify_relevance_record(advice) == "Relevant"
    assert classify_relevance_record(irrelevant) == "Irrelevant"
    assert classify_relevance_record(unknown) == "Cannot determine"
