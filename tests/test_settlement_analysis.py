import pandas as pd

from src.settlement_analysis import (
    classify_settlement_record,
    settlement_category_summary,
)


def test_explicit_settlement_is_classified():
    record = pd.Series({"feedback_text": "I paid him back and we are fully settled."})
    assert classify_settlement_record(record) == "Explicitly settled"


def test_outside_payment_is_not_presented_as_splitwise_payment():
    record = pd.Series({"feedback_text": "I paid by UPI and settled the balance."})
    assert classify_settlement_record(record) == "Paid outside Splitwise"


def test_owing_money_is_not_assumed_settled():
    record = pd.Series({"feedback_text": "She owes me 2000 rupees."})
    assert classify_settlement_record(record) == "Still unpaid or unresolved"


def test_summary_has_original_ids_and_excerpts():
    records = pd.DataFrame(
        {
            "record_id": [1, 2, 3],
            "feedback_text": [
                "I paid him back.",
                "He owes me money.",
                "No clear settlement outcome.",
            ],
            "research_source": ["A", "B", "C"],
            "source_url": ["https://a", "https://b", "https://c"],
            "settlement_category": [
                "Explicitly settled",
                "Still unpaid or unresolved",
                "Insufficient evidence",
            ],
        }
    )
    summary = settlement_category_summary(records)
    settled = summary.loc[
        summary["Settlement category"] == "Explicitly settled"
    ].iloc[0]
    assert settled["Supporting record count"] == 1
    assert "1" in settled["Supporting record IDs"]
    assert "paid" in settled["Excerpts"].lower()
