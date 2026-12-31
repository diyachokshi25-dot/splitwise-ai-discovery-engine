import pandas as pd

from src.research_questions import (
    SUGGESTED_QUESTIONS,
    score_research_question,
)


def test_external_payment_question_matches_upi_records_only():
    records = pd.DataFrame(
        {
            "record_id": [1, 2, 3],
            "research_source": ["Reddit", "YouTube", "Blog"],
            "feedback_text": [
                "I paid the roommate by UPI.",
                "Use another app alternative.",
                "The article explains UPI settlement.",
            ],
            "source_url": [
                "https://example.com/1",
                "https://example.com/2",
                "https://example.com/3",
            ],
        }
    )
    matches = score_research_question(
        records,
        SUGGESTED_QUESTIONS[1],
    )
    assert set(matches["record_id"]) == {1, 3}
    assert 2 not in set(matches["record_id"])


def test_delayed_roommate_question_requires_roommate_context():
    records = pd.DataFrame(
        {
            "record_id": [1, 2],
            "research_source": ["Reddit", "Google Play Store"],
            "feedback_text": [
                "My roommate owed rent for months and kept delaying settlement.",
                "I delayed updating the app settings.",
            ],
            "source_url": ["https://example.com/1", "https://example.com/2"],
        }
    )
    matches = score_research_question(
        records,
        SUGGESTED_QUESTIONS[0],
    )
    assert set(matches["record_id"]) == {1}


def test_different_suggested_questions_return_different_top_records():
    records = pd.DataFrame(
        {
            "record_id": [1, 2, 3],
            "research_source": ["Reddit", "Reddit", "Blog"],
            "feedback_text": [
                "The roommate delays settlement and owes money.",
                "The couple shares expenses and uses a spreadsheet.",
                "UPI is a suggested outside payment method.",
            ],
            "source_url": [
                "https://example.com/1",
                "https://example.com/2",
                "https://example.com/3",
            ],
        }
    )
    delayed = score_research_question(records, SUGGESTED_QUESTIONS[0])
    outside = score_research_question(records, SUGGESTED_QUESTIONS[1])
    couple = score_research_question(records, SUGGESTED_QUESTIONS[3])

    assert set(delayed["record_id"]) == {1}
    assert set(outside["record_id"]) == {3}
    assert set(couple["record_id"]) == {2}
