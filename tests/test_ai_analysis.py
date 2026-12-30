from src.ai_analysis import analyse_in_batches, balanced_record_selection
from src.data_processor import process_dataframe


class FakeClient:
    def __init__(self):
        self.calls = 0

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict:
        self.calls += 1
        if "synthesi" in system_prompt.lower():
            return {
                "themes": [],
                "contradictory_evidence": [],
                "unanswered_questions": ["A test question."],
                "dataset_limitations": ["A test limitation."],
            }
        return {
            "direct_observations": [],
            "inferences": [],
            "hypotheses": [],
            "contradictions": [],
            "unanswered_questions": [],
        }


def test_ai_sample_selects_usable_records_in_round_robin_source_order():
    import pandas as pd

    df = pd.DataFrame(
        {
            "research_text": ["a", "b", "c", "d", "e"],
            "source_platform": ["Blog", "YouTube", "Blog", "Google Play Store", "Reddit"],
            "source_url": [
                "https://example.com/1",
                "https://example.com/2",
                "https://example.com/3",
                "https://example.com/4",
                "https://example.com/5",
            ],
            "recordType": ["review"] * 5,
        }
    )
    result = process_dataframe(df)
    selected = balanced_record_selection(result.canonical, limit=4)

    assert len(selected) == 4
    assert set(selected["research_source"]) == {"Blog", "Google Play Store", "Reddit", "YouTube"}


def test_analysis_returns_evidence_schema_and_no_fabricated_themes():
    import pandas as pd

    df = pd.DataFrame(
        {
            "research_text": ["Could not repay for several days", "Settled quickly"],
            "source_platform": ["Google Play Store", "Apple App Store"],
            "source_url": [
                "https://example.com/google",
                "https://example.com/apple",
            ],
            "recordType": ["review", "review"],
        }
    )
    result = process_dataframe(df)
    client = FakeClient()

    analysis = analyse_in_batches(
        result.canonical,
        client=client,
        model="fake-model",
        limit=2,
        batch_size=25,
    )

    assert analysis["themes"] == []
    assert analysis["records_analyzed"] == 2
    assert analysis["unanswered_questions"] == ["A test question."]
