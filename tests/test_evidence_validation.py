from pathlib import Path

import pandas as pd
import pytest

from src.data_processor import process_dataframe
from src.evidence_validation import (
    ai_theme_ids,
    build_evidence_log,
    calculate_agreement,
    evidence_log_markdown,
    find_unsupported_or_weak_findings,
    load_evidence_decisions,
    save_evidence_decision,
    select_golden_set,
)


def test_golden_set_is_bounded_and_balanced():
    df = pd.DataFrame(
        {
            "research_text": [f"Feedback {index}" for index in range(100)],
            "source_platform": (
                ["Google Play Store"] * 50
                + ["YouTube"] * 30
                + ["Apple App Store"] * 10
                + ["Reddit"] * 10
            ),
            "source_url": [f"https://example.com/{index}" for index in range(100)],
            "recordType": ["review"] * 100,
        }
    )
    processed = process_dataframe(df)
    golden = select_golden_set(processed.canonical, limit=20)

    assert len(golden) == 20
    assert set(golden["research_source"]) == {
        "Google Play Store",
        "YouTube",
        "Apple App Store",
        "Reddit",
    }


def test_agreement_calculates_actual_false_positives_and_false_negatives():
    manual = {
        1: {"Trust"},
        2: set(),
        3: {"Settlement"},
    }
    ai = {
        1: {"Trust", "Payment"},
        2: {"Payment"},
        3: set(),
    }

    result = calculate_agreement(manual, ai)

    assert result.compared_records == 3
    assert result.exact_matches == 0
    assert result.false_positive_count == 2
    assert result.false_negative_count == 1
    assert result.agreement_rate == 0


def test_ai_theme_ids_uses_supplied_record_evidence():
    analysis = {
        "themes": [
            {
                "title": "Balance confusion",
                "direct_evidence": [{"record_id": 7}],
                "inferences": [{"record_id": 8}],
                "hypotheses": [],
                "contradictions": [],
            }
        ]
    }
    assert ai_theme_ids(analysis) == {
        7: {"Balance confusion"},
        8: {"Balance confusion"},
    }


def test_weak_finding_is_identified_without_inventing_evidence():
    analysis = {
        "themes": [
            {
                "title": "Unverified theme",
                "description": "Not established by direct evidence.",
                "evidence_type": "hypothesis",
                "confidence": "low",
                "direct_evidence": [],
                "inferences": [{"record_id": 1}],
            }
        ]
    }
    weak = find_unsupported_or_weak_findings(analysis)
    assert len(weak) == 1
    assert "No direct evidence" in weak.iloc[0]["Weakness reasons"]


def test_save_decision_requires_reason_and_persists_decision(tmp_path: Path):
    db_path = tmp_path / "evidence.db"
    ai_finding = {
        "title": "Delayed reminders",
        "description": "AI description.",
        "evidence_type": "mixed",
        "confidence": "medium",
        "direct_evidence": [
            {
                "record_id": 12,
                "original_feedback": "Please remind the borrower.",
                "source_url": "https://example.com/12",
            }
        ],
        "inferences": [],
        "hypotheses": [],
        "contradictions": [],
    }

    with pytest.raises(ValueError):
        save_evidence_decision(
            "Delayed reminders",
            ai_finding,
            "Rejected",
            "",
            db_path=db_path,
        )

    save_evidence_decision(
        "Delayed reminders",
        ai_finding,
        "Rejected",
        "The supplied record does not establish a reminder feature request.",
        db_path=db_path,
    )
    decisions = load_evidence_decisions(db_path)
    assert len(decisions) == 1
    assert decisions.iloc[0]["human_decision"] == "Rejected"
    assert "reminder feature request" in decisions.iloc[0]["human_reason"]


def test_evidence_log_exports_ai_and_human_fields():
    analysis = {
        "themes": [
            {
                "title": "Settlement discomfort",
                "description": "AI summary.",
                "evidence_type": "direct",
                "confidence": "high",
                "direct_evidence": [
                    {
                        "record_id": 5,
                        "original_feedback": "I feel awkward asking.",
                        "source_url": "https://example.com/5",
                    }
                ],
                "inferences": [],
                "hypotheses": [],
                "contradictions": [],
            }
        ]
    }
    decisions = {
        "Settlement discomfort": {
            "decision": "Approved",
            "corrected_title": "",
            "corrected_description": "",
            "reason": "",
        }
    }
    log = build_evidence_log(analysis, decisions)
    markdown = evidence_log_markdown(log)

    assert len(log) == 1
    assert log.iloc[0]["finding_origin"] == "AI-generated"
    assert log.iloc[0]["human_decision"] == "Approved"
    assert "I feel awkward asking." in log.iloc[0]["original_feedback"]
    assert "# Evidence Log" in markdown
