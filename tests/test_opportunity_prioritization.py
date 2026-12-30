import pandas as pd

from src.opportunity_prioritization import identify_opportunities


def _decision(decision="Approved", evidence_type="mixed", confidence="high"):
    return pd.DataFrame(
        [
            {
                "finding_id": "balance-context",
                "ai_title": "Fragmented Balance Communication",
                "ai_description": "Users described manual balance reconciliation.",
                "ai_evidence_type": evidence_type,
                "ai_confidence": confidence,
                "record_ids": "22; 24",
                "original_feedback": (
                    "A roommate used a spreadsheet and asked for better balance context."
                ),
                "source_urls": "https://example.com/22; https://example.com/24",
                "human_decision": decision,
                "human_corrected_title": "",
                "human_corrected_description": "",
                "human_reason": "",
            }
        ]
    )


def test_no_opportunities_when_no_human_approval_exists():
    table = identify_opportunities(_decision(decision="Pending"))
    assert table.empty


def test_approved_finding_creates_evidence_backed_opportunity():
    table = identify_opportunities(_decision())

    assert len(table) == 1
    row = table.iloc[0]
    assert row["Opportunity"] == "Fragmented Balance Communication"
    assert row["Supporting record IDs"] == "22; 24"
    assert "https://example.com/22" in row["Supporting URLs"]
    assert "measured" in row["Seven-day settlement influence"]
    assert row["Target user segment"] == "Roommate or housemate"
    assert 0 <= row["Framework priority score"] <= 5


def test_rejected_and_unapproved_findings_are_excluded():
    decisions = pd.concat(
        [
            _decision(decision="Rejected"),
            _decision(decision="Pending"),
        ],
        ignore_index=True,
    )
    assert identify_opportunities(decisions).empty


def test_corrected_finding_uses_human_title_and_description():
    decisions = _decision(decision="Corrected")
    decisions.loc[0, "human_corrected_title"] = "Balance Context Improvement"
    decisions.loc[0, "human_corrected_description"] = (
        "Human-approved description with a narrower scope."
    )

    table = identify_opportunities(decisions)

    assert table.iloc[0]["Opportunity"] == "Balance Context Improvement"
