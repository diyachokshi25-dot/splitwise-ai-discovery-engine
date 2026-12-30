from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


EVIDENCE_SCORES = {
    "strong direct": 5,
    "weak direct": 3,
    "inference": 2,
    "hypothesis": 1,
}

CONFIDENCE_SCORES = {
    "high": 5,
    "medium": 3,
    "low": 1,
}


@dataclass(frozen=True)
class OpportunityWeights:
    impact: int = 35
    record_support: int = 20
    evidence_strength: int = 25
    feasibility: int = 15
    risk: int = 5


def _text(value: object) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def _approved_decisions(decisions: pd.DataFrame) -> pd.DataFrame:
    if decisions is None or decisions.empty:
        return pd.DataFrame()
    if "human_decision" not in decisions.columns:
        return pd.DataFrame()
    return decisions[
        decisions["human_decision"].astype(str).str.strip().str.lower().isin(
            {"approved", "corrected"}
        )
    ].copy()


def _record_count(decision: pd.Series) -> int:
    record_ids = _text(decision.get("record_ids"))
    if not record_ids:
        return 0
    unique_ids = {
        value.strip()
        for value in record_ids.replace(",", ";").split(";")
        if value.strip()
    }
    return len(unique_ids)


def _evidence_strength(decision: pd.Series) -> tuple[str, int]:
    evidence_type = _text(decision.get("ai_evidence_type")).lower()
    confidence = _text(decision.get("ai_confidence")).lower()
    direct_count = 1 if "direct" in evidence_type else 0
    base = CONFIDENCE_SCORES.get(confidence, 1)
    score = min(5, base if direct_count or base >= 3 else base + 1)
    if score >= 5:
        label = "Strong"
    elif score >= 3:
        label = "Moderate"
    else:
        label = "Weak"
    return label, score


def _segment_support(feedback: str) -> str:
    text = feedback.lower()
    segments = []
    rules = (
        ("Roommate or housemate", ("roommate", "flatmate", "housemate")),
        ("Couple or partner", ("partner", "couple", "boyfriend", "girlfriend")),
        ("Trip or travel group", ("trip", "travel", "vacation")),
        ("Friends", ("friend", "friends")),
        ("Family", ("family", "parent", "sibling")),
    )
    for segment, terms in rules:
        if any(term in text for term in terms):
            segments.append(segment)
    return "; ".join(dict.fromkeys(segments)) if segments else "Not established"


def _opportunity_template(title: str, evidence_type: str) -> dict:
    title_lower = title.lower()
    evidence_lower = evidence_type.lower()

    if "paywall" in title_lower or "feature limitation" in title_lower:
        return {
            "user_problem": "Restrictions may prevent users from recording or reviewing shared expenses.",
            "behaviour": "Users encounter entry or feature limitations before shared expenses are fully tracked.",
            "product_improvement": "Improve discoverability and usability of core expense-entry and balance-review workflows without changing pricing or external payment systems.",
            "user_value": "Less interruption when recording and reviewing shared expenses.",
            "impact": 4,
            "feasibility": 4,
            "risk": 2,
        }
    if "social friction" in title_lower or "emotional" in title_lower:
        return {
            "user_problem": "Social discomfort may delay review or acknowledgement of outstanding balances.",
            "behaviour": "Users postpone reconciliation or face uncomfortable communication around outstanding amounts.",
            "product_improvement": "Add neutral, group-visible settlement context and an optional preparation workflow that helps users review balances before discussion.",
            "user_value": "Lower social friction during reconciliation.",
            "impact": 5,
            "feasibility": 4,
            "risk": 3,
        }
    if "complex" in title_lower or "transaction" in title_lower:
        return {
            "user_problem": "Mixed, recurring or uneven expenses can be difficult to enter and interpret.",
            "behaviour": "Users abandon detailed tracking or perform later manual reconciliation.",
            "product_improvement": "Improve split configuration, recurring-expense handling and balance explanations using in-product workflows.",
            "user_value": "More accurate and easier-to-understand shared-expense records.",
            "impact": 5,
            "feasibility": 4,
            "risk": 2,
        }
    if "reminder" in title_lower or "trust" in title_lower:
        return {
            "user_problem": "Users may lose confidence in balances or believe nudges are ineffective.",
            "behaviour": "Users manually verify balances or delay action while uncertainty remains.",
            "product_improvement": "Add transparent balance explanations, calculation history and discrepancy review without automated debtor reminders or financial rewards.",
            "user_value": "Greater confidence in whether balances are correct.",
            "impact": 4,
            "feasibility": 5,
            "risk": 2,
        }
    if "fragment" in title_lower or "workaround" in title_lower or "communication" in title_lower:
        return {
            "user_problem": "Settlement information may be split across Splitwise, chat and spreadsheets.",
            "behaviour": "Users maintain parallel records and manually reconcile external information.",
            "product_improvement": "Provide clearer in-product expense context, discussion history and export or import workflows that reduce parallel tracking.",
            "user_value": "A more consistent record and easier settlement review.",
            "impact": 4,
            "feasibility": 4,
            "risk": 3,
        }
    return {
        "user_problem": "The approved finding identifies a user problem, but no specific product mechanism is established.",
        "behaviour": "The exact behavior is not sufficiently established by the approved evidence.",
        "product_improvement": "Run focused discovery to define a realistic in-product intervention.",
        "user_value": "Potentially lower friction, if further evidence confirms the problem.",
        "impact": 3,
        "feasibility": 3,
        "risk": 4,
    }


def _score_scale(value: int) -> float:
    return max(1.0, min(5.0, float(value)))


def identify_opportunities(
    decisions: pd.DataFrame,
    weights: OpportunityWeights = OpportunityWeights(),
) -> pd.DataFrame:
    approved = _approved_decisions(decisions)
    if approved.empty:
        return pd.DataFrame(
            columns=[
                "Opportunity",
                "User problem",
                "Target user segment",
                "Contributing behaviour",
                "Supporting record IDs",
                "Supporting feedback",
                "Supporting URLs",
                "Seven-day settlement influence",
                "Proposed product improvement",
                "Expected user value",
                "Evidence strength",
                "Risks and limitations",
                "Impact score",
                "Record support score",
                "Evidence score",
                "Feasibility score",
                "Risk score",
                "Framework priority score",
            ]
        )

    rows = []
    for _, decision in approved.iterrows():
        title = _text(decision.get("human_corrected_title")) or _text(
            decision.get("ai_title")
        ) or "Approved finding"
        description = _text(decision.get("human_corrected_description")) or _text(
            decision.get("ai_description")
        )
        feedback = _text(decision.get("original_feedback"))
        urls = _text(decision.get("source_urls"))
        record_count = _record_count(decision)
        evidence_label, evidence_score = _evidence_strength(decision)
        template = _opportunity_template(
            title,
            _text(decision.get("ai_evidence_type")),
        )

        record_support_score = 1.0
        if record_count >= 5:
            record_support_score = 5.0
        elif record_count >= 3:
            record_support_score = 4.0
        elif record_count >= 2:
            record_support_score = 3.0

        impact_score = _score_scale(template["impact"])
        feasibility_score = _score_scale(template["feasibility"])
        risk_score = _score_scale(template["risk"])
        weighted_score = (
            impact_score * weights.impact
            + record_support_score * weights.record_support
            + evidence_score * weights.evidence_strength
            + feasibility_score * weights.feasibility
            + (6 - risk_score) * weights.risk
        ) / 100

        limitation = (
            "Public-feedback frequency is not market prevalence. "
            "The score is a transparent prioritisation input, not a measured "
            "seven-day settlement uplift. "
        )
        limitation += (
            "No segment claim is made unless the feedback explicitly contains it."
        )
        if evidence_label == "Weak":
            limitation += " The approved evidence is weak and needs further validation."

        rows.append(
            {
                "Opportunity": title,
                "User problem": template["user_problem"],
                "Target user segment": _segment_support(feedback),
                "Contributing behaviour": template["behaviour"],
                "Supporting record IDs": _text(decision.get("record_ids")),
                "Supporting feedback": feedback,
                "Supporting URLs": urls,
                "Seven-day settlement influence": (
                    "May reduce reconciliation or tracking friction that could delay "
                    "full settlement. This relationship is not measured."
                ),
                "Proposed product improvement": template["product_improvement"],
                "Expected user value": template["user_value"],
                "Evidence strength": evidence_label,
                "Risks and limitations": limitation,
                "Impact score": impact_score,
                "Record support score": record_support_score,
                "Evidence score": evidence_score,
                "Feasibility score": feasibility_score,
                "Risk score": risk_score,
                "Framework priority score": round(weighted_score, 2),
                "AI/original finding description": description,
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["Framework priority score", "Opportunity"],
        ascending=[False, True],
    ).reset_index(drop=True)
