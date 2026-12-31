from __future__ import annotations

import re

import pandas as pd


RELEVANCE_CATEGORIES = (
    "Relevant",
    "Partially relevant",
    "Irrelevant",
    "Cannot determine",
)


IRRELEVANT_PATTERNS = (
    r"\b(worst app|excellent app|amazing app|love(d)? this app|bad app|great app)\b",
    r"\b(the best app|best app for groups|alternative app|other alternatives)\b",
    r"\b(auto deduct|free trial|wallet deduction|trial subscription)\b",
)

PARTIAL_PATTERNS = (
    r"\b(split expenses|record transactions|add friends|expense tracking|tracking (?:bills|expenses))\b",
    r"\b(upgrade|subscription|paywall|daily entry limit|forced to)\b",
    r"\b(payment screenshot|spreadsheet|excel|upi|bank transfer|cash)\b",
)

RELEVANT_PATTERNS = (
    r"\b(settl(?:e|ed|ement|ing)|repay(?:ment)?|owe[s]?|owing|outstanding|unpaid|delayed|overdue|fully paid|paid back)\b",
    r"\b(monthly reminder|remind those|request(?:ing)? money|payment request|balance confusion|who owes whom)\b",
    r"\b(7[- ]day|seven[- ]day|paid outside|paid (?:via|through)|cash settlement|bank transfer|upi)\b",
)

INSUFFICIENT_PATTERNS = (
    r"^[\s\.\,\-!?]*$",
)


def classify_relevance_record(record: pd.Series) -> str:
    text = str(record.get("feedback_text", "")).strip()
    lowered = text.lower()
    if not text or any(re.search(pattern, lowered) for pattern in INSUFFICIENT_PATTERNS):
        return "Cannot determine"
    if any(re.search(pattern, lowered) for pattern in RELEVANT_PATTERNS):
        return "Relevant"
    if any(re.search(pattern, lowered) for pattern in PARTIAL_PATTERNS):
        return "Partially relevant"
    if any(re.search(pattern, lowered) for pattern in IRRELEVANT_PATTERNS):
        return "Irrelevant"
    return "Cannot determine"


def classify_relevance_records(canonical: pd.DataFrame) -> pd.DataFrame:
    records = canonical.copy(deep=True)
    records["relevance_category"] = records.apply(
        classify_relevance_record,
        axis=1,
    )
    return records


def relevance_summary(records: pd.DataFrame) -> pd.DataFrame:
    if "relevance_category" not in records.columns:
        raise ValueError("Relevance categories have not been calculated.")

    counts = (
        records["relevance_category"]
        .value_counts()
        .reindex(RELEVANCE_CATEGORIES, fill_value=0)
    )
    return pd.DataFrame(
        [
            {
                "Relevance category": category,
                "Record count": int(counts[category]),
            }
            for category in RELEVANCE_CATEGORIES
        ]
    )


def relevant_for_main_analysis(records: pd.DataFrame) -> pd.DataFrame:
    if "relevance_category" not in records.columns:
        raise ValueError("Relevance categories have not been calculated.")
    return records.loc[
        records["relevance_category"].isin(
            {"Relevant", "Partially relevant"}
        )
    ].copy()
