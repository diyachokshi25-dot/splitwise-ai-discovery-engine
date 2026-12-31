from __future__ import annotations

import re

import pandas as pd


CATEGORIES = (
    "Explicitly settled",
    "Explicitly delayed",
    "Still unpaid or unresolved",
    "Paid outside Splitwise",
    "Paid through Splitwise",
    "Settlement method not mentioned",
    "Insufficient evidence",
)


SETTLED_PATTERNS = (
    r"\b(settled|settled up|fully paid|paid back|paid (him|her|them)|repaid|reimbursement (?:is|was) complete)\b",
)

DELAY_PATTERNS = (
    r"\b(been waiting|waited|pushing it off|pushed off|delayed|months to settle|did not pay|hasn.t paid|owe[s]? .* month)\b",
)

UNPAID_PATTERNS = (
    r"\b(owes?|owing|unpaid|still (?:owe|owing|unsettled)|outstanding|hasn.t (?:paid|settled)|haven.t (?:paid|settled))\b",
)

OUTSIDE_PATTERNS = (
    r"\b(upi|bank transfer|bank account|cash|venmo|paypal|gpay|phonepe|paytm|razorpay|zelle|paid directly|paid outside)\b",
)

INSPLITWISE_PATTERNS = (
    r"\b(settle (?:in|through|with) splitwise|paid via splitwise|paid through splitwise|splitwise (?:settlement|payment)|mark(?:ed)? (?:as )?paid)\b",
)


def _matches(text: str, patterns: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in patterns)


def classify_settlement_record(record: pd.Series) -> str:
    text = str(record.get("feedback_text", "")).strip()
    if not text:
        return "Insufficient evidence"

    outside = _matches(text, OUTSIDE_PATTERNS)
    in_splitwise = _matches(text, INSPLITWISE_PATTERNS)
    settled = _matches(text, SETTLED_PATTERNS)
    unpaid = _matches(text, UNPAID_PATTERNS)
    delayed = _matches(text, DELAY_PATTERNS)

    if outside:
        return "Paid outside Splitwise"
    if in_splitwise:
        return "Paid through Splitwise"
    if settled and not unpaid:
        return "Explicitly settled"
    if delayed:
        return "Explicitly delayed"
    if unpaid:
        return "Still unpaid or unresolved"

    payment_terms = (
        r"\b(pay|paid|payment|repay|repayment|owe|owing|settle|settled|balance|debt)\b"
    )
    if re.search(payment_terms, text.lower()):
        return "Settlement method not mentioned"
    return "Insufficient evidence"


def classify_settlement_records(canonical: pd.DataFrame) -> pd.DataFrame:
    required = {"record_id", "feedback_text", "research_source", "source_url"}
    missing = required.difference(canonical.columns)
    if missing:
        raise ValueError(
            "Missing settlement-analysis columns: " + ", ".join(sorted(missing))
        )

    records = canonical.loc[
        canonical["feedback_text"].fillna("").astype(str).str.strip().ne("")
    ].copy()
    records["settlement_category"] = records.apply(
        classify_settlement_record,
        axis=1,
    )
    return records


def settlement_category_summary(records: pd.DataFrame) -> pd.DataFrame:
    if "settlement_category" not in records.columns:
        raise ValueError("Settlement categories have not been calculated.")
    counts = (
        records["settlement_category"]
        .value_counts()
        .reindex(CATEGORIES, fill_value=0)
    )
    rows = []
    for category in CATEGORIES:
        subset = records.loc[records["settlement_category"] == category]
        excerpts = [
            str(value).strip()
            for value in subset["feedback_text"].head(3).tolist()
            if str(value).strip()
        ]
        rows.append(
            {
                "Settlement category": category,
                "Supporting record count": int(counts[category]),
                "Supporting record IDs": "; ".join(
                    str(value)
                    for value in subset["record_id"].head(20).tolist()
                ),
                "Excerpts": " || ".join(excerpts),
            }
        )
    return pd.DataFrame(rows)
