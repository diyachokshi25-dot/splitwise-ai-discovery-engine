from __future__ import annotations

import re

import pandas as pd


SUGGESTED_QUESTIONS = [
    "What reasons for delayed settlement appear in roommate discussions?",
    "What evidence suggests that users pay outside Splitwise?",
    "What problems occur when one person repeatedly pays for others?",
    "What differences appear between couples and roommate expenses?",
    "What evidence exists for trust or confusion around balances?",
    "What workarounds do users use for tracking or settling shared expenses?",
]


QUESTION_PROFILES = {
    SUGGESTED_QUESTIONS[0]: {
        "required": ("roommate", "flatmate", "housemate"),
        "positive": (
            "delay", "settle", "owed", "owe", "pay", "repay",
            "outstanding", "unpaid", "balance", "months",
        ),
        "negative": ("subscription", "app store", "free trial"),
    },
    SUGGESTED_QUESTIONS[1]: {
        "required": (),
        "positive": (
            "upi", "bank", "cash", "gpay", "phonepe", "paytm",
            "paid directly", "outside splitwise", "paid via",
        ),
        "negative": ("alternative app", "download", "subscription"),
    },
    SUGGESTED_QUESTIONS[2]: {
        "required": (),
        "positive": (
            "roommate", "flatmate", "groceries", "bills",
            "repeated", "always", "covers", "fronts",
            "one person", "out of money", "owes",
        ),
        "negative": ("recipe", "clothes", "gym"),
    },
    SUGGESTED_QUESTIONS[3]: {
        "required": (),
        "positive": (
            "partner", "couple", "roommate", "flatmate",
            "shared expenses", "shared bills", "household",
        ),
        "negative": ("app alternative", "subscription"),
    },
    SUGGESTED_QUESTIONS[4]: {
        "required": (),
        "positive": (
            "trust", "confusion", "balance", "owed", "owes",
            "calculate", "miscalculated", "wrong", "verify",
            "don't know", "doesn't know",
        ),
        "negative": ("subscription", "free trial"),
    },
    SUGGESTED_QUESTIONS[5]: {
        "required": (),
        "positive": (
            "spreadsheet", "excel", "whatsapp", "alternative",
            "cash", "upi", "bank", "manual", "workaround",
            "another app", "separate sheet",
        ),
        "negative": ("subscription", "free trial"),
    },
}


def _custom_profile(question: str) -> dict:
    words = [
        word
        for word in re.findall(r"[a-zA-Z]+", question.lower())
        if len(word) >= 4
        and word not in {
            "what",
            "which",
            "where",
            "when",
            "does",
            "appear",
            "suggest",
            "evidence",
        }
    ]
    return {
        "required": (),
        "positive": tuple(dict.fromkeys(words)),
        "negative": (),
    }


def score_research_question(
    canonical: pd.DataFrame,
    question: str,
    limit: int = 20,
) -> pd.DataFrame:
    if canonical is None or canonical.empty:
        return pd.DataFrame()

    profile = QUESTION_PROFILES.get(question, _custom_profile(question))
    text = canonical["feedback_text"].fillna("").astype(str)
    rows = []

    for _, row in canonical.iterrows():
        feedback = str(row["feedback_text"]).strip()
        lowered = feedback.lower()
        required = profile["required"]
        if required and not any(term in lowered for term in required):
            continue

        score = sum(
            3
            if term in lowered
            else 0
            for term in profile["positive"]
        )
        score -= sum(
            2
            if term in lowered
            else 0
            for term in profile["negative"]
        )
        if score <= 0:
            continue

        rows.append(
            {
                "record_id": int(row["record_id"]),
                "research_source": str(row["research_source"]),
                "feedback_text": feedback,
                "source_url": str(row["source_url"]),
                "match_score": score,
            }
        )

    if not rows:
        return pd.DataFrame()

    return (
        pd.DataFrame(rows)
        .sort_values(["match_score", "record_id"], ascending=[False, True])
        .head(limit)
        .reset_index(drop=True)
    )
