from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


THEME_ALIASES = {
    "social friction and emotional burden of settlement": "Settlement discomfort",
    "settlement discomfort": "Settlement discomfort",
    "ineffectiveness of automated reminders and trust issues": "Reminders and trust",
    "automated reminders and repayment behaviour": "Reminders and trust",
    "reminders and trust": "Reminders and trust",
    "paywall restrictions and feature limitations": "Feature restrictions",
    "feature restrictions": "Feature restrictions",
    "complexity of mixed and recurring transactions": "Complex transactions",
    "mixed transaction complexity": "Complex transactions",
    "fragmented communication and alternative workarounds": "Communication and workarounds",
    "communication and workarounds": "Communication and workarounds",
}


def canonical_theme(value: object) -> str:
    text = "" if value is None or pd.isna(value) else str(value).strip()
    key = text.casefold()
    return THEME_ALIASES.get(key, text)


def canonical_theme_set(value: object) -> set[str]:
    if value is None or pd.isna(value):
        return set()
    result = set()
    for item in str(value).split(";"):
        canonical = canonical_theme(item)
        if canonical:
            result.add(canonical)
    return result


@dataclass(frozen=True)
class LabelComparison:
    compared_records: int
    exact_matches: int
    partial_matches: int
    disagreements: int
    agreement_rate: float | None
    record_errors: pd.DataFrame


def compare_sets(
    manual: pd.DataFrame,
    ai_ids: dict[int, set[str]],
) -> LabelComparison:
    if manual is None or manual.empty:
        return LabelComparison(
            compared_records=0,
            exact_matches=0,
            partial_matches=0,
            disagreements=0,
            agreement_rate=None,
            record_errors=pd.DataFrame(),
        )

    rows = []
    exact = 0
    partial = 0
    disagree = 0
    manual_ids = set()
    for _, row in manual.iterrows():
        try:
            record_id = int(row["record_id"])
        except (TypeError, ValueError):
            continue
        manual_ids.add(record_id)
    compared_ids = sorted(manual_ids.intersection(ai_ids))

    if not compared_ids:
        return LabelComparison(
            compared_records=0,
            exact_matches=0,
            partial_matches=0,
            disagreements=0,
            agreement_rate=None,
            record_errors=pd.DataFrame(),
        )

    manual_by_id = (
        manual.set_index("record_id")
        if "record_id" in manual.columns
        else pd.DataFrame()
    )
    for record_id in compared_ids:
        row = manual_by_id.loc[record_id]
        manual_themes = canonical_theme_set(row.get("human_theme_label"))
        ai_themes = {
            canonical_theme(theme)
            for theme in ai_ids.get(record_id, set())
        }
        exact_match = manual_themes == ai_themes
        overlap = manual_themes.intersection(ai_themes)
        if exact_match:
            exact += 1
            status = "Exact"
        elif overlap:
            partial += 1
            status = "Partial"
        else:
            disagree += 1
            status = "Disagreement"
        rows.append(
            {
                "record_id": record_id,
                "manual_themes": "; ".join(sorted(manual_themes)) or "(none)",
                "ai_themes": "; ".join(sorted(ai_themes)) or "(none)",
                "overlap": "; ".join(sorted(overlap)) or "(none)",
                "comparison": status,
            }
        )

    compared = len(rows)
    agreement = exact / compared if compared else None
    return LabelComparison(
        compared_records=compared,
        exact_matches=exact,
        partial_matches=partial,
        disagreements=disagree,
        agreement_rate=agreement,
        record_errors=pd.DataFrame(rows),
    )


def compare_scalar_labels(
    manual: pd.DataFrame,
    ai_predictions: dict[int, str],
    manual_column: str,
) -> LabelComparison:
    if manual is None or manual.empty:
        return LabelComparison(
            compared_records=0,
            exact_matches=0,
            partial_matches=0,
            disagreements=0,
            agreement_rate=None,
            record_errors=pd.DataFrame(),
        )

    rows = []
    exact = 0
    disagree = 0
    manual_by_id = manual.set_index("record_id")
    compared_ids = sorted(
        set(manual_by_id.index.astype(int)).intersection(ai_predictions)
    )
    for record_id in compared_ids:
        row = manual_by_id.loc[record_id]
        manual_value = str(row.get(manual_column, "")).strip()
        ai_value = str(ai_predictions.get(record_id, "")).strip()
        match = bool(manual_value) and manual_value.casefold() == ai_value.casefold()
        if match:
            exact += 1
            status = "Exact"
        else:
            disagree += 1
            status = "Disagreement"
        rows.append(
            {
                "record_id": record_id,
                "manual_label": manual_value or "(none)",
                "ai_label": ai_value or "(none)",
                "comparison": status,
            }
        )

    compared = len(rows)
    return LabelComparison(
        compared_records=compared,
        exact_matches=exact,
        partial_matches=0,
        disagreements=disagree,
        agreement_rate=exact / compared if compared else None,
        record_errors=pd.DataFrame(rows),
    )
