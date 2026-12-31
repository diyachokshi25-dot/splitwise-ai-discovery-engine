from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


EVIDENCE_DB = Path(__file__).resolve().parents[1] / "data" / "evidence_log.db"


@dataclass(frozen=True)
class ValidationResult:
    agreement_rate: float | None
    exact_matches: int
    compared_records: int
    false_positive_count: int
    false_negative_count: int
    record_errors: pd.DataFrame


def ai_theme_ids(analysis: dict) -> dict[int, set[str]]:
    result: dict[int, set[str]] = {}
    for theme in analysis.get("themes", []):
        title = str(theme.get("title", "Untitled theme"))
        for section_name in (
            "direct_evidence",
            "inferences",
            "hypotheses",
            "contradictions",
        ):
            evidence = theme.get(section_name, [])
            if not isinstance(evidence, list):
                continue
            for item in evidence:
                if not isinstance(item, dict) or "record_id" not in item:
                    continue
                try:
                    record_id = int(item["record_id"])
                except (TypeError, ValueError):
                    continue
                result.setdefault(record_id, set()).add(title)
    return result


def calculate_agreement(
    manual_labels: dict[int, set[str]],
    ai_labels: dict[int, set[str]],
) -> ValidationResult:
    common_ids = sorted(set(manual_labels).intersection(ai_labels))
    if not common_ids:
        return ValidationResult(
            agreement_rate=None,
            exact_matches=0,
            compared_records=0,
            false_positive_count=0,
            false_negative_count=0,
            record_errors=pd.DataFrame(
                columns=[
                    "record_id",
                    "manual_themes",
                    "ai_themes",
                    "false_positives",
                    "false_negatives",
                    "match",
                ]
            ),
        )

    rows = []
    exact_matches = 0
    false_positive_count = 0
    false_negative_count = 0

    for record_id in common_ids:
        manual = set(manual_labels.get(record_id, set()))
        ai = set(ai_labels.get(record_id, set()))
        false_positives = sorted(ai - manual)
        false_negatives = sorted(manual - ai)
        exact = not false_positives and not false_negatives
        exact_matches += int(exact)
        false_positive_count += len(false_positives)
        false_negative_count += len(false_negatives)
        rows.append(
            {
                "record_id": record_id,
                "manual_themes": "; ".join(sorted(manual)) or "(none)",
                "ai_themes": "; ".join(sorted(ai)) or "(none)",
                "false_positives": "; ".join(false_positives) or "(none)",
                "false_negatives": "; ".join(false_negatives) or "(none)",
                "match": "Yes" if exact else "No",
            }
        )

    return ValidationResult(
        agreement_rate=exact_matches / len(common_ids),
        exact_matches=exact_matches,
        compared_records=len(common_ids),
        false_positive_count=false_positive_count,
        false_negative_count=false_negative_count,
        record_errors=pd.DataFrame(rows),
    )


def find_unsupported_or_weak_findings(analysis: dict) -> pd.DataFrame:
    rows = []
    for theme in analysis.get("themes", []):
        direct = theme.get("direct_evidence", [])
        inferences = theme.get("inferences", [])
        confidence = str(theme.get("confidence", "low")).lower()
        evidence_type = str(theme.get("evidence_type", "mixed")).lower()
        reasons = []
        if not isinstance(direct, list) or not direct:
            reasons.append("No direct evidence")
        if confidence == "low":
            reasons.append("Low confidence")
        if evidence_type not in {"direct", "mixed"}:
            reasons.append("Finding is hypothesis-led")
        if isinstance(inferences, list) and len(inferences) > len(direct if isinstance(direct, list) else []):
            reasons.append("More inference references than direct evidence")
        if reasons:
            rows.append(
                {
                    "Finding": str(theme.get("title", "Untitled theme")),
                    "Description": str(theme.get("description", "")),
                    "Weakness reasons": "; ".join(reasons),
                    "Confidence": confidence,
                    "Evidence type": evidence_type,
                }
            )
    return pd.DataFrame(
        rows,
        columns=["Finding", "Description", "Weakness reasons", "Confidence", "Evidence type"],
    )


def select_golden_set(canonical: pd.DataFrame, limit: int = 20) -> pd.DataFrame:
    usable = canonical.loc[
        canonical["feedback_text"].notna()
        & canonical["feedback_text"].astype(str).str.strip().ne("")
        & ~canonical["unusable_record"]
    ].copy()
    if usable.empty:
        return usable

    source_groups = []
    for _, group in usable.groupby("research_source", sort=True):
        source_groups.append(group.reset_index(drop=True))

    selected = []
    positions = [0] * len(source_groups)
    selected_ids = set()
    while len(selected) < limit:
        added = False
        for source_index, group in enumerate(source_groups):
            position = positions[source_index]
            if position >= len(group):
                continue
            row = group.iloc[position]
            positions[source_index] = position + 1
            record_id = int(row["record_id"])
            if record_id not in selected_ids:
                selected.append(row)
                selected_ids.add(record_id)
                added = True
            if len(selected) >= limit:
                break
        if not added:
            break
    return pd.DataFrame(selected)


def build_evidence_log(
    analysis: dict,
    human_decisions: dict[str, dict],
) -> pd.DataFrame:
    rows = []
    for theme in analysis.get("themes", []):
        title = str(theme.get("title", "Untitled theme"))
        decision = human_decisions.get(title, {})
        evidence_ids = set()
        evidence_text = []
        source_urls = set()

        for section_name in (
            "direct_evidence",
            "inferences",
            "hypotheses",
            "contradictions",
        ):
            evidence = theme.get(section_name, [])
            if not isinstance(evidence, list):
                continue
            for item in evidence:
                if not isinstance(item, dict):
                    continue
                if "record_id" in item:
                    evidence_ids.add(str(item["record_id"]))
                evidence_text.append(
                    f"{section_name}: {item.get('original_feedback', '')}"
                )
                url = str(item.get("source_url", "")).strip()
                if url:
                    source_urls.add(url)

        rows.append(
            {
                "finding_id": title,
                "finding_origin": "AI-generated",
                "ai_title": title,
                "ai_description": str(theme.get("description", "")),
                "ai_evidence_type": str(theme.get("evidence_type", "mixed")),
                "ai_confidence": str(theme.get("confidence", "low")),
                "record_ids": "; ".join(sorted(evidence_ids)),
                "original_feedback": " || ".join(evidence_text),
                "source_urls": "; ".join(sorted(source_urls)),
                "human_decision": str(decision.get("decision", "Pending")),
                "human_corrected_title": str(decision.get("corrected_title", "")),
                "human_corrected_description": str(
                    decision.get("corrected_description", "")
                ),
                "human_reason": str(decision.get("reason", "")),
            }
        )
    return pd.DataFrame(rows)


def evidence_log_markdown(log: pd.DataFrame) -> str:
    lines = ["# Evidence Log", ""]
    if log.empty:
        lines.append("No AI findings were available.")
        return "\n".join(lines)

    for _, row in log.iterrows():
        lines.extend(
            [
                f"## {row['ai_title']}",
                "",
                f"- Origin: {row['finding_origin']}",
                f"- AI confidence: {row['ai_confidence']}",
                f"- AI evidence type: {row['ai_evidence_type']}",
                f"- Human decision: {row['human_decision']}",
                f"- Human reason: {row['human_reason'] or 'Not provided'}",
                f"- Record IDs: {row['record_ids'] or 'None'}",
                f"- Source URLs: {row['source_urls'] or 'None'}",
                "",
                "### AI finding",
                "",
                str(row["ai_description"]),
                "",
                "### Original evidence",
                "",
                str(row["original_feedback"]),
                "",
            ]
        )
        if row["human_decision"] == "Corrected":
            lines.extend(
                [
                    "### Human correction",
                    "",
                    f"**Title:** {row['human_corrected_title']}",
                    "",
                    str(row["human_corrected_description"]),
                    "",
                ]
            )
    return "\n".join(lines)


def init_evidence_log_db(db_path: Path = EVIDENCE_DB) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS evidence_decisions (
                finding_id TEXT PRIMARY KEY,
                ai_title TEXT NOT NULL,
                ai_description TEXT NOT NULL,
                ai_evidence_type TEXT,
                ai_confidence TEXT,
                record_ids TEXT,
                original_feedback TEXT,
                source_urls TEXT,
                human_decision TEXT NOT NULL,
                human_corrected_title TEXT,
                human_corrected_description TEXT,
                human_reason TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )


def save_evidence_decision(
    finding_id: str,
    ai_finding: dict,
    decision: str,
    reason: str,
    corrected_title: str = "",
    corrected_description: str = "",
    db_path: Path = EVIDENCE_DB,
) -> None:
    if decision not in {"Approved", "Rejected", "Corrected"}:
        raise ValueError("Decision must be Approved, Rejected or Corrected.")
    if decision != "Approved" and not reason.strip():
        raise ValueError("A reason is required for rejected or corrected findings.")
    if decision == "Corrected" and not (
        corrected_title.strip() or corrected_description.strip()
    ):
        raise ValueError("A corrected title or description is required.")

    evidence_ids = set()
    evidence_feedback = []
    source_urls = set()
    for section_name in (
        "direct_evidence",
        "inferences",
        "hypotheses",
        "contradictions",
    ):
        evidence = ai_finding.get(section_name, [])
        if not isinstance(evidence, list):
            continue
        for item in evidence:
            if not isinstance(item, dict):
                continue
            if "record_id" in item:
                evidence_ids.add(str(item["record_id"]))
            evidence_feedback.append(
                f"{section_name}: {item.get('original_feedback', '')}"
            )
            url = str(item.get("source_url", "")).strip()
            if url:
                source_urls.add(url)

    init_evidence_log_db(db_path)
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO evidence_decisions (
                finding_id, ai_title, ai_description, ai_evidence_type,
                ai_confidence, record_ids, original_feedback, source_urls,
                human_decision, human_corrected_title,
                human_corrected_description, human_reason, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(finding_id) DO UPDATE SET
                ai_title=excluded.ai_title,
                ai_description=excluded.ai_description,
                ai_evidence_type=excluded.ai_evidence_type,
                ai_confidence=excluded.ai_confidence,
                record_ids=excluded.record_ids,
                original_feedback=excluded.original_feedback,
                source_urls=excluded.source_urls,
                human_decision=excluded.human_decision,
                human_corrected_title=excluded.human_corrected_title,
                human_corrected_description=excluded.human_corrected_description,
                human_reason=excluded.human_reason,
                updated_at=excluded.updated_at
            """,
            (
                finding_id,
                str(ai_finding.get("title", "")),
                str(ai_finding.get("description", "")),
                str(ai_finding.get("evidence_type", "mixed")),
                str(ai_finding.get("confidence", "low")),
                "; ".join(sorted(evidence_ids)),
                " || ".join(evidence_feedback),
                "; ".join(sorted(source_urls)),
                decision,
                corrected_title.strip(),
                corrected_description.strip(),
                reason.strip(),
            ),
        )


def load_evidence_decisions(db_path: Path = EVIDENCE_DB) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame(
            columns=[
                "finding_id",
                "ai_title",
                "ai_description",
                "ai_evidence_type",
                "ai_confidence",
                "record_ids",
                "original_feedback",
                "source_urls",
                "human_decision",
                "human_corrected_title",
                "human_corrected_description",
                "human_reason",
                "updated_at",
            ]
        )
    init_evidence_log_db(db_path)
    with sqlite3.connect(db_path) as connection:
        return pd.read_sql_query(
            "SELECT * FROM evidence_decisions ORDER BY updated_at DESC",
            connection,
        )
