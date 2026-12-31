from __future__ import annotations

from pathlib import Path

import pandas as pd


def build_research_report(
    dataset_name: str,
    report: dict,
    source_df: pd.DataFrame,
    analysis: dict | None,
    evidence_decisions: pd.DataFrame,
    opportunities: pd.DataFrame,
    golden_set: pd.DataFrame | None = None,
) -> str:
    lines = [
        "# Splitwise AI Discovery Engine - Final Research Report",
        "",
        "## Research Overview",
        "",
        f"- Dataset: {dataset_name}",
        f"- Total records: {report.get('total_records', 0)}",
        f"- Usable records: {report.get('usable_records', 0)}",
        f"- Missing feedback text: {report.get('missing_feedback_text', 0)}",
        f"- Duplicate feedback text: {report.get('duplicate_feedback', 0)}",
        "",
        "## Relevance Classification",
        "",
        "- Relevant: records directly or clearly related to settlement behaviour.",
        "- Partially relevant: limited context only.",
        "- Irrelevant: excluded from settlement and theme conclusions.",
        "- Cannot determine: insufficient evidence; excluded from conclusions.",
        "",
        "## Dataset Quality",
        "",
        f"- Exact duplicate rows: {report.get('exact_duplicate_rows', 0)}",
        f"- Unusable records: {report.get('unusable_records', 0)}",
        f"- Total columns: {report.get('total_columns', 0)}",
        "",
        "## Source Distribution",
        "",
    ]
    if source_df.empty:
        lines.append("No source distribution was available.")
    else:
        for _, row in source_df.iterrows():
            lines.append(
                f"- {row['Research source']}: {row['Records']} records"
            )

    lines.extend(["", "## AI-Identified Themes", ""])
    if not analysis or not analysis.get("themes"):
        lines.append("No AI analysis has been run in the current session.")
    else:
        for theme in analysis["themes"]:
            lines.extend(
                [
                    f"### {theme['title']}",
                    "",
                    str(theme.get("description", "")),
                    "",
                    f"- Evidence type: {theme.get('evidence_type', 'mixed')}",
                    f"- Evidence strength: {theme.get('evidence_strength', 'inference')}",
                    f"- Confidence: {theme.get('confidence', 'low')}",
                    f"- Support explanation: {theme.get('support_explanation', '')}",
                ]
            )
            evidence_sections = (
                "direct_evidence",
                "inferences",
                "hypotheses",
                "contradictions",
            )
            for section_name in evidence_sections:
                evidence = theme.get(section_name, [])
                if evidence:
                    lines.append(f"- {section_name.replace('_', ' ').title()}:")
                    for item in evidence:
                        lines.append(
                            f"  - Record {item.get('record_id')}: "
                            f"{item.get('original_feedback', '')}"
                        )
                        if item.get("source_url"):
                            lines.append(f"  - URL: {item['source_url']}")

    lines.extend(["", "## Settlement Behaviour", ""])
    if golden_set is not None and not golden_set.empty:
        counts = golden_set["human_relevance_label"].value_counts(dropna=False)
        for label, count in counts.items():
            lines.append(f"- Human relevance - {label}: {count} golden-set records")
        strength = golden_set["evidence_strength"].value_counts(dropna=False)
        for label, count in strength.items():
            lines.append(f"- Evidence strength - {label}: {count} golden-set records")
    else:
        lines.append(
            "No completed golden-set file is loaded in the current session."
        )

    lines.extend(["", "## Evidence Validation", ""])
    if evidence_decisions.empty:
        lines.append("No Phase 4 human decisions have been recorded.")
    else:
        for _, row in evidence_decisions.iterrows():
            lines.append(
                f"- {row['ai_title']} - {row['human_decision']}"
                + (
                    f": {row['human_reason']}"
                    if pd.notna(row.get("human_reason")) and row["human_reason"]
                    else ""
                )
            )

    lines.extend(["", "## Approved Insights", ""])
    approved = pd.DataFrame()
    if not evidence_decisions.empty:
        approved = evidence_decisions[
            evidence_decisions["human_decision"].astype(str).str.lower().isin(
                {"approved", "corrected"}
            )
        ]
    if approved.empty:
        lines.append("No findings have been approved or corrected.")
    else:
        for _, row in approved.iterrows():
            title = row["human_corrected_title"] or row["ai_title"]
            description = row["human_corrected_description"] or row["ai_description"]
            lines.append(f"### {title}")
            lines.append("")
            lines.append(str(description))
            if row["source_urls"]:
                lines.append(f"- URLs: {row['source_urls']}")

    lines.extend(["", "## Opportunity Prioritisation", ""])
    if opportunities.empty:
        lines.append("No opportunities have been generated from approved findings.")
    else:
        for _, row in opportunities.iterrows():
            lines.extend(
                [
                    f"### {row['Opportunity']}",
                    "",
                    f"- User problem: {row['User problem']}",
                    f"- Target segment: {row['Target user segment']}",
                    f"- Contributing behaviour: {row['Contributing behaviour']}",
                    f"- Proposed improvement: {row['Proposed product improvement']}",
                    f"- Evidence strength: {row['Evidence strength']}",
                    f"- Framework priority score: {row['Framework priority score']}",
                    f"- Risks and limitations: {row['Risks and limitations']}",
                    f"- Supporting URLs: {row['Supporting URLs']}",
                ]
            )

    lines.extend(
        [
            "",
            "## Research Limitations",
            "",
            "- Public-feedback frequency is not market prevalence.",
            "- The opportunity framework is a prioritisation aid, not measured business impact.",
            "- No seven-day settlement uplift is claimed.",
            "- Findings may be affected by source imbalance and sparse structured fields.",
            "- Automated debtor reminders, rewards and payment-system changes are excluded.",
            "",
            "## Evidence and Method Notes",
            "",
            "All findings should be read together with their record IDs, original feedback "
            "and source URLs. AI-generated findings are separate from human-approved findings.",
        ]
    )
    return "\n".join(lines)
