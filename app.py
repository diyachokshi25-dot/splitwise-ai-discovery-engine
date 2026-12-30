from pathlib import Path
import hashlib

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ai_analysis import (
    OpenAICompatibleClient,
    analyse_in_batches,
    resolve_api_credentials,
)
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
from src.opportunity_prioritization import identify_opportunities
from src.report_builder import build_research_report


DEMO_CSV = Path(__file__).resolve().parent / "Splitwise_Consolidated_Research_Cleaned.csv"

st.set_page_config(
    page_title="Splitwise AI Discovery Engine",
    page_icon=":bar_chart:",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1450px; padding-top: 1.5rem; }
    [data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SECTIONS = [
    "Research Overview",
    "Dataset Quality",
    "Source Distribution",
    "AI-Identified Themes",
    "Settlement Behaviour",
    "User Problems",
    "Segment Analysis",
    "Evidence Validation",
    "Approved Insights",
    "Opportunity Prioritisation",
    "Research Limitations",
    "Downloadable Final Report",
]

with st.sidebar:
    st.title("Splitwise Discovery")
    st.caption("Seven-day settlement research")
    section = st.radio("Dashboard section", SECTIONS)
    st.divider()
    uploaded_file = st.file_uploader("Upload a research CSV", type=["csv"])
    use_demo = False
    if DEMO_CSV.exists():
        use_demo = st.checkbox("Use bundled dataset", value=True)
    golden_upload = st.file_uploader(
        "Optional completed golden-set CSV",
        type=["csv"],
        key="golden_upload",
    )

source = uploaded_file
if use_demo and uploaded_file is None:
    source = DEMO_CSV

if source is None:
    st.info("Upload a CSV or enable the bundled dataset.")
    st.stop()

try:
    if hasattr(source, "read"):
        source.seek(0)
        df = pd.read_csv(source)
        dataset_name = getattr(source, "name", "Uploaded CSV")
    else:
        df = pd.read_csv(source)
        dataset_name = source.name
    result = process_dataframe(df)
except Exception as exc:
    st.error(f"Could not read or process the dataset: {exc}")
    st.stop()

dataset_fingerprint = hashlib.sha256(
    df.to_csv(index=False).encode("utf-8")
).hexdigest()
if st.session_state.get("dataset_fingerprint") != dataset_fingerprint:
    st.session_state["dataset_fingerprint"] = dataset_fingerprint
    st.session_state.pop("phase3_analysis", None)

if not result.detection.text:
    st.error(
        "No feedback-text column was detected. Upload a CSV containing a "
        "supported feedback field."
    )
    st.stop()
if not result.detection.source:
    st.error(
        "No research-source column was detected. Upload a CSV containing a "
        "supported source field."
    )
    st.stop()

golden_set = None
if golden_upload is not None:
    try:
        golden_upload.seek(0)
        golden_set = pd.read_csv(golden_upload)
        required_golden_columns = {
            "record_id",
            "original_feedback_text",
            "source_url",
            "human_relevance_label",
            "evidence_strength",
            "human_theme_label",
            "human_notes",
        }
        missing_golden_columns = required_golden_columns.difference(
            golden_set.columns
        )
        if missing_golden_columns:
            raise ValueError(
                "Missing golden-set columns: "
                + ", ".join(sorted(missing_golden_columns))
            )
    except Exception as exc:
        st.error(f"Could not read the golden-set CSV: {exc}")

if golden_set is None:
    completed_golden = DEMO_CSV.parent / "golden_set_completed.csv"
    if completed_golden.exists():
        golden_set = pd.read_csv(completed_golden)

report = result.report
canonical = result.canonical

available_sources = sorted(
    canonical["research_source"].dropna().astype(str).unique()
)
with st.sidebar:
    st.divider()
    selected_sources = st.multiselect(
        "Research source filter",
        options=available_sources,
        default=available_sources,
    )

filtered = canonical[
    canonical["research_source"].astype(str).isin(selected_sources)
].copy()

source_df = (
    filtered["research_source"]
    .astype(str)
    .value_counts()
    .rename_axis("Research source")
    .reset_index(name="Records")
)
analysis = st.session_state.get("phase3_analysis")
evidence_decisions = load_evidence_decisions()
opportunities = identify_opportunities(evidence_decisions)


def evidence_table(theme):
    rows = []
    for evidence_type in (
        "direct_evidence",
        "inferences",
        "hypotheses",
        "contradictions",
    ):
        evidence = theme.get(evidence_type, [])
        if not isinstance(evidence, list):
            continue
        for item in evidence:
            if not isinstance(item, dict):
                continue
            rows.append(
                {
                    "Evidence type": evidence_type.replace("_", " ").title(),
                    "Record ID": item.get("record_id"),
                    "Original feedback": item.get("original_feedback", ""),
                    "Source": item.get("source", ""),
                    "Source URL": item.get("source_url", ""),
                }
            )
    return pd.DataFrame(rows)


st.title(section)

if section == "Research Overview":
    st.caption("Phase 6 - Final professional research dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total records", f"{report['total_records']:,}")
    c2.metric("Usable records", f"{report['usable_records']:,}")
    c3.metric("AI themes", len(analysis["themes"]) if analysis else 0)
    c4.metric("Human decisions", len(evidence_decisions))

    st.markdown("### Business objective")
    st.info(
        "Increase the percentage of Splitwise shared expenses that are fully "
        "settled within seven days of being added."
    )

    st.markdown("### Current status")
    if analysis:
        st.success(
            f"The current session analysed {analysis['records_analyzed']} records "
            f"from {len(analysis['source_distribution_analyzed'])} sources."
        )
    else:
        st.info("Run AI analysis below to populate theme and settlement findings.")

    st.markdown("### Dataset coverage")
    if source_df.empty:
        st.info("No records match the selected source filter.")
    else:
        fig = px.bar(
            source_df,
            x="Records",
            y="Research source",
            orientation="h",
            title="Records by research source",
        )
        st.plotly_chart(fig, use_container_width=True)

elif section == "Dataset Quality":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Columns", report["total_columns"])
    c2.metric("Missing feedback", report["missing_feedback_text"])
    c3.metric("Duplicate feedback", report["duplicate_feedback"])
    c4.metric("Exact duplicate rows", report["exact_duplicate_rows"])

    st.markdown("### Detected columns")
    st.dataframe(
        pd.DataFrame(
            [
                ("Feedback", ", ".join(result.detection.text) or "Not detected"),
                ("Source", ", ".join(result.detection.source) or "Not detected"),
                ("URL", ", ".join(result.detection.source_url) or "Not detected"),
                ("Date", ", ".join(result.detection.date) or "Not detected"),
                ("Rating", ", ".join(result.detection.rating) or "Not detected"),
            ],
            columns=["Field", "Detected CSV columns"],
        ),
        hide_index=True,
        use_container_width=True,
    )

    missing_df = pd.DataFrame(
        [
            {"Column": column, "Missing": count}
            for column, count in report["missing_columns"].items()
        ]
    ).sort_values("Missing", ascending=False)
    if not missing_df.empty:
        fig = px.bar(
            missing_df.head(20),
            x="Missing",
            y="Column",
            orientation="h",
            title="Top missing-value columns",
        )
        st.plotly_chart(fig, use_container_width=True)

elif section == "Source Distribution":
    if source_df.empty:
        st.info("No records match the selected source filter.")
    else:
        fig = px.pie(
            source_df,
            values="Records",
            names="Research source",
            title="Source composition",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(source_df, hide_index=True, use_container_width=True)

elif section == "AI-Identified Themes":
    try:
        secrets = dict(st.secrets)
    except Exception:
        secrets = {}
    api_key, model, base_url = resolve_api_credentials(secrets)
    if not api_key:
        st.info("Configure LLM_API_KEY to run AI analysis.")
    b1, b2 = st.columns(2)
    run_sample = b1.button("Test on 30 records", disabled=not bool(api_key))
    run_full = b2.button("Process filtered dataset", disabled=not bool(api_key))
    if run_sample or run_full:
        analysis_df = filtered[
            filtered["feedback_text"].fillna("").astype(str).str.strip().ne("")
            & ~filtered["unusable_record"]
        ].copy()
        if analysis_df.empty:
            st.warning("No usable feedback records are available.")
        else:
            try:
                client = OpenAICompatibleClient(api_key, model, base_url)
                with st.spinner("Analysing balanced batches..."):
                    analysis = analyse_in_batches(
                        analysis_df,
                        client,
                        model,
                        limit=30 if run_sample else None,
                        batch_size=10,
                        base_url=base_url,
                    )
                st.session_state["phase3_analysis"] = analysis
                st.success(
                    f"Analysed {analysis['records_analyzed']} records "
                    f"across {analysis['batches_run']} batch(es)."
                )
            except Exception as exc:
                st.error(f"AI analysis could not be completed: {exc}")

    analysis = st.session_state.get("phase3_analysis")
    if not analysis or not analysis.get("themes"):
        st.info("Run AI analysis in the dataset workflow before reviewing themes.")
    else:
        for theme in analysis["themes"]:
            with st.expander(theme["title"], expanded=True):
                st.write(theme["description"])
                st.caption(
                    f"Evidence type: {theme['evidence_type']} | "
                    f"Confidence: {theme['confidence']}"
                )
                evidence_df = evidence_table(theme)
                if not evidence_df.empty:
                    st.dataframe(
                        evidence_df,
                        hide_index=True,
                        use_container_width=True,
                    )

elif section == "Settlement Behaviour":
    st.warning(
        "Settlement outcome cannot be interpreted as measured conversion or "
        "seven-day settlement rates without direct outcome fields."
    )
    settlement_words = (
        "settle",
        "repay",
        "payment",
        "owe",
        "debt",
        "balance",
        "reminder",
        "delay",
        "overdue",
    )
    text = filtered["feedback_text"].fillna("").astype(str).str.lower()
    counts = {
        word: int(text.str.contains(word, regex=False).sum())
        for word in settlement_words
    }
    settlement_df = pd.DataFrame(
        [
            {"Term": term, "Records containing term": count}
            for term, count in counts.items()
        ]
    ).sort_values("Records containing term", ascending=False)
    fig = px.bar(
        settlement_df,
        x="Term",
        y="Records containing term",
        title="Settlement-language frequency in filtered records",
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Term counts describe text coverage only and are not estimates of actual behavior."
    )

elif section == "User Problems":
    if not analysis or not analysis.get("themes"):
        st.info("No AI themes are available in the current session.")
    else:
        for theme in analysis["themes"]:
            st.markdown(f"### {theme['title']}")
            st.write(theme["description"])
            evidence_df = evidence_table(theme)
            if not evidence_df.empty:
                with st.expander("Supporting evidence"):
                    st.dataframe(
                        evidence_df,
                        hide_index=True,
                        use_container_width=True,
                    )

elif section == "Segment Analysis":
    if golden_set is None or golden_set.empty:
        st.info("Upload or load a completed golden-set CSV to compare segments.")
    else:
        text = golden_set["original_feedback_text"].fillna("").astype(str)
        segments = {
            "Roommate": text.str.contains(
                "roommate|flatmate|housemate", case=False, regex=True
            ).sum(),
            "Couple/Partner": text.str.contains(
                "partner|couple|boyfriend|girlfriend", case=False, regex=True
            ).sum(),
            "Trip/Travel": text.str.contains(
                "trip|travel|vacation", case=False, regex=True
            ).sum(),
            "Friends": text.str.contains(
                "friend|friends", case=False, regex=True
            ).sum(),
        }
        segment_df = pd.DataFrame(
            [
                {"Segment cue": segment, "Golden-set records": int(count)}
                for segment, count in segments.items()
            ]
        )
        fig = px.bar(
            segment_df,
            x="Segment cue",
            y="Golden-set records",
            title="Segment cues in completed golden set",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Segment cues are text-based context signals, not population estimates."
        )

elif section == "Evidence Validation":
    if not analysis:
        st.info("Run AI analysis to enable evidence validation.")
    else:
        if golden_set is not None and not golden_set.empty:
            required = {
                "record_id",
                "human_theme_label",
            }.difference(golden_set.columns)
            if required:
                st.error(
                    "Golden-set CSV is missing required columns: "
                    + ", ".join(sorted(required))
                )
            else:
                manual_labels = {}
                for _, row in golden_set.iterrows():
                    try:
                        record_id = int(row["record_id"])
                    except (TypeError, ValueError):
                        continue
                    themes = {
                        theme.strip()
                        for theme in str(row["human_theme_label"]).split(";")
                        if theme.strip()
                    }
                    manual_labels[record_id] = themes

                ai_labels = ai_theme_ids(analysis)
                validation = calculate_agreement(manual_labels, ai_labels)
                st.markdown("### Golden-set agreement")
                if validation.agreement_rate is None:
                    st.info(
                        "No overlap exists between the loaded golden-set record IDs "
                        "and AI evidence record IDs."
                    )
                else:
                    c1, c2, c3 = st.columns(3)
                    c1.metric(
                        "Agreement rate",
                        f"{validation.agreement_rate:.1%}",
                    )
                    c2.metric(
                        "Exact matches",
                        f"{validation.exact_matches}/{validation.compared_records}",
                    )
                    c3.metric(
                        "Classification errors",
                        str(
                            validation.false_positive_count
                            + validation.false_negative_count
                        ),
                    )
                    st.dataframe(
                        validation.record_errors,
                        hide_index=True,
                        use_container_width=True,
                    )

        st.markdown("### Human review")
        if "human_decisions" not in st.session_state:
            st.session_state["human_decisions"] = {}
        persisted = load_evidence_decisions()
        for _, row in persisted.iterrows():
            st.session_state["human_decisions"].setdefault(
                str(row["ai_title"]),
                {
                    "decision": str(row["human_decision"]),
                    "corrected_title": str(row["human_corrected_title"] or ""),
                    "corrected_description": str(row["human_corrected_description"] or ""),
                    "reason": str(row["human_reason"] or ""),
                },
            )

        for theme in analysis["themes"]:
            title = str(theme["title"])
            existing = st.session_state["human_decisions"].get(title, {})
            with st.expander(title, expanded=False):
                st.write(theme["description"])
                evidence_df = evidence_table(theme)
                if not evidence_df.empty:
                    st.dataframe(
                        evidence_df,
                        hide_index=True,
                        use_container_width=True,
                    )
                decision = st.selectbox(
                    "Human decision",
                    ["Pending", "Approved", "Rejected", "Corrected"],
                    index=["Pending", "Approved", "Rejected", "Corrected"].index(
                        existing.get("decision", "Pending")
                    ),
                    key=f"phase6_decision_{title}",
                )
                corrected_title = st.text_input(
                    "Corrected title",
                    value=existing.get("corrected_title", ""),
                    key=f"phase6_corrected_title_{title}",
                )
                corrected_description = st.text_area(
                    "Corrected description",
                    value=existing.get("corrected_description", ""),
                    key=f"phase6_corrected_description_{title}",
                )
                reason = st.text_area(
                    "Reason",
                    value=existing.get("reason", ""),
                    key=f"phase6_reason_{title}",
                )
                if st.button("Record decision", key=f"phase6_save_{title}"):
                    try:
                        save_evidence_decision(
                            title,
                            theme,
                            decision,
                            reason,
                            corrected_title,
                            corrected_description,
                        )
                        st.session_state["human_decisions"][title] = {
                            "decision": decision,
                            "corrected_title": corrected_title,
                            "corrected_description": corrected_description,
                            "reason": reason,
                        }
                        st.success("Human decision recorded.")
                    except ValueError as exc:
                        st.error(str(exc))

        st.markdown("### Weak or unsupported findings")
        weak = find_unsupported_or_weak_findings(analysis)
        if weak.empty:
            st.success("No weak findings identified by the rule-based check.")
        else:
            st.dataframe(weak, hide_index=True, use_container_width=True)

        st.markdown("### Contradictory evidence")
        contradictions = analysis.get("contradictory_evidence", [])
        if contradictions:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Description": item["description"],
                            "Record IDs": ", ".join(
                                str(value) for value in item["record_ids"]
                            ),
                            "Confidence": item["confidence"],
                        }
                        for item in contradictions
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No contradictions were returned in the current AI result.")

elif section == "Approved Insights":
    if evidence_decisions.empty:
        st.info("No human decisions have been recorded.")
    else:
        approved = evidence_decisions[
            evidence_decisions["human_decision"].astype(str).str.lower().isin(
                {"approved", "corrected"}
            )
        ]
        unapproved = evidence_decisions[
            ~evidence_decisions["human_decision"].astype(str).str.lower().isin(
                {"approved", "corrected"}
            )
        ]
        st.markdown("### Approved findings")
        if approved.empty:
            st.info("No approved or corrected findings.")
        else:
            st.dataframe(approved, hide_index=True, use_container_width=True)
        st.markdown("### Unapproved findings")
        if unapproved.empty:
            st.success("No unapproved findings remain.")
        else:
            st.dataframe(unapproved, hide_index=True, use_container_width=True)

elif section == "Opportunity Prioritisation":
    if opportunities.empty:
        st.info(
            "No opportunities are available until findings are marked Approved "
            "or Corrected."
        )
    else:
        fig = px.bar(
            opportunities,
            x="Framework priority score",
            y="Opportunity",
            orientation="h",
            title="Opportunity framework comparison",
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            opportunities[
                [
                    "Opportunity",
                    "User problem",
                    "Target user segment",
                    "Supporting record IDs",
                    "Supporting URLs",
                    "Proposed product improvement",
                    "Evidence strength",
                    "Framework priority score",
                    "Risks and limitations",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )

elif section == "Research Limitations":
    st.markdown(
        """
        - Public-feedback frequency is not market prevalence.
        - Google Play and YouTube dominate this consolidated dataset.
        - Missing and unstructured settlement fields limit direct outcome analysis.
        - AI scores are framework inputs, not measured seven-day settlement uplift.
        - Blog and article text may be prescriptive or hypothetical.
        - No segment estimate is reliable without representative sampling.
        """
    )
    st.warning(
        "This dashboard does not claim that an opportunity caused or will cause "
        "a settlement-rate change."
    )

elif section == "Downloadable Final Report":
    opportunities = identify_opportunities(evidence_decisions)
    report_markdown = build_research_report(
        dataset_name,
        report,
        source_df,
        analysis,
        evidence_decisions,
        opportunities,
        golden_set,
    )
    st.download_button(
        "Download final research report",
        data=report_markdown.encode("utf-8"),
        file_name="splitwise_final_research_report.md",
        mime="text/markdown",
    )
    st.download_button(
        "Download filtered dataset CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_splitwise_research.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download Evidence Log CSV",
        data=evidence_decisions.to_csv(index=False).encode("utf-8"),
        file_name="evidence_log.csv",
        mime="text/csv",
    )
