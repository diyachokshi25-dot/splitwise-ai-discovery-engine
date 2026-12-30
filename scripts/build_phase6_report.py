import pandas as pd

from src.report_builder import build_research_report
from src.evidence_validation import load_evidence_decisions


df = pd.read_csv("Splitwise_Consolidated_Research_Cleaned.csv")
report = {
    "total_records": len(df),
    "usable_records": len(df),
    "missing_feedback_text": 1,
    "duplicate_feedback": 140,
    "exact_duplicate_rows": 0,
    "unusable_records": 1,
    "total_columns": len(df.columns),
}
source_df = pd.DataFrame(
    [
        {"Research source": "Google Play Store", "Records": 1011},
        {"Research source": "YouTube", "Records": 428},
        {"Research source": "Apple App Store", "Records": 20},
        {"Research source": "Reddit", "Records": 12},
        {"Research source": "Blog", "Records": 4},
    ]
)
golden = pd.read_csv("golden_set_completed.csv")
decisions = load_evidence_decisions()
opportunities = pd.DataFrame()

markdown = build_research_report(
    "Splitwise_Consolidated_Research_Cleaned.csv",
    report,
    source_df,
    None,
    decisions,
    opportunities,
    golden,
)
with open("splitwise_research_report.md", "w", encoding="utf-8") as handle:
    handle.write(markdown)
