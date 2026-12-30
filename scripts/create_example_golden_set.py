import pandas as pd


SOURCE_FILE = "golden_set_for_human_labeling.csv"
OUTPUT_FILE = "golden_set_with_example_labels.csv"

examples = {
    1: (
        "Irrelevant",
        "Not applicable",
        "",
        "Only expresses dissatisfaction; no settlement behaviour is mentioned.",
    ),
    22: (
        "Relevant",
        "Strong direct",
        "Ineffectiveness of Automated Reminders and Trust Issues",
        "The user describes monthly reminders helping people who forget to pay.",
    ),
    1022: (
        "Relevant",
        "Strong direct",
        "Social Friction and Emotional Burden of Settlement; "
        "Complexity of Mixed and Recurring Transactions",
        "The user directly describes delayed repayment and mixed expenses "
        "that took time to resolve.",
    ),
    1044: (
        "Partially relevant",
        "Hypothesis",
        "Social Friction and Emotional Burden of Settlement",
        "This is prescriptive and hypothetical rather than a firsthand "
        "repayment account.",
    ),
}

df = pd.read_csv(SOURCE_FILE)
for column in (
    "human_relevance_label",
    "evidence_strength",
    "human_theme_label",
    "human_notes",
):
    df[column] = df[column].astype("string")

for record_id, values in examples.items():
    matches = df.index[df["record_id"] == record_id]
    if len(matches):
        row = matches[0]
        df.loc[row, "human_relevance_label"] = values[0]
        df.loc[row, "evidence_strength"] = values[1]
        df.loc[row, "human_theme_label"] = values[2]
        df.loc[row, "human_notes"] = values[3]

df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
print(f"Created {OUTPUT_FILE} with {len(df)} records")
