import pandas as pd


SOURCE_FILE = "golden_set_with_example_labels.csv"
OUTPUT_FILE = "golden_set_with_examples_first.csv"
EXAMPLE_IDS = [1, 22, 1022, 1044]

df = pd.read_csv(SOURCE_FILE)
example_rows = df[df["record_id"].isin(EXAMPLE_IDS)].copy()
remaining_rows = df[~df["record_id"].isin(EXAMPLE_IDS)].copy()

example_rows["record_id"] = pd.Categorical(
    example_rows["record_id"],
    categories=EXAMPLE_IDS,
    ordered=True,
)
example_rows = example_rows.sort_values("record_id")

output = pd.concat([example_rows, remaining_rows], ignore_index=True)
output.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
print(f"Created {OUTPUT_FILE} with {len(output)} records")
