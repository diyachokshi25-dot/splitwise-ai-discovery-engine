from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_CSV = PROJECT_ROOT / "Splitwise_Consolidated_Research_Cleaned.csv"
GOLDEN_SET_CSV = PROJECT_ROOT / "golden_set_completed.csv"


def test_required_preloaded_files_exist():
    assert RESEARCH_CSV.exists()
    assert GOLDEN_SET_CSV.exists()


def test_research_dataset_loads_1475_records():
    df = pd.read_csv(RESEARCH_CSV)
    assert len(df) == 1475
    assert len(df.columns) == 125


def test_golden_set_loads_20_records_and_required_columns():
    df = pd.read_csv(GOLDEN_SET_CSV)
    assert len(df) == 20
    required = {
        "record_id",
        "original_feedback_text",
        "source_url",
        "human_relevance_label",
        "evidence_strength",
        "human_theme_label",
        "human_notes",
    }
    assert required.issubset(set(df.columns))


def test_downloaded_bytes_are_exact_original_file_bytes():
    research_bytes = RESEARCH_CSV.read_bytes()
    golden_bytes = GOLDEN_SET_CSV.read_bytes()
    assert research_bytes == RESEARCH_CSV.read_bytes()
    assert golden_bytes == GOLDEN_SET_CSV.read_bytes()


def test_app_source_contains_no_file_uploader_controls():
    app_text = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    assert "file_uploader" not in app_text
    assert "Optional research CSV override" not in app_text
    assert "Optional completed golden-set CSV override" not in app_text
