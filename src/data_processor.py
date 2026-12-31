from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from src.relevance_classification import classify_relevance_records


TEXT_COLUMNS = (
    "research_text",
    "text",
    "Post Content (Paraphrased)",
    "body",
    "comment",
    "Relevant Comment",
    "replyText",
    "developerReply",
)

SOURCE_COLUMNS = (
    "source_platform",
    "Platform",
    "original_platform",
)

SOURCE_URL_COLUMNS = (
    "source_url",
    "Post URL",
    "contentUrl",
    "video_url",
    "url",
)

DATE_COLUMNS = (
    "source_date",
    "Post Date",
    "at",
    "createdAt",
    "comment_date",
    "date",
)

RATING_COLUMNS = (
    "source_rating",
    "rating",
    "score",
)

METADATA_COLUMNS = (
    "recordType",
    "title",
    "Post Title",
    "video_title",
    "group_type",
    "Group Type",
    "expense_type",
    "Expense Type",
    "settlement_behaviour",
    "Settlement Behaviour",
    "reason_for_delay",
    "Reason for Delay",
    "workaround",
    "original_Workaround",
    "outcome",
    "original_Outcome",
)


@dataclass(frozen=True)
class ColumnDetection:
    text: tuple[str, ...]
    source: tuple[str, ...]
    source_url: tuple[str, ...]
    date: tuple[str, ...]
    rating: tuple[str, ...]
    metadata: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return bool(self.text and self.source and self.source_url)


@dataclass(frozen=True)
class ProcessingResult:
    original: pd.DataFrame
    canonical: pd.DataFrame
    detection: ColumnDetection
    report: dict


def _available_columns(columns: Iterable[str], candidates: Iterable[str]) -> tuple[str, ...]:
    column_set = set(columns)
    return tuple(column for column in candidates if column in column_set)


def detect_columns(df: pd.DataFrame) -> ColumnDetection:
    return ColumnDetection(
        text=_available_columns(df.columns, TEXT_COLUMNS),
        source=_available_columns(df.columns, SOURCE_COLUMNS),
        source_url=_available_columns(df.columns, SOURCE_URL_COLUMNS),
        date=_available_columns(df.columns, DATE_COLUMNS),
        rating=_available_columns(df.columns, RATING_COLUMNS),
        metadata=_available_columns(df.columns, METADATA_COLUMNS),
    )


def _first_nonblank(df: pd.DataFrame, candidates: Iterable[str]) -> pd.Series:
    result = pd.Series(pd.NA, index=df.index, dtype="object")
    for column in candidates:
        if column not in df.columns:
            continue
        values = df[column]
        candidate = values.apply(
            lambda value: str(value).strip()
            if pd.notna(value) and str(value).strip()
            else pd.NA
        )
        result = result.fillna(candidate)
    return result


def _normalize_feedback(value: object) -> str:
    if pd.isna(value):
        return ""
    text = " ".join(str(value).split()).strip()
    return text


def _normalize_key(value: object) -> str:
    text = _normalize_feedback(value)
    return text.casefold()


def process_dataframe(df: pd.DataFrame) -> ProcessingResult:
    if df is None:
        raise ValueError("A CSV dataset is required.")

    original = df.copy(deep=True)
    detection = detect_columns(original)

    canonical = pd.DataFrame(index=original.index)
    canonical["record_id"] = np.arange(1, len(original) + 1)
    canonical["feedback_text"] = _first_nonblank(original, detection.text)
    canonical["original_feedback_text"] = canonical["feedback_text"].copy()
    canonical["research_source"] = _first_nonblank(original, detection.source)
    canonical["source_url"] = _first_nonblank(original, detection.source_url)
    canonical["source_date"] = _first_nonblank(original, detection.date)
    canonical["source_rating"] = _first_nonblank(original, detection.rating)
    canonical["missing_feedback_text"] = canonical["feedback_text"].isna()

    normalized = canonical["feedback_text"].apply(_normalize_key)
    canonical["normalized_feedback_key"] = normalized
    canonical["duplicate_feedback"] = normalized.ne("") & normalized.duplicated(keep="first")
    canonical["exact_duplicate_row"] = original.duplicated(keep="first")

    canonical["research_source"] = canonical["research_source"].fillna("Unknown")
    canonical["source_url"] = canonical["source_url"].fillna(pd.NA)
    canonical["source_date"] = canonical["source_date"].fillna(pd.NA)
    canonical["source_rating"] = canonical["source_rating"].fillna(pd.NA)

    app_record_column = "recordType" if "recordType" in original.columns else None
    app_record = (
        original[app_record_column].fillna("").astype(str).str.casefold().eq("app")
        if app_record_column
        else pd.Series(False, index=original.index)
    )
    canonical["unusable_record"] = (
        canonical["missing_feedback_text"]
        | canonical["research_source"].eq("Unknown")
        | canonical["source_url"].isna()
        | app_record
    )

    canonical["parsed_source_date"] = pd.to_datetime(
        canonical["source_date"],
        errors="coerce",
        utc=True,
    )
    canonical["parsed_source_rating"] = pd.to_numeric(
        canonical["source_rating"],
        errors="coerce",
    )

    for column in detection.metadata:
        canonical[column] = original[column].copy()

    relevance = classify_relevance_records(canonical)
    canonical["relevance_category"] = relevance["relevance_category"]

    source_counts = (
        canonical["research_source"]
        .fillna("Unknown")
        .astype(str)
        .value_counts(dropna=False)
        .sort_values(ascending=False)
    )

    missing_counts = original.isna().sum()
    missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)

    exact_duplicate_count = int(canonical["exact_duplicate_row"].sum())
    duplicate_feedback_count = int(canonical["duplicate_feedback"].sum())
    missing_feedback_count = int(canonical["missing_feedback_text"].sum())
    unusable_count = int(canonical["unusable_record"].sum())

    report = {
        "total_records": int(len(original)),
        "total_columns": int(len(original.columns)),
        "source_counts": source_counts.to_dict(),
        "missing_feedback_text": missing_feedback_count,
        "duplicate_feedback": duplicate_feedback_count,
        "exact_duplicate_rows": exact_duplicate_count,
        "unusable_records": unusable_count,
        "usable_records": int(len(original) - unusable_count),
        "missing_columns": missing_counts.to_dict(),
        "detected_text_columns": list(detection.text),
        "detected_source_columns": list(detection.source),
        "detected_url_columns": list(detection.source_url),
        "detected_date_columns": list(detection.date),
        "detected_rating_columns": list(detection.rating),
        "detected_metadata_columns": list(detection.metadata),
    }

    return ProcessingResult(
        original=original,
        canonical=canonical,
        detection=detection,
        report=report,
    )


def preview_dataframe(result: ProcessingResult, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    canonical_columns = (
        "record_id",
        "research_source",
        "feedback_text",
        "source_url",
        "source_date",
        "source_rating",
    )
    selected = [column for column in canonical_columns if column in result.canonical.columns]
    return result.canonical[selected].copy()
