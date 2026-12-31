from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Iterable, Protocol

import pandas as pd


CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "cache"


class LLMClient(Protocol):
    def complete_json(self, system_prompt: str, user_prompt: str) -> dict:
        ...


class OpenAICompatibleClient:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Install openai from requirements.txt before running AI analysis."
            ) from exc

        kwargs = {"api_key": api_key, "timeout": 45}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            max_tokens=600,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content
        if not content:
            raise RuntimeError("The LLM returned an empty response.")
        return json.loads(content)


def resolve_api_credentials(
    secrets: dict | None = None,
) -> tuple[str | None, str, str | None]:
    secrets = secrets or {}
    api_key = secrets.get("LLM_API_KEY") or os.getenv("LLM_API_KEY")
    model = (
        secrets.get("LLM_MODEL")
        or os.getenv("LLM_MODEL")
        or "gpt-4o-mini"
    )
    base_url = (
        secrets.get("LLM_BASE_URL")
        or os.getenv("LLM_BASE_URL")
    )

    key_is_groq = bool(api_key and str(api_key).strip().startswith("gsk_"))
    placeholder_endpoint = bool(
        base_url
        and "openai-compatible-endpoint.example" in str(base_url).lower()
    )
    if key_is_groq and (not base_url or placeholder_endpoint):
        base_url = "https://api.groq.com/openai/v1"
    if key_is_groq and str(model).lower().startswith("gpt-"):
        model = "qwen/qwen3.8-27b"
    return api_key, model, base_url


def usable_records(canonical: pd.DataFrame) -> pd.DataFrame:
    required = {"record_id", "feedback_text", "research_source", "source_url"}
    missing = required.difference(canonical.columns)
    if missing:
        raise ValueError(f"Missing canonical columns: {', '.join(sorted(missing))}")

    records = canonical.loc[
        canonical["feedback_text"].notna()
        & canonical["feedback_text"].astype(str).str.strip().ne("")
        & ~canonical["unusable_record"]
    ].copy()
    if "normalized_feedback_key" in records.columns:
        records = records.loc[
            ~records["normalized_feedback_key"].duplicated(keep="first")
        ].copy()
    records["feedback_text"] = records["feedback_text"].astype(str)
    records["research_source"] = (
        records["research_source"].fillna("Unknown").astype(str)
    )
    records["source_url"] = records["source_url"].fillna("").astype(str)
    return records


def balanced_record_selection(
    canonical: pd.DataFrame,
    limit: int | None = None,
) -> pd.DataFrame:
    records = usable_records(canonical)
    if "relevance_category" in records.columns:
        records = records.loc[
            records["relevance_category"].isin(
                {"Relevant", "Partially relevant"}
            )
        ].copy()
    if records.empty:
        return records

    groups = {}
    for source, group in records.groupby("research_source", sort=True):
        groups[str(source)] = group

    selected_rows = []
    index = {source: 0 for source in groups}
    target = len(records) if limit is None else max(0, limit)
    selected_ids = set()

    while len(selected_rows) < target:
        added = False
        for source in sorted(groups):
            position = index[source]
            group = groups[source]
            if position >= len(group):
                continue
            row = group.iloc[position]
            index[source] += 1
            record_id = int(row["record_id"])
            if record_id not in selected_ids:
                selected_rows.append(row)
                selected_ids.add(record_id)
                added = True
            if len(selected_rows) >= target:
                break
        if not added:
            break

    if not selected_rows:
        return records.iloc[0:0]
    return pd.DataFrame(selected_rows).drop(
        columns=["normalized_feedback_key"],
        errors="ignore",
    )


def make_batches(
    records: pd.DataFrame,
    batch_size: int = 25,
) -> list[pd.DataFrame]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    return [
        records.iloc[start:start + batch_size].copy()
        for start in range(0, len(records), batch_size)
    ]


def _cache_key(
    model: str,
    records: pd.DataFrame,
    phase: str,
    base_url: str | None = None,
) -> str:
    payload = [
        {
            "record_id": int(row.record_id),
            "source": str(row.research_source),
            "url": str(row.source_url),
            "text": str(row.feedback_text),
        }
        for _, row in records.iterrows()
    ]
    raw = json.dumps(
        {
            "model": model,
            "base_url": base_url or "default",
            "phase": phase,
            "records": payload,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _read_cache(
    model: str,
    records: pd.DataFrame,
    phase: str,
    base_url: str | None = None,
) -> dict | None:
    key = _cache_key(model, records, phase, base_url)
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
    return None


def _write_cache(
    model: str,
    records: pd.DataFrame,
    phase: str,
    value: dict,
    base_url: str | None = None,
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = _cache_key(model, records, phase, base_url)
    path = CACHE_DIR / f"{key}.json"
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _records_as_prompt(records: pd.DataFrame) -> str:
    lines = []
    for _, row in records.iterrows():
        text = str(row.feedback_text).replace("\r", " ").replace("\n", " ").strip()
        url = str(row.source_url).strip()
        lines.append(
            json.dumps(
                {
                    "record_id": int(row.record_id),
                    "source": str(row.research_source),
                    "source_url": url,
                    "feedback": text,
                },
                ensure_ascii=False,
            )
        )
    return "\n".join(lines)


BATCH_SYSTEM_PROMPT = """
You analyse qualitative Splitwise research for a seven-day expense settlement objective.
Do not invent findings, percentages, statistics, quotes or record URLs.
Only cite record IDs supplied in the input.
Separate direct experience, indirect evidence, hypothetical content and prescriptive content.
Separate direct evidence, inference, and hypotheses.
Use only the supplied text and metadata.
Return JSON only.
"""

BATCH_USER_TEMPLATE = """
Analyse this batch of records.

Records:
{records_json}

Return this JSON shape:
{{
  "direct_observations": [
    {{
      "title": "short factual theme label",
      "description": "what the supplied evidence directly shows",
      "record_ids": [1],
      "evidence_type": "direct_experience|indirect_evidence|hypothetical|prescriptive",
      "evidence_strength": "strong|weak|inference|not_applicable",
      "confidence": "high|medium|low",
      "support_explanation": "why the cited record supports the theme"
    }}
  ],
  "inferences": [
    {{
      "title": "short inference label",
      "description": "a reasoned interpretation of the supplied evidence",
      "record_ids": [1],
      "confidence": "high|medium|low"
    }}
  ],
  "hypotheses": [
    {{
      "title": "short hypothesis label",
      "description": "a plausible explanation not established by the evidence",
      "record_ids": [1],
      "confidence": "low"
    }}
  ],
  "contradictions": [
    {{
      "description": "explicitly conflicting evidence",
      "record_ids": [1, 2],
      "confidence": "high|medium|low"
    }}
  ],
  "unanswered_questions": [
    "A question the supplied records do not establish"
  ]
}}

Do not classify a blog recommendation or hypothetical example as direct experience.
Do not claim that an absence of a term proves that a topic is absent.
Do not provide opportunities or prioritisation.
Do not create statistics or percentages.
"""

SYNTHESIS_SYSTEM_PROMPT = """
You synthesise qualitative Splitwise research findings for a seven-day expense settlement goal.
Never invent findings, statistics, percentages, quotes or URLs.
Only use supplied record IDs and batch evidence.
Separate direct experience, indirect evidence, hypothetical content and prescriptive content.
Separate direct evidence, inference and hypotheses.
Preserve contradictory evidence.
Return JSON only.
"""

SYNTHESIS_USER_TEMPLATE = """
Synthesize the batch observations into at most five meaningful themes.

Batch findings:
{batch_findings_json}

Dataset source distribution:
{source_distribution_json}

Return this JSON shape:
{{
  "themes": [
    {{
      "title": "theme title",
      "description": "synthesis grounded only in the supplied findings",
      "evidence_type": "direct_experience|indirect_evidence|hypothetical|prescriptive|mixed",
      "evidence_strength": "strong|weak|inference|not_applicable",
      "confidence": "high|medium|low",
      "support_explanation": "why each cited record supports this theme",
      "direct_evidence_record_ids": [1],
      "inference_record_ids": [1],
      "hypothesis_record_ids": [1],
      "contradiction_record_ids": [1, 2]
    }}
  ],
  "contradictory_evidence": [
    {{
      "description": "where supplied evidence conflicts",
      "record_ids": [1, 2],
      "confidence": "high|medium|low"
    }}
  ],
  "unanswered_questions": [
    "question the dataset cannot answer"
  ],
  "dataset_limitations": [
    "limitations including source imbalance"
  ]
}}

Use the source distribution only as evidence about coverage, not proof of prevalence.
No opportunity prioritisation.
"""


def analyse_in_batches(
    canonical: pd.DataFrame,
    client: LLMClient,
    model: str,
    limit: int | None = None,
    batch_size: int = 25,
    base_url: str | None = None,
) -> dict:
    records = balanced_record_selection(canonical, limit=limit)
    all_relevant_categorized = usable_records(canonical)
    relevance_counts = {}
    if "relevance_category" in all_relevant_categorized.columns:
        relevance_counts = (
            all_relevant_categorized["relevance_category"]
            .value_counts()
            .to_dict()
        )
    if records.empty:
        return {
            "themes": [],
            "contradictory_evidence": [],
            "unanswered_questions": [
                "No usable feedback records were available."
            ],
            "dataset_limitations": [
                "The processed dataset contained no usable feedback text."
            ],
        }

    batch_results = []
    for batch in make_batches(records, batch_size=batch_size):
        cached = _read_cache(model, batch, "batch", base_url)
        if cached is not None:
            batch_result = cached
        else:
            user_prompt = BATCH_USER_TEMPLATE.format(
                records_json=_records_as_prompt(batch)
            )
            batch_result = client.complete_json(
                BATCH_SYSTEM_PROMPT,
                user_prompt,
            )
            _write_cache(model, batch, "batch", batch_result, base_url)
        batch_results.append(batch_result)

    source_distribution = (
        records["research_source"]
        .astype(str)
        .value_counts()
        .sort_values(ascending=False)
        .to_dict()
    )
    synthesis_records = records
    cached_synthesis = _read_cache(
        model,
        synthesis_records,
        "synthesis",
        base_url,
    )
    if cached_synthesis is not None:
        synthesis = cached_synthesis
    else:
        user_prompt = SYNTHESIS_USER_TEMPLATE.format(
            batch_findings_json=json.dumps(batch_results, ensure_ascii=False),
            source_distribution_json=json.dumps(
                source_distribution,
                ensure_ascii=False,
            ),
        )
        synthesis = client.complete_json(
            SYNTHESIS_SYSTEM_PROMPT,
            user_prompt,
        )
        _write_cache(
            model,
            synthesis_records,
            "synthesis",
            synthesis,
            base_url,
        )

    themes = synthesis.get("themes", [])
    if not isinstance(themes, list):
        themes = []

    valid_ids = {
        int(value)
        for value in records["record_id"].tolist()
    }
    records_by_id = records.set_index("record_id")

    def evidence_for(
        ids: Iterable[object],
        evidence_type: str,
        evidence_strength: str,
        confidence: str,
        support_explanation: str,
    ) -> list[dict]:
        evidence = []
        seen = set()
        for raw_id in ids:
            try:
                record_id = int(raw_id)
            except (TypeError, ValueError):
                continue
            if record_id not in valid_ids or record_id in seen:
                continue
            seen.add(record_id)
            row = records_by_id.loc[record_id]
            evidence.append(
                {
                    "record_id": record_id,
                    "source": str(row["research_source"]),
                    "original_feedback": str(
                        row.get(
                            "original_feedback_text",
                            row["feedback_text"],
                        )
                    ),
                    "source_url": str(row["source_url"]),
                    "evidence_type": evidence_type,
                    "evidence_strength": evidence_strength,
                    "ai_confidence": confidence,
                    "support_explanation": support_explanation,
                }
            )
        return evidence

    normalized_themes = []
    for theme in themes[:5]:
        if not isinstance(theme, dict):
            continue
        evidence_type = str(theme.get("evidence_type", "mixed"))
        evidence_strength = str(
            theme.get("evidence_strength", "inference")
        )
        confidence = str(theme.get("confidence", "low"))
        support_explanation = str(
            theme.get("support_explanation", "")
        )
        normalized_themes.append(
            {
                "title": str(theme.get("title", "Untitled theme")),
                "description": str(theme.get("description", "")),
                "evidence_type": evidence_type,
                "evidence_strength": evidence_strength,
                "confidence": confidence,
                "support_explanation": support_explanation,
                "direct_evidence": evidence_for(
                    theme.get("direct_evidence_record_ids", []),
                    evidence_type,
                    evidence_strength,
                    confidence,
                    support_explanation,
                ),
                "inferences": evidence_for(
                    theme.get("inference_record_ids", []),
                    evidence_type,
                    evidence_strength,
                    confidence,
                    support_explanation,
                ),
                "hypotheses": evidence_for(
                    theme.get("hypothesis_record_ids", []),
                    evidence_type,
                    evidence_strength,
                    confidence,
                    support_explanation,
                ),
                "contradictions": evidence_for(
                    theme.get("contradiction_record_ids", []),
                    evidence_type,
                    evidence_strength,
                    confidence,
                    support_explanation,
                ),
            }
        )

    contradictory = synthesis.get("contradictory_evidence", [])
    if not isinstance(contradictory, list):
        contradictory = []
    normalized_contradictions = []
    for item in contradictory:
        if not isinstance(item, dict):
            continue
        normalized_contradictions.append(
            {
                "description": str(item.get("description", "")),
                "record_ids": [
                    int(value)
                    for value in item.get("record_ids", [])
                    if str(value).isdigit()
                    and int(value) in valid_ids
                ],
                "evidence": evidence_for(
                    item.get("record_ids", []),
                    "mixed",
                    "inference",
                    str(item.get("confidence", "low")),
                    str(item.get("description", "")),
                ),
                "confidence": item.get("confidence", "low"),
            }
        )

    unanswered = synthesis.get("unanswered_questions", [])
    limitations = synthesis.get("dataset_limitations", [])
    if not isinstance(unanswered, list):
        unanswered = []
    if not isinstance(limitations, list):
        limitations = []

    return {
        "themes": normalized_themes,
        "contradictory_evidence": normalized_contradictions,
        "unanswered_questions": [
            str(item) for item in unanswered
        ],
        "dataset_limitations": [
            str(item) for item in limitations
        ],
        "records_analyzed": int(len(records)),
        "batches_run": int(
            len(make_batches(records, batch_size=batch_size))
        ),
        "source_distribution_analyzed": source_distribution,
        "relevance_counts": relevance_counts,
        "records_used_in_analysis": int(len(records)),
    }
