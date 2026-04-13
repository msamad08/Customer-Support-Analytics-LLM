from __future__ import annotations

import json
from collections import Counter

import pandas as pd

from src.config import DATA_RAW_PATH, REPORTS_DIR, TEXT_COL
from src.preprocess import get_clean_dataframe


def build_prompt(df: pd.DataFrame) -> str:
    top_ticket_types = df["ticket_type"].value_counts().head(5)
    top_priorities = df["ticket_priority"].value_counts()
    top_statuses = df["ticket_status"].value_counts()

    resolution_by_type = (
        df.groupby("ticket_type")["time_to_resolution"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
    )

    satisfaction_by_type = (
        df.groupby("ticket_type")["customer_satisfaction_rating"]
        .mean()
        .sort_values()
        .head(5)
    )

    low_rated_tickets = df[df["customer_satisfaction_rating"] <= 2][TEXT_COL].dropna().head(10)
    unresolved_tickets = df[df["ticket_status"] != "closed"][TEXT_COL].dropna().head(10)

    prompt = f"""
You are a customer support analytics expert.

Analyze the support ticket summaries below and provide:
1. Top recurring customer problems
2. Main causes of dissatisfaction
3. Operational bottlenecks affecting response or resolution
4. High-priority support risks
5. Recommended business actions
6. A short executive summary

Top ticket types:
{top_ticket_types.to_string()}

Priority distribution:
{top_priorities.to_string()}

Status distribution:
{top_statuses.to_string()}

Longest average resolution times by ticket type:
{resolution_by_type.to_string()}

Lowest satisfaction ticket types:
{satisfaction_by_type.to_string()}

Examples of low-rated ticket descriptions:
{low_rated_tickets.tolist()}

Examples of unresolved ticket descriptions:
{unresolved_tickets.tolist()}

Return the answer in concise bullet points.
""".strip()

    return prompt


def build_local_summary(df: pd.DataFrame) -> dict:
    top_ticket_types = df["ticket_type"].value_counts().head(5).to_dict()

    worst_satisfaction = (
        df.groupby("ticket_type")["customer_satisfaction_rating"]
        .mean()
        .sort_values()
        .head(5)
        .round(2)
        .to_dict()
    )

    longest_resolution = (
        df.groupby("ticket_type")["time_to_resolution"]
        .mean()
        .sort_values(ascending=False)
        .head(5)
        .round(2)
        .to_dict()
    )

    unresolved_counts = (
        df[df["ticket_status"] != "closed"]["ticket_type"]
        .value_counts()
        .head(5)
        .to_dict()
    )

    all_low_rated_text = " ".join(
        df[df["customer_satisfaction_rating"] <= 2][TEXT_COL].dropna().astype(str).tolist()
    ).split()

    common_low_rated_words = Counter(all_low_rated_text).most_common(15)

    return {
        "top_ticket_types": top_ticket_types,
        "worst_satisfaction_categories": worst_satisfaction,
        "longest_resolution_categories": longest_resolution,
        "unresolved_ticket_types": unresolved_counts,
        "common_words_in_low_rated_tickets": common_low_rated_words,
        "recommendations": [
            "Prioritize process improvements for categories with the lowest satisfaction.",
            "Investigate categories with the longest average resolution times.",
            "Review unresolved ticket queues for recurring operational bottlenecks.",
            "Use ticket descriptions to build routing and triage rules for faster support response.",
        ],
    }


def main() -> None:
    df = get_clean_dataframe(DATA_RAW_PATH)

    prompt = build_prompt(df)
    summary = build_local_summary(df)

    with open(REPORTS_DIR / "llm_prompt.txt", "w", encoding="utf-8") as f:
        f.write(prompt)

    with open(REPORTS_DIR / "local_insight_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved prompt to: {REPORTS_DIR / 'llm_prompt.txt'}")
    print(f"Saved local summary to: {REPORTS_DIR / 'local_insight_summary.json'}")


if __name__ == "__main__":
    main()