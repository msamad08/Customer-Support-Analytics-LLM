from __future__ import annotations

from collections import Counter

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.config import DATA_RAW_PATH
from src.preprocess import clean_text, get_clean_dataframe
from src.llm_insights import build_local_summary, build_prompt


app = FastAPI(
    title="Customer Support Analytics + LLM Insight API",
    version="1.0.0",
    description="Analyze customer support tickets and generate business insights."
)


class TicketInput(BaseModel):
    ticket_subject: str
    ticket_description: str


@app.get("/")
def root():
    return {"message": "Customer Support Analytics API is running."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/dataset-summary")
def dataset_summary():
    df = get_clean_dataframe(DATA_RAW_PATH)
    summary = build_local_summary(df)
    return summary


@app.get("/llm-prompt")
def llm_prompt():
    df = get_clean_dataframe(DATA_RAW_PATH)
    prompt = build_prompt(df)
    return {"prompt": prompt}


@app.post("/analyze-ticket")
def analyze_ticket(ticket: TicketInput):
    combined_text = f"{ticket.ticket_subject} {ticket.ticket_description}".strip()
    cleaned = clean_text(combined_text)

    words = cleaned.split()
    word_counts = Counter(words).most_common(10)

    urgent_keywords = {
        "urgent", "refund", "cancel", "broken", "error", "failed",
        "issue", "problem", "not working", "delay", "charged"
    }

    found_flags = [kw for kw in urgent_keywords if kw in cleaned]

    heuristic_summary = {
        "text_length_words": len(words),
        "top_keywords": word_counts,
        "possible_risk_flags": found_flags,
        "summary": (
            "This ticket appears to describe a customer support issue. "
            "Review the flagged keywords and route based on urgency, refund risk, "
            "or technical failure indicators."
        ),
        "recommended_actions": [
            "Check whether the issue suggests billing/refund handling.",
            "Review for technical troubleshooting needs.",
            "Prioritize faster response if multiple risk keywords are present."
        ]
    }

    return heuristic_summary