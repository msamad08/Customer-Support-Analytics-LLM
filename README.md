# Customer Support Analytics + LLM Insight Engine

End-to-end analytics and NLP project using customer support ticket data to identify recurring customer problems, operational bottlenecks, and satisfaction drivers.

## Project Goals

- Clean and analyze support ticket data
- Identify trends across ticket type, priority, and status
- Measure resolution time and satisfaction patterns
- Generate LLM-ready business insight prompts
- Serve summaries through a FastAPI application

## Project Structure

```text
customer-support-nlp-project/
├── data/
│   ├── raw/
│   │   └── customer_support_tickets.csv
│   └── processed/
├── outputs/
│   ├── figures/
│   └── reports/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocess.py
│   ├── analytics.py
│   ├── llm_insights.py
│   └── app.py
├── requirements.txt
├── .gitignore
└── README.md