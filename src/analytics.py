from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src.config import DATA_RAW_PATH, FIGURES_DIR, REPORTS_DIR
from src.preprocess import get_clean_dataframe


def save_series_csv(series: pd.Series, path) -> None:
    series.rename("value").to_csv(path)


def main() -> None:
    df = get_clean_dataframe(DATA_RAW_PATH)

    print("Shape:", df.shape)

    # -----------------------------
    # Ticket Type Distribution
    # -----------------------------
    ticket_type_counts = df["ticket_type"].value_counts()
    save_series_csv(ticket_type_counts, REPORTS_DIR / "ticket_type_counts.csv")

    plt.figure(figsize=(10, 5))
    ticket_type_counts.head(10).plot(kind="bar")
    plt.title("Top Ticket Types")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ticket_type_counts.png")
    plt.close()

    # -----------------------------
    # Priority Distribution
    # -----------------------------
    ticket_priority_counts = df["ticket_priority"].value_counts()
    save_series_csv(ticket_priority_counts, REPORTS_DIR / "ticket_priority_counts.csv")

    plt.figure(figsize=(8, 5))
    ticket_priority_counts.plot(kind="bar")
    plt.title("Ticket Priority Distribution")
    plt.ylabel("Count")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ticket_priority_distribution.png")
    plt.close()

    # -----------------------------
    # Status Distribution
    # -----------------------------
    ticket_status_counts = df["ticket_status"].value_counts()
    save_series_csv(ticket_status_counts, REPORTS_DIR / "ticket_status_counts.csv")

    plt.figure(figsize=(8, 5))
    ticket_status_counts.plot(kind="bar")
    plt.title("Ticket Status Distribution")
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ticket_status_distribution.png")
    plt.close()

    # -----------------------------
    # Avg Resolution Time by Type
    # -----------------------------
    resolution_by_type = (
        df.groupby("ticket_type")["time_to_resolution"]
        .mean()
        .sort_values(ascending=False)
    )
    save_series_csv(resolution_by_type, REPORTS_DIR / "resolution_by_type.csv")

    plt.figure(figsize=(10, 5))
    resolution_by_type.head(10).plot(kind="bar")
    plt.title("Average Resolution Time by Ticket Type")
    plt.ylabel("Average Time to Resolution")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "resolution_by_type.png")
    plt.close()

    # -----------------------------
    # Avg Satisfaction by Type
    # -----------------------------
    satisfaction_by_type = (
        df.groupby("ticket_type")["customer_satisfaction_rating"]
        .mean()
        .sort_values()
    )
    save_series_csv(satisfaction_by_type, REPORTS_DIR / "satisfaction_by_type.csv")

    plt.figure(figsize=(10, 5))
    satisfaction_by_type.plot(kind="bar")
    plt.title("Average Satisfaction by Ticket Type")
    plt.ylabel("Average Satisfaction Rating")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "satisfaction_by_type.png")
    plt.close()

    # -----------------------------
    # Avg Satisfaction by Priority
    # -----------------------------
    satisfaction_by_priority = (
        df.groupby("ticket_priority")["customer_satisfaction_rating"]
        .mean()
        .sort_values()
    )
    save_series_csv(
        satisfaction_by_priority,
        REPORTS_DIR / "satisfaction_by_priority.csv",
    )

    # -----------------------------
    # Worst unresolved categories
    # -----------------------------
    unresolved_df = df[df["ticket_status"] != "closed"].copy()
    unresolved_counts = unresolved_df["ticket_type"].value_counts()
    save_series_csv(unresolved_counts, REPORTS_DIR / "unresolved_ticket_types.csv")

    print(f"Reports saved to: {REPORTS_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()