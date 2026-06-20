"""
Relevance Judgments Manager

Handles loading, saving, and managing relevance judgments for IR evaluation.
Judgments are stored in a CSV file: relevance_judgments.csv
"""

import os
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
JUDGMENTS_PATH = os.path.join(_ROOT, "relevance_judgments.csv")


def load_judgments() -> pd.DataFrame:
    """Load existing relevance judgments from CSV.

    Returns a DataFrame with columns: query, doc_index, relevant (0/1)
    """
    if os.path.exists(JUDGMENTS_PATH):
        return pd.read_csv(JUDGMENTS_PATH)
    return pd.DataFrame(columns=["query", "doc_index", "relevant"])


def save_judgments(judgments_df: pd.DataFrame):
    """Persist the relevance judgments DataFrame to disk."""
    judgments_df.to_csv(JUDGMENTS_PATH, index=False)


def get_relevant_ids_for_query(query: str, judgments_df: pd.DataFrame = None) -> set:
    """Return set of doc_index values judged relevant for *query*."""
    if judgments_df is None:
        judgments_df = load_judgments()
    if judgments_df.empty:
        return set()
    mask = (judgments_df["query"].str.lower() == query.lower()) & (judgments_df["relevant"] == 1)
    return set(judgments_df.loc[mask, "doc_index"].tolist())


def add_judgment(query: str, doc_index: int, relevant: int):
    """Add or update a single relevance judgment."""
    df = load_judgments()
    # Remove existing judgment for the same (query, doc_index) pair
    mask = (df["query"].str.lower() == query.lower()) & (df["doc_index"] == doc_index)
    df = df[~mask]
    # Add new
    new_row = pd.DataFrame([{"query": query, "doc_index": doc_index, "relevant": relevant}])
    df = pd.concat([df, new_row], ignore_index=True)
    save_judgments(df)
    return df


def get_all_judged_queries(judgments_df: pd.DataFrame = None) -> list:
    """Return a list of unique queries that have judgments."""
    if judgments_df is None:
        judgments_df = load_judgments()
    if judgments_df.empty:
        return []
    return sorted(judgments_df["query"].str.strip().unique().tolist())


def synthesize_ground_truth(query: str, df: pd.DataFrame) -> set:
    """Synthesize ground truth from dataset metadata when no manual judgments exist.

    A document is considered relevant if the query string appears in its
    ``Theme_Refined``, ``Retrieval_Keywords_Refined``, or ``translation`` columns.
    """
    relevant = set()
    query_lower = query.lower()
    for idx, row in df.iterrows():
        text = " ".join([
            str(row.get("Theme_Refined", "")),
            str(row.get("Retrieval_Keywords_Refined", "")),
            str(row.get("translation", "")),
        ]).lower()
        if query_lower in text:
            relevant.add(idx)
    return relevant
