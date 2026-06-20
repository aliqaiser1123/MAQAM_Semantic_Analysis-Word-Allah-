"""
MAQAM IR Evaluation Metrics

Academic IR evaluation functions:
  • Precision@K
  • Recall@K
  • F1 Score
  • Average Precision (AP)
  • Mean Average Precision (MAP)
  • Mean Reciprocal Rank (MRR)
"""

from typing import List, Set, Dict
import numpy as np
import pandas as pd


def precision_at_k(retrieved_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    """Precision@K = |Relevant ∩ Retrieved@K| / K"""
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    return len(set(top_k) & relevant_ids) / k


def recall_at_k(retrieved_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    """Recall@K = |Relevant ∩ Retrieved@K| / |Relevant|"""
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    return len(set(top_k) & relevant_ids) / len(relevant_ids)


def f1_at_k(retrieved_ids: List[int], relevant_ids: Set[int], k: int) -> float:
    """F1@K = 2·P·R / (P+R)"""
    p = precision_at_k(retrieved_ids, relevant_ids, k)
    r = recall_at_k(retrieved_ids, relevant_ids, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def average_precision(retrieved_ids: List[int], relevant_ids: Set[int]) -> float:
    """Average Precision for a single query.

    AP = (1/|Relevant|) × Σ Precision@i  for each i where doc_i is relevant.
    """
    if not relevant_ids:
        return 0.0
    hits = 0
    sum_precision = 0.0
    for i, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            hits += 1
            sum_precision += hits / i
    return sum_precision / len(relevant_ids)


def reciprocal_rank(retrieved_ids: List[int], relevant_ids: Set[int]) -> float:
    """Reciprocal Rank = 1 / rank_of_first_relevant_doc"""
    for i, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / i
    return 0.0


# ═══════════════════════════════════════════════════════════════════════════
# AGGREGATE METRICS (over multiple queries)
# ═══════════════════════════════════════════════════════════════════════════

def compute_all_metrics(
    retrieved_ids: List[int],
    relevant_ids: Set[int],
    k_values: List[int] = None,
) -> Dict[str, float]:
    """Compute all single-query metrics at several K cut-offs.

    Returns a flat dict:  { "P@5": …, "R@5": …, "F1@5": …, "P@10": …, … , "AP": …, "RR": … }
    """
    if k_values is None:
        k_values = [5, 10, 20]

    metrics: Dict[str, float] = {}
    for k in k_values:
        metrics[f"P@{k}"] = round(precision_at_k(retrieved_ids, relevant_ids, k), 4)
        metrics[f"R@{k}"] = round(recall_at_k(retrieved_ids, relevant_ids, k), 4)
        metrics[f"F1@{k}"] = round(f1_at_k(retrieved_ids, relevant_ids, k), 4)

    metrics["AP"] = round(average_precision(retrieved_ids, relevant_ids), 4)
    metrics["RR"] = round(reciprocal_rank(retrieved_ids, relevant_ids), 4)
    return metrics


def mean_average_precision(all_query_results: List[Dict]) -> float:
    """MAP = mean of AP across queries.

    Each dict in *all_query_results* must have keys ``retrieved_ids`` (list)
    and ``relevant_ids`` (set).
    """
    if not all_query_results:
        return 0.0
    return float(np.mean([
        average_precision(q["retrieved_ids"], q["relevant_ids"])
        for q in all_query_results
    ]))


def mean_reciprocal_rank(all_query_results: List[Dict]) -> float:
    """MRR = mean of RR across queries."""
    if not all_query_results:
        return 0.0
    return float(np.mean([
        reciprocal_rank(q["retrieved_ids"], q["relevant_ids"])
        for q in all_query_results
    ]))
