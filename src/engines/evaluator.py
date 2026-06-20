import pandas as pd
from src.ir_pipeline.ranker import rank_results

def evaluate_ir(df: pd.DataFrame, queries_dict: dict):
    """
    Evaluates the IR pipeline using Precision@5, Precision@10, Recall, and MRR.
    """
    results = []
    
    for query_name, query_text in queries_dict.items():
        # Synthesize ground truth: any row where Theme_Refined or Retrieval_Keywords_Refined contain the query_name
        ground_truth_df = df[
            df['Theme_Refined'].astype(str).str.contains(query_name, case=False, na=False) |
            df['Retrieval_Keywords_Refined'].astype(str).str.contains(query_name, case=False, na=False)
        ]
        
        relevant_ids = set(ground_truth_df.index)
        
        # If no ground truth, skip or record 0
        if not relevant_ids:
            continue
            
        # Retrieve top 10 using Ranker
        retrieved_df = rank_results(query_text, df, top_k=10)
        retrieved_ids = set(retrieved_df.index)
        
        top5_ids = set(retrieved_df.head(5).index)
        
        # Calculate P@5
        p5 = len(top5_ids.intersection(relevant_ids)) / 5.0
        
        # Calculate P@10
        p10 = len(retrieved_ids.intersection(relevant_ids)) / 10.0
        
        # Calculate Recall
        # Note: True Recall might be low if total relevant documents > 10, but we compute it based on total relevant
        recall = len(retrieved_ids.intersection(relevant_ids)) / len(relevant_ids)
        
        # Calculate MRR
        mrr = 0.0
        for rank, idx in enumerate(retrieved_df.index, 1):
            if idx in relevant_ids:
                mrr = 1.0 / rank
                break
                
        results.append({
            "Query": query_name,
            "MRR": round(mrr, 3),
            "Precision@5": round(p5, 2),
            "Precision@10": round(p10, 2),
            "Recall": round(recall, 2),
            "Total Relevant in DB": len(relevant_ids),
            "Retrieved Relevant": len(retrieved_ids.intersection(relevant_ids))
        })
        
    return pd.DataFrame(results)
