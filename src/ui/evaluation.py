"""
MAQAM — IR Evaluation Page (Simplified)

Tabs:
  1. Search           — Clean UI for searching and viewing Top-K results
  2. Batch Evaluation — Run queries to get MAP, MRR, P@K, and R@K metrics
"""

import streamlit as st
import numpy as np
import pandas as pd
from src.data_loader import load_data
from src.ir_pipeline.ir_engine import IREngine, preprocess_text
from src.ir_pipeline.evaluation_metrics import (
    compute_all_metrics, mean_average_precision, mean_reciprocal_rank,
)
from src.ir_pipeline.relevance_judgments import (
    load_judgments, save_judgments, get_relevant_ids_for_query,
    add_judgment, get_all_judged_queries, synthesize_ground_truth,
)


@st.cache_resource
def _build_engine(use_stemming: bool, use_lemmatization: bool):
    """Build and cache the IR engine so it persists across reruns."""
    df = load_data()
    return IREngine(df, use_stemming=use_stemming, use_lemmatization=use_lemmatization)


def render_evaluation():
    st.title("📚 Information Retrieval Evaluation")
    st.markdown("Test the accuracy and performance of the semantic search pipeline.")

    with st.expander("⚙️ Advanced Settings"):
        st.markdown("Adjust how text is processed before searching:")
        col_s, col_l = st.columns(2)
        with col_s:
            use_stemming = st.checkbox("Enable Stemming", value=False, key="ir_stem")
        with col_l:
            use_lemmatization = st.checkbox("Enable Lemmatization", value=False, key="ir_lem")

    engine = _build_engine(use_stemming, use_lemmatization)

    tab1, tab2 = st.tabs(["🔍 Search", "📊 Batch Evaluation"])

    with tab1:
        _render_search_tab(engine)
    with tab2:
        _render_evaluation_tab(engine)


def _render_search_tab(engine: IREngine):
    st.subheader("Test a Query")

    if "active_search_query" not in st.session_state:
        st.session_state.active_search_query = ""

    query = st.text_input("Search:", placeholder="e.g. creator of heavens and earth", key="ir_query")
    
    if st.button("🔍 Search", key="ir_search_btn"):
        st.session_state.active_search_query = query

    active_query = st.session_state.active_search_query

    if active_query:
        with st.spinner("Retrieving documents..."):
            results, query_vec, all_scores = engine.search(active_query, top_k=10)

        if results.empty or results["similarity_score"].max() == 0:
            st.warning("No matching documents found.")
            return

        # Calculate metrics for the search FIRST so they appear at the very top
        judgments_df = load_judgments()
        relevant_ids = get_relevant_ids_for_query(active_query, judgments_df)
        if not relevant_ids:
            relevant_ids = synthesize_ground_truth(active_query, engine.df)

        if relevant_ids:
            retrieved_ids = results.index.tolist()
            metrics = compute_all_metrics(retrieved_ids, relevant_ids, [10])
            
            st.markdown("### 🏆 Top-10 Retrieval Metrics")
            col_m1, col_m2, col_m3 = st.columns(3)
            col_m1.metric("Precision@10", metrics.get("P@10", 0))
            col_m2.metric("Recall@10", metrics.get("R@10", 0))
            col_m3.metric("F1@10", metrics.get("F1@10", 0))
            st.markdown("---")

        st.success(f"Found {len(results[results['similarity_score'] > 0])} results!")

        for _, row in results.iterrows():
            score = row["similarity_score"]
            if score == 0:
                continue
            
            doc_idx = row.name
            
            # Determine current feedback status
            existing = judgments_df[
                (judgments_df["query"].str.lower() == active_query.lower()) &
                (judgments_df["doc_index"] == doc_idx)
            ]
            current_label = None
            badge_html = ""
            if not existing.empty:
                current_label = int(existing.iloc[0]["relevant"])
                if current_label == 1:
                    badge_html = "<span style='background: rgba(0,255,0,0.1); color: #00FF00; padding: 2px 8px; border-radius: 10px; font-size: 0.8rem; margin-left: 10px;'>✅ Relevant</span>"
                elif current_label == 0:
                    badge_html = "<span style='background: rgba(255,0,0,0.1); color: #FF4444; padding: 2px 8px; border-radius: 10px; font-size: 0.8rem; margin-left: 10px;'>❌ Irrelevant</span>"

            st.markdown(
                f"""
                <div style="background: var(--card-bg); border: 1px solid var(--border-color);
                            border-radius: 12px; padding: 1.2rem; margin-bottom: 0.5rem; box-shadow: 0 2px 8px rgba(0,0,0,0.05);">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                        <span style="font-size: 1.1rem; font-weight: 700; color: var(--text-color);">
                            Rank #{row["rank"]} {badge_html}
                        </span>
                        <span style="background: rgba(0,120,255,0.1); color: var(--primary-color); padding: 4px 12px;
                                     border-radius: 20px; font-weight: 600; font-size: 0.9rem;">
                            Score: {score:.3f}
                        </span>
                    </div>
                    <p style="color: var(--muted-color); font-size: 0.85rem; margin: 0;">
                        Surah {row.get('surah_no', '?')} : Ayah {row.get('ayah_no', '?')}
                    </p>
                    <p style="font-size: 1.3rem; text-align: right; direction: rtl; color: var(--text-color);
                              line-height: 2; margin: 0.8rem 0; font-family: 'Traditional Arabic', serif;">
                        {row.get('Verse', '')}
                    </p>
                    <p style="color: var(--text-color); font-size: 0.95rem; line-height: 1.6; margin: 0;">
                        {row.get('translation', '')}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            
            # Interactive Streamlit buttons for feedback immediately below the HTML card
            c1, c2, _ = st.columns([2, 2, 8])
            with c1:
                if st.button("👍 Mark Relevant", key=f"srch_rel_{doc_idx}_{active_query}", use_container_width=True):
                    add_judgment(active_query, doc_idx, 1)
                    st.rerun()
            with c2:
                if st.button("👎 Mark Irrelevant", key=f"srch_nrel_{doc_idx}_{active_query}", use_container_width=True):
                    add_judgment(active_query, doc_idx, 0)
                    st.rerun()
            
            st.markdown("<br>", unsafe_allow_html=True)


def _render_evaluation_tab(engine: IREngine):
    st.subheader("Evaluate System Accuracy")

    st.markdown("Run multiple queries to generate academic evaluation metrics like Precision and Recall.")

    query_input = st.text_area(
        "Enter test queries (comma-separated):",
        value="mercy, forgiveness, creator, judgment, heaven, earth",
        key="eval_queries",
    )

    if st.button("▶️ Run Evaluation", key="eval_run_btn"):
        queries = [q.strip() for q in query_input.split(",") if q.strip()]
        if not queries:
            st.error("Please enter at least one query.")
            return

        judgments_df = load_judgments()
        all_query_results = []
        per_query_rows = []

        progress = st.progress(0)
        for i, q in enumerate(queries):
            results, _, _ = engine.search(q, top_k=10)
            retrieved_ids = results.index.tolist()

            # Prefer manual judgments if they exist, otherwise fallback to synthesized
            relevant_ids = get_relevant_ids_for_query(q, judgments_df)
            source = "Manual"
            if not relevant_ids:
                relevant_ids = synthesize_ground_truth(q, engine.df)
                source = "Auto"

            if not relevant_ids:
                per_query_rows.append({"Query": q, "Status": "No relevant docs found"})
                continue

            metrics = compute_all_metrics(retrieved_ids, relevant_ids, [5, 10])
            metrics["Query"] = q
            metrics["Docs"] = len(relevant_ids)
            metrics["Source"] = source
            per_query_rows.append(metrics)

            all_query_results.append({"retrieved_ids": retrieved_ids, "relevant_ids": relevant_ids})
            progress.progress((i + 1) / len(queries))

        progress.empty()

        if not per_query_rows:
            st.warning("No results to display.")
            return

        results_df = pd.DataFrame(per_query_rows)
        lead_cols = ["Query", "Docs", "Source"]
        metric_cols = [c for c in results_df.columns if c not in lead_cols and c != "Status"]
        results_df = results_df[[c for c in lead_cols + sorted(metric_cols) if c in results_df.columns]]

        # Main Score Metrics
        if all_query_results:
            map_score = mean_average_precision(all_query_results)
            mrr_score = mean_reciprocal_rank(all_query_results)

            st.markdown("### Overall System Score")
            c1, c2 = st.columns(2)
            c1.metric("MAP (Mean Average Precision)", f"{map_score:.3f}")
            c2.metric("MRR (Mean Reciprocal Rank)", f"{mrr_score:.3f}")

        st.markdown("### Per-Query Breakdown")
        st.dataframe(results_df, use_container_width=True, hide_index=True)

    # --- Relevance Labeling Section ---
    st.markdown("---")
    with st.expander("🛠️ Advanced: Manual Relevance Labeling"):
        st.markdown("Search for documents and manually mark them as relevant to build a custom test set.")
        label_query = st.text_input("Query:", placeholder="e.g. mercy", key="label_query")

        if label_query:
            results, _, _ = engine.search(label_query, top_k=10)
            judgments_df = load_judgments()

            if results.empty or results["similarity_score"].max() == 0:
                st.info("No documents found.")
            else:
                for _, row in results.iterrows():
                    if row["similarity_score"] == 0:
                        continue
                    doc_idx = row.name

                    # Check existing judgment
                    existing = judgments_df[
                        (judgments_df["query"].str.lower() == label_query.lower()) &
                        (judgments_df["doc_index"] == doc_idx)
                    ]
                    current_label = None
                    if not existing.empty:
                        current_label = int(existing.iloc[0]["relevant"])

                    badge = "✅" if current_label == 1 else "❌" if current_label == 0 else ""
                    
                    st.markdown(f"**[{row.get('surah_no', '?')}:{row.get('ayah_no', '?')}]** {badge}  \n_{row.get('translation', '')[:100]}..._")
                    
                    c1, c2, c3 = st.columns([1, 1, 8])
                    with c1:
                        if st.button("Rel", key=f"rel_{doc_idx}_{label_query}"):
                            add_judgment(label_query, doc_idx, 1)
                            st.rerun()
                    with c2:
                        if st.button("Not", key=f"nrel_{doc_idx}_{label_query}"):
                            add_judgment(label_query, doc_idx, 0)
                            st.rerun()
                    st.markdown("<hr style='margin: 0.5em 0;'>", unsafe_allow_html=True)
