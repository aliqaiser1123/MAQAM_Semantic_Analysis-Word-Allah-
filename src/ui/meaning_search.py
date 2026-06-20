import streamlit as st
from src.data_loader import load_data
from src.ir_pipeline.intent_detector import detect_intent
from src.ir_pipeline.dimension_matcher import match_dimensions
from src.ir_pipeline.ranker import rank_results

def render_meaning_search():
    st.title("Meaning & Natural Language Search")

    st.markdown("Enter a meaning (e.g., *Mercy, Guidance, Creation*) or a natural language query (e.g., *Show me those ayahs where Allah is described as the Merciful*).")

    query = st.text_input("Query:", placeholder="e.g., Show occurrences related to forgiveness")

    df = load_data()

    if st.button("Search") and query:
        st.subheader("Results")
        with st.spinner("Analyzing intent and retrieving..."):
            intent = detect_intent(query)
            
            st.info(f"**Detected Intent:** {intent['type'].capitalize()} Query")
            
            if intent['type'] == 'meaning':
                results = rank_results(query, df, top_k=15)
            elif intent['type'] == 'dimension':
                st.write(f"**Extracted Dimensions:** {intent['entities']}")
                filtered_df = match_dimensions(df, intent['entities'])
                results = rank_results(intent['original_query'], filtered_df, top_k=15)
                if results.empty:
                    st.warning("Dimension match yielded no results. Falling back to pure meaning search.")
                    results = rank_results(query, df, top_k=15)
            elif intent['type'] == 'ayah':
                surah = intent['entities'].get('surah')
                ayah = intent['entities'].get('ayah')
                st.write(f"**Extracted Ayah:** Surah {surah}, Ayah {ayah}")
                results = df[(df['surah_no'] == surah) & (df['ayah_no'] == ayah)]
            
            if not results.empty:
                for _, row in results.iterrows():
                    with st.expander(f"Surah {row['surah_no']}, Ayah {row['ayah_no']} | Theme: {row.get('Theme_Normalized', 'N/A')}"):
                        st.write(f"**Verse:** {row.get('Verse', 'N/A')}")
                        if 'Score' in row:
                            st.write(f"**Relevance Score:** {row['Score']:.4f}")
                        st.write("---")
                        st.write(f"**Semantic Label:** {row.get('Semantic_Label', 'N/A')}")
                        st.write(f"**Retrieval Keywords:** {row.get('Retrieval_Keywords', 'N/A')}")
            else:
                st.warning("No results found.")
