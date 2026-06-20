import streamlit as st
from src.data_loader import load_data, get_dimensions
from src.engines.ayah_analyzer import analyze_ayah

def render_ayah_analysis():
    st.title("Ayah Analysis Engine")
    st.markdown("Enter a Surah and Ayah number, or a verse substring to get a 7-dimensional analysis for occurrences of Allah.")

    df = load_data()

    col1, col2 = st.columns(2)
    with col1:
        surah = st.number_input("Surah Number", min_value=1, max_value=114, value=1)
    with col2:
        ayah = st.number_input("Ayah Number", min_value=1, value=1)

    text_input = st.text_input("Or enter full Ayah text (substring):")

    if st.button("Analyze"):
        if text_input:
            results = analyze_ayah(df, text=text_input)
        else:
            results = analyze_ayah(df, surah=surah, ayah=ayah)
            
        if not results.empty:
            st.success(f"Found {len(results)} occurrence(s) of Allah in this input.")
            
            dimensions = get_dimensions()
            
            for idx, row in results.iterrows():
                with st.expander(f"Occurrence {idx + 1} - Surah {row.get('surah_no')}, Ayah {row.get('ayah_no')}", expanded=True):
                    st.write(f"**Verse:** {row.get('Verse', 'N/A')}")
                    st.write("### 7-Dimensional Analysis")
                    
                    cols = st.columns(2)
                    for i, dim in enumerate(dimensions):
                        col_idx = i % 2
                        val = row.get(dim, 'N/A')
                        cols[col_idx].write(f"**{dim.replace('_', ' ')}:** {val}")
                        
        else:
            st.warning("No occurrences found for the given input.")
