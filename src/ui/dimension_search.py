import streamlit as st
from src.data_loader import load_data, get_dimensions
from src.ir_pipeline.dimension_matcher import match_dimensions

def render_dimension_search():
    st.title("Dimension Search")

    df = load_data()
    dimensions = get_dimensions()

    st.markdown("### Filter by Dimensions")

    filters = {}
    
    # We will use columns to make the UI look better instead of just sidebar
    cols = st.columns(3)

    for idx, dim in enumerate(dimensions):
        if dim in df.columns:
            options = ["All"] + sorted([str(x) for x in df[dim].dropna().unique() if str(x).strip()])
            with cols[idx % 3]:
                selection = st.selectbox(f"{dim.replace('_', ' ')}", options)
                if selection != "All":
                    filters[dim] = selection

    if st.button("Search Dimensions"):
        st.subheader("Results")
        if filters:
            filtered_df = match_dimensions(df, filters)
            st.success(f"Found {len(filtered_df)} matches.")
            st.dataframe(filtered_df[['surah_no', 'ayah_no', 'Verse'] + list(filters.keys())])
        else:
            st.warning("Please select at least one dimension to filter.")
