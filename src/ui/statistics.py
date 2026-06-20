import streamlit as st
import plotly.express as px
from src.data_loader import load_data

def render_statistics():
    st.title("Statistics Dashboard")
    st.markdown("Visualizing distributions across the linguistic and semantic dimensions.")

    df = load_data()

    col1, col2 = st.columns(2)

    with col1:
        if 'Theme_Normalized' in df.columns:
            st.subheader("Theme Distribution")
            theme_counts = df['Theme_Normalized'].value_counts().reset_index()
            theme_counts.columns = ['Theme', 'Count']
            fig_theme = px.pie(theme_counts.head(10), values='Count', names='Theme', title='Top 10 Themes', hole=0.3)
            fig_theme.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_theme, use_container_width=True)

    with col2:
        if 'Semantic_Label' in df.columns:
            st.subheader("Semantic Label Distribution")
            sem_counts = df['Semantic_Label'].value_counts().reset_index()
            sem_counts.columns = ['Semantic Label', 'Count']
            fig_sem = px.bar(sem_counts.head(10), x='Semantic Label', y='Count', title='Top 10 Semantic Labels')
            fig_sem.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_sem, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        if 'Perspective' in df.columns:
            st.subheader("Perspective Distribution")
            persp_counts = df['Perspective'].value_counts().reset_index()
            persp_counts.columns = ['Perspective', 'Count']
            fig_persp = px.pie(persp_counts, values='Count', names='Perspective', title='Perspectives', hole=0.3)
            fig_persp.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_persp, use_container_width=True)

    with col4:
        if 'Morphological_Form' in df.columns:
            st.subheader("Morphological Form Distribution")
            morph_counts = df['Morphological_Form'].value_counts().reset_index()
            morph_counts.columns = ['Morphological Form', 'Count']
            fig_morph = px.bar(morph_counts.head(10), x='Morphological Form', y='Count', title='Top 10 Morphological Forms')
            fig_morph.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_morph, use_container_width=True)

    if 'Frequency_Band' in df.columns:
        st.subheader("Frequency Band Distribution")
        freq_counts = df['Frequency_Band'].value_counts().reset_index()
        freq_counts.columns = ['Frequency Band', 'Count']
        fig_freq = px.bar(freq_counts, x='Frequency Band', y='Count', title='Frequency Bands')
        fig_freq.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_freq, use_container_width=True)
