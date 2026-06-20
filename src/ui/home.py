import streamlit as st
from src.data_loader import load_data

def render_home():
    # Outer container to centralize everything
    st.markdown("<div style='display: flex; flex-direction: column; align-items: center; justify-content: center; padding-top: 5vh;'>", unsafe_allow_html=True)
    
    st.markdown("<h1 style='text-align: center; font-size: 6rem; margin: 0; line-height: 1;'>MAQAM</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size: 1.5rem; color: #00D4FF; font-weight: 600; margin-top: 10px;'>Divine Meaning Retrieval</p>", unsafe_allow_html=True)
    
    st.write("<br><br>", unsafe_allow_html=True)
    
    # 3 columns for perfectly centered cards
    col1, col2, col3 = st.columns(3)
    
    card_style = """
        <div style='text-align: center; padding: 2rem; background: rgba(255,255,255,0.02); border-radius: 20px; border: 1px solid rgba(255,255,255,0.08); margin: 0 auto; max-width: 280px; transition: transform 0.3s ease;'>
            <h1 style='font-size: 3.5rem; margin: 0; padding-bottom: 0.5rem;'>{icon}</h1>
            <h3 style='margin: 0; color: #e6edf3; font-size: 1.3rem; font-weight: 600;'>{title}</h3>
            <p style='color: #8b949e; font-size: 1rem; margin-top: 0.5rem; font-weight: 300;'>{desc}</p>
        </div>
    """
    
    with col1:
        st.markdown(card_style.format(
            icon="✨", 
            title="Semantic Search", 
            desc="Beyond simple keywords."
        ), unsafe_allow_html=True)

    with col2:
        st.markdown(card_style.format(
            icon="🗂️", 
            title="7-D Filtering", 
            desc="Precise linguistic filters."
        ), unsafe_allow_html=True)
        
    with col3:
        st.markdown(card_style.format(
            icon="📊", 
            title="Deep Analytics", 
            desc="Visual data insights."
        ), unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)
    st.write("<br><br>", unsafe_allow_html=True)
    
    # Load dataset silently
    df = load_data()
        
    st.markdown(f"<p style='text-align: center; color: #586069; font-size: 0.85rem; margin-top: 2rem;'>System Ready • <b>{len(df)}</b> occurrences</p>", unsafe_allow_html=True)
