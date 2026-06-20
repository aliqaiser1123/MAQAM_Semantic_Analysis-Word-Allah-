import streamlit as st
from streamlit_option_menu import option_menu
import os

# Set page config globally
st.set_page_config(
    page_title="MAQAM | Meaning Retrieval System",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Load CSS
def local_css(file_name):
    if os.path.exists(file_name):
        with open(file_name) as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

local_css("assets/style.css")

# Import UI components
from src.ui.home import render_home
from src.ui.meaning_search import render_meaning_search
from src.ui.dimension_search import render_dimension_search
from src.ui.ayah_analysis import render_ayah_analysis
from src.ui.statistics import render_statistics
from src.ui.evaluation import render_evaluation

# Create the top navigation bar
selected = option_menu(
    menu_title=None,
    options=["Home", "Meaning Search", "Dimension Search", "Ayah Analysis", "Statistics", "Evaluation"],
    icons=["house", "search", "funnel", "book", "bar-chart", "check-circle"],
    menu_icon="cast",
    default_index=0,
    orientation="horizontal",
    styles={
        "container": {"padding": "0!important", "background-color": "rgba(0, 0, 0, 0.03)", "border-radius": "10px", "border": "1px solid rgba(0, 0, 0, 0.05)"},
        "icon": {"color": "#0078FF", "font-size": "18px"},
        "nav-link": {"font-size": "15px", "text-align": "center", "margin":"0px", "--hover-color": "rgba(0, 0, 0, 0.05)", "color": "#1a1a1a", "font-weight": "600"},
        "nav-link-selected": {"background-color": "#0078FF", "color": "white", "box-shadow": "0 4px 15px rgba(0, 120, 255, 0.2)"},
    }
)

# Router
if selected == "Home":
    render_home()
elif selected == "Meaning Search":
    render_meaning_search()
elif selected == "Dimension Search":
    render_dimension_search()
elif selected == "Ayah Analysis":
    render_ayah_analysis()
elif selected == "Statistics":
    render_statistics()
elif selected == "Evaluation":
    render_evaluation()
