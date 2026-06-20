import pandas as pd
import streamlit as st
import os

@st.cache_data
def load_data():
    """
    Loads the MAQAM dataset from the root directory.
    Uses st.cache_data to keep it in memory for fast retrieval.
    Prefers MAQAM_FINAL_with_translation.csv for English Translation support.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Prefer the file with translations
    file_path = os.path.join(root, "dataset", "MAQAM_FINAL_with_translation.csv")
    if not os.path.exists(file_path):
        file_path = os.path.join(root, "dataset", "MAQAM_FINAL.csv")
    
    df = pd.read_csv(file_path)
    
    # Fill NaN values for text columns to prevent errors during NLP/TF-IDF operations
    text_columns = ['Retrieval_Keywords_Refined', 'Query_Expansion_Refined', 'Theme_Refined', 'Semantic_Refined']
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].fillna("")
    
    # Fill translation column
    if 'translation' in df.columns:
        df['translation'] = df['translation'].fillna("")
            
    return df

def get_dimensions():
    """
    Returns the 7 key dimensions used in the system.
    """
    return [
        "Grammatical_Refined",
        "Semantic_Refined",
        "Morphological_Refined",
        "Frequency_Band_Refined",
        "Theme_Refined",
        "Sociolinguistic_Refined",
        "Perspective_Refined"
    ]
