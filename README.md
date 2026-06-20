# MAQAM: Meaning Retrieval System for the Word Allah in the Quran

MAQAM is a production-quality Information Retrieval project designed to retrieve occurrences of "Allah" based on meaning, context, themes, and linguistic dimensions rather than simple keyword matching.

## Core Features
1. **Meaning Search:** Ranked retrieval using TF-IDF and Cosine Similarity.
2. **Natural Language Search:** Intent detection mapping queries to dimensions.
3. **Dimension Search:** Filtering by 7 key dimensions (Grammatical Case, Semantic Label, Morphological Form, etc.).
4. **Ayah Analysis:** 7-dimensional extraction for specific verses.
5. **Statistics Dashboard:** Visualizations of dimensional distribution.

## Tech Stack
- Python
- Streamlit
- Pandas (In-memory execution)
- Scikit-Learn
- Plotly

## Running the Application
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
