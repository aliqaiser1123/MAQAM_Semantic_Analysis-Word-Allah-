import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def rank_results(query: str, df: pd.DataFrame, top_k: int = 10) -> pd.DataFrame:
    """
    Ranks the dataframe rows against the query using TF-IDF and Cosine Similarity.
    Combines text fields to create the document corpus.
    """
    if df.empty:
        return df

    # Create a combined text column for TF-IDF
    # We use Retrieval_Keywords, Query_Expansion, Theme_Normalized, and Semantic_Label
    
    def combine_text(row):
        cols = ['Retrieval_Keywords', 'Query_Expansion', 'Theme_Normalized', 'Semantic_Label']
        text = []
        for c in cols:
            if c in row and pd.notna(row[c]):
                text.append(str(row[c]))
        return " ".join(text)

    documents = df.apply(combine_text, axis=1).tolist()
    
    # If all documents are empty strings
    if not any(documents):
        return df.head(top_k)

    # Initialize TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(stop_words='english')
    
    # Fit and transform the documents
    try:
        tfidf_matrix = vectorizer.fit_transform(documents)
    except ValueError:
        # Happens if vocab is empty
        return df.head(top_k)
        
    # Transform the query
    query_vec = vectorizer.transform([query])
    
    # Compute cosine similarity
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
    
    # Add scores to dataframe
    df_scored = df.copy()
    df_scored['Score'] = similarities
    
    # Sort by Score descending
    df_ranked = df_scored.sort_values(by='Score', ascending=False)
    
    # Drop rows with 0 similarity if it's a pure meaning search
    df_ranked = df_ranked[df_ranked['Score'] > 0]
    
    return df_ranked.head(top_k)
