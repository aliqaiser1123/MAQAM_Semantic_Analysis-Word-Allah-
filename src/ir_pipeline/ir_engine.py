"""
MAQAM IR Engine — Core Information Retrieval Pipeline

This module implements a complete academic IR pipeline:
  Document Collection → Preprocessing → TF-IDF Vectorization →
  Query Vectorization → Cosine Similarity → Top-K Ranked Retrieval

The English Translation column is used as the primary document corpus.
"""

import re
import string
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# NLTK STOPWORDS — loaded once at module level
# ---------------------------------------------------------------------------
try:
    from nltk.corpus import stopwords
    _STOPWORDS = set(stopwords.words("english"))
except Exception:
    # Fallback minimal stopword list if NLTK data is missing
    _STOPWORDS = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
        "your", "yours", "yourself", "yourselves", "he", "him", "his",
        "himself", "she", "her", "hers", "herself", "it", "its", "itself",
        "they", "them", "their", "theirs", "themselves", "what", "which",
        "who", "whom", "this", "that", "these", "those", "am", "is", "are",
        "was", "were", "be", "been", "being", "have", "has", "had", "having",
        "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
        "or", "because", "as", "until", "while", "of", "at", "by", "for",
        "with", "about", "against", "between", "through", "during", "before",
        "after", "above", "below", "to", "from", "up", "down", "in", "out",
        "on", "off", "over", "under", "again", "further", "then", "once",
        "here", "there", "when", "where", "why", "how", "all", "both",
        "each", "few", "more", "most", "other", "some", "such", "no", "nor",
        "not", "only", "own", "same", "so", "than", "too", "very", "s", "t",
        "can", "will", "just", "don", "should", "now",
    }

# ---------------------------------------------------------------------------
# STEMMER / LEMMATIZER — lazy-loaded
# ---------------------------------------------------------------------------
_stemmer = None
_lemmatizer = None

def _get_stemmer():
    global _stemmer
    if _stemmer is None:
        from nltk.stem import PorterStemmer
        _stemmer = PorterStemmer()
    return _stemmer

def _get_lemmatizer():
    global _lemmatizer
    if _lemmatizer is None:
        from nltk.stem import WordNetLemmatizer
        _lemmatizer = WordNetLemmatizer()
    return _lemmatizer


# ═══════════════════════════════════════════════════════════════════════════
# PREPROCESSING PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def preprocess_text(text: str, *, use_stemming: bool = False, use_lemmatization: bool = False) -> str:
    """Apply the full preprocessing pipeline to a single text string.

    Steps
    -----
    1. Lowercasing
    2. Punctuation removal
    3. Tokenization (whitespace split)
    4. Stopword removal (NLTK English)
    5. Optional stemming  (Porter)
    6. Optional lemmatization (WordNet)

    Returns the cleaned, space-joined token string.
    """
    if not text or not isinstance(text, str):
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Punctuation removal
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 3. Tokenization
    tokens = text.split()

    # 4. Stopword removal
    tokens = [t for t in tokens if t not in _STOPWORDS]

    # 5. Optional stemming
    if use_stemming:
        stemmer = _get_stemmer()
        tokens = [stemmer.stem(t) for t in tokens]

    # 6. Optional lemmatization
    if use_lemmatization:
        lem = _get_lemmatizer()
        tokens = [lem.lemmatize(t) for t in tokens]

    return " ".join(tokens)


# ═══════════════════════════════════════════════════════════════════════════
# IR ENGINE CLASS
# ═══════════════════════════════════════════════════════════════════════════

class IREngine:
    """Complete TF-IDF Vector-Space IR engine.

    Parameters
    ----------
    df : pd.DataFrame
        The MAQAM dataset (must contain a ``translation`` column).
    use_stemming : bool
        Apply Porter stemming during preprocessing.
    use_lemmatization : bool
        Apply WordNet lemmatization during preprocessing.
    """

    def __init__(self, df: pd.DataFrame, *, use_stemming: bool = False, use_lemmatization: bool = False):
        self.df = df.copy()
        self.use_stemming = use_stemming
        self.use_lemmatization = use_lemmatization

        # --- Preprocessing ---
        self.df["processed_translation"] = self.df["translation"].apply(
            lambda t: preprocess_text(t, use_stemming=use_stemming, use_lemmatization=use_lemmatization)
        )

        self.documents = self.df["processed_translation"].tolist()

        # --- TF-IDF Vectorization ---
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=30_000,
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.documents)
        self.feature_names = self.vectorizer.get_feature_names_out()

    # ------------------------------------------------------------------ #
    # VOCABULARY / MATRIX STATISTICS
    # ------------------------------------------------------------------ #

    def vocab_size(self) -> int:
        return len(self.feature_names)

    def num_documents(self) -> int:
        return self.tfidf_matrix.shape[0]

    def num_terms(self) -> int:
        return self.tfidf_matrix.shape[1]

    def top_idf_terms(self, n: int = 20) -> pd.DataFrame:
        """Return the terms with the highest IDF weights."""
        idf = self.vectorizer.idf_
        top_idx = np.argsort(idf)[-n:][::-1]
        return pd.DataFrame({
            "Term": self.feature_names[top_idx],
            "IDF Weight": np.round(idf[top_idx], 4),
        })

    def most_frequent_terms(self, n: int = 20) -> pd.DataFrame:
        """Return the most frequent terms across the corpus (by document-frequency)."""
        freq = np.asarray(self.tfidf_matrix.astype(bool).sum(axis=0)).flatten()
        top_idx = np.argsort(freq)[-n:][::-1]
        return pd.DataFrame({
            "Term": self.feature_names[top_idx],
            "Document Frequency": freq[top_idx].astype(int),
        })

    def sample_doc_vector(self, doc_idx: int = 0, top_n: int = 15) -> pd.DataFrame:
        """Return the top TF-IDF terms for a specific document."""
        vec = self.tfidf_matrix[doc_idx].toarray().flatten()
        top_idx = np.argsort(vec)[-top_n:][::-1]
        return pd.DataFrame({
            "Term": self.feature_names[top_idx],
            "TF-IDF Weight": np.round(vec[top_idx], 4),
        })

    # ------------------------------------------------------------------ #
    # QUERY & RETRIEVAL
    # ------------------------------------------------------------------ #

    def search(self, query: str, top_k: int = 10):
        """Retrieve the Top-K documents ranked by cosine similarity.

        Returns
        -------
        results : pd.DataFrame
            Slice of self.df with extra columns ``similarity_score`` and ``rank``.
        query_vec : sparse matrix
            The transformed query vector (useful for explainability).
        all_scores : np.ndarray
            Full similarity score array for every document (useful for distribution plots).
        """
        # Apply identical preprocessing to the query
        processed_query = preprocess_text(
            query,
            use_stemming=self.use_stemming,
            use_lemmatization=self.use_lemmatization,
        )

        query_vec = self.vectorizer.transform([processed_query])
        scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # Rank descending
        top_indices = np.argsort(-scores)[:top_k]

        results = self.df.iloc[top_indices].copy()
        results["similarity_score"] = scores[top_indices]
        results["rank"] = list(range(1, len(top_indices) + 1))

        return results, query_vec, scores

    def explain_match(self, query_vec, doc_idx: int, top_n: int = 10) -> pd.DataFrame:
        """Show which terms contributed most to the similarity between
        the query vector and a specific document.

        For each term present in *both* query and document, the contribution
        is ``q_weight × d_weight``.
        """
        q = query_vec.toarray().flatten()
        d = self.tfidf_matrix[doc_idx].toarray().flatten()
        contribution = q * d
        top_idx = np.argsort(contribution)[-top_n:][::-1]
        rows = []
        for i in top_idx:
            if contribution[i] > 0:
                rows.append({
                    "Term": self.feature_names[i],
                    "Query TF-IDF": round(float(q[i]), 4),
                    "Doc TF-IDF": round(float(d[i]), 4),
                    "Contribution": round(float(contribution[i]), 6),
                })
        return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Term", "Query TF-IDF", "Doc TF-IDF", "Contribution"])
