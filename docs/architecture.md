# System Architecture

## Data Layer
- **Source:** `dataset/MAQAM_FINAL.csv` containing dataset with multiple linguistic dimensions.
- **Loader:** `src/data_loader.py` uses `pandas` and `st.cache_data` for efficient in-memory querying.

## IR Pipeline (`src/ir_pipeline`)
1. **Stage 1 - Intent Detection (`intent_detector.py`):** Uses regex and heuristic keyword mapping to identify if a user query is targeting specific Ayahs, searching for specific dimensions (e.g., "acts as Creator"), or conducting a general meaning search.
2. **Stage 2 - Dimension Matching (`dimension_matcher.py`):** Pre-filters the DataFrame using pandas slicing for detected entities.
3. **Stage 3 - Ranking (`ranker.py`):** Generates a combined text string from features (`Retrieval_Keywords`, `Query_Expansion`, `Theme_Normalized`, `Semantic_Label`). Applies `TfidfVectorizer` and calculates `cosine_similarity` to rank top results.

## Core Engines (`src/engines`)
- **Ayah Analyzer:** Looks up occurrences by `surah_no` and `ayah_no` or verse text and extracts the 7 target dimensions.
- **Evaluator:** Synthesizes ground truth based on keyword matching to evaluate P@5, P@10, and Recall.

## Presentation Layer
- **Streamlit App:** Multi-page dashboard consisting of Home, Meaning Search, Dimension Search, Ayah Analysis, Statistics, and Evaluation.
