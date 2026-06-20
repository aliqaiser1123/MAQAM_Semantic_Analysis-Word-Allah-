import pandas as pd

def match_dimensions(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """
    Filters the dataset based on provided dimension filters.
    filters: dict where keys are column names and values are the values to match.
    Allows partial matching for strings.
    """
    matched_df = df.copy()
    
    for col, value in filters.items():
        if col in matched_df.columns:
            # Case-insensitive substring match
            matched_df = matched_df[matched_df[col].astype(str).str.contains(str(value), case=False, na=False)]
            
    return matched_df
