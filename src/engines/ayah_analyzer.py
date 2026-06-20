import pandas as pd

def analyze_ayah(df: pd.DataFrame, surah: int = None, ayah: int = None, text: str = None) -> pd.DataFrame:
    """
    Extracts the 7-dimensional analysis for occurrences of Allah in a specific Ayah.
    Input can be surah + ayah number, or a substring of the verse text.
    """
    if surah and ayah:
        # Match by surah and ayah
        result = df[(df['surah_no'] == surah) & (df['ayah_no'] == ayah)]
    elif text:
        # Match by text
        result = df[df['Verse'].str.contains(text, case=False, na=False)]
    else:
        return pd.DataFrame()
        
    return result
