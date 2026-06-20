import re

def detect_intent(query: str):
    """
    Detects the intent of the user's query.
    Returns a dictionary with:
    - type: 'ayah', 'dimension', or 'meaning'
    - entities: extracted context
    """
    query_lower = query.lower()
    
    # Check for Ayah Query
    # e.g., "surah 2 ayah 5" or "2:5"
    ayah_pattern1 = re.search(r'surah\s+(\d+)\s+ayah\s+(\d+)', query_lower)
    ayah_pattern2 = re.search(r'(\d+):(\d+)', query_lower)
    
    if ayah_pattern1:
        return {
            'type': 'ayah',
            'entities': {'surah': int(ayah_pattern1.group(1)), 'ayah': int(ayah_pattern1.group(2))}
        }
    elif ayah_pattern2:
        return {
            'type': 'ayah',
            'entities': {'surah': int(ayah_pattern2.group(1)), 'ayah': int(ayah_pattern2.group(2))}
        }
    
    # Check for Dimension Query / Specific constraints
    # e.g., "acts as Creator", "described as the Merciful"
    dimension_entities = {}
    is_dimension = False
    
    if "creator" in query_lower:
        dimension_entities['Theme_Refined'] = 'Creation'
        is_dimension = True
    if "merciful" in query_lower or "mercy" in query_lower:
        dimension_entities['Theme_Refined'] = 'Mercy'
        # Can also set Semantic_Label
    
    if "acts as" in query_lower or "action" in query_lower:
        dimension_entities['Grammatical_Refined'] = 'Nominative' # often subject
        is_dimension = True
        
    if "described as" in query_lower or "attribute" in query_lower:
        dimension_entities['Semantic_Refined'] = 'Divine Attributes'
        is_dimension = True
        
    if "speaks directly" in query_lower or "voice" in query_lower:
        dimension_entities['Perspective_Refined'] = 'First Person'
        is_dimension = True

    if is_dimension:
        return {
            'type': 'dimension',
            'entities': dimension_entities,
            'original_query': query
        }
        
    # Default is Meaning Query
    return {
        'type': 'meaning',
        'entities': {'keyword': query}
    }
