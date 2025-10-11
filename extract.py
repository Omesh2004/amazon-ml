import pandas as pd
import re
import numpy as np
import json
from typing import Tuple, Dict, Any

# ---------------- Custom JSON Encoder ---------------- #
class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.floating, np.bool_)):
            return obj.item()
        elif isinstance(obj, float) and np.isnan(obj):
            return None
        return super().default(obj)


# ---------------- Helper Functions ---------------- #

def infer_state(unit: str) -> str:
    """Infer physical state (solid/liquid/other) from unit."""
    if not unit:
        return "other"
    unit = unit.lower().strip()

    if any(u in unit for u in ['l', 'litre', 'liter', 'ml', 'ltr', 'fl oz', 'floz']):
        return "liquid"
    elif any(u in unit for u in ['kg', 'g', 'mg', 'lb', 'oz', 'ounce', 'pound']):
        return "solid"
    else:
        return "other"


def standardize_quantity(value: float, unit: str) -> Tuple[float, str]:
    """Standardize quantity to grams or milliliters."""
    if pd.isna(value) or not unit:
        return np.nan, ""

    state = infer_state(unit)
    unit = unit.lower().strip()

    if state == 'solid':
        conversions = {
            'kg': 1000, 'kilogram': 1000, 'kilograms': 1000,
            'g': 1, 'gram': 1, 'grams': 1,
            'mg': 0.001, 'milligram': 0.001, 'milligrams': 0.001,
            'lb': 453.592, 'pound': 453.592, 'pounds': 453.592,
            'oz': 28.3495, 'ounce': 28.3495, 'ounces': 28.3495
        }
        for u, factor in conversions.items():
            if unit.startswith(u):
                return value * factor, 'g'

    elif state == 'liquid':
        conversions = {
            'l': 1000, 'litre': 1000, 'liter': 1000, 
            'ml': 1, 'milliliter': 1, 'millilitre': 1,
            'fl oz': 29.5735, 'floz': 29.5735, 'fluid ounce': 29.5735
        }
        for u, factor in conversions.items():
            if unit.startswith(u):
                return value * factor, 'ml'

    # Default for counts
    if unit in ['count', 'pcs', 'pack', 'packs', 'ct', 'bottle', 'bottles', 'unit', 'units', 'ea', 'each']:
        return value, 'count'

    return value, unit


def extract_brand_and_object(item_name: str) -> Tuple[str, str]:
    """Extract brand name and core object type from item name.
    
    Brand: First 1-2 capitalized words at the start
    Object: Core product description (2-4 words max, stripped of extra details)
    
    Example: "NPG Dried Lotus Seeds 16 Oz, Uncooked..." -> Brand: "NPG", Object: "Dried Lotus Seeds"
    """
    if not isinstance(item_name, str) or not item_name.strip():
        return "", ""
    
    item_name = item_name.strip()
    
    # Remove common trailing phrases that add extra context
    trailing_phrases = [
        r',\s*.*$',  # Remove everything after comma
        r'\s+-\s+.*$',  # Remove everything after dash
        r'\s+for\s+.*$',  # Remove "for ..." usage descriptions
        r'\s+with\s+.*$',  # Remove "with ..." descriptions
        r'\s+in\s+.*$',  # Remove "in ..." descriptions
        r'\s+perfect\s+.*$',  # Remove "perfect ..." descriptions
        r'\|\s*.*$',  # Remove everything after pipe
    ]
    
    cleaned_name = item_name
    for pattern in trailing_phrases:
        cleaned_name = re.sub(pattern, '', cleaned_name, flags=re.IGNORECASE)
    
    # Common descriptor words that are not brand names
    non_brand_descriptors = {
        'organic', 'fresh', 'pure', 'natural', 'premium', 'extra', 'super',
        'whole', 'raw', 'free', 'homemade', 'artisan', 'authentic', 'original',
        'traditional', 'classic', 'deluxe', 'special', 'gourmet', 'imported',
        'best', 'quality', 'grade', 'dried', 'frozen', 'canned', 'instant',
        'uncooked', 'cooked', 'roasted', 'salted', 'unsalted', 'sweet', 'spicy'
    }
    
    words = cleaned_name.split()
    
    if len(words) == 0:
        return "", ""
    
    if len(words) == 1:
        return "", words[0]
    
    # Identify brand: first 1-2 capitalized words that aren't descriptors
    brand_words = []
    brand_end_idx = 0
    
    for i, word in enumerate(words[:3]):  # Check first 3 words max
        word_lower = word.lower()
        
        # Stop if we hit a descriptor or all lowercase word
        if word_lower in non_brand_descriptors or not word[0].isupper():
            brand_end_idx = i
            break
        
        # Check if word looks like a brand (capitalized, short abbreviation, or proper noun)
        if word[0].isupper():
            # All caps likely acronym brand (NPG, HP, IBM)
            if word.isupper() and len(word) <= 5:
                brand_words.append(word)
            # Title case proper noun
            elif len(word) > 1 and not word.isupper():
                brand_words.append(word)
                # Usually brand is just 1-2 words, if we have 2, stop
                if len(brand_words) >= 2:
                    brand_end_idx = i + 1
                    break
            # Single capital letter (unusual for brand)
            elif len(word) == 1:
                brand_words.append(word)
        
        brand_end_idx = i + 1
    
    # If we grabbed too many words as brand, limit to 2
    if len(brand_words) > 2:
        brand_end_idx = 2
        brand_words = brand_words[:2]
    
    # Extract object type: next 2-4 words after brand
    object_start_idx = max(brand_end_idx, len(brand_words))
    
    # Get core product words (limit to 2-4 words for concise object type)
    object_words = words[object_start_idx:object_start_idx + 4]
    
    # Remove common adjectives from start of object type to get core noun
    while object_words and object_words[0].lower() in non_brand_descriptors:
        object_words = object_words[1:]
    
    # Limit object type to maximum 4 words for conciseness
    object_words = object_words[:4]
    
    # Special case: if no brand found, first word might be brand if second word is descriptor
    if not brand_words and len(words) >= 2:
        if words[0][0].isupper() and words[1].lower() in non_brand_descriptors:
            brand_words = [words[0]]
            object_words = words[1:5]
    
    brand = ' '.join(brand_words).strip()
    object_type = ' '.join(object_words).strip()
    
    # Fallback: if no object type extracted, use 2-3 words after brand
    if not object_type and len(words) > len(brand_words):
        remaining = words[len(brand_words):]
        object_type = ' '.join(remaining[:3])
    
    # If still no brand but have object type, try extracting first capitalized word
    if not brand and object_type:
        parts = object_type.split()
        if len(parts) > 1 and parts[0][0].isupper() and parts[0].lower() not in non_brand_descriptors:
            brand = parts[0]
            object_type = ' '.join(parts[1:])
    
    return brand, object_type


def extract_single_item_details(text: str) -> Dict[str, Any]:
    """Extract item name, pack info, quantity, and unit from a catalog description (enhanced)."""
    default = {
        "item_name": "",
        "brand_name": "",
        "object_type": "",
        "quantity_value_raw": np.nan,
        "quantity_unit_raw": "",
        "packs_count": 1,
        "raw_title": "",
    }

    if not isinstance(text, str) or not text.strip():
        return default

    # Extract item name more robustly
    item_match = re.search(r'Item Name:\s*(.*?)(?:\nBullet Point|\nProduct Description|\nValue:|$)', text, re.DOTALL | re.IGNORECASE)
    item_text = item_match.group(1).strip() if item_match else text.strip()
    details = {"raw_title": item_text}

    quantity_value, unit, packs_count = np.nan, "", 1

    # --- First, check the Value and Unit fields from the CSV --- #
    value_match = re.search(r'Value:\s*([\d.]+)', text, re.IGNORECASE)
    unit_match = re.search(r'Unit:\s*([^\n]+)', text, re.IGNORECASE)
    
    if value_match and unit_match:
        try:
            quantity_value = float(value_match.group(1))
            unit = unit_match.group(1).strip()
        except:
            pass

    # --- If no structured data found, try patterns in item name --- #
    if pd.isna(quantity_value):
        qty_patterns = [
            r'(\d+(?:\.\d+)?)\s*[xX*×]\s*(\d+(?:\.\d+)?)\s*(kg|g|mg|ml|l|litre|liter|ltr|fl\s*oz|oz|lb|ounce|pound)',
            r'(\d+(?:\.\d+)?)\s*(kg|g|mg|ml|l|litre|liter|ltr|fl\s*oz|oz|lb|ounce|pound)(?:\s|$|,)',
            r'(\d+(?:\.\d+)?)\s*(count|ct|pcs|pieces|pack|packs|bottles|bars|units|cans|jars)',
            r'(\d+(?:\.\d+)?)(kg|g|mg|ml|l|oz|lb)(?:\s|$|,)',
        ]

        for pattern in qty_patterns:
            match = re.search(pattern, item_text, re.IGNORECASE)
            if match:
                try:
                    groups = match.groups()
                    if len(groups) == 3:
                        packs_count = float(groups[0])
                        quantity_value = float(groups[1])
                        unit = groups[2]
                    else:
                        quantity_value = float(groups[0])
                        unit = groups[1] if len(groups) >= 2 else ""
                    break
                except (ValueError, IndexError):
                    continue

    # --- Pack count patterns --- #
    pack_patterns = [
        r'[Pp]ack\s*(?:of\s*)?(\d+)',
        r'(\d+)\s*[xX]\s*[Pp]ack',
        r'(\d+)\s*(?:box|boxes|carton|case|cases|ct|count)',
        r'(\d+)\s*[Pp]ouches?',
        r'(\d+)\s*(?:bag|bags|jar|jars|bottle|bottles|can|cans)',
        r'case\s*of\s*(\d+)',
    ]
    
    for p in pack_patterns:
        m = re.search(p, item_text, re.IGNORECASE)
        if m:
            try:
                packs_count = int(m.group(1))
                break
            except:
                pass

    # --- Final fallback --- #
    if pd.isna(quantity_value) or not unit:
        all_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(kg|g|mg|ml|l|litre|liter|ltr|fl\s*oz|oz|lb|ounce|pound|count|ct|pack|packs)', item_text, re.IGNORECASE)
        if all_matches:
            for match in all_matches:
                if len(match) == 2 and match[1].strip():
                    try:
                        quantity_value = float(match[0])
                        unit = match[1]
                        break
                    except:
                        continue

    # --- Clean the item name --- #
    clean_name = item_text
    
    patterns_to_remove = [
        r'\d+\s*[xX*×]\s*\d*\s*(?:kg|g|mg|ml|l|litre|liter|ltr|fl\s*oz|oz|lb|ounce|pound)',
        r'\d+(?:\.\d+)?\s*(?:kg|g|mg|ml|l|litre|liter|ltr|fl\s*oz|oz|lb|ounce|pound)',
        r'\b[Pp]ack\s*(?:of\s*)?\d+\b',
        r'\b\d+\s*[xX]\s*[Pp]ack\b',
        r'\b\d+\s*(?:box|boxes|carton|case|cases|ct|count|pouches?|bags?|jars?|bottles?|cans?)\b',
        r'case\s*of\s*\d+',
    ]
    
    for pattern in patterns_to_remove:
        clean_name = re.sub(pattern, '', clean_name, flags=re.IGNORECASE)
    
    clean_name = re.sub(r'\s{2,}', ' ', clean_name)
    clean_name = clean_name.strip(' ,.-|')
    
    if not clean_name.strip():
        clean_name = re.sub(r'\s{2,}', ' ', item_text).strip()

    # --- Extract brand and object type --- #
    brand_name, object_type = extract_brand_and_object(clean_name)

    details.update({
        "item_name": clean_name.strip(),
        "brand_name": brand_name,
        "object_type": object_type,
        "quantity_value_raw": quantity_value if not pd.isna(quantity_value) else np.nan,
        "quantity_unit_raw": unit.strip() if unit else "",
        "packs_count": int(packs_count if not pd.isna(packs_count) and packs_count > 0 else 1),
    })
    return {**default, **details}


def extract_and_standardize_features(df: pd.DataFrame) -> pd.DataFrame:
    """Applies feature extraction and unit standardization."""
    df.columns = df.columns.str.strip()

    print("🔍 Extracting features from catalog content...")
    extracted = df['catalog_content'].apply(extract_single_item_details).apply(pd.Series)
    df = pd.concat([df.reset_index(drop=True), extracted.reset_index(drop=True)], axis=1)

    df['quantity_value_raw'] = pd.to_numeric(df['quantity_value_raw'], errors='coerce')
    df['packs_count'] = pd.to_numeric(df['packs_count'], errors='coerce').fillna(1).astype(int)

    print("🔄 Standardizing units...")
    standardized = df.apply(
        lambda r: standardize_quantity(r['quantity_value_raw'], r['quantity_unit_raw']),
        axis=1, result_type='expand'
    )
    standardized.columns = ['quantity_value_base', 'quantity_unit_base']
    df = pd.concat([df, standardized], axis=1)

    df['total_base_qty'] = df['quantity_value_base'] * df['packs_count']
    df['state'] = df['quantity_unit_base'].apply(infer_state)

    # Fill missing with safe defaults
    df['item_name'] = df['item_name'].fillna("").str.strip()
    df['brand_name'] = df['brand_name'].fillna("").str.strip()
    df['object_type'] = df['object_type'].fillna("").str.strip()
    df['quantity_unit_base'] = df['quantity_unit_base'].fillna("")
    df['quantity_value_base'] = df['quantity_value_base'].fillna(0)
    df['total_base_qty'] = df['total_base_qty'].fillna(0)
    
    # For items where we couldn't extract quantity, try to infer from the raw title
    mask = (df['quantity_value_base'] == 0) & (df['quantity_unit_base'] == "")
    df.loc[mask, 'quantity_unit_base'] = 'count'
    df.loc[mask, 'quantity_value_base'] = 1
    df.loc[mask, 'total_base_qty'] = df.loc[mask, 'packs_count']

    return df


# ---------------- Generate Clean CSV ---------------- #

INPUT_FILE = "./data/test/sample_test.csv"
OUTPUT_FILE = "./data/test/sample_test_cleaned.csv"

try:
    df_train = pd.read_csv(INPUT_FILE)
    print(f"✅ Loaded {len(df_train)} rows from {INPUT_FILE}")

    df_features = extract_and_standardize_features(df_train)
    
    # Show some statistics
    print(f"\n📊 Extraction Results:")
    print(f"Items with extracted names: {len(df_features[df_features['item_name'].str.len() > 0])}/{len(df_features)}")
    print(f"Items with brand names: {len(df_features[df_features['brand_name'].str.len() > 0])}/{len(df_features)}")
    print(f"Items with object types: {len(df_features[df_features['object_type'].str.len() > 0])}/{len(df_features)}")
    print(f"Items with quantity values: {len(df_features[~df_features['quantity_value_raw'].isna()])}/{len(df_features)}")
    print(f"Items with units: {len(df_features[df_features['quantity_unit_raw'].str.len() > 0])}/{len(df_features)}")
    
    df_features.to_csv(OUTPUT_FILE, index=False)

    print(f"\n✅ Clean dataset saved successfully as '{OUTPUT_FILE}'")
    print(f"Columns in cleaned CSV: {list(df_features.columns)}")
    
    # Show a few examples
    print(f"\n🔍 Sample of extracted data:")
    sample_cols = ['item_name', 'brand_name', 'object_type', 'quantity_value_raw', 'quantity_unit_raw', 'packs_count']
    print(df_features[sample_cols].head(15).to_string())

except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()