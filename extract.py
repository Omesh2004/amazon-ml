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

    return value, unit  # Return original if no conversion found


def extract_single_item_details(text: str) -> Dict[str, Any]:
    """Extract item name, pack info, quantity, and unit from a catalog description (enhanced)."""
    default = {
        "item_name": "",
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
            # If we found value/unit from the structured data, use that as primary
        except:
            pass

    # --- If no structured data found, try patterns in item name --- #
    if pd.isna(quantity_value):
        # More comprehensive quantity patterns
        qty_patterns = [
            # Pattern for "2 x 500g" or "3x100ml"
            r'(\d+(?:\.\d+)?)\s*[xX*×]\s*(\d+(?:\.\d+)?)\s*(kg|g|mg|ml|l|litre|liter|ltr|fl\s*oz|oz|lb|ounce|pound)',
            # Pattern for "500g" or "12 oz"
            r'(\d+(?:\.\d+)?)\s*(kg|g|mg|ml|l|litre|liter|ltr|fl\s*oz|oz|lb|ounce|pound)(?:\s|$|,)',
            # Pattern for counts "16 count" or "12 ct"
            r'(\d+(?:\.\d+)?)\s*(count|ct|pcs|pieces|pack|packs|bottles|bars|units|cans|jars)',
            # Pattern for measurements without space "500g" "12oz"
            r'(\d+(?:\.\d+)?)(kg|g|mg|ml|l|oz|lb)(?:\s|$|,)',
        ]

        for pattern in qty_patterns:
            match = re.search(pattern, item_text, re.IGNORECASE)
            if match:
                try:
                    groups = match.groups()
                    if len(groups) == 3:  # 2x500g pattern
                        packs_count = float(groups[0])
                        quantity_value = float(groups[1])
                        unit = groups[2]
                    else:  # 500g pattern
                        quantity_value = float(groups[0])
                        unit = groups[1] if len(groups) >= 2 else ""
                    break
                except (ValueError, IndexError):
                    continue

    # --- Pack count patterns (expanded) --- #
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

    # --- Final fallback: extract any number+unit combination --- #
    if pd.isna(quantity_value) or not unit:
        all_matches = re.findall(r'(\d+(?:\.\d+)?)\s*(kg|g|mg|ml|l|litre|liter|ltr|fl\s*oz|oz|lb|ounce|pound|count|ct|pack|packs)', item_text, re.IGNORECASE)
        if all_matches:
            # Use the first match that has both number and unit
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
    
    # Remove quantity patterns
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
    
    # Clean up extra spaces and punctuation
    clean_name = re.sub(r'\s{2,}', ' ', clean_name)
    clean_name = clean_name.strip(' ,.-|')
    
    # If clean name is empty after processing, use original but clean it up
    if not clean_name.strip():
        clean_name = re.sub(r'\s{2,}', ' ', item_text).strip()

    details.update({
        "item_name": clean_name.strip(),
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

INPUT_FILE = "sample_test.csv"
OUTPUT_FILE = "sample_test_cleaned.csv"

try:
    df_train = pd.read_csv(INPUT_FILE)
    print(f" Loaded {len(df_train)} rows from {INPUT_FILE}")

    df_features = extract_and_standardize_features(df_train)
    
    # Show some statistics
    print(f"\n Extraction Results:")
    print(f"Items with extracted names: {len(df_features[df_features['item_name'].str.len() > 0])}/{len(df_features)}")
    print(f"Items with quantity values: {len(df_features[~df_features['quantity_value_raw'].isna()])}/{len(df_features)}")
    print(f"Items with units: {len(df_features[df_features['quantity_unit_raw'].str.len() > 0])}/{len(df_features)}")
    
    df_features.to_csv(OUTPUT_FILE, index=False)

    print(f"\n Clean dataset saved successfully as '{OUTPUT_FILE}'")
    print(f"Columns in cleaned CSV: {list(df_features.columns)}")
    
    # Show a few examples
    print(f"\n Sample of extracted data:")
    sample_cols = ['item_name', 'quantity_value_raw', 'quantity_unit_raw', 'packs_count', 'quantity_value_base', 'quantity_unit_base']
    print(df_features[sample_cols].head(10).to_string())

except Exception as e:
    print(f" Error: {e}")
    import traceback
    traceback.print_exc()