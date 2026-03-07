"""
AI Rule Generator Module

Uses Gemini to automatically generate data quality rules based on
dataset analysis. Aware of all supported rule types including
domain-specific format validators (PAN, Aadhaar, GSTIN, IFSC, etc.).
"""
import json
import re
import pandas as pd
from configs.gemini_config import get_gemini_model, generate_with_retry
from modules.rule_engine import NAMED_PATTERNS


# ---------------------------------------------------------------------------
# Format names grouped by category (for the prompt)
# ---------------------------------------------------------------------------
_FORMAT_CATALOG = """
COMMUNICATION:
  email, phone, phone_in (Indian mobile), phone_us

INDIA-SPECIFIC IDENTIFIERS:
  pan, aadhaar, gstin, ifsc, pin_code, voter_id,
  driving_license_in, passport_in, upi_id

INTERNATIONAL IDENTIFIERS:
  ssn (US), zip_us, postcode_uk, postal_code (generic), passport (generic)

FINANCIAL:
  credit_card, iban, swift, currency_amount

NETWORK / TECH:
  url, ipv4, ipv6, mac_address, uuid, domain

GENERAL:
  alpha, alphanumeric, numeric_string, percentage, hex_color
"""


def generate_rules(
    df: pd.DataFrame,
    sample: pd.DataFrame,
    column_metadata: dict,
) -> list:
    """
    Use Gemini AI to generate data quality rules for the dataset.

    Args:
        df: Full DataFrame (for schema info)
        sample: Sample DataFrame to send to Gemini
        column_metadata: Column metadata dict

    Returns:
        tuple[list, str]: (validated rules, dataset summary)
    """
    model = get_gemini_model()

    # Build column info block
    columns_info = []
    for col, meta in column_metadata.items():
        columns_info.append(
            f"  - {col}: dtype={meta['dtype']}, "
            f"nulls={meta['null_count']} ({meta['null_percentage']}%), "
            f"unique={meta['unique_count']}, "
            f"samples={meta['sample_values'][:3]}"
        )
    columns_str = "\n".join(columns_info)

    sample_str = sample.head(20).to_csv(index=False)

    prompt = f"""You are a senior data quality engineer. Analyze this dataset and generate comprehensive validation rules.

=== DATASET METADATA ===
Total Rows: {len(df)}
Total Columns: {len(df.columns)}

=== COLUMN INFORMATION ===
{columns_str}

=== SAMPLE DATA (first 20 rows) ===
{sample_str}

=== INSTRUCTIONS ===
Generate thorough data quality rules for EACH column. Pay special attention to:
1. Column name semantics — infer the real-world meaning.
2. Data type correctness and observed value patterns.
3. Domain-specific format validation (see format catalog below).
4. Value ranges, uniqueness, and null expectations.
5. Referential and business-logic constraints you can infer.

=== AVAILABLE RULE TYPES ===

"unique"       – Values must be unique (IDs, keys).
"not_null"     – Column must not contain nulls.
"range"        – Numeric values within [min, max].
                 Extra params: "min", "max"
"regex"        – Values must match a custom regex pattern.
                 Extra params: "pattern"
"format"       – Domain-specific format check with optional checksum.
                 Extra params: "format_type" (one of the names below)
"categorical"  – Values must be in an allowed set.
                 Extra params: "allowed_values"
"date"         – Values must be parsable dates.
                 Extra params: "format" (e.g. "%Y-%m-%d")
"length"       – String length within bounds.
                 Extra params: "min_length", "max_length"
"cross_field"  – Relationship between columns (placeholder).
                 Extra params: "related_column", "condition"

=== FORMAT TYPE CATALOG (for "format" rule) ===
{_FORMAT_CATALOG}

=== RESPONSE FORMAT ===
Return a JSON object with this EXACT structure:
{{
  "rules": [
    {{
      "column": "column_name",
      "rule": "rule_type",
      "description": "Clear description of what the rule checks",
      "severity": "high|medium|low",
      ...additional parameters based on rule type...
    }}
  ],
  "dataset_summary": "Brief summary of the dataset contents and purpose"
}}

=== KEY GUIDELINES ===
- Use "format" with the appropriate "format_type" for columns that look
  like email, PAN, Aadhaar, GSTIN, IFSC, phone numbers, postal codes,
  credit cards, URLs, IP addresses, UPI IDs, etc.
- For email columns, prefer {{"rule":"format","format_type":"email"}} over
  a raw regex rule.
- For Indian PAN, use {{"rule":"format","format_type":"pan"}}.
- For Aadhaar, use {{"rule":"format","format_type":"aadhaar"}}.
- Generate MULTIPLE rules per column when appropriate (e.g. not_null AND format).
- Set severity to "high" for identity columns, financial data, and
  critical business fields.
- Return ONLY valid JSON — no markdown, no code blocks.
"""

    try:
        response = generate_with_retry(model, prompt)
        response_text = response.text.strip()

        response_text = _clean_json_response(response_text)

        result = json.loads(response_text)
        rules = result.get("rules", [])
        dataset_summary = result.get("dataset_summary", "")

        validated_rules = _validate_rules(rules, df)

        return validated_rules, dataset_summary

    except json.JSONDecodeError:
        return (
            _generate_fallback_rules(df, column_metadata),
            "Could not parse AI response. Using fallback rules.",
        )

    except Exception as e:
        return (
            _generate_fallback_rules(df, column_metadata),
            f"AI analysis error: {str(e)}. Using fallback rules.",
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_json_response(text: str) -> str:
    """Strip markdown code-block wrappers from Gemini output."""
    text = re.sub(r'^```json\s*', '', text)
    text = re.sub(r'^```\s*', '', text)
    text = re.sub(r'\s*```$', '', text)
    return text.strip()


def _validate_rules(rules: list, df: pd.DataFrame) -> list:
    """Validate and sanitise generated rules."""
    valid_rule_types = {
        "unique", "not_null", "range", "regex", "format",
        "categorical", "date", "length", "cross_field", "custom",
    }
    valid_severities = {"high", "medium", "low"}
    validated = []

    for rule in rules:
        if rule.get("column") not in df.columns:
            continue

        if rule.get("rule") not in valid_rule_types:
            rule["rule"] = "custom"

        if rule.get("severity") not in valid_severities:
            rule["severity"] = "medium"

        if not rule.get("description"):
            rule["description"] = f"{rule['rule']} check on {rule['column']}"

        # Normalise format_type to lowercase
        if rule.get("format_type"):
            rule["format_type"] = rule["format_type"].lower()

        validated.append(rule)

    return validated


# ---------------------------------------------------------------------------
# Column-name heuristic patterns for fallback detection
# ---------------------------------------------------------------------------
_COLUMN_FORMAT_HINTS = {
    "email":    ["email", "e_mail", "email_address", "emailid", "mail"],
    "phone":    ["phone", "mobile", "cell", "telephone", "contact_number", "tel"],
    "phone_in": ["mobile_in", "indian_mobile"],
    "pan":      ["pan", "pan_number", "pan_no", "pancard"],
    "aadhaar":  ["aadhaar", "aadhar", "aadhaar_number", "uid", "aadhar_no"],
    "gstin":    ["gstin", "gst_number", "gst_no", "gst"],
    "ifsc":     ["ifsc", "ifsc_code"],
    "pin_code": ["pin_code", "pincode", "zip", "postal_code", "zip_code", "postcode"],
    "url":      ["url", "website", "link", "homepage", "web_url"],
    "ipv4":     ["ip", "ip_address", "ipv4"],
    "uuid":     ["uuid", "guid", "request_id", "trace_id"],
    "credit_card": ["credit_card", "card_number", "cc_number"],
    "ssn":      ["ssn", "social_security"],
    "iban":     ["iban"],
    "passport": ["passport", "passport_number", "passport_no"],
    "upi_id":   ["upi", "upi_id", "vpa"],
}


def _generate_fallback_rules(df: pd.DataFrame, column_metadata: dict) -> list:
    """Generate rules heuristically when AI generation fails."""
    rules = []

    for col, meta in column_metadata.items():
        col_lower = col.lower().strip()

        # --- Not-null for columns with low null rate ---
        if meta["null_percentage"] < 5:
            rules.append({
                "column": col,
                "rule": "not_null",
                "description": f"{col} should not contain null values",
                "severity": "medium",
            })

        # --- Unique for ID-like columns ---
        if meta["unique_count"] == len(df) and any(
            kw in col_lower for kw in ("id", "key", "code", "uuid")
        ):
            rules.append({
                "column": col,
                "rule": "unique",
                "description": f"{col} should contain unique values",
                "severity": "high",
            })

        # --- Range for numeric columns ---
        if meta["dtype"] in ("int64", "float64"):
            numeric_col = df[col].dropna()
            if len(numeric_col) > 0:
                rules.append({
                    "column": col,
                    "rule": "range",
                    "description": f"{col} values should be within the observed range",
                    "severity": "medium",
                    "min": float(numeric_col.min()),
                    "max": float(numeric_col.max()),
                })

        # --- Format detection via column name heuristics ---
        for fmt, keywords in _COLUMN_FORMAT_HINTS.items():
            if col_lower in keywords or any(kw in col_lower for kw in keywords):
                rules.append({
                    "column": col,
                    "rule": "format",
                    "format_type": fmt,
                    "description": f"{col} must be a valid {NAMED_PATTERNS[fmt]['label']}",
                    "severity": "high",
                })
                break  # one format rule per column

    return rules
