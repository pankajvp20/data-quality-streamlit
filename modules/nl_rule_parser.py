"""
Natural Language Rule Parser Module

Accepts human-written data quality rules in plain English and uses
Gemini to convert them into structured rule objects that the rule
engine can execute.
"""
import json
import re
import pandas as pd
from configs.gemini_config import get_gemini_model, generate_with_retry
from modules.rule_engine import NAMED_PATTERNS


# ---------------------------------------------------------------------------
# Available format types (for context in the prompt)
# ---------------------------------------------------------------------------
_SUPPORTED_FORMATS = ", ".join(sorted(NAMED_PATTERNS.keys()))


def parse_natural_language_rules(
    nl_text: str,
    df: pd.DataFrame,
) -> dict:
    """
    Convert natural-language rule descriptions into structured rules
    that the rule engine can execute.

    Args:
        nl_text:  One or more rules written in plain English
                  (separated by newlines or semicolons).
        df:       The target DataFrame (needed for column-name context).

    Returns:
        dict with keys:
            "rules"  – list of structured rule dicts
            "errors" – list of strings for any rules that could not be parsed
    """
    model = get_gemini_model()

    columns_info = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        sample_vals = df[col].dropna().head(3).tolist()
        columns_info.append(f"  - {col} (dtype: {dtype}, samples: {sample_vals})")
    columns_block = "\n".join(columns_info)

    prompt = f"""You are a data quality rule parser. Your job is to convert
human-written data quality rules into machine-readable JSON rules.

=== TARGET DATASET COLUMNS ===
{columns_block}

=== USER-WRITTEN RULES ===
{nl_text}

=== AVAILABLE RULE TYPES ===
1. "unique"       – column values must be unique.
2. "not_null"     – column must not contain null / empty values.
3. "range"        – numeric column within bounds.
                    Extra: "min", "max"
4. "regex"        – values must match a regex pattern.
                    Extra: "pattern"
5. "format"       – domain-specific format check.
                    Extra: "format_type" (one of: {_SUPPORTED_FORMATS})
6. "categorical"  – values must belong to an allowed set.
                    Extra: "allowed_values" (list of strings)
7. "date"         – values must be valid dates.
                    Extra: "format" (strftime, e.g. "%Y-%m-%d")
8. "length"       – string length within bounds.
                    Extra: "min_length", "max_length"

=== INSTRUCTIONS ===
For each user-written rule:
1. Identify which column(s) it applies to. Match column names
   case-insensitively from the list above.
2. Map it to the most appropriate rule type.
3. Extract any parameters (min, max, allowed values, pattern, etc.).
4. If the rule mentions a well-known format (email, PAN, Aadhaar,
   GSTIN, IFSC, phone, credit card, etc.), use rule type "format"
   with the correct "format_type".
5. If you cannot map a rule, include it in the "errors" list with
   a clear explanation.

=== RESPONSE FORMAT ===
Return ONLY valid JSON (no markdown, no code blocks):
{{
  "rules": [
    {{
      "column": "exact_column_name_from_dataset",
      "rule": "rule_type",
      "description": "Human-readable description",
      "severity": "high|medium|low",
      ...extra params...
    }}
  ],
  "errors": [
    "Could not parse: '<original text>' — reason: ..."
  ]
}}

IMPORTANT:
- Column names in the output MUST exactly match one of the dataset columns.
- Return ONLY valid JSON.
"""

    try:
        response = generate_with_retry(model, prompt)
        response_text = _clean_json(response.text.strip())
        result = json.loads(response_text)

        rules = result.get("rules", [])
        errors = result.get("errors", [])

        validated = _validate_parsed_rules(rules, df)
        return {"rules": validated, "errors": errors}

    except json.JSONDecodeError:
        return {
            "rules": [],
            "errors": ["Failed to parse AI response as JSON. Please try rephrasing your rules."],
        }
    except Exception as e:
        return {
            "rules": [],
            "errors": [f"Error: {str(e)}"],
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_json(text: str) -> str:
    text = re.sub(r'^```json\s*', '', text)
    text = re.sub(r'^```\s*', '', text)
    text = re.sub(r'\s*```$', '', text)
    return text.strip()


def _validate_parsed_rules(rules: list, df: pd.DataFrame) -> list:
    """Sanitise and validate parsed rules against the actual DataFrame."""
    valid_types = {
        "unique", "not_null", "range", "regex", "format",
        "categorical", "date", "length", "cross_field", "custom",
    }
    valid_severities = {"high", "medium", "low"}
    validated = []

    for rule in rules:
        col = rule.get("column", "")

        # Case-insensitive column matching
        col_match = _resolve_column(col, df)
        if col_match is None:
            continue
        rule["column"] = col_match

        if rule.get("rule") not in valid_types:
            rule["rule"] = "custom"

        if rule.get("severity") not in valid_severities:
            rule["severity"] = "medium"

        if not rule.get("description"):
            rule["description"] = f"{rule['rule']} check on {rule['column']}"

        if rule.get("format_type"):
            rule["format_type"] = rule["format_type"].lower()

        validated.append(rule)

    return validated


def _resolve_column(name: str, df: pd.DataFrame) -> str | None:
    """
    Resolve a column name case-insensitively.
    Returns the exact column name from the DataFrame, or None.
    """
    if name in df.columns:
        return name

    lower_map = {c.lower(): c for c in df.columns}
    return lower_map.get(name.lower())
