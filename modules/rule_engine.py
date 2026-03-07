"""
Rule Engine Module

Validates data against AI-generated rules. Includes comprehensive
domain-specific validators for common data formats such as email,
PAN, Aadhaar, GSTIN, IFSC, PIN codes, phone numbers, credit cards, etc.
"""
import re
import pandas as pd
import numpy as np
from datetime import datetime


# ---------------------------------------------------------------------------
# Named regex patterns registry
# ---------------------------------------------------------------------------
NAMED_PATTERNS = {
    # --- Communication ---
    "email": {
        "pattern": r'^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$',
        "label": "Email address",
    },
    "phone": {
        "pattern": r'^[\+]?[(]?[0-9]{1,4}[)]?[\-\s\./0-9]{6,15}$',
        "label": "Phone number",
    },
    "phone_in": {
        "pattern": r'^(\+91[\-\s]?)?[6-9]\d{9}$',
        "label": "Indian mobile number",
    },
    "phone_us": {
        "pattern": r'^(\+1[\-\s]?)?(\(?\d{3}\)?[\-\s]?)?\d{3}[\-\s]?\d{4}$',
        "label": "US phone number",
    },

    # --- India-specific identifiers ---
    "pan": {
        "pattern": r'^[A-Z]{5}[0-9]{4}[A-Z]$',
        "label": "Indian PAN",
    },
    "aadhaar": {
        "pattern": r'^[2-9]\d{3}\s?\d{4}\s?\d{4}$',
        "label": "Indian Aadhaar number",
    },
    "gstin": {
        "pattern": r'^\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d]$',
        "label": "Indian GSTIN",
    },
    "ifsc": {
        "pattern": r'^[A-Z]{4}0[A-Z0-9]{6}$',
        "label": "Indian IFSC code",
    },
    "pin_code": {
        "pattern": r'^[1-9]\d{5}$',
        "label": "Indian PIN code",
    },
    "voter_id": {
        "pattern": r'^[A-Z]{3}\d{7}$',
        "label": "Indian Voter ID (EPIC)",
    },
    "driving_license_in": {
        "pattern": r'^[A-Z]{2}\d{2}\s?\d{4}\s?\d{7}$',
        "label": "Indian driving licence",
    },
    "passport_in": {
        "pattern": r'^[A-Z]\d{7}$',
        "label": "Indian passport number",
    },
    "upi_id": {
        "pattern": r'^[\w.\-]+@[\w]+$',
        "label": "UPI ID",
    },

    # --- International identifiers ---
    "ssn": {
        "pattern": r'^\d{3}-\d{2}-\d{4}$',
        "label": "US Social Security Number",
    },
    "zip_us": {
        "pattern": r'^\d{5}(-\d{4})?$',
        "label": "US ZIP code",
    },
    "postcode_uk": {
        "pattern": r'^[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}$',
        "label": "UK postcode",
    },
    "postal_code": {
        "pattern": r'^\d{4,10}$',
        "label": "Generic postal code",
    },
    "passport": {
        "pattern": r'^[A-Z0-9]{6,9}$',
        "label": "Passport number (generic)",
    },

    # --- Financial ---
    "credit_card": {
        "pattern": r'^(?:4\d{12}(?:\d{3})?|5[1-5]\d{14}|3[47]\d{13}|6(?:011|5\d{2})\d{12})$',
        "label": "Credit card number",
    },
    "iban": {
        "pattern": r'^[A-Z]{2}\d{2}[A-Z0-9]{11,30}$',
        "label": "IBAN",
    },
    "swift": {
        "pattern": r'^[A-Z]{6}[A-Z0-9]{2}([A-Z0-9]{3})?$',
        "label": "SWIFT/BIC code",
    },
    "currency_amount": {
        "pattern": r'^-?\d{1,3}(,\d{3})*(\.\d{1,4})?$',
        "label": "Currency amount",
    },

    # --- Network / Tech ---
    "url": {
        "pattern": r'^https?://[^\s/$.?#].[^\s]*$',
        "label": "URL",
    },
    "ipv4": {
        "pattern": r'^((25[0-5]|2[0-4]\d|[01]?\d?\d)\.){3}(25[0-5]|2[0-4]\d|[01]?\d?\d)$',
        "label": "IPv4 address",
    },
    "ipv6": {
        "pattern": r'^([0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}$',
        "label": "IPv6 address",
    },
    "mac_address": {
        "pattern": r'^([0-9A-Fa-f]{2}[:\-]){5}[0-9A-Fa-f]{2}$',
        "label": "MAC address",
    },
    "uuid": {
        "pattern": r'^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$',
        "label": "UUID",
    },
    "domain": {
        "pattern": r'^(?:[a-zA-Z0-9](?:[a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,}$',
        "label": "Domain name",
    },

    # --- General ---
    "alpha": {
        "pattern": r'^[A-Za-z]+$',
        "label": "Alphabetic characters only",
    },
    "alphanumeric": {
        "pattern": r'^[A-Za-z0-9]+$',
        "label": "Alphanumeric characters only",
    },
    "numeric_string": {
        "pattern": r'^\d+$',
        "label": "Numeric string",
    },
    "percentage": {
        "pattern": r'^-?\d{1,3}(\.\d{1,2})?%?$',
        "label": "Percentage value",
    },
    "hex_color": {
        "pattern": r'^#([A-Fa-f0-9]{6}|[A-Fa-f0-9]{3})$',
        "label": "Hex colour code",
    },
}


# ---------------------------------------------------------------------------
# Checksum validators (beyond simple regex)
# ---------------------------------------------------------------------------

def _luhn_check(number_str: str) -> bool:
    """Validate a number string using the Luhn algorithm (credit cards, etc.)."""
    digits = [int(d) for d in number_str if d.isdigit()]
    if len(digits) < 12:
        return False
    checksum = 0
    reverse = digits[::-1]
    for i, d in enumerate(reverse):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


def _aadhaar_verhoeff_check(number_str: str) -> bool:
    """
    Basic structural check for Aadhaar.
    Full Verhoeff checksum is complex; we validate structure + first digit.
    """
    clean = number_str.replace(" ", "")
    if not re.match(r'^[2-9]\d{11}$', clean):
        return False
    return True


def _pan_check(value: str) -> bool:
    """Validate PAN structure: ABCDE1234F, 4th char encodes holder type."""
    if not re.match(r'^[A-Z]{5}[0-9]{4}[A-Z]$', value):
        return False
    valid_4th = set("ABCFGHLJPT")  # valid holder-type codes
    return value[3] in valid_4th


def _gstin_check(value: str) -> bool:
    """Validate GSTIN structure including embedded PAN."""
    if not re.match(r'^\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d]$', value):
        return False
    state_code = int(value[:2])
    if state_code < 1 or state_code > 38:
        return False
    return _pan_check(value[2:12])


def _ifsc_check(value: str) -> bool:
    """Validate IFSC code: 4 alpha + 0 + 6 alphanumeric."""
    return bool(re.match(r'^[A-Z]{4}0[A-Z0-9]{6}$', value))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def validate_rules(df: pd.DataFrame, rules: list) -> list:
    """
    Validate DataFrame against a list of rules.

    Args:
        df: Input DataFrame
        rules: List of rule dicts from AI rule generator

    Returns:
        list: Validation results for each rule
    """
    results = []

    for rule in rules:
        column = rule.get("column")
        rule_type = rule.get("rule")

        if column not in df.columns:
            results.append(
                _create_result(rule, False, 0, len(df), f"Column '{column}' not found")
            )
            continue

        col_data = df[column]

        try:
            handler = _RULE_DISPATCH.get(rule_type)
            if handler:
                result = handler(col_data, rule)
            else:
                result = _create_result(
                    rule, True, len(col_data), len(col_data),
                    "Custom rule — not auto-validated",
                )

            results.append(result)

        except Exception as e:
            results.append(
                _create_result(rule, False, 0, len(col_data), f"Validation error: {str(e)}")
            )

    return results


# ---------------------------------------------------------------------------
# Result helper
# ---------------------------------------------------------------------------

def _create_result(
    rule: dict,
    passed: bool,
    valid_count: int,
    total_count: int,
    message: str = "",
    invalid_values: list = None,
) -> dict:
    """Create a standardised result dict."""
    return {
        "column": rule.get("column", "unknown"),
        "rule_type": rule.get("rule", "unknown"),
        "description": rule.get("description", ""),
        "severity": rule.get("severity", "medium"),
        "passed": bool(passed),
        "valid_count": int(valid_count),
        "total_count": int(total_count),
        "pass_rate": round(float(valid_count / total_count) * 100, 2) if total_count > 0 else 0,
        "message": message,
        "invalid_values": list(invalid_values[:20]) if invalid_values else [],
    }


# ---------------------------------------------------------------------------
# Individual checkers
# ---------------------------------------------------------------------------

def _check_unique(col_data: pd.Series, rule: dict) -> dict:
    """Check if column values are unique."""
    non_null = col_data.dropna()
    duplicates = non_null[non_null.duplicated()]
    dup_count = int(len(duplicates))
    valid_count = int(len(non_null)) - dup_count
    passed = dup_count == 0

    invalid_vals = duplicates.unique().tolist()[:20]
    message = f"{dup_count} duplicate values found" if not passed else "All values are unique"

    return _create_result(rule, passed, valid_count, len(non_null), message,
                          [str(v) for v in invalid_vals])


def _check_not_null(col_data: pd.Series, rule: dict) -> dict:
    """Check if column has no null values."""
    null_count = int(col_data.isnull().sum())
    valid_count = int(len(col_data)) - null_count
    passed = null_count == 0

    message = f"{null_count} null values found" if not passed else "No null values"
    return _create_result(rule, passed, valid_count, len(col_data), message)


def _check_range(col_data: pd.Series, rule: dict) -> dict:
    """Check if numeric values are within range."""
    min_val = rule.get("min", float('-inf'))
    max_val = rule.get("max", float('inf'))

    numeric_data = pd.to_numeric(col_data, errors='coerce')
    non_null = numeric_data.dropna()

    if len(non_null) == 0:
        return _create_result(rule, True, 0, len(col_data), "No numeric values to validate")

    out_of_range = non_null[(non_null < min_val) | (non_null > max_val)]
    valid_count = int(len(non_null)) - int(len(out_of_range))
    passed = len(out_of_range) == 0

    invalid_vals = out_of_range.tolist()[:20]
    message = (
        f"{len(out_of_range)} values out of range [{min_val}, {max_val}]"
        if not passed
        else f"All values within range [{min_val}, {max_val}]"
    )

    return _create_result(rule, passed, valid_count, len(non_null), message,
                          [str(v) for v in invalid_vals])


def _check_regex(col_data: pd.Series, rule: dict) -> dict:
    """
    Check if string values match a regex pattern.
    Supports named patterns from NAMED_PATTERNS registry.
    """
    pattern = rule.get("pattern", "")

    # Resolve named pattern
    if pattern.lower() in NAMED_PATTERNS:
        pattern = NAMED_PATTERNS[pattern.lower()]["pattern"]

    non_null = col_data.dropna().astype(str)

    if len(non_null) == 0:
        return _create_result(rule, True, 0, len(col_data), "No values to validate")

    try:
        matches = non_null.str.match(pattern, na=False)
        valid_count = int(matches.sum())
        invalid_count = int(len(non_null)) - valid_count
        passed = invalid_count == 0

        invalid_vals = non_null[matches == False].tolist()[:20]
        message = (
            f"{invalid_count} values don't match pattern"
            if not passed
            else "All values match pattern"
        )

        return _create_result(rule, passed, valid_count, len(non_null), message,
                              invalid_vals)
    except re.error:
        return _create_result(rule, False, 0, len(non_null),
                              f"Invalid regex pattern: {pattern}")


def _check_format(col_data: pd.Series, rule: dict) -> dict:
    """
    Domain-specific format validation using named patterns + optional
    checksum verification for PAN, Aadhaar, GSTIN, credit cards, etc.
    """
    fmt = rule.get("format_type", "").lower()

    if fmt not in NAMED_PATTERNS:
        return _create_result(rule, True, len(col_data), len(col_data),
                              f"Unknown format type '{fmt}' — skipped")

    pattern = NAMED_PATTERNS[fmt]["pattern"]
    label = NAMED_PATTERNS[fmt]["label"]

    # Pick the optional checksum function
    checksum_fn = _CHECKSUM_DISPATCH.get(fmt)

    non_null = col_data.dropna().astype(str).str.strip()

    if len(non_null) == 0:
        return _create_result(rule, True, 0, len(col_data), "No values to validate")

    invalid_vals = []
    valid_count = 0

    for val in non_null:
        val_upper = val.upper()
        regex_ok = bool(re.match(pattern, val_upper))
        checksum_ok = checksum_fn(val_upper) if (regex_ok and checksum_fn) else regex_ok

        if regex_ok and checksum_ok:
            valid_count += 1
        else:
            invalid_vals.append(val)

    passed = len(invalid_vals) == 0
    message = (
        f"{len(invalid_vals)} values failed {label} validation"
        if not passed
        else f"All values are valid {label} format"
    )

    return _create_result(rule, passed, valid_count, len(non_null), message,
                          invalid_vals[:20])


def _check_categorical(col_data: pd.Series, rule: dict) -> dict:
    """Check if values belong to allowed categories."""
    allowed = rule.get("allowed_values", [])

    if not allowed:
        cardinality = int(col_data.nunique())
        passed = cardinality <= 50
        message = f"Column has {cardinality} unique values"
        return _create_result(rule, passed, len(col_data), len(col_data), message)

    non_null = col_data.dropna().astype(str)
    allowed_set = set(str(v) for v in allowed)

    invalid_mask = (non_null.isin(allowed_set) == False)
    invalid_count = int(invalid_mask.sum())
    valid_count = int(len(non_null)) - invalid_count
    passed = invalid_count == 0

    invalid_vals = non_null[invalid_mask].unique().tolist()[:20]
    message = (
        f"{invalid_count} values not in allowed set"
        if not passed
        else "All values in allowed set"
    )

    return _create_result(rule, passed, valid_count, len(non_null), message, invalid_vals)


def _check_date(col_data: pd.Series, rule: dict) -> dict:
    """Check if values are valid dates."""
    date_format = rule.get("format", None)
    non_null = col_data.dropna().astype(str)

    if len(non_null) == 0:
        return _create_result(rule, True, 0, len(col_data), "No values to validate")

    invalid_dates = []
    valid_count = 0

    for val in non_null:
        try:
            if date_format:
                datetime.strptime(str(val), date_format)
            else:
                pd.to_datetime(val)
            valid_count += 1
        except (ValueError, TypeError):
            invalid_dates.append(str(val))

    passed = len(invalid_dates) == 0
    message = (
        f"{len(invalid_dates)} invalid date values found"
        if not passed
        else "All values are valid dates"
    )

    return _create_result(rule, passed, valid_count, len(non_null), message,
                          invalid_dates[:20])


def _check_length(col_data: pd.Series, rule: dict) -> dict:
    """Check if string values are within length bounds."""
    min_len = rule.get("min_length", 0)
    max_len = rule.get("max_length", float('inf'))

    non_null = col_data.dropna().astype(str)

    if len(non_null) == 0:
        return _create_result(rule, True, 0, len(col_data), "No values to validate")

    lengths = non_null.str.len()
    invalid_mask = (lengths < min_len) | (lengths > max_len)
    invalid_count = int(invalid_mask.sum())
    valid_count = int(len(non_null)) - invalid_count
    passed = invalid_count == 0

    invalid_vals = non_null[invalid_mask].tolist()[:20]
    message = (
        f"{invalid_count} values outside length range [{min_len}, {max_len}]"
        if not passed
        else f"All values within length range [{min_len}, {max_len}]"
    )

    return _create_result(rule, passed, valid_count, len(non_null), message, invalid_vals)


def _check_cross_field(col_data: pd.Series, rule: dict) -> dict:
    """
    Placeholder for cross-field validation (e.g., start_date < end_date).
    Must be handled at DataFrame level; not yet implemented.
    """
    return _create_result(
        rule, True, len(col_data), len(col_data),
        "Cross-field rules require full DataFrame context — skipped",
    )


# ---------------------------------------------------------------------------
# Dispatch tables
# ---------------------------------------------------------------------------

_RULE_DISPATCH = {
    "unique": _check_unique,
    "not_null": _check_not_null,
    "range": _check_range,
    "regex": _check_regex,
    "format": _check_format,
    "categorical": _check_categorical,
    "date": _check_date,
    "length": _check_length,
    "cross_field": _check_cross_field,
}

_CHECKSUM_DISPATCH = {
    "pan": _pan_check,
    "aadhaar": _aadhaar_verhoeff_check,
    "gstin": _gstin_check,
    "ifsc": _ifsc_check,
    "credit_card": _luhn_check,
}


# ---------------------------------------------------------------------------
# Summary helper
# ---------------------------------------------------------------------------

def get_results_summary(results: list) -> dict:
    """Get a summary of validation results."""
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = int(total) - int(passed)

    high_severity_failures = sum(
        1 for r in results if not r["passed"] and r["severity"] == "high"
    )

    return {
        "total_rules": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": round((passed / total) * 100, 2) if total > 0 else 0,
        "high_severity_failures": high_severity_failures,
    }
