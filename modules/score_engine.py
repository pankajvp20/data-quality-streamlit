"""
Score Engine Module
Calculates overall data quality scores using weighted metrics.
"""
import pandas as pd


def calculate_quality_score(df: pd.DataFrame, profile: dict, validation_results: list) -> dict:
    """
    Calculate the overall data quality score.
    
    Formula:
        Score = (1 - null_rate) * 0.25 +
                (1 - duplicate_rate) * 0.20 +
                (rule_pass_rate) * 0.35 +
                (completeness_rate) * 0.20
    
    Args:
        df: Input DataFrame
        profile: Profiling results from profiler module
        validation_results: Rule validation results from rule_engine
    
    Returns:
        dict: Quality scores breakdown
    """
    overview = profile.get("overview", {})
    
    # Null rate
    total_cells = overview.get("total_cells", 1)
    missing_cells = overview.get("missing_cells", 0)
    null_rate = missing_cells / total_cells if total_cells > 0 else 0
    
    # Duplicate rate
    row_count = overview.get("row_count", 1)
    duplicate_rows = overview.get("duplicate_rows", 0)
    duplicate_rate = duplicate_rows / row_count if row_count > 0 else 0
    
    # Rule pass rate
    total_rules = len(validation_results)
    rules_passed = sum(1 for r in validation_results if r["passed"])
    rule_pass_rate = rules_passed / total_rules if total_rules > 0 else 1
    
    # Completeness rate (% of columns with no nulls)
    null_analysis = profile.get("null_analysis", {})
    complete_columns = len(null_analysis.get("complete_columns", []))
    total_columns = overview.get("column_count", 1)
    completeness_rate = complete_columns / total_columns if total_columns > 0 else 1
    
    # Weighted score
    weights = {
        "null_score": 0.25,
        "duplicate_score": 0.20,
        "rule_score": 0.35,
        "completeness_score": 0.20,
    }
    
    component_scores = {
        "null_score": round((1.0 - float(null_rate)) * 100, 2),
        "duplicate_score": round((1.0 - float(duplicate_rate)) * 100, 2),
        "rule_score": round(rule_pass_rate * 100, 2),
        "completeness_score": round(completeness_rate * 100, 2),
    }
    
    overall_score = sum(
        component_scores[key] * weight
        for key, weight in weights.items()
    )
    overall_score = round(overall_score, 2)
    
    # Quality grade
    grade = _get_grade(overall_score)
    
    return {
        "overall_score": overall_score,
        "grade": grade,
        "component_scores": component_scores,
        "weights": weights,
        "details": {
            "null_rate": round(null_rate * 100, 2),
            "duplicate_rate": round(duplicate_rate * 100, 2),
            "rule_pass_rate": round(rule_pass_rate * 100, 2),
            "completeness_rate": round(completeness_rate * 100, 2),
            "total_rules": total_rules,
            "rules_passed": rules_passed,
            "rules_failed": int(total_rules) - int(rules_passed),
        }
    }


def _get_grade(score: float) -> str:
    """Get letter grade for quality score."""
    if score >= 95:
        return "A+"
    elif score >= 90:
        return "A"
    elif score >= 85:
        return "B+"
    elif score >= 80:
        return "B"
    elif score >= 75:
        return "C+"
    elif score >= 70:
        return "C"
    elif score >= 60:
        return "D"
    else:
        return "F"


def get_score_color(score: float) -> str:
    """Get color based on score value for UI display."""
    if score >= 90:
        return "#10B981"  # Emerald
    elif score >= 75:
        return "#F59E0B"  # Amber
    elif score >= 60:
        return "#F97316"  # Orange
    else:
        return "#EF4444"  # Red


def get_grade_emoji(grade: str) -> str:
    """Get text label for quality grade (kept for API compatibility)."""
    return ""

