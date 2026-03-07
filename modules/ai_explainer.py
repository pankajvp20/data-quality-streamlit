"""
AI Explainer Module
Uses Gemini to explain anomalies and data quality issues.
"""
import json
from configs.gemini_config import get_gemini_model, generate_with_retry


def explain_issues(validation_results: list, quality_scores: dict) -> list:
    """
    Use Gemini AI to explain data quality issues found during validation.
    
    Args:
        validation_results: Results from rule validation
        quality_scores: Quality score breakdown
    
    Returns:
        list: AI-generated explanations for each failed rule
    """
    # Filter only failed rules
    failed_rules = [r for r in validation_results if not r["passed"]]
    
    if not failed_rules:
        return [{
            "type": "success",
            "title": "No Issues Found",
            "explanation": "All data quality rules passed successfully. The dataset appears clean and well-structured.",
            "recommendations": ["Continue monitoring data quality as new data is ingested."],
        }]
    
    model = get_gemini_model()
    
    # Build context about all failures
    issues_context = []
    for result in failed_rules:
        issue = {
            "column": result["column"],
            "rule_type": result["rule_type"],
            "description": result["description"],
            "severity": result["severity"],
            "pass_rate": result["pass_rate"],
            "message": result["message"],
            "invalid_samples": result.get("invalid_values", [])[:10],
        }
        issues_context.append(issue)
    
    issues_json = json.dumps(issues_context, indent=2, default=str)
    
    prompt = f"""You are a data quality expert. Analyze these data quality issues and provide explanations and recommendations.

=== QUALITY SCORE ===
Overall Score: {quality_scores['overall_score']}%
Grade: {quality_scores['grade']}

=== FAILED DATA QUALITY RULES ===
{issues_json}

=== INSTRUCTIONS ===
For each failed rule, provide:
1. A root cause analysis (what likely caused this issue)
2. Impact assessment (how this affects data consumers)
3. Specific remediation steps

Return a JSON object with this EXACT structure:
{{
  "explanations": [
    {{
      "column": "column_name",
      "rule_type": "the rule type that failed",
      "root_cause": "Explanation of likely root cause",
      "impact": "How this issue affects data quality and downstream users",
      "recommendations": ["Step 1", "Step 2", "Step 3"],
      "priority": "high|medium|low"
    }}
  ],
  "overall_assessment": "Brief overall assessment of the dataset quality",
  "top_priority_actions": ["Action 1", "Action 2", "Action 3"]
}}

IMPORTANT: Return ONLY valid JSON, no markdown formatting or code blocks.
"""
    
    try:
        response = generate_with_retry(model, prompt)
        response_text = response.text.strip()
        
        # Clean up response
        response_text = _clean_json_response(response_text)
        result = json.loads(response_text)
        
        explanations = result.get("explanations", [])
        overall_assessment = result.get("overall_assessment", "")
        top_actions = result.get("top_priority_actions", [])
        
        return {
            "explanations": explanations,
            "overall_assessment": overall_assessment,
            "top_priority_actions": top_actions,
        }
    
    except Exception as e:
        # Fallback explanations
        return _generate_fallback_explanations(failed_rules, quality_scores)


def _clean_json_response(text: str) -> str:
    """Clean up Gemini response to extract valid JSON."""
    import re
    text = re.sub(r'^```json\s*', '', text)
    text = re.sub(r'^```\s*', '', text)
    text = re.sub(r'\s*```$', '', text)
    return text.strip()


def _generate_fallback_explanations(failed_rules: list, quality_scores: dict) -> dict:
    """Generate basic explanations when AI is unavailable."""
    explanations = []
    
    for result in failed_rules:
        explanation = {
            "column": result["column"],
            "rule_type": result["rule_type"],
            "root_cause": _get_generic_root_cause(result["rule_type"]),
            "impact": "May affect data consumers relying on this column's integrity.",
            "recommendations": _get_generic_recommendations(result["rule_type"]),
            "priority": result["severity"],
        }
        explanations.append(explanation)
    
    return {
        "explanations": explanations,
        "overall_assessment": f"Dataset quality score is {quality_scores['overall_score']}%. "
                              f"There are {len(failed_rules)} rule violations that need attention.",
        "top_priority_actions": [
            "Review and fix high-severity rule violations",
            "Investigate root causes of data quality issues",
            "Implement data validation at ingestion point",
        ],
    }


def _get_generic_root_cause(rule_type: str) -> str:
    """Get generic root cause based on rule type."""
    causes = {
        "unique": "Duplicate values may be caused by repeated data ingestion, merge errors, or missing deduplication logic.",
        "not_null": "Missing values may result from incomplete data extraction, optional fields, or ETL failures.",
        "range": "Out-of-range values may be caused by data entry errors, unit conversion issues, or test data.",
        "regex": "Pattern mismatches may be due to inconsistent formatting, data migration issues, or free-text input.",
        "categorical": "Invalid categories may result from data entry errors, schema changes, or missing validation.",
        "date": "Invalid dates may be caused by format inconsistencies, timezone issues, or parsing errors.",
        "length": "Length violations may be due to truncation, encoding issues, or inconsistent data sources.",
    }
    return causes.get(rule_type, "Data quality issue detected. Manual investigation recommended.")


def _get_generic_recommendations(rule_type: str) -> list:
    """Get generic recommendations based on rule type."""
    recommendations = {
        "unique": [
            "Implement deduplication logic in the data pipeline",
            "Add unique constraints at the database level",
            "Review data sources for duplicate records",
        ],
        "not_null": [
            "Add NOT NULL constraints at the database level",
            "Implement default values for optional fields",
            "Review ETL pipeline for data loss",
        ],
        "range": [
            "Add range validation at the data entry point",
            "Review data transformation logic",
            "Implement outlier detection and alerting",
        ],
        "regex": [
            "Standardize input formatting",
            "Add format validation at the UI level",
            "Implement data cleansing transformations",
        ],
        "categorical": [
            "Maintain and enforce a master list of allowed values",
            "Add dropdown/select inputs instead of free text",
            "Implement data standardization pipelines",
        ],
        "date": [
            "Standardize date formats across data sources",
            "Add date parsing and validation in the ETL pipeline",
            "Handle timezone conversions explicitly",
        ],
        "length": [
            "Add length constraints at the database level",
            "Review data truncation issues",
            "Validate field lengths at the input stage",
        ],
    }
    return recommendations.get(rule_type, ["Review data quality issue manually"])
