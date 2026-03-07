"""
Data Profiler Module
Computes comprehensive data profiling statistics.
"""
import pandas as pd
import numpy as np


def compute_profile(df: pd.DataFrame) -> dict:
    """
    Compute comprehensive data profiling statistics.
    
    Args:
        df: Input DataFrame
    
    Returns:
        dict: Profiling results
    """
    profile = {
        "overview": _compute_overview(df),
        "columns": _compute_column_profiles(df),
        "null_analysis": _compute_null_analysis(df),
        "duplicate_analysis": _compute_duplicate_analysis(df),
    }
    return profile


def _compute_overview(df: pd.DataFrame) -> dict:
    """Compute high-level dataset overview."""
    total_cells = df.shape[0] * df.shape[1]
    missing_cells = int(df.isnull().sum().sum())
    dup_count = int(df.duplicated().sum())
    
    return {
        "row_count": len(df),
        "column_count": len(df.columns),
        "total_cells": total_cells,
        "missing_cells": missing_cells,
        "missing_percentage": round((missing_cells / total_cells) * 100, 2) if total_cells > 0 else 0,
        "duplicate_rows": dup_count,
        "duplicate_percentage": round((dup_count / len(df)) * 100, 2) if len(df) > 0 else 0,
        "memory_usage_mb": round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 2),
    }


def _compute_column_profiles(df: pd.DataFrame) -> dict:
    """Compute per-column profiling statistics."""
    column_profiles = {}
    
    for col in df.columns:
        col_data = df[col]
        null_count = int(col_data.isnull().sum())
        total = len(col_data)
        profile = {
            "dtype": str(col_data.dtype),
            "null_count": null_count,
            "null_percentage": round((null_count / total) * 100, 2) if total > 0 else 0,
            "unique_count": int(col_data.nunique()),
            "unique_percentage": round(
                (col_data.nunique() / total) * 100, 2
            ) if total > 0 else 0,
        }
        
        # Numeric column stats
        if pd.api.types.is_numeric_dtype(col_data):
            profile.update({
                "mean": round(float(col_data.mean()), 4) if not col_data.isnull().all() else None,
                "median": round(float(col_data.median()), 4) if not col_data.isnull().all() else None,
                "std": round(float(col_data.std()), 4) if not col_data.isnull().all() else None,
                "min": float(col_data.min()) if not col_data.isnull().all() else None,
                "max": float(col_data.max()) if not col_data.isnull().all() else None,
                "q1": round(float(col_data.quantile(0.25)), 4) if not col_data.isnull().all() else None,
                "q3": round(float(col_data.quantile(0.75)), 4) if not col_data.isnull().all() else None,
                "zeros": int((col_data == 0).sum()),
                "negatives": int((col_data < 0).sum()),
                "is_numeric": True,
            })
        else:
            profile["is_numeric"] = False
            # String/categorical stats
            non_null = col_data.dropna()
            if len(non_null) > 0:
                value_counts = non_null.value_counts()
                profile.update({
                    "most_common": str(value_counts.index[0]) if len(value_counts) > 0 else None,
                    "most_common_count": int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
                    "top_5_values": {str(k): int(v) for k, v in value_counts.head(5).items()},
                    "avg_length": round(non_null.astype(str).str.len().mean(), 2),
                    "min_length": int(non_null.astype(str).str.len().min()),
                    "max_length": int(non_null.astype(str).str.len().max()),
                })
        
        column_profiles[col] = profile
    
    return column_profiles


def _compute_null_analysis(df: pd.DataFrame) -> dict:
    """Analyze null value patterns."""
    null_counts = df.isnull().sum()
    row_count = len(df)
    null_pcts = {col: round((int(count) / row_count) * 100, 2) if row_count > 0 else 0
                 for col, count in null_counts.items()}
    
    return {
        "null_counts": {col: int(count) for col, count in null_counts.items()},
        "null_percentages": null_pcts,
        "columns_with_nulls": [col for col, count in null_counts.items() if int(count) > 0],
        "complete_columns": [col for col, count in null_counts.items() if int(count) == 0],
        "rows_with_any_null": int(df.isnull().any(axis=1).sum()),
        "complete_rows": int((df.isnull().any(axis=1) == False).sum()),
    }


def _compute_duplicate_analysis(df: pd.DataFrame) -> dict:
    """Analyze duplicate rows."""
    dup_count = int(df.duplicated().sum())
    row_count = len(df)
    
    return {
        "total_duplicates": dup_count,
        "duplicate_percentage": round((dup_count / row_count) * 100, 2) if row_count > 0 else 0,
        "unique_rows": int(row_count) - int(dup_count),
    }


def get_null_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Get null value distribution for visualization."""
    null_sums_int = df.isnull().sum().astype(int)
    row_count = int(len(df))
    
    if row_count > 0:
        null_percentages = ((null_sums_int / row_count) * 100).round(2).values
        non_null_counts = null_sums_int.rsub(row_count).values
    else:
        null_percentages = np.zeros(len(df.columns))
        non_null_counts = np.zeros(len(df.columns), dtype=int)

    null_data = pd.DataFrame({
        "Column": df.columns,
        "Null Count": null_sums_int.values,
        "Null %": null_percentages,
        "Non-Null Count": non_null_counts,
    })
    return null_data.sort_values("Null Count", ascending=False)


def get_column_type_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Get column type distribution for visualization."""
    type_counts = df.dtypes.astype(str).value_counts()
    return pd.DataFrame({
        "Data Type": type_counts.index,
        "Count": type_counts.values,
    })
