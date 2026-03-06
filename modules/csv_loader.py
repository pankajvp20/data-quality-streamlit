"""
CSV Loader Module
Handles CSV file upload, parsing, and initial validation.
"""
import pandas as pd
import streamlit as st
from io import StringIO


def load_csv(uploaded_file) -> pd.DataFrame:
    """
    Load a CSV file into a pandas DataFrame.
    
    Args:
        uploaded_file: Streamlit UploadedFile object
    
    Returns:
        pd.DataFrame: Loaded DataFrame
    
    Raises:
        ValueError: If the file is empty or cannot be parsed
    """
    try:
        # Reset file pointer
        uploaded_file.seek(0)
        
        # Try reading with different encodings
        try:
            df = pd.read_csv(uploaded_file, encoding='utf-8')
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding='latin-1')
        
        if df.empty:
            raise ValueError("The uploaded CSV file is empty.")
        
        if len(df.columns) < 2:
            raise ValueError(
                "The CSV file must have at least 2 columns. "
                "Please check the delimiter."
            )
        
        return df
    
    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded file contains no data.")
    except pd.errors.ParserError as e:
        raise ValueError(f"Error parsing CSV file: {str(e)}")


def get_sample(df: pd.DataFrame, n: int = 50) -> pd.DataFrame:
    """
    Get a sample of the DataFrame for AI analysis.
    Uses head for small datasets, random sample for large ones.
    
    Args:
        df: Input DataFrame
        n: Number of sample rows
    
    Returns:
        pd.DataFrame: Sample of the data
    """
    if len(df) <= n:
        return df.copy()
    return df.sample(n=n, random_state=42)


def get_column_metadata(df: pd.DataFrame) -> dict:
    """
    Extract column metadata from the DataFrame.
    
    Args:
        df: Input DataFrame
    
    Returns:
        dict: Column metadata including types, null counts, unique counts
    """
    metadata = {}
    total = len(df)
    for col in df.columns:
        null_count = int(df[col].isnull().sum())
        metadata[col] = {
            "dtype": str(df[col].dtype),
            "null_count": null_count,
            "null_percentage": round((null_count / total) * 100, 2) if total > 0 else 0,
            "unique_count": int(df[col].nunique()),
            "sample_values": df[col].dropna().head(5).tolist(),
        }
    return metadata
