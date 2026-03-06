"""
Gemini AI Configuration
"""
import os
import google.generativeai as genai

# Load API key from environment variable or Streamlit secrets
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Model configuration
GEMINI_MODEL = "gemini-1.5-flash"

# Generation config
GENERATION_CONFIG = {
    "temperature": 0.2,
    "top_p": 0.8,
    "top_k": 40,
    "max_output_tokens": 8192,
}

def get_gemini_model():
    """Initialize and return the Gemini model."""
    api_key = GEMINI_API_KEY
    if not api_key:
        try:
            import streamlit as st
            api_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            pass
    
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. Set it as an environment variable "
            "or in Streamlit secrets (.streamlit/secrets.toml)."
        )
    
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        generation_config=GENERATION_CONFIG,
    )
    return model
