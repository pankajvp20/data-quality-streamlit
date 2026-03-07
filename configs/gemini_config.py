"""
Gemini AI Configuration
"""
import os
import time
import logging
import google.generativeai as genai

logger = logging.getLogger(__name__)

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


def generate_with_retry(model, prompt, max_retries=3, initial_delay=2):
    """
    Call model.generate_content with automatic retry on 429 rate-limit errors.

    Uses exponential backoff: waits initial_delay * 2^attempt seconds between
    retries.

    Args:
        model:         A GenerativeModel instance from google.generativeai.
        prompt:        The prompt string to send.
        max_retries:   Maximum number of retry attempts (default 3).
        initial_delay: Base delay in seconds before the first retry (default 2).

    Returns:
        The GenerateContentResponse from the Gemini API.

    Raises:
        The last exception if all retries are exhausted.
    """
    for attempt in range(max_retries + 1):
        try:
            return model.generate_content(prompt)
        except Exception as e:
            error_str = str(e)
            is_rate_limit = "429" in error_str or "Resource has been exhausted" in error_str
            if is_rate_limit and attempt < max_retries:
                delay = initial_delay * (2 ** attempt)
                logger.warning(
                    "Gemini rate limit hit (attempt %d/%d). Retrying in %ds...",
                    attempt + 1, max_retries, delay,
                )
                time.sleep(delay)
            else:
                raise
