"""
llm.py
Handles LLM interaction using Google Gemini (free tier).
"""

import logging
from typing import Optional

import google.generativeai as genai

from app.config import GEMINI_API_KEY, GEMINI_MODEL, SYSTEM_PROMPT

logger = logging.getLogger(__name__)

_model = None


def get_llm():
    global _model
    if _model is None:
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not set in environment variables.")
        genai.configure(api_key=GEMINI_API_KEY)
        _model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            generation_config=genai.GenerationConfig(
                temperature=0.1,       # Low temperature for factual, grounded answers
                max_output_tokens=1024,
                top_p=0.8,
            ),
            safety_settings=[
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
            ],
        )
        logger.info(f"Gemini model initialised: {GEMINI_MODEL}")
    return _model


def generate_answer(question: str, context: str) -> Optional[str]:
    """
    Generate a grounded answer using Gemini.
    Returns the answer string, or None if generation fails.
    """
    model = get_llm()
    prompt = SYSTEM_PROMPT.format(context=context, question=question)

    try:
        logger.info(f"Sending prompt to Gemini for question: '{question[:80]}...'")
        response = model.generate_content(prompt)

        if response.text:
            logger.info("Gemini response received successfully")
            return response.text.strip()

        logger.warning("Gemini returned an empty response")
        return None

    except Exception as e:
        logger.error(f"Gemini generation failed: {e}")
        raise RuntimeError(f"LLM generation error: {e}") from e
