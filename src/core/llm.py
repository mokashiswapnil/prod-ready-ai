"""
Unified LLM Generation Service Module.

Provides robust, multi-provider LLM inference (Google Gemini, OpenAI, or Local/Fallback)
for HyDE query expansion, RAPTOR hierarchical summarization, Contextual headers,
and Agent execution.
"""

import os
import logging
from typing import Optional, List, Dict, Any

from src.config import settings

logger = logging.getLogger("src.core.llm")


class LLMService:
    """Production LLM provider supporting OpenAI, Gemini, and resilient offline fallbacks."""

    def __init__(self):
        """
        Initializes the multi-provider LLM router state container.
        """
        self._openai_client = None
        self._gemini_client = None
        self._initialized = False

    def _init_clients(self):
        """
        Lazily initializes official SDK clients for OpenAI and Google Gemini using configured API keys.

        Gracefully logs warnings if credentials are absent and enables offline deterministic fallbacks.
        """
        if self._initialized:
            return

        # 1. Initialize OpenAI if key is present
        openai_key = getattr(settings, "OPENAI_API_KEY", None) or os.environ.get("OPENAI_API_KEY")
        if openai_key:
            try:
                import openai
                self._openai_client = openai.OpenAI(api_key=openai_key)
            except Exception as e:
                logger.warning(f"Could not initialize OpenAI client: {e}")

        # 2. Initialize Gemini if key is present
        gemini_key = getattr(settings, "GEMINI_API_KEY", None) or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if gemini_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=gemini_key)
                self._gemini_client = genai
            except Exception as e:
                logger.warning(f"Could not initialize Gemini client: {e}")

        self._initialized = True

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        max_tokens: int = 500,
        temperature: float = 0.2
    ) -> Optional[str]:
        """
        Executes a real LLM generation call using the best available configured provider.

        Returns None if no API provider is reachable.

        Args:
            prompt (str): The natural language query or instruction string.
            system_instruction (Optional[str]): Parameter for system instruction. (default: None)
            max_tokens (int): Parameter for max tokens. (default: 500)
            temperature (float): Parameter for temperature. (default: 0.2)

        Returns:
            Optional[str]: Output string or serialized payload.
        """
        self._init_clients()

        # Try Gemini first if configured
        if self._gemini_client is not None:
            try:
                model = self._gemini_client.GenerativeModel(
                    model_name="gemini-1.5-flash",
                    system_instruction=system_instruction
                )
                response = model.generate_content(
                    prompt,
                    generation_config={"max_output_tokens": max_tokens, "temperature": temperature}
                )
                if response and response.text:
                    return response.text.strip()
            except Exception as e:
                logger.warning(f"Gemini generation call failed, attempting fallback: {e}")

        # Try OpenAI if configured
        if self._openai_client is not None:
            try:
                messages = []
                if system_instruction:
                    messages.append({"role": "system", "content": system_instruction})
                messages.append({"role": "user", "content": prompt})

                response = self._openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature
                )
                if response.choices and response.choices[0].message.content:
                    return response.choices[0].message.content.strip()
            except Exception as e:
                logger.warning(f"OpenAI generation call failed: {e}")

        return None


llm_service = LLMService()
