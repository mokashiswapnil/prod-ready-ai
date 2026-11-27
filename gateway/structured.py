"""
Constrained Structured Outputs Engine (Pydantic v2).
Enforces schema validation on every LLM decision, router, and extraction boundary.
"""

import json
import re
from typing import Any, Dict, Optional, Type, TypeVar
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(Exception):
    """Raised when LLM output violates the required Pydantic v2 schema."""
    def __init__(self, message: str, raw_output: str, validation_errors: Optional[Any] = None):
        super().__init__(message)
        self.raw_output = raw_output
        self.validation_errors = validation_errors


class StructuredOutputParser:
    """Extracts, cleans, and validates structured JSON into Pydantic v2 models."""

    @staticmethod
    def clean_json_string(raw_text: str) -> str:
        """Strips markdown code blocks, backticks, and extraneous whitespace."""
        text = raw_text.strip()
        # Remove ```json ... ``` or ``` ... ```
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if match:
            return match.group(1).strip()
        return text

    @classmethod
    def parse(cls, raw_text: str, target_schema: Type[T]) -> T:
        """
        Parses raw LLM string response into a strictly validated Pydantic model instance.
        """
        cleaned = cls.clean_json_string(raw_text)
        try:
            parsed_dict = json.loads(cleaned)
        except json.JSONDecodeError as jde:
            raise StructuredOutputError(
                f"Failed to parse raw output as JSON: {jde.msg} at line {jde.lineno} col {jde.colno}",
                raw_output=raw_text
            ) from jde

        try:
            return target_schema.model_validate(parsed_dict)
        except ValidationError as ve:
            raise StructuredOutputError(
                f"Output failed Pydantic v2 schema validation for {target_schema.__name__}: {ve.errors()}",
                raw_output=raw_text,
                validation_errors=ve.errors()
            ) from ve


def enforce_structured_output(target_schema: Type[T]):
    """Decorator to enforce strict Pydantic v2 structured output validation on LLM calling methods."""
    def decorator(func):
        async def wrapper(*args, **kwargs) -> T:
            result = await func(*args, **kwargs)
            if isinstance(result, target_schema):
                return result
            if isinstance(result, str):
                return StructuredOutputParser.parse(result, target_schema)
            if isinstance(result, dict):
                return target_schema.model_validate(result)
            raise StructuredOutputError(
                f"Unexpected output type '{type(result)}' received for schema '{target_schema.__name__}'",
                raw_output=str(result)
            )
        return wrapper
    return decorator
