"""Pydantic-validated structured output on top of the existing LLMProvider interface."""

from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.config.llm_config import LLMProvider
from app.utils.exceptions import AppError

T = TypeVar("T", bound=BaseModel)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


class StructuredOutputError(AppError):
    status_code, code = 502, "structured_output_invalid"


def extract_json(text: str) -> object:
    t = _FENCE.sub("", (text or "").strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start != -1 and end > start:
            return json.loads(t[start : end + 1])
        raise


def structured_complete(
    llm: LLMProvider, model: type[T], prompt: str, *, system: str, temperature: float = 0.0,
    max_output_tokens: int = 2048, retries: int = 1, usage_sink: dict | None = None,
) -> T:
    """Call the model, parse JSON, validate with Pydantic; on failure retry once with the validation error."""
    error_note = ""
    for attempt in range(retries + 1):
        res = llm.complete(prompt + error_note, system=system, temperature=temperature, max_output_tokens=max_output_tokens)
        if usage_sink is not None and res.usage:
            for k, v in res.usage.items():
                usage_sink[k] = usage_sink.get(k, 0) + int(v)
        try:
            return model.model_validate(extract_json(res.text))
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            msg = str(exc)[:400].replace("\n", " ")
            error_note = f"\n\nYour previous reply was invalid ({msg}). Reply with ONLY a JSON object matching the schema."
    raise StructuredOutputError("The model did not return valid structured output")
