"""Schema-validated LLM calls.

`call_structured` asks the backend for JSON constrained to a Pydantic model's
schema (Ollama `format`, HF `response_format`), validates the reply, and on a
validation failure makes exactly one repair attempt that shows the model its
own reply and the validation error. If that also fails it raises
StructuredOutputError; callers must turn that into an explicit "unverifiable"
result and never treat it as a pass.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

logger = logging.getLogger("hallu-check.structured")

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """The model did not return output matching the schema (after one repair)."""


def _reply_text(response: Any) -> str:
    try:
        return (response.choices[0].message.content or "").strip()
    except (AttributeError, IndexError, TypeError):
        return ""


def _chat(client: Any, schema: Dict[str, Any], **kwargs: Any) -> str:
    try:
        return _reply_text(client.chat_completion(
            response_format={"type": "json", "value": schema}, **kwargs))
    except Exception as e:  # backend may not support constrained decoding
        logger.warning("structured | constrained call failed (%s); retrying unconstrained", str(e)[:120])
    try:
        return _reply_text(client.chat_completion(**kwargs))
    except Exception as e:
        raise StructuredOutputError(f"LLM call failed: {str(e)[:200]}") from e


def call_structured(
    client: Any,
    messages: List[Dict[str, str]],
    model_cls: Type[T],
    *,
    model: Optional[str] = None,
    max_tokens: int = 1024,
    temperature: float = 0.1,
) -> T:
    schema = model_cls.model_json_schema()
    convo = list(messages)
    last_error = ""

    for attempt in (1, 2):  # first try + one repair
        raw = _chat(client, schema, model=model, messages=convo,
                    max_tokens=max_tokens, temperature=temperature)
        try:
            return model_cls.model_validate_json(raw)
        except ValidationError as e:
            last_error = str(e)
            logger.warning("structured | attempt %d failed validation: %s", attempt, last_error[:200])
        if attempt == 1:
            convo = convo + [
                {"role": "assistant", "content": raw[:2000]},
                {"role": "user", "content": (
                    "That reply was not valid. Validation error:\n"
                    f"{last_error[:600]}\n"
                    "Reply again with ONLY a JSON object matching this schema, no other text:\n"
                    f"{schema}"
                )},
            ]

    raise StructuredOutputError(f"{model_cls.__name__}: {last_error[:300]}")
