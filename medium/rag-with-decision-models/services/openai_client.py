import time
from functools import lru_cache
from typing import Any

from openai import APIConnectionError, OpenAI, RateLimitError

from config.settings import DECISIONS_MODEL, OPENAI_API_KEY

_RETRYABLE = (RateLimitError, APIConnectionError)
_MAX_RETRIES = 3
_RETRY_DELAY = 5


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    return OpenAI(api_key=OPENAI_API_KEY)


def with_retry(fn, *args, **kwargs):
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except _RETRYABLE as e:
            if attempt == _MAX_RETRIES or getattr(e, "type", None) == "insufficient_quota":
                raise
            time.sleep(_RETRY_DELAY * attempt)


def _to_dict(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


def create_decision(input_text: str, questions: list[dict], client: OpenAI | None = None) -> dict:
    """Calls POST /v1/decisions and returns {"answers": {name: answer_dict}, "usage": {...}}."""
    client = client or get_client()
    response = with_retry(
        client.decisions.create,
        model=DECISIONS_MODEL,
        input=input_text,
        questions=questions,
    )
    data = _to_dict(response)
    answers = {}
    for question, answer in zip(questions, data.get("answers", [])):
        answer = _to_dict(answer)
        answers[answer.get("name") or question["name"]] = answer
    return {"answers": answers, "usage": data.get("usage") or {}}
