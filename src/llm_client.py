"""LLM client supporting offline mock and optional live modes."""

import json
import os
import time
import warnings
from pathlib import Path

import mock_llm


ROOT = Path(__file__).resolve().parents[1]

API_URL = mock_llm.URL
LIVE_API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_NAME = "openai/gpt-4o-mini"

BASE_DELAY = 0.05
MAX_RETRIES = 3

USAGE = {
    "total_calls": 0,
    "successful_calls": 0,
    "failed_calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "retries": 0,
}


def reset_usage():
    """Reset usage statistics and the mock request counter."""
    for key in USAGE:
        USAGE[key] = 0

    if os.getenv("LLM_MODE", "mock").lower() == "mock":
        mock_llm.reset()


def save_usage():
    """Save accumulated LLM usage statistics to a JSON file."""
    output_dir = ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "llm_usage.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(USAGE, file, indent=4)

    return output_path


def call_llm(
    messages,
    temperature=0.0,
    max_tokens=300,
    retries=MAX_RETRIES
):
    """Send chat messages and return the assistant's response text.

    Retries HTTP 429 responses using exponential backoff.
    Raises RuntimeError for unsuccessful or malformed responses.
    """
    if not isinstance(retries, int) or retries < 0:
        raise ValueError("retries must be a non-negative integer.")

    mode = os.getenv("LLM_MODE", "mock").lower()
    api_key = os.getenv("OPENROUTER_API_KEY")

    if mode == "mock":
        if not api_key:
            api_key = "offline-capstone-token"

        post_request = mock_llm.post
        url = API_URL

    elif mode == "live":
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is required when LLM_MODE=live."
            )

        import requests

        post_request = requests.post
        url = os.getenv("OPENROUTER_API_URL", LIVE_API_URL)

    else:
        raise ValueError(
            "Invalid LLM_MODE. Choose 'mock' or 'live'."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for retry_number in range(retries + 1):
        USAGE["total_calls"] += 1

        try:
            response = post_request(
                url,
                headers=headers,
                json=payload,
                timeout=60,
            )

        except Exception as exc:
            USAGE["failed_calls"] += 1
            raise RuntimeError(
                f"LLM request failed: {exc}"
            ) from exc

        if response.status_code == 200:
            try:
                result = response.json()
                choice = result["choices"][0]
                content = choice["message"]["content"]
                finish_reason = choice.get("finish_reason")

                if not isinstance(content, str):
                    raise ValueError(
                        "Response content is not text."
                    )

            except (ValueError, KeyError, IndexError, TypeError) as exc:
                USAGE["failed_calls"] += 1
                raise RuntimeError(
                    f"Invalid LLM response format: {exc}"
                ) from exc

            usage_data = result.get("usage", {})

            for field in ("prompt_tokens", "completion_tokens"):
                token_count = usage_data.get(field)

                if (
                    isinstance(token_count, (int, float))
                    and not isinstance(token_count, bool)
                ):
                    USAGE[field] += token_count

            USAGE["successful_calls"] += 1

            if finish_reason == "length":
                warnings.warn(
                    "LLM response was truncated because max_tokens "
                    "was reached.",
                    RuntimeWarning,
                )

            return content

        if response.status_code == 429:
            if retry_number < retries:
                USAGE["retries"] += 1
                delay = BASE_DELAY * (2 ** retry_number)
                time.sleep(delay)
                continue

            USAGE["failed_calls"] += 1
            raise RuntimeError(
                f"LLM rate limit exceeded after {retries} retries."
            )

        try:
            error_detail = response.json().get("error", {}).get(
                "message", response.text
            )
        except (ValueError, AttributeError, TypeError):
            error_detail = response.text

        USAGE["failed_calls"] += 1

        raise RuntimeError(
            f"LLM request failed with HTTP "
            f"{response.status_code}: {error_detail}"
        )

    USAGE["failed_calls"] += 1
    raise RuntimeError("LLM request failed unexpectedly.")


def chat_completion(
    system_prompt,
    user_prompt=None,
    max_tokens=300,
    retries=MAX_RETRIES,
    conversation_messages=None
):
    """Provide the legacy chat interface used by Part D modules.

    Returns response text, or None when the request fails.
    """
    if conversation_messages is None:
        conversation_messages = [
            {
                "role": "user",
                "content": user_prompt or "",
            }
        ]

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        }
    ] + conversation_messages

    try:
        return call_llm(
            messages,
            temperature=0.0,
            max_tokens=max_tokens,
            retries=retries,
        )
    except RuntimeError:
        return None
