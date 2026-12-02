
"""LLM client supporting offline mock and optional live modes."""

import os
import time
import warnings

import mock_llm

API_URL = mock_llm.URL
LIVE_API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_NAME = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send chat messages and return the assistant's response text.

    Retries HTTP 429 responses up to three times using exponential backoff.
    Raises RuntimeError for unsuccessful or malformed responses.
    """
    mode = os.getenv("LLM_MODE", "mock").lower()

    api_key = os.getenv("OPENROUTER_API_KEY")

    if mode == "mock" and not api_key:
        api_key = "offline-capstone-token"
    elif mode == "live" and not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required when LLM_MODE=live."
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

    if mode == "mock":
        post_request = mock_llm.post
        url = API_URL

    elif mode == "live":
        import requests

        post_request = requests.post
        url = os.getenv("OPENROUTER_API_URL", LIVE_API_URL)

    else:
        raise ValueError(
            "Invalid LLM_MODE. Choose 'mock' or 'live'."
        )

    for retry_number in range(MAX_RETRIES + 1):
        try:
            response = post_request(
                url,
                headers=headers,
                json=payload,
                timeout=60,
            )

        except Exception as exc:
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
                    raise ValueError("Response content is not text.")

            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise RuntimeError(
                    f"Invalid LLM response format: {exc}"
                ) from exc

            if finish_reason == "length":
                warnings.warn(
                    "LLM response was truncated because max_tokens "
                    "was reached.",
                    RuntimeWarning,
                )

            return content

        if response.status_code == 429:
            if retry_number < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** retry_number)
                time.sleep(delay)
                continue

            raise RuntimeError(
                "LLM rate limit exceeded after "
                f"{MAX_RETRIES} retries."
            )

        try:
            error_detail = response.json().get("error", {}).get(
                "message", response.text
            )
        except (ValueError, AttributeError):
            error_detail = response.text

        raise RuntimeError(
            f"LLM request failed with HTTP "
            f"{response.status_code}: {error_detail}"
        )

    raise RuntimeError("LLM request failed unexpectedly.")
