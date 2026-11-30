
import json
import time
from pathlib import Path

import mock_llm

ROOT = Path(__file__).resolve().parents[1]

API_URL = mock_llm.URL
API_HEADERS = {
    "Authorization": "Bearer offline-capstone-token",
    "Content-Type": "application/json"
}

MODEL_NAME = "mock-gpt-capstone"

USAGE = {
    "total_calls": 0,
    "successful_calls": 0,
    "failed_calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "retries": 0
}


def reset_usage():
    mock_llm.reset()
    for key in USAGE:
        USAGE[key] = 0


def chat_completion(
    system_prompt,
    user_prompt=None,
    max_tokens=300,
    retries=3,
    conversation_messages=None
):
    """Send a request with optional conversation history."""

    if conversation_messages is None:
        conversation_messages = [
            {"role": "user", "content": user_prompt or ""}
        ]

    messages = [
        {"role": "system", "content": system_prompt}
    ] + conversation_messages

    for attempt in range(retries + 1):
        USAGE["total_calls"] += 1

        try:
            response = mock_llm.post(
                API_URL,
                headers=API_HEADERS,
                json={
                    "model": MODEL_NAME,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": max_tokens
                },
                timeout=30
            )

            if response.status_code == 429:
                USAGE["retries"] += 1

                if attempt < retries:
                    time.sleep(0.1 * (attempt + 1))
                    continue

                USAGE["failed_calls"] += 1
                return None

            if response.status_code != 200:
                USAGE["failed_calls"] += 1
                return None

            body = response.json()
            content = body["choices"][0]["message"]["content"]

            USAGE["successful_calls"] += 1
            USAGE["prompt_tokens"] += body["usage"]["prompt_tokens"]
            USAGE["completion_tokens"] += body["usage"]["completion_tokens"]

            return content

        except (KeyError, TypeError, ValueError):
            USAGE["failed_calls"] += 1
            return None

    USAGE["failed_calls"] += 1
    return None


def save_usage():
    output_dir = ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / "llm_usage.json"

    with open(path, "w", encoding="utf-8") as file:
        json.dump(USAGE, file, indent=4)

    return path


if __name__ == "__main__":
    reset_usage()

    result = chat_completion(
        "You are a helpful assistant.",
        "Test the offline mock LLM."
    )

    print("LLM response:", result)
    print("Usage:", USAGE)
    save_usage()
