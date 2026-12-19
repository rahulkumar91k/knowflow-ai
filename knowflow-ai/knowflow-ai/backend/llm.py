"""Thin client for the local Ollama server (plain HTTP, no SDK needed)."""
import json

import requests

from . import config


class LLMError(Exception):
    """Raised with a message that is safe to show to the user."""


def status() -> dict:
    try:
        r = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        names = [m["name"] for m in r.json().get("models", [])]
        ready = config.LLM_MODEL in names or f"{config.LLM_MODEL}:latest" in names
        return {"running": True, "model": config.LLM_MODEL, "model_ready": ready}
    except requests.RequestException:
        return {"running": False, "model": config.LLM_MODEL, "model_ready": False}


def stream_chat(messages, num_predict=None):
    """Yield answer tokens one by one."""
    options = {"temperature": config.TEMPERATURE, "num_ctx": 4096}
    if num_predict:
        options["num_predict"] = num_predict
    payload = {"model": config.LLM_MODEL, "messages": messages, "stream": True, "options": options}
    try:
        with requests.post(f"{config.OLLAMA_URL}/api/chat", json=payload, stream=True,
                           timeout=(5, config.LLM_TIMEOUT)) as r:
            if r.status_code == 404:
                raise LLMError(f"Model '{config.LLM_MODEL}' is not installed. Run: ollama pull {config.LLM_MODEL}")
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("error"):
                    raise LLMError(obj["error"])
                token = obj.get("message", {}).get("content", "")
                if token:
                    yield token
                if obj.get("done"):
                    break
    except requests.ConnectionError as exc:
        raise LLMError(f"Cannot reach Ollama at {config.OLLAMA_URL}. Start it with: ollama serve") from exc
    except requests.Timeout as exc:
        raise LLMError("The model took too long to respond. Try a smaller model or a shorter question.") from exc
    except requests.RequestException as exc:
        raise LLMError(f"Ollama request failed: {exc}") from exc


def complete(messages, num_predict=64) -> str:
    return "".join(stream_chat(messages, num_predict=num_predict))
