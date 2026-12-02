"""Shared helpers for talking to the local Ollama server."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from app.core import config


class OllamaError(RuntimeError):
    """Ollama is unreachable, a model is missing, or a request failed."""


class LLMError(OllamaError):
    """The chat/generation model failed."""


def list_ollama_models(base_url: str = config.OLLAMA_BASE_URL) -> set[str]:
    """Return the model names installed in Ollama (raises OllamaError if unreachable)."""
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=config.OLLAMA_TIMEOUT) as resp:
            payload = json.load(resp)
    except urllib.error.URLError as exc:
        raise OllamaError(
            f"Cannot reach Ollama at {base_url} ({getattr(exc, 'reason', exc)}). "
            "Start it with `ollama serve` (or launch the Ollama app) and try again."
        ) from exc
    except (TimeoutError, json.JSONDecodeError) as exc:
        raise OllamaError(f"Ollama at {base_url} did not respond correctly: {exc}") from exc

    names = {m.get("name", "") for m in payload.get("models", [])}
    names |= {m.get("model", "") for m in payload.get("models", [])}
    names.discard("")
    return names


def model_installed(model: str, installed: set[str]) -> bool:
    # "nomic-embed-text" should match "nomic-embed-text:latest"
    if model in installed:
        return True
    if ":" not in model:
        return f"{model}:latest" in installed
    return False


def ensure_ollama_model(model: str, base_url: str = config.OLLAMA_BASE_URL,
                        error_cls: type[OllamaError] = OllamaError) -> None:
    """Raise ``error_cls`` with an actionable message if ``model`` isn't installed."""
    try:
        installed = list_ollama_models(base_url)
    except OllamaError as exc:
        raise error_cls(str(exc)) from exc
    if not model_installed(model, installed):
        listing = ", ".join(sorted(installed)) or "none"
        raise error_cls(
            f"Model '{model}' is not installed in Ollama. "
            f"Run `ollama pull {model}`. Installed models: {listing}."
        )


def get_chat_model(temperature: float = config.LLM_TEMPERATURE) -> ChatOllama:
    options = {}
    if config.LLM_REASONING is not None:
        options["reasoning"] = config.LLM_REASONING
    return ChatOllama(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=temperature,
        num_ctx=config.LLM_NUM_CTX,
        num_predict=config.LLM_MAX_TOKENS,
        client_kwargs={"timeout": config.LLM_TIMEOUT},
        **options,
    )


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def generate(system_prompt: str, user_prompt: str,
             temperature: float = config.LLM_TEMPERATURE,
             examples: list[tuple[str, str]] | None = None) -> str:
    """Generate one reply; ``examples`` are (user, assistant) few-shot pairs."""
    messages = [SystemMessage(content=system_prompt)]
    for user_text, assistant_text in examples or []:
        messages += [HumanMessage(content=user_text), AIMessage(content=assistant_text)]
    messages.append(HumanMessage(content=user_prompt))
    try:
        reply = get_chat_model(temperature).invoke(messages)
    except Exception as exc:  # httpx/ollama raise a variety of error types
        # Turn a vague transport/404 error into a precise one when possible.
        ensure_ollama_model(config.LLM_MODEL, error_cls=LLMError)
        raise LLMError(
            f"Generation request to Ollama model '{config.LLM_MODEL}' failed "
            f"({type(exc).__name__}: {exc})."
        ) from exc
    # Safety net in case a reasoning model still emits its thinking inline.
    return _THINK_RE.sub("", str(reply.content)).strip()
