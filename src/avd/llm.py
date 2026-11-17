"""Talking to language models.

By default everything goes to Ollama on this computer, so nothing leaves it. A
different service can be configured for the planning step, which only ever sends
text. Pictures are refused for any address that is not this computer unless the
project explicitly allows it."""
from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlparse

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


class LLMError(RuntimeError):
    pass


@dataclass
class Endpoint:
    url: str  # Ollama: http://127.0.0.1:11434   OpenAI-compatible: https://host/v1
    model: str
    api_key: str | None = None
    allow_images: bool = True

    @property
    def is_local(self) -> bool:
        return (urlparse(self.url).hostname or "") in LOCAL_HOSTS

    @property
    def is_ollama(self) -> bool:
        """Ollama's own API is used when the address does not end in /v1; it lets us
        set the context size, which the OpenAI-style API cannot."""
        return not urlparse(self.url).path.rstrip("/").endswith("/v1")


def endpoint(settings: dict, purpose: str) -> Endpoint:
    """Where to send requests for 'vision' (frames and photos) or 'planner' (text only)."""
    local = settings.get("llm_url") or "http://127.0.0.1:11434"
    if purpose == "vision":
        ep = Endpoint(local, settings["vision_model"])
        ep.allow_images = ep.is_local or bool(settings.get("allow_cloud_vision"))
        return ep
    url = settings.get("planner_url") or local
    key = settings.get("planner_api_key") or os.environ.get("AVD_PLANNER_KEY")
    return Endpoint(url, settings["planner_model"], key, allow_images=False)


def local_models(settings: dict) -> list[dict]:
    """The models installed in the local Ollama, largest first, as [{name, gb}]; empty if it is not running."""
    import urllib.request

    url = (settings.get("llm_url") or "http://127.0.0.1:11434").rstrip("/") + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            tags = json.loads(r.read().decode()).get("models", [])
    except (OSError, ValueError):
        return []
    return sorted(({"name": m["name"], "gb": round(m.get("size", 0) / 1e9, 1)} for m in tags), key=lambda m: -m["gb"])


def _post(url: str, body: dict, api_key: str | None, timeout: float) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise LLMError(f"{exc.code} from {urlparse(url).netloc}: {detail}") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise LLMError(f"Could not reach the model at {urlparse(url).netloc}: {getattr(exc, 'reason', exc)}") from None


def parse_json(text: str) -> dict:
    """The JSON object in a model's reply, tolerating thinking blocks and stray prose."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except ValueError:
            pass
    raise LLMError(f"The model did not return valid JSON: {text[:200]!r}")


def chat(ep: Endpoint, system: str, user: str, images: list[bytes] | None = None, schema: dict | None = None,
         temperature: float = 0.2, max_tokens: int = 1024, num_ctx: int = 8192, timeout: float = 600,
         think: bool | None = None) -> dict | str:
    """One question, one answer. With `schema`, the reply is parsed JSON matching it."""
    images = images or []
    if images and not ep.allow_images:
        raise LLMError(f"Refusing to send pictures to {urlparse(ep.url).netloc}: only a model on this computer may see your footage.")
    if ep.is_ollama:
        message = {"role": "user", "content": user}
        if images:
            message["images"] = [base64.b64encode(i).decode() for i in images]
        body = {
            "model": ep.model, "stream": False, "keep_alive": "15m",
            "messages": [{"role": "system", "content": system}, message],
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": num_ctx},
        }
        if schema:
            body["format"] = schema
        if think is not None:
            body["think"] = think  # only when asked: some models answer nothing at all with thinking switched off
        # Some models reason before they answer, and that reasoning is counted against
        # the reply length; give it room so the answer itself is not cut off.
        body["options"]["num_predict"] = max_tokens + 3000
        reply = _post(ep.url.rstrip("/") + "/api/chat", body, ep.api_key, timeout)
        text = reply.get("message", {}).get("content", "")
        if not text.strip() and reply.get("done_reason") == "length":
            raise LLMError(f"{ep.model} ran out of room before answering; try a non-thinking ('instruct') model.")
    else:
        content: list | str = user
        if images:
            content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(i).decode()}} for i in images]
        body = {"model": ep.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        if (urlparse(ep.url).hostname or "").endswith("openai.com"):
            body["max_completion_tokens"] = max(max_tokens, 4096)  # newer models count their reasoning here too
        else:
            body.update(max_tokens=max_tokens, temperature=temperature)
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "result", "schema": schema, "strict": True}}
        reply = _post(ep.url.rstrip("/") + "/chat/completions", body, ep.api_key, timeout)
        text = reply["choices"][0]["message"].get("content") or ""
    return parse_json(text) if schema else text.strip()


def obj(**props) -> dict:
    """A strict JSON schema for an object whose every property is required."""
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
