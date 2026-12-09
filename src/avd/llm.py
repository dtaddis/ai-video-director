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
from pathlib import Path
from urllib.parse import urlparse

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
CLAUDE_URL = "https://api.anthropic.com"
# Planning models offered in the cloud: (id, name, what it is like). The first is the default.
CLOUD_MODELS = [
    ("claude-opus-5-5", "Claude Opus 5.5", "the best balance of judgement and cost"),
    ("claude-sonnet-5-5", "Claude Sonnet 5.5", "faster and about half the price"),
    ("claude-fable-5-2", "Claude Fable 5.2", "Anthropic's most capable, about twice the price"),
]
OPENAI_URL = "https://api.openai.com/v1"
# OpenAI renames its models often, so once a key is saved the app also asks OpenAI which it has.
OPENAI_MODELS = [
    ("gpt-5.1", "GPT-5.1", "a reasoning model that has stayed available; newer ones are listed once your key is saved"),
]
# The services that may plan a film from the words. They never see a picture.
PROVIDERS = {
    "claude": {"company": "Anthropic", "url": CLAUDE_URL, "file": "anthropic.key", "env": "ANTHROPIC_API_KEY",
               "models": CLOUD_MODELS, "setting": "cloud_model"},
    "openai": {"company": "OpenAI", "url": OPENAI_URL, "file": "openai.key", "env": "OPENAI_API_KEY",
               "models": OPENAI_MODELS, "setting": "openai_model"},
}
MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,79}$")


def cloud_model(settings: dict, provider: str | None = None) -> str:
    """The model that plans for this provider (the project's own choice, or the first offered)."""
    info = PROVIDERS[provider or settings.get("planner_provider")]
    return settings.get(info["setting"]) or info["models"][0][0]


def key_file(provider: str = "claude") -> Path:
    """Where an API key typed into the app is kept: in your user folder, never in a project
    (projects are packed into files you may share)."""
    return Path(os.environ.get("AVD_CONFIG") or Path.home() / ".config" / "avd") / PROVIDERS[provider]["file"]


def cloud_key(provider: str = "claude") -> str | None:
    """A key saved through the app. Without one, the provider's SDK finds its own: the
    ANTHROPIC_API_KEY or OPENAI_API_KEY environment variable (or, for Claude, `ant auth login`)."""
    try:
        return key_file(provider).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def key_status(provider: str) -> str | None:
    """'saved', 'environment' or None: whether a key is to hand, never the key itself."""
    return "saved" if cloud_key(provider) else "environment" if os.environ.get(PROVIDERS[provider]["env"]) else None


_live: dict = {}


def cloud_models(provider: str, fresh: bool = False) -> list[dict]:
    """The models offered for a provider, as [{id, name, about}]. Once a key is to hand, the
    models the account can use are added (only the key is sent to ask). The answer is kept for
    ten minutes; `fresh` asks again now and raises LLMError if the service cannot be asked."""
    info = PROVIDERS[provider]
    offered = [{"id": m, "name": n, "about": a} for m, n, a in info["models"]]
    # Claude's SDK can also sign in through `ant auth login`, which leaves no key to see: try when asked.
    if not fresh and not key_status(provider):
        return offered
    import time

    key = cloud_key(provider) or os.environ.get(info["env"])
    seen = _live.get((provider, key))
    if fresh or not seen or time.time() - seen[0] > 600:
        try:
            listed = _anthropic_models(key) if provider == "claude" else _openai_models(key)
        except Exception as exc:  # noqa: BLE001  (no package, no network, a bad key: offer the usual names)
            if fresh:
                raise LLMError(_why_not_listed(info["company"], exc)) from None
            listed = []
        seen = (time.time(), listed)
        _live[(provider, key)] = seen
    known = {m["id"] for m in offered}
    return offered + [{"id": i, "name": n, "about": f"listed by {info['company']}"} for i, n in seen[1] if i not in known]


def _why_not_listed(company: str, exc: Exception) -> str:
    kind = type(exc).__name__
    if isinstance(exc, ImportError):
        return f"The {company} package is not installed."
    if kind in ("AuthenticationError", "PermissionDeniedError"):
        return f"{company} did not accept the key."
    if kind in ("APIConnectionError", "APITimeoutError"):
        return f"Could not reach {company}. Check the internet connection."
    if kind == "AnthropicError" or "credentials" in str(exc).lower() or "api_key" in str(exc).lower():
        return f"No {company} key to ask with. Paste one and save it first."
    return f"Could not ask {company} for its models ({kind})."


def _anthropic_models(key: str | None) -> list[tuple[str, str]]:
    """The Claude models this account can use, as (id, name), newest first (the order Anthropic gives)."""
    import anthropic

    client = anthropic.Anthropic(api_key=key, timeout=8, max_retries=0) if key else anthropic.Anthropic(timeout=8, max_retries=0)
    return [(m.id, getattr(m, "display_name", None) or m.id) for m in client.models.list()]


def _openai_models(key: str | None) -> list[tuple[str, str]]:
    """Chat models this OpenAI account can use, newest-looking first, as (id, name)."""
    import openai

    client = openai.OpenAI(api_key=key, timeout=8, max_retries=0) if key else openai.OpenAI(timeout=8, max_retries=0)
    ids = [m.id for m in client.models.list()]
    skip =("audio", "realtime", "tts", "transcribe", "image", "embedding", "search", "instruct", "moderation", "codex", "-mini-", "nano")
    ids = [i for i in ids if re.match(r"^(gpt-\d|o\d)", i) and not any(s in i for s in skip) and not re.search(r"-\d{4}-\d{2}-\d{2}$", i)]
    return [(i, i) for i in sorted(ids, key=lambda i: [int(n) for n in re.findall(r"\d+", i)][:2], reverse=True)]


def save_cloud_key(key: str | None, provider: str = "claude") -> None:
    _live.clear()
    f = key_file(provider)
    if not key:
        f.unlink(missing_ok=True)
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(key.strip(), encoding="utf-8")
    try:
        os.chmod(f, 0o600)
    except OSError:
        pass


class LLMError(RuntimeError):
    pass


@dataclass
class Endpoint:
    url: str  # Ollama: http://127.0.0.1:11434   OpenAI-compatible: https://host/v1
    model: str
    api_key: str | None = None
    allow_images: bool = True
    provider: str = "ollama"  # 'ollama' or OpenAI-style by address; 'claude' or 'openai' (their own APIs, text only)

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
    provider = settings.get("planner_provider")
    if provider in PROVIDERS:
        # Only words ever go: transcripts, descriptions written on this computer, dates and your notes.
        return Endpoint(PROVIDERS[provider]["url"], cloud_model(settings), cloud_key(provider), allow_images=False, provider=provider)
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
    if ep.provider == "claude":
        return _claude(ep, system, user, schema, timeout)
    if ep.provider == "openai":
        return _openai(ep, system, user, schema, timeout)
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


def _claude_schema(schema: dict) -> dict:
    """The schema without number limits, which structured outputs do not take; the app
    checks ratings and the like itself."""
    if isinstance(schema, dict):
        return {k: _claude_schema(v) for k, v in schema.items() if k not in ("minimum", "maximum")}
    if isinstance(schema, list):
        return [_claude_schema(v) for v in schema]
    return schema


def _claude(ep: Endpoint, system: str, user: str, schema: dict | None, timeout: float) -> dict | str:
    """One question to Claude through Anthropic's SDK. Text only: there is no way to pass pictures here."""
    try:
        import anthropic
    except ImportError:
        raise LLMError("Planning with Claude needs Anthropic's Python package. In the app's folder run: uv add anthropic") from None
    client = anthropic.Anthropic(api_key=ep.api_key, timeout=max(timeout, 1200)) if ep.api_key else anthropic.Anthropic(timeout=max(timeout, 1200))
    output = {"effort": "high"}  # planning a film is judgement work
    if schema:
        output["format"] = {"type": "json_schema", "schema": _claude_schema(schema)}
    try:
        # Streamed, as a whole tour's transcript is a long read and the answer can be long too.
        # If a safety check declines, Anthropic's servers retry on a fallback model.
        with client.beta.messages.stream(
            model=ep.model, max_tokens=64000, system=system, messages=[{"role": "user", "content": user}],
            output_config=output, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        ) as stream:
            message = stream.get_final_message()
    except anthropic.AuthenticationError:
        raise LLMError("Claude did not accept the API key. Check it in the Project tab, or sign in again with `ant auth login`.") from None
    except anthropic.PermissionDeniedError as exc:
        raise LLMError(f"Claude refused this account: {exc.message}") from None
    except anthropic.RateLimitError:
        raise LLMError("Claude is busy or this account's limit was reached. Try again in a minute.") from None
    except anthropic.APIStatusError as exc:
        raise LLMError(f"Claude: {exc.status_code} {exc.message}") from None
    except anthropic.APIConnectionError:
        raise LLMError("Could not reach Claude. Check the internet connection.") from None
    except anthropic.AnthropicError as exc:  # no credentials found, and the like
        raise LLMError(f"Claude could not be used: {exc}") from None
    if message.stop_reason == "refusal":
        raise LLMError("Claude declined to answer this part.")
    if message.stop_reason == "max_tokens":
        raise LLMError("Claude's answer was too long and was cut off.")
    text = "".join(b.text for b in message.content if b.type == "text")
    return parse_json(text) if schema else text.strip()


def _openai(ep: Endpoint, system: str, user: str, schema: dict | None, timeout: float) -> dict | str:
    """One question to an OpenAI model through OpenAI's SDK. Text only, like Claude."""
    try:
        import openai
    except ImportError:
        raise LLMError("Planning with OpenAI needs OpenAI's Python package. In the app's folder run: uv add openai") from None
    body = {"model": ep.model, "max_completion_tokens": 64000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "result", "schema": _claude_schema(schema), "strict": True}}
    try:
        client = openai.OpenAI(api_key=ep.api_key, timeout=max(timeout, 1200)) if ep.api_key else openai.OpenAI(timeout=max(timeout, 1200))
        try:
            reply = client.chat.completions.create(reasoning_effort="high", **body)  # planning a film is judgement work
        except openai.BadRequestError as exc:
            if "reasoning" not in str(exc).lower():
                raise
            reply = client.chat.completions.create(**body)  # a model that does not reason first
    except openai.AuthenticationError:
        raise LLMError("OpenAI did not accept the API key. Check it in the Project tab.") from None
    except openai.PermissionDeniedError as exc:
        raise LLMError(f"OpenAI refused this account: {exc.message}") from None
    except openai.RateLimitError as exc:
        raise LLMError(f"OpenAI is busy, or this account is out of credit or over its limit: {exc.message}") from None
    except openai.APIStatusError as exc:
        raise LLMError(f"OpenAI: {exc.status_code} {exc.message}") from None
    except openai.APIConnectionError:
        raise LLMError("Could not reach OpenAI. Check the internet connection.") from None
    except openai.OpenAIError as exc:  # no key found, and the like
        raise LLMError(f"OpenAI could not be used: {exc}") from None
    choice = reply.choices[0]
    if getattr(choice.message, "refusal", None):
        raise LLMError("The OpenAI model declined to answer this part.")
    if choice.finish_reason == "length":
        raise LLMError("The OpenAI model's answer was too long and was cut off.")
    text = choice.message.content or ""
    return parse_json(text) if schema else text.strip()


def obj(**props) -> dict:
    """A strict JSON schema for an object whose every property is required."""
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
