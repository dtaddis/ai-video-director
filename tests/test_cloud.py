"""Planning with Claude or OpenAI: words only, never pictures; the key stays out of the project."""
import json
import sys
import types

import pytest
from fastapi.testclient import TestClient

from avd import llm, script
from avd.server import create_app

from test_film import film  # noqa: F401  (fixture)
from test_story import fake_model


class FakeAnthropic:
    """Stands in for Anthropic's SDK: records each request and answers from `reply`."""
    sent: list = []
    reply = "{}"
    stop = "end_turn"

    listed = [("claude-opus-5-5", "Claude Opus 5.5"), ("claude-haiku-5-5", "Claude Haiku 5.5")]
    refuse_key = False

    def __init__(self, api_key=None, timeout=None, max_retries=None):
        self.api_key = api_key

        def models_list():
            if FakeAnthropic.refuse_key:
                raise sys.modules["anthropic"].AuthenticationError("invalid x-api-key")
            return [types.SimpleNamespace(id=i, display_name=n) for i, n in FakeAnthropic.listed]

        self.models = types.SimpleNamespace(list=models_list)
        outer = self

        class Stream:
            def __init__(self, kw):
                FakeAnthropic.sent.append({"key": outer.api_key, **kw})

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def get_final_message(self):
                return types.SimpleNamespace(stop_reason=FakeAnthropic.stop,
                                             content=[types.SimpleNamespace(type="thinking", thinking=""), types.SimpleNamespace(type="text", text=FakeAnthropic.reply)])

        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(stream=lambda **kw: Stream(kw)))


@pytest.fixture
def claude(monkeypatch, tmp_path):
    module = types.ModuleType("anthropic")
    module.Anthropic = FakeAnthropic
    for name in ("AnthropicError", "APIStatusError", "APIConnectionError", "AuthenticationError", "PermissionDeniedError", "RateLimitError"):
        setattr(module, name, type(name, (Exception,), {}))
    monkeypatch.setitem(sys.modules, "anthropic", module)
    monkeypatch.setenv("AVD_CONFIG", str(tmp_path / "config"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)  # this computer may have one: tests never reach OpenAI
    FakeAnthropic.sent = []
    FakeAnthropic.stop = "end_turn"
    FakeAnthropic.refuse_key = False
    llm._live.clear()
    return FakeAnthropic


def test_claude_gets_words_and_never_pictures(claude):
    settings = {"planner_provider": "claude", "cloud_model": "claude-opus-5-5", "planner_model": "qwen3:30b", "vision_model": "x"}
    ep = llm.endpoint(settings, "planner")
    assert (ep.provider, ep.model, ep.allow_images, ep.is_local) == ("claude", "claude-opus-5-5", False, False)
    assert llm.endpoint(settings, "vision").is_local  # watching stays on this computer whatever plans
    with pytest.raises(llm.LLMError, match="Refusing to send pictures"):
        llm.chat(ep, "sys", "words", images=[b"\xff\xd8"])
    assert claude.sent == []

    claude.reply = '{"rating": 4}'
    schema = llm.obj(rating={"type": "integer", "minimum": 1, "maximum": 5})
    assert llm.chat(ep, "You plan films.", "What was said.", schema=schema) == {"rating": 4}
    (req,) = claude.sent
    assert req["model"] == "claude-opus-5-5" and req["system"] == "You plan films."
    assert req["messages"] == [{"role": "user", "content": "What was said."}]  # plain text, nothing else
    fmt = req["output_config"]["format"]["schema"]
    assert "minimum" not in json.dumps(fmt) and fmt["required"] == ["rating"]
    assert req["key"] is None  # no key saved: the SDK finds its own

    llm.save_cloud_key("sk-test-123")
    llm.chat(llm.endpoint(settings, "planner"), "s", "u")
    assert claude.sent[-1]["key"] == "sk-test-123"
    claude.stop = "refusal"
    with pytest.raises(llm.LLMError, match="declined"):
        llm.chat(ep, "s", "u", schema=schema)


def test_claude_reads_the_whole_trip_at_once(film, claude, monkeypatch):  # noqa: F811
    proj, con, first = film
    asked = []
    chat = fake_model(asked)
    monkeypatch.setattr(llm, "chat", lambda ep, *a, **kw: (asked.append(ep.provider), chat(ep, *a, **kw))[1])
    proj.settings.update(telling="story", exact_cuts=False, planner_provider="claude")
    result = script.write(con, proj.settings, "A documentary.")
    assert result["parts"] == 1 and result["model"] == "claude-opus-5-5"
    assert "claude" in asked
    assert result["approach"] == "" and result["considered"][0]["chosen"]


def test_the_key_stays_out_of_the_project(film, claude, tmp_path):  # noqa: F811
    proj, con, first = film
    client = TestClient(create_app(proj.root.parent, proj))
    assert client.get("/api/models").json()["clouds"]["claude"]["key"] is None
    assert client.post("/api/cloud/key", json={"key": "not a key"}).status_code == 400
    assert client.post("/api/cloud/key", json={"key": "sk-x", "provider": "elsewhere"}).status_code == 400
    assert client.post("/api/cloud/key", json={"key": "sk-ant-abc"}).json() == {"key": "saved"}
    out = client.get("/api/models").json()
    assert out["clouds"]["claude"]["key"] == "saved" and "sk-ant-abc" not in json.dumps(out)
    assert out["clouds"]["openai"]["key"] is None  # each service keeps its own key
    assert [m["id"] for m in out["clouds"]["claude"]["models"]][0] == "claude-opus-5-5"
    assert "sk-ant-abc" not in (proj.root / "project.json").read_text(encoding="utf-8")
    assert (tmp_path / "config" / "anthropic.key").read_text(encoding="utf-8") == "sk-ant-abc"
    assert client.post("/api/settings", json={"planner_provider": "elsewhere"}).status_code == 400
    assert client.post("/api/settings", json={"planner_provider": "claude", "cloud_model": "claude-sonnet-5-5"}).status_code == 200
    assert client.get("/api/smart").json()["planner_model"] == "claude-sonnet-5-5"
    # A model Anthropic listed for the key, beyond the three described, can be chosen too.
    assert client.post("/api/settings", json={"cloud_model": "claude-haiku-5-5"}).status_code == 200
    assert client.post("/api/settings", json={"cloud_model": "claude; rm"}).status_code == 400
    assert client.post("/api/cloud/key", json={"key": None}).json() == {"key": None}


def test_full_script_shot_by_shot(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    monkeypatch.setattr(llm, "chat", fake_model([]))
    proj.settings.update(telling="story", exact_cuts=False)
    proj.save()
    script.write(con, proj.settings, "x")
    from avd import edit
    edit.build(con, proj.root, proj.settings)
    client = TestClient(create_app(proj.root.parent, proj))
    d = client.get("/api/script/full").json()
    talk = [s for s in d["shots"] if s["role"] == "talk"]
    assert len(talk) == 1 and talk[0]["said"] == "hello there look at this one"
    assert talk[0]["chapter"] == "Arriving" and talk[0]["passage"]["topic"] == "Greeting"
    assert d["script"]["outline"] == "Hello, then a look around." and d["script"]["considered"]
    starts = [s["at"] for s in d["shots"]]
    assert starts == sorted(starts) and d["seconds"] == pytest.approx(sum(s["seconds"] for s in d["shots"]) + (proj.settings["start_card_seconds"] if proj.settings.get("start_card") else 0), abs=0.05)


class FakeOpenAI:
    """Stands in for OpenAI's SDK: records each request and answers from `reply`."""
    sent: list = []
    reply = "{}"
    finish = "stop"
    refusal = None
    listed = ["gpt-6.1", "gpt-5.1", "gpt-6.1-2026-10-26", "gpt-image-2", "text-embedding-3-large", "o5"]
    no_reasoning = False

    def __init__(self, api_key=None, timeout=None, max_retries=None):
        self.api_key = api_key

        def create(**kw):
            FakeOpenAI.sent.append({"key": self.api_key, **kw})
            if FakeOpenAI.no_reasoning and "reasoning_effort" in kw:
                raise sys.modules["openai"].BadRequestError("Unsupported parameter: 'reasoning_effort'")
            message = types.SimpleNamespace(content=FakeOpenAI.reply, refusal=FakeOpenAI.refusal)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason=FakeOpenAI.finish)])

        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
        self.models = types.SimpleNamespace(list=lambda: [types.SimpleNamespace(id=i) for i in FakeOpenAI.listed])


@pytest.fixture
def openai(monkeypatch, tmp_path):
    module = types.ModuleType("openai")
    module.OpenAI = FakeOpenAI
    module.OpenAIError = type("OpenAIError", (Exception,), {})
    module.APIConnectionError = type("APIConnectionError", (module.OpenAIError,), {})
    module.APIStatusError = type("APIStatusError", (module.OpenAIError,), {"status_code": 400, "message": "bad"})
    for name in ("BadRequestError", "AuthenticationError", "PermissionDeniedError", "RateLimitError"):
        setattr(module, name, type(name, (module.APIStatusError,), {}))
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setenv("AVD_CONFIG", str(tmp_path / "config"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm._live.clear()
    FakeOpenAI.sent, FakeOpenAI.finish, FakeOpenAI.refusal, FakeOpenAI.no_reasoning = [], "stop", None, False
    return FakeOpenAI


def test_openai_gets_words_and_never_pictures(openai):
    settings = {"planner_provider": "openai", "openai_model": "gpt-6.1", "planner_model": "qwen3:30b", "vision_model": "x"}
    ep = llm.endpoint(settings, "planner")
    assert (ep.provider, ep.model, ep.allow_images, ep.is_local) == ("openai", "gpt-6.1", False, False)
    assert llm.endpoint(settings, "vision").is_local
    with pytest.raises(llm.LLMError, match="Refusing to send pictures"):
        llm.chat(ep, "sys", "words", images=[b"\xff\xd8"])
    assert openai.sent == []

    openai.reply = '{"rating": 4}'
    schema = llm.obj(rating={"type": "integer", "minimum": 1, "maximum": 5})
    assert llm.chat(ep, "You plan films.", "What was said.", schema=schema) == {"rating": 4}
    (req,) = openai.sent
    assert req["model"] == "gpt-6.1" and req["reasoning_effort"] == "high"
    assert req["messages"] == [{"role": "system", "content": "You plan films."}, {"role": "user", "content": "What was said."}]
    fmt = req["response_format"]["json_schema"]
    assert fmt["strict"] and "minimum" not in json.dumps(fmt) and fmt["schema"]["required"] == ["rating"]
    assert req["key"] is None  # no key saved: the SDK finds its own

    llm.save_cloud_key("sk-openai-1", "openai")
    assert llm.cloud_key("claude") is None and llm.cloud_key("openai") == "sk-openai-1"
    openai.no_reasoning = True  # a model that does not reason first is asked again without it
    assert llm.chat(llm.endpoint(settings, "planner"), "s", "u", schema=schema) == {"rating": 4}
    assert openai.sent[-1]["key"] == "sk-openai-1" and "reasoning_effort" not in openai.sent[-1]
    openai.refusal = "No."
    with pytest.raises(llm.LLMError, match="declined"):
        llm.chat(ep, "s", "u", schema=schema)
    openai.refusal, openai.finish = None, "length"
    with pytest.raises(llm.LLMError, match="cut off"):
        llm.chat(ep, "s", "u", schema=schema)


def test_openai_reads_the_whole_trip_at_once(film, openai, monkeypatch):  # noqa: F811
    proj, con, first = film
    asked = []
    chat = fake_model(asked)
    monkeypatch.setattr(llm, "chat", lambda ep, *a, **kw: (asked.append(ep.provider), chat(ep, *a, **kw))[1])
    proj.settings.update(telling="story", exact_cuts=False, planner_provider="openai", openai_model="gpt-6.1")
    result = script.write(con, proj.settings, "A documentary.")
    assert result["parts"] == 1 and result["model"] == "gpt-6.1" and "openai" in asked


def test_openai_models_listed_once_a_key_is_saved(film, openai):  # noqa: F811
    proj, con, first = film
    client = TestClient(create_app(proj.root.parent, proj))
    r = client.post("/api/settings", json={"planner_provider": "openai", "openai_model": " gpt-6.1 "})
    assert r.status_code == 200 and r.json()["openai_model"] == "gpt-6.1"
    assert client.post("/api/settings", json={"openai_model": "gpt 6; rm"}).status_code == 400
    out = client.get("/api/models").json()["clouds"]["openai"]
    assert [m["id"] for m in out["models"]] == ["gpt-5.1"] and out["key"] is None  # no key: nothing is asked
    assert client.post("/api/cloud/key", json={"key": "sk-openai-2", "provider": "openai"}).json() == {"key": "saved"}
    out = client.get("/api/models").json()
    ids = [m["id"] for m in out["clouds"]["openai"]["models"]]
    assert ids == ["gpt-5.1", "gpt-6.1", "o5"]  # chat models only, no dated copies, newest first
    assert out["clouds"]["openai"]["key"] == "saved" and "sk-openai-2" not in json.dumps(out)
    assert out["clouds"]["claude"]["key"] is None
    assert client.get("/api/smart").json()["planner_model"] == "gpt-6.1"
    assert "sk-openai-2" not in (proj.root / "project.json").read_text(encoding="utf-8")

    # Query models asks again at once, past the ten minutes the list is otherwise kept.
    openai.listed = ["gpt-7"]
    r = client.post("/api/cloud/models", json={"provider": "openai"}).json()
    assert [m["id"] for m in r["models"]] == ["gpt-5.1", "gpt-7"] and r["listed"] == 1 and r["model"] == "gpt-6.1"


def test_query_claude_models(film, claude):  # noqa: F811
    proj, con, first = film
    client = TestClient(create_app(proj.root.parent, proj))
    client.post("/api/settings", json={"planner_provider": "claude"})
    out = client.get("/api/models").json()["clouds"]["claude"]
    assert len(out["models"]) == 3  # no key to hand: nothing is asked until you say so
    claude.refuse_key = True
    r = client.post("/api/cloud/models", json={"provider": "claude"})
    assert r.status_code == 502 and "did not accept the key" in r.json()["detail"]
    claude.refuse_key = False
    client.post("/api/cloud/key", json={"key": "sk-ant-1", "provider": "claude"})
    r = client.post("/api/cloud/models", json={"provider": "claude"}).json()
    ids = [m["id"] for m in r["models"]]
    assert ids[:3] == ["claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2"] and ids[3:] == ["claude-haiku-5-5"]
    assert r["models"][3]["name"] == "Claude Haiku 5.5" and r["listed"] == 1 and r["key"] == "saved"
    assert client.post("/api/cloud/models", json={"provider": "nope"}).status_code == 400
