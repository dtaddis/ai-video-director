"""Planning with Claude: words only, never pictures; the key stays out of the project."""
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

    def __init__(self, api_key=None, timeout=None):
        self.api_key = api_key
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
    FakeAnthropic.sent = []
    FakeAnthropic.stop = "end_turn"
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
    proj.settings.update(telling="story", planner_provider="claude")
    result = script.write(con, proj.settings, "A documentary.")
    assert result["parts"] == 1 and result["model"] == "claude-opus-5-5"
    assert "claude" in asked
    assert result["approach"] == "" and result["considered"][0]["chosen"]


def test_the_key_stays_out_of_the_project(film, claude, tmp_path):  # noqa: F811
    proj, con, first = film
    client = TestClient(create_app(proj.root.parent, proj))
    assert client.get("/api/models").json()["key"] is None
    assert client.post("/api/cloud/key", json={"key": "not a key"}).status_code == 400
    assert client.post("/api/cloud/key", json={"key": "sk-ant-abc"}).json() == {"key": "saved"}
    out = client.get("/api/models").json()
    assert out["key"] == "saved" and "sk-ant-abc" not in json.dumps(out)
    assert [m["id"] for m in out["cloud"]][0] == "claude-opus-5-5"
    assert "sk-ant-abc" not in (proj.root / "project.json").read_text(encoding="utf-8")
    assert (tmp_path / "config" / "anthropic.key").read_text(encoding="utf-8") == "sk-ant-abc"
    assert client.post("/api/settings", json={"planner_provider": "elsewhere"}).status_code == 400
    assert client.post("/api/settings", json={"planner_provider": "claude", "cloud_model": "claude-sonnet-5-5"}).status_code == 200
    assert client.get("/api/smart").json()["planner_model"] == "claude-sonnet-5-5"
    assert client.post("/api/cloud/key", json={"key": None}).json() == {"key": None}


def test_full_script_shot_by_shot(film, monkeypatch):  # noqa: F811
    proj, con, first = film
    monkeypatch.setattr(llm, "chat", fake_model([]))
    proj.settings.update(telling="story")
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
