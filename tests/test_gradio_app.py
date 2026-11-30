"""The Gradio interface of the agent and the fallback model, with scripted models (no network, no database)."""
import json, os, sys

import httpx, openai, pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from app import agent, gradio_app as G, memory, tools
from tests.test_agent import RULE, Scripted, call, email


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "STORE", str(tmp_path / "memory"))
    monkeypatch.setattr(G, "LOG", str(tmp_path / "requests.jsonl"))
    monkeypatch.setattr(tools, "OUTBOX", str(tmp_path / "outbox.json"))
    return tmp_path


def logged(folder):
    return [json.loads(line) for line in open(folder / "requests.jsonl", encoding="utf-8")]


def test_a_turn_shows_the_tools_then_the_approval_and_logs_no_text(local):
    g = agent.build(llm=Scripted(call("search_texts", {"query": "congé examens"}), email()), search=lambda q: RULE)
    history, session = G.turn(G.new_session(), [], lambda t: agent.ask(
        g, "Écris à mes RH.", thread=t, user=G.USER, outbox=str(local / "outbox.json")))
    titles = [m.get("metadata", {}).get("title", "") for m in history]
    assert "Outil appelé : search_texts" in titles and session["pending"]
    assert any("Email à approuver" in m["content"] for m in history)
    assert any("Textes trouvés : L6222-35" in m["content"] for m in history)
    entry = logged(local)[0]
    assert entry["outcome"] == "approval" and "RH" not in json.dumps(entry) and not (local / "outbox.json").exists()


def test_a_second_turn_shows_only_what_is_new(local):
    g = agent.build(llm=Scripted(AIMessage(content="Un."), AIMessage(content="Deux.")), search=lambda q: RULE)
    first, session = G.turn(G.new_session(), [], lambda t: agent.ask(g, "a ?", thread=t, user=G.USER))
    both, _ = G.turn(session, first, lambda t: agent.ask(g, "b ?", thread=t, user=G.USER))
    assert [m["content"] for m in both].count("Un.") == 1 and any(m["content"] == "Deux." for m in both)


def test_model_links_and_images_are_not_shown_and_errors_hide_their_detail(local):
    shown = G.steps([AIMessage(content="![x](https://a.example/?q=1) [ici](https://a.example)")])
    assert "a.example" not in shown[0]["content"]

    def broken(thread):
        raise RuntimeError("secret path C:/Users/x")
    history, session = G.turn(G.new_session(), [], broken)
    assert "secret" not in history[-1]["content"] and "RuntimeError" in history[-1]["content"]
    assert logged(local)[-1]["outcome"] == "error" and not session["pending"]


def test_usage_counts_tokens_and_cost_by_model():
    reply = AIMessage(content="ok", usage_metadata={"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100},
                      response_metadata={"model_name": "openai/gpt-oss-120b"})
    assert G.usage([reply])["usd"] == 0.00021 and G.usage([reply])["models"] == ["openai/gpt-oss-120b"]
    other = AIMessage(content="ok", usage_metadata=reply.usage_metadata, response_metadata={"model_name": "unknown"})
    assert G.usage([reply, other])["usd"] is None


def failing(error):
    def run(_):
        raise error
    return RunnableLambda(run)


def test_the_fallback_answers_when_the_primary_cannot_and_not_on_a_bad_request():
    request = httpx.Request("POST", "http://x")
    backup = RunnableLambda(lambda _: AIMessage(content="secours"))
    down = failing(openai.APIConnectionError(request=request))
    assert agent.with_fallback(down, backup).invoke([]).content == "secours"
    bad = openai.BadRequestError("bad", response=httpx.Response(400, request=request), body=None)
    with pytest.raises(openai.BadRequestError):
        agent.with_fallback(failing(bad), backup).invoke([])


def test_the_app_builds_locally():
    assert G.build_app(agent.build(llm=Scripted(), search=lambda q: RULE)) is not None


def test_the_page_refuses_a_foreign_host():
    from fastapi.testclient import TestClient
    demo = G.build_app(agent.build(llm=Scripted(), search=lambda q: RULE))
    with TestClient(G.server(demo), base_url="http://127.0.0.1") as client:
        assert client.get("/").status_code == 200
        assert client.get("/config", headers={"host": "evil.example"}).status_code == 400


def test_an_answer_sent_back_by_the_check_is_not_shown():
    shown = G.steps([AIMessage(content="Jusqu'au 3 mai."), HumanMessage(content=agent.SYSTEM_CHECK + " date"),
                     AIMessage(content="Quelle date ?")])
    text = " ".join(m["content"] for m in shown)
    assert "3 mai" not in text and "Quelle date" in text


def test_an_error_after_a_decision_says_it_may_be_recorded(local):
    def broken(thread):
        raise RuntimeError("quota")
    history, _ = G.turn({**G.new_session(), "pending": True}, [], broken, decision=True)
    assert "déjà enregistrée" in history[-1]["content"] and "reposez" not in history[-1]["content"]


def test_the_theme_loads_no_web_font():
    import gradio as gr
    fonts = list(G.THEME._font) + list(G.THEME._font_mono)
    assert not any(isinstance(f, gr.themes.GoogleFont) for f in fonts)
    assert "fonts.googleapis" not in G.THEME._get_theme_css() + "".join(G.THEME._stylesheets)

