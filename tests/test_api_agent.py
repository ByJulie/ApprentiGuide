import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app import agent, memory
from tests.test_agent import RULE, Scripted, call, email

from app import gradio_app  # noqa: F401  puts app/ on the path
import api
import api_agent


@pytest.fixture
def scripted(tmp_path, monkeypatch):
    monkeypatch.setattr(memory, "STORE", str(tmp_path / "memory"))
    monkeypatch.setattr(api_agent.ui, "LOG", str(tmp_path / "requests.jsonl"))
    api_agent.CHATS.clear()

    def use(*replies):
        llm = Scripted(*replies)
        monkeypatch.setattr(api_agent, "_graph", agent.build(llm=llm, search=lambda q: RULE))
        return llm
    return use


def send(history, chat, shown=None):
    """A message as Open WebUI sends it: the history and the answer displayed above (by default the draft)."""
    if shown is None:
        pending = next((c["pending"] for c in api_agent.CHATS.values() if c["pending"]), None)
        shown = api_agent.email_question(pending) if pending else ""
    return api_agent.reply(history, chat, shown)


def outbox():
    from app import tools
    try:
        with open(tools.OUTBOX, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []


ASK = "Écris un email à mes RH pour mes congés d'examen"


def paused(scripted):
    scripted(call("search_texts", {"query": "congé"}), email(), AIMessage(content="Fait."))
    steps, answer = api_agent.reply([ASK], "chat1")
    assert steps == ["Outil appelé : search_texts", "Outil appelé : send_email"]
    assert "Email à approuver" in answer and outbox() == []


@pytest.mark.parametrize("word, decision", [("Oui.", "approved"), ("non", "refused")])
def test_the_typed_word_decides_the_email(scripted, word, decision):
    paused(scripted)
    send([ASK, word], "chat1")
    assert [r["decision"] for r in outbox()] == [decision]
    assert api_agent.CHATS["chat1"]["pending"] is None


def test_another_answer_keeps_the_email_waiting(scripted):
    paused(scripted)
    _, answer = send([ASK, "oui mais change l'objet"], "chat1")
    assert "oui" in answer and outbox() == [] and api_agent.CHATS["chat1"]["pending"]


@pytest.mark.parametrize("chat, history", [("chat2", [ASK, "oui"]), ("chat1", ["autre question", "oui"]),
                                           (None, [ASK, "oui"])])
def test_oui_from_another_or_changed_conversation_approves_nothing(scripted, chat, history):
    paused(scripted)

    scripted(AIMessage(content="Que voulez-vous ?"))
    send(history, chat)
    assert outbox() == []


def test_oui_under_an_older_draft_approves_nothing(scripted):
    paused(scripted)
    _, answer = send([ASK, "oui"], "chat1", shown="Email à approuver\n\nRéférence du brouillon : `ancien`")
    assert outbox() == [] and "Référence du brouillon" in answer
    send([ASK, "oui", "oui"], "chat1", shown=answer)
    assert [r["decision"] for r in outbox()] == ["approved"]


def test_distress_gets_the_help_message_while_an_email_waits(scripted):
    paused(scripted)
    _, answer = send([ASK, "Je pense à en finir"], "chat1")
    assert "3114" in answer and outbox() == [] and api_agent.CHATS["chat1"]["pending"]


@pytest.mark.parametrize("wanted", [False, True])
def test_the_langfuse_keys_stay_only_when_traces_are_asked(monkeypatch, wanted):
    import os
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "fake")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "fake")
    api_agent.ui.set_tracing(wanted)
    assert ("LANGFUSE_PUBLIC_KEY" in os.environ) is wanted and ("LANGFUSE_SECRET_KEY" in os.environ) is wanted


def test_an_id_no_search_returned_is_flagged(scripted):
    scripted(call("search_texts", {"query": "congé"}),
             AIMessage(content="5 jours [L6222\u201135], article L 6222-35, voir aussi L9999-1 et (F1234)."))
    _, answer = api_agent.reply(["Combien de jours ?"], "chat1")
    assert answer.split("Citation non vérifiée")[1].split("\n")[0].endswith(": L9999-1, F1234")


def test_the_api_lists_and_serves_the_agent(scripted):
    scripted(AIMessage(content="Bonjour ![x](https://attacker/?q=1)"))
    client = TestClient(api.app, base_url="http://127.0.0.1")
    assert api_agent.MODEL_ID in [m["id"] for m in client.get("/v1/models").json()["data"]]
    body = {"model": api_agent.MODEL_ID, "stream": True, "messages": [{"role": "user", "content": "Salut"}]}
    text = client.post("/v1/chat/completions", json=body, headers={"X-OpenWebUI-Chat-Id": "c"}).text
    assert "Bonjour" in text and "attacker" not in text and "[DONE]" in text
    events = [json.loads(line[6:])["event"] for line in text.splitlines() if "\"event\"" in line]
    assert events and all(e["type"] == "status" and e["data"]["description"] for e in events)


def test_the_third_model_answers_when_the_two_first_fail():
    import openai
    import httpx
    from langchain_core.runnables import RunnableLambda

    def down(_):
        raise openai.APIConnectionError(request=httpx.Request("POST", "http://127.0.0.1:9"))
    chain = agent.with_fallback(RunnableLambda(down), RunnableLambda(down), RunnableLambda(lambda _: "local"))
    assert chain.invoke("x") == "local"


def test_the_chain_tries_each_key_then_the_small_model_then_the_local_one(monkeypatch):
    from app import pipeline
    for i, env in enumerate(["GROQ_API_KEY"] + [f"GROQ_API_KEY_{n}" for n in range(2, 7)], 1):
        monkeypatch.setenv(env, f"fake{i}")
    chain = agent.default_llm(fallback=True)
    links = [(r.bound.model_name, r.bound.openai_api_key.get_secret_value()) for r in [chain.runnable, *chain.fallbacks]]
    big, small = pipeline.CFG["model"]["name"], pipeline.CFG["model"]["fallback"]
    keys = ["fake1", "fake2", "fake3", "fake4"]          # 5 and 6 are kept out of the chain
    assert links == [(big, k) for k in keys] + [(small, k) for k in keys] + [("apprentiguide-local", "ollama")]
