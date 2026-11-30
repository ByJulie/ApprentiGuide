"""The agent as a second model of the API, for Open WebUI (Agentic AI, S10).

The tool calls show as status lines. Before an email is kept, the draft is shown and the user types « oui » or « non »:
the answer is read in code and given to agent.decide, the model never sees it as a request. It counts only when the
answer just above carries the reference of the waiting draft (an older draft can be brought back on screen with the
arrows of Open WebUI). A conversation is known by
the header Open WebUI sends with ENABLE_FORWARD_USER_INFO_HEADERS=True; without it no email can be approved. If the
history differs from the one seen (edited or regenerated message, restarted API), the agent starts again and any
pending email is dropped. Each request is logged without its text, as in the Gradio interface. No Langfuse trace
unless AGENT_TRACE=1 (school passages and email drafts may then leave the computer: fictional data only).
AGENT_BREAK=primary or groq cuts that model, to demonstrate the fallbacks."""
import os
import re
import threading
import time
import uuid

import gradio_app as ui          # shared with the Gradio interface: cleaning, draft, cost, log
from app import agent, guardrail

MODEL_ID = "apprentiguide-agent"
YES, NO = {"oui", "yes"}, {"non", "no"}
MAX_CHATS = 100
CHATS: dict[str, dict] = {}      # chat id -> thread, user messages seen, messages seen, pending approval
LOCK = threading.Lock()          # one request at a time (one local user, Groq's rate limit)
_graph = None
DASHES = re.compile("[\u2010-\u2015\u2212]")       # the model often writes L6222-35 with another hyphen
# article (L, R, D), fact sheet (F) or school rule, with or without brackets
CITED = re.compile(r"(?<![\w-])(?:[LRDF]\.?\s?\d{3,6}(?:-\d+)*|aivancity-R[PI]-\d+(?:\.\d+)*)(?!\w)")


def unverified(answer: str, messages: list) -> list[str]:
    """Ids written in the answer that no search of the conversation returned."""
    known = {i.upper() for m in messages if getattr(m, "name", "") == "search_texts"
             for i in re.findall(r'"id":\s*"([^"]+)"', str(m.content))}
    cited = [re.sub(r"^([LRDF])\.?\s?", r"\1", i) for i in CITED.findall(DASHES.sub("-", answer))]
    return list(dict.fromkeys(i for i in cited if i.upper() not in known))


def graph():
    global _graph
    if _graph is None:
        broken = os.environ.get("AGENT_BREAK", "")
        model = agent.default_llm(fallback=True, break_primary=broken == "primary", break_groq=broken == "groq")
        ui.set_tracing(os.environ.get("AGENT_TRACE") == "1")
        _graph = agent.build(llm=model)
    return _graph


def new_chat() -> dict:
    return {"thread": uuid.uuid4().hex, "users": [], "seen": 0, "pending": None}


def email_question(approval: dict) -> str:
    return (ui.draft(approval) + f"\n\nRéférence du brouillon : `{approval['draft_id']}`\n\n"
            "Répondez seulement **oui** pour approuver, **non** pour refuser.")


def reply(users: list[str], chat_id: str | None, shown: str = "") -> tuple[list[str], str]:
    """users: every user message of the conversation, the last one new. shown: the answer displayed just above it.
    Returns (status lines, answer)."""
    with LOCK:
        chat = CHATS.pop(chat_id, None) if chat_id else None
        dropped = ""
        if chat is None or chat["users"] != users[:-1]:
            if chat and chat["pending"]:
                dropped = "L'email en attente est abandonné : la conversation a changé.\n\n"
            chat = new_chat()
        steps, answer, chat = run(chat, users[-1], shown)
        chat["users"] = list(users)
        if chat_id:
            CHATS[chat_id] = chat
            while len(CHATS) > MAX_CHATS:
                CHATS.pop(next(iter(CHATS)))
        elif chat["pending"]:
            answer += ("\n\n⚠️ Cette interface n'identifie pas la conversation : l'email ne peut pas être approuvé "
                       "(voir le README).")
        return steps, dropped + answer


def run(chat: dict, text: str, shown: str) -> tuple[list[str], str, dict]:
    word = text.strip().strip(" .!").lower()
    decision = None
    if chat["pending"]:
        blocked = guardrail.check(text)       # distress or injection: the fixed message, the email keeps waiting
        if blocked.blocked:
            return [], blocked.message, chat
        if word not in YES | NO or chat["pending"]["draft_id"] not in shown:
            return [], "Un email attend votre décision. Le voici :\n\n" + email_question(chat["pending"]), chat
        decision = word in YES
    start = time.time()
    try:
        if decision is None:
            out = agent.ask(graph(), text, thread=chat["thread"], user=ui.USER)
        else:
            out = agent.decide(graph(), decision, thread=chat["thread"], user=ui.USER)
    except Exception as e:       # shown without detail
        ui.log({"outcome": "error", "error": type(e).__name__, "seconds": round(time.time() - start, 1)})
        message = f"L'agent n'a pas pu répondre ({type(e).__name__}). Reposez la question."
        if decision is not None:  # the tool node writes the outbox before the model is called again
            message = (f"Erreur après votre décision ({type(e).__name__}). Elle est peut-être déjà enregistrée : "
                       "vérifiez data/private/outbox.json avant de redemander un email.")
        return [], message, new_chat()
    seconds = round(time.time() - start, 1)
    new = out["messages"][chat["seen"]:]
    # tool names only: results (the school rules among them) are not displayed
    steps = [f"Outil appelé : {c['name']}" for m in new for c in (getattr(m, "tool_calls", None) or [])]
    if any(str(getattr(m, "content", "")).startswith(agent.SYSTEM_CHECK) for m in new):
        steps.append("Contrôle en code : une date ou un délai non vérifié a été renvoyé au modèle")
    if out["paused"]:
        answer = email_question(out["approval"])
    else:
        answer = ui.clean(out["answer"]) or "L'agent s'est arrêté sans réponse (limite d'appels). Reformulez."
        if not out.get("blocked") and (missing := unverified(out["answer"], out["messages"])):
            answer += f"\n\n⚠️ Citation non vérifiée (absente des textes trouvés) : {', '.join(missing)}"
    measured = ui.usage(new)
    ui.log({"outcome": "blocked" if out.get("blocked") else "approval" if out["paused"] else "answer",
            "seconds": seconds, **measured})
    if measured["models"]:
        cost = "coût inconnu" if measured["usd"] is None else f"{measured['usd']:.5f} $"
        answer += (f"\n\n---\n*{', '.join(measured['models'])} · {measured['model_calls']} appels au modèle · "
                   f"{measured['tokens_in'] + measured['tokens_out']} tokens · {cost} · {seconds} s*")
    seen = len(out["messages"]) if out["messages"] else chat["seen"]
    return steps, answer, {**chat, "seen": seen, "pending": out.get("approval") if out["paused"] else None}
