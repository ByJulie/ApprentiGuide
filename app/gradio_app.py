"""Gradio interface of the agent (Agentic AI, S10): chat, the tool steps, the approval of an email, the fallback model.

    python app/gradio_app.py                    # http://127.0.0.1:7860, needs the database (README, section 3)
    python app/gradio_app.py --break-primary    # demo: the primary model is unreachable, the fallback answers
    python app/gradio_app.py --trace            # Langfuse traces, fictional data only (see below)

Local only (127.0.0.1, no public link). No Langfuse trace unless --trace: the search reads the private school
regulations and the masking of the traces is incomplete (docs/safety_plan.md), so both can then leave the computer. One demo user. Every request is logged without its text in
data/private/requests.jsonl: time, model calls, tool calls, tokens, cost, seconds, models, outcome."""
import argparse, json, os, sys, textwrap, time, uuid
from datetime import datetime

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"          # read by gradio when it is imported
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "app")]          # app/api.py imports its neighbours by their short name

import gradio as gr
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from langchain_core.messages import AIMessage, ToolMessage

from api import inert, no_model_links
from app import agent

USER = "demo"                                   # one local user: its memory is data/private/memory/demo.json
LOG = os.path.join(ROOT, "data", "private", "requests.jsonl")
# USD per million tokens (input, output) on Groq. 120b: console.groq.com, read 30 Nov. 2026; 20b: third-party price
# trackers, not checked on Groq's own page.
PRICES = {"openai/gpt-oss-120b": (0.15, 0.60), "openai/gpt-oss-20b": (0.075, 0.30),
          "apprentiguide-local": (0.0, 0.0)}      # local model: no API cost
NOTICE = ("Vous parlez à une intelligence artificielle. Elle peut se tromper : vérifiez auprès de votre école ou de "
          "vos RH. Démonstration locale, utilisez des données fictives.")
HEADER = f"""<div id="head"><h1>ApprentiGuide</h1>
<p>Droits des apprentis et des étudiants, à partir des textes officiels et du règlement de l'école.</p>
<small>{NOTICE}</small></div>"""
# Fonts of the computer only: a theme with a named web font would load it from Google.
THEME = gr.themes.Default(font=["system-ui", "Segoe UI", "Roboto", "sans-serif"],
                          font_mono=["ui-monospace", "Consolas", "monospace"])
CSS = """
#head { padding: 10px 20px; border-radius: 16px; color: #fff; background: linear-gradient(120deg, #232641, #4f46e5); }
#head h1 { margin: 0; color: #fff; font-size: 1.6rem; }
#head p { margin: 2px 0 4px; color: #fff; }
#head small { color: #e0e7ff; }
"""


def clean(text: str) -> str:
    """Model text before the browser shows it: no image, link or tag."""
    return inert(no_model_links(text or "", final=True))


def say(content: str, title: str | None = None) -> dict:
    return {"role": "assistant", "content": content, **({"metadata": {"title": title}} if title else {})}


def steps(messages: list) -> list[dict]:
    """The new messages of a turn as chat bubbles: each tool call and its result folded, then the answer."""
    shown = []
    for i, m in enumerate(messages):
        following = str(getattr(messages[i + 1], "content", "")) if i + 1 < len(messages) else ""
        if isinstance(m, AIMessage):
            for c in m.tool_calls or []:
                args = json.dumps(c["args"], ensure_ascii=False)[:300]
                shown.append(say(clean(args), title=f"Outil appelé : {c['name']}"))
            if m.content and not m.tool_calls and not following.startswith(agent.SYSTEM_CHECK):
                shown.append(say(clean(m.content)))
        elif isinstance(m, ToolMessage):
            result = str(m.content)
            if m.name == "search_texts" and result.startswith("{"):   # ids only: the school rules are not displayed
                ids = [p["id"] for p in json.loads(result).get("passages", [])]
                result = "Textes trouvés : " + (", ".join(ids) or "aucun")
            shown.append(say(clean(result[:300]), title=f"Résultat : {m.name}"))
        elif str(getattr(m, "content", "")).startswith(agent.SYSTEM_CHECK):
            shown.append(say("Une réponse annonçait une date ou un délai non vérifié : écartée et renvoyée au modèle.", title="Contrôle en code"))
    return shown


def draft(approval: dict) -> str:
    """The email exactly as it will be written if approved (a code block: nothing in it is rendered)."""
    text = f"À : {approval['to']}\nObjet : {approval['subject']}\n\n{approval['body']}\n\nTextes cités : " \
           f"{', '.join(approval.get('cited_ids') or []) or 'aucun'}"
    # long lines folded (nothing else changes), so the whole email is read without scrolling sideways
    text = "\n".join("\n".join(textwrap.wrap(line, 100, replace_whitespace=False)) for line in text.split("\n"))
    return "**Email à approuver** (rien n'est envoyé : un email approuvé est gardé dans une boîte locale)\n\n" \
           f"````text\n{text.replace('````', '')}\n````"


def usage(messages: list) -> dict:
    """Model calls, tool calls, tokens and cost of the agent's replies (the French rewrite of the search not included)."""
    replies = [m for m in messages if isinstance(m, AIMessage)]
    tokens_in = tokens_out = 0
    usd, models = 0.0, []
    for m in replies:
        u, name = m.usage_metadata or {}, (m.response_metadata or {}).get("model_name", "")
        tokens_in += u.get("input_tokens", 0)
        tokens_out += u.get("output_tokens", 0)
        price = PRICES.get(name)
        usd = None if usd is None or (u and not price) else usd + (
            (u.get("input_tokens", 0) * price[0] + u.get("output_tokens", 0) * price[1]) / 1e6 if price else 0)
        if name and name not in models:
            models.append(name)
    return {"model_calls": len(replies), "tool_calls": sum(len(m.tool_calls or []) for m in replies),
            "tokens_in": tokens_in, "tokens_out": tokens_out, "usd": None if usd is None else round(usd, 6),
            "models": models}


def log(entry: dict, path: str | None = None) -> None:
    path = path or LOG
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"at": datetime.now().isoformat(timespec="seconds"), **entry}) + "\n")


def set_tracing(wanted: bool) -> None:
    """Without the Langfuse keys in the environment, the agent sends no trace (app/tracing.py). To call after
    .env is read."""
    if wanted:
        print("Langfuse traces ON: school passages and email drafts may be sent. Use fictional data only.")
        return
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        os.environ.pop(name, None)


def new_session() -> dict:
    return {"thread": uuid.uuid4().hex, "seen": 0, "pending": False}


def turn(session: dict, history: list, run, decision: bool = False) -> tuple[list, dict]:
    """Runs one step of the agent (a question, or a decision on an email), adds what happened to the chat and
    logs it. run(thread) returns what agent.ask or agent.decide returns."""
    start = time.time()
    try:
        out = run(session["thread"])
    except Exception as e:              # shown without detail: no trace of the program in the page
        log({"outcome": "error", "error": type(e).__name__, "seconds": round(time.time() - start, 1)})
        message = f"L'agent n'a pas pu répondre ({type(e).__name__}). La conversation repart à zéro : reposez la question."
        if decision:        # the tool node writes the outbox before the model is called again
            message = (f"Erreur après votre décision ({type(e).__name__}). Elle est peut-être déjà enregistrée : "
                       "vérifiez la boîte locale (data/private/outbox.json) avant de redemander un email. La "
                       "conversation repart à zéro.")
        return history + [say(message)], new_session()
    seconds = round(time.time() - start, 1)
    new = out["messages"][session["seen"]:]
    shown = steps(new)
    if out.get("blocked"):
        shown = [say(clean(out["answer"]), title=None)]
    if out["paused"]:
        shown.append(say(draft(out["approval"])))
    measured = usage(new)
    log({"outcome": "blocked" if out.get("blocked") else "approval" if out["paused"] else "answer",
         "seconds": seconds, **measured})
    if measured["models"]:
        cost = "coût inconnu" if measured["usd"] is None else f"{measured['usd']:.5f} $"
        shown.append(say(f"{', '.join(measured['models'])} · {measured['model_calls']} appels au modèle · "
                         f"{measured['tokens_in'] + measured['tokens_out']} tokens · {cost} · {seconds} s",
                         title="Mesure"))
    seen = len(out["messages"]) if out["messages"] else session["seen"]
    return history + shown, {**session, "seen": seen, "pending": out["paused"]}


def build_app(graph) -> gr.Blocks:
    with gr.Blocks(title="ApprentiGuide", analytics_enabled=False) as demo:
        gr.HTML(HEADER)
        session = gr.State(new_session)
        chat = gr.Chatbot(height=520, sanitize_html=True, label="Conversation", buttons=[])    # no share button
        with gr.Row(visible=False) as approval:
            yes = gr.Button("Approuver", variant="primary")
            no = gr.Button("Refuser", variant="stop")
        box = gr.Textbox(label="Votre question", max_length=2000, autofocus=True)
        restart = gr.Button("Nouvelle conversation")

        def screen(history, s):
            return history, s, gr.update(visible=s["pending"]), gr.update(value="", interactive=not s["pending"])

        def ask(text, history, s):
            if not text.strip() or s["pending"]:
                return screen(history, s)
            history = history + [{"role": "user", "content": clean(text)}]
            return screen(*turn(s, history, lambda t: agent.ask(graph, text, thread=t, user=USER)))

        def decide(approved, history, s):
            if not s["pending"]:
                return screen(history, s)
            history = history + [{"role": "user", "content": "J'approuve." if approved else "Je refuse."}]
            return screen(*turn(s, history, lambda t: agent.decide(graph, approved, thread=t, user=USER),
                                decision=True))

        outputs = [chat, session, approval, box]
        private = {"api_visibility": "private", "concurrency_limit": 1}      # no public API, one request at a time
        box.submit(ask, [box, chat, session], outputs, **private)
        yes.click(lambda h, s: decide(True, h, s), [chat, session], outputs, **private)
        no.click(lambda h, s: decide(False, h, s), [chat, session], outputs, **private)
        restart.click(lambda: screen([], new_session()), None, outputs, **private)
    return demo


def server(demo: gr.Blocks) -> FastAPI:
    """The page behind a Host check: a web page that points its own domain at 127.0.0.1 (DNS rebinding) is refused."""
    web = FastAPI()
    web.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    return gr.mount_gradio_app(web, demo, path="", show_error=False, footer_links=[], theme=THEME, css=CSS)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--break-primary", action="store_true", help="demo of the fallback: primary model unreachable")
    ap.add_argument("--break-groq", action="store_true", help="demo of the local fallback: Groq unreachable")
    ap.add_argument("--trace", action="store_true",
                    help="send Langfuse traces (school passages and drafts may leave: fictional data only)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    model = agent.default_llm(fallback=True, break_primary=a.break_primary, break_groq=a.break_groq)   # reads .env
    set_tracing(a.trace)
    print(f"ApprentiGuide agent: http://127.0.0.1:{a.port}")
    uvicorn.run(server(build_app(agent.build(llm=model))), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
