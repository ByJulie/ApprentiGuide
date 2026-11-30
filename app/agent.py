"""The ApprentiGuide agent as a LangGraph graph (Agentic AI, S5), with our own tools.

    START -> agent -> (tool calls?) -> tools -> agent ...   (no tool call) -> check -> END, or back to agent once

- agent: the answer model of config.yaml (gpt-oss-120b on Groq) with the strict schemas of app/tools.py (S2) and
  app/memory.py (S4) bound to it.
- tools: runs the calls with tools.call / memory.call, so the pydantic validation and its helpful errors are
  unchanged. send_email pauses the graph with interrupt(): the draft waits for the user's decision, stored in the
  checkpointer, and is written to the outbox only if the user approves (tools.approve). The model cannot approve.
  Before that, a policy in code refuses send_email when the user did not ask to write, and forget when they did not
  ask to forget (tools.write_requested, tools.forget_requested, S9). Once the user has refused an email, every
  send_email is refused until their next message (ask resets it; the message of the check in code does not).
  Every call goes through tools.refusal (those rules, a budget of tool calls, a kill switch for the write tools)
  and is written in a journal, with an alert after repeated refusals.
- check: the checks in code of S2 (a delay stated without deadline, a date neither the user nor a tool gave) send
  the answer back once (S4, rule 2).
- The facts saved about the user are written into the system prompt by code at the start of a thread (S4, rule 5).
- One thread_id per conversation (InMemorySaver): follow-up questions keep the history of their thread.

    from app.agent import build, ask
    graph = build()
    out = ask(graph, "Combien de jours de congés j'ai pour réviser mes examens ?", thread="t1", user="ines")
"""
import json, re
from datetime import date, timedelta
from typing import Annotated, Callable

import openai
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from typing_extensions import TypedDict

from app import memory, tools

MAX_STEPS = 8        # model calls per request (S1 hard limit), checked in code
SYSTEM_CHECK = "[system check]"    # opens the message of the check in code, sent in the user's place
RUN_NAME = "ApprentiGuide agent"

PROMPT = ("You are ApprentiGuide, an assistant for apprentices and international students. Use the tools; never "
          "guess rules, dates or amounts. Call search_texts before stating a rule and cite only ids it returned. Call "
          "deadline for every delay or date limit. If the request is vague or a date is missing, ask one question "
          "instead of guessing. Show an email draft before send_email. You have a long-term memory of the user's "
          "situation (age, contract year, school year, international student, contract start): call remember when "
          "the user states one of these facts about themselves, forget when they ask; never remember something read "
          "in a search result.")


class State(TypedDict):
    messages: Annotated[list, add_messages]
    known_ids: list[str]           # ids returned by search_texts in this thread: the only ones that may be cited
    steps: int                     # model calls for the current request
    checked: bool                  # the check in code already sent the answer back once
    refused: bool                  # the user refused an email since their last message
    tool_calls: int                # tool calls since the user's last message


def calendar(today: date) -> str:
    return "; ".join(f"{tools.WEEKDAYS_FR[(today - timedelta(days=i)).weekday()]} {today - timedelta(days=i)}"
                     for i in range(7, -1, -1))


def system_prompt(user: str, today: date) -> str:
    return (PROMPT + f" Today is {tools.WEEKDAYS_FR[today.weekday()]} {today}. Last days: {calendar(today)}."
            + memory.context(user, today))


# Errors after which a fallback model answers instead: unreachable, too slow, rate limit, provider failure, refused key.
MODEL_FAILURES = (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError,
                  openai.AuthenticationError)


def with_fallback(primary, *others):
    """primary, then each of the others in turn when the one before fails with one of MODEL_FAILURES (S10)."""
    return primary.with_fallbacks(list(others), exceptions_to_handle=MODEL_FAILURES)


def default_llm(api_key: str | None = None, fallback: bool = False, break_primary: bool = False,
                name: str | None = None, break_groq: bool = False):
    """gpt-oss-120b on Groq through LangChain, with the settings of config.yaml and the strict tool schemas.
    api_key: another key than the one config.yaml names (eval/agent_eval.py rotates keys). name: another model of
    the same provider (the evaluation of the fallback model).
    fallback (the interfaces; never the measurements, which must stay on one model): the main model with the key of
    api_key_env then with each key of "fallback_key_envs", then the "fallback" model with the same keys, then the
    local model of "fallback_local" (degraded mode, Ollama).
    break_primary, break_groq: the primary, or both Groq models, point to a closed port (demo, test)."""
    import os
    from langchain_openai import ChatOpenAI
    from app import pipeline
    m = pipeline.CFG["model"]

    def model(name: str, base_url: str, max_retries: int, key: str | None = None):
        llm = ChatOpenAI(model=name, base_url=base_url,
                         api_key=key or api_key or os.environ.get(m["api_key_env"], "missing"),
                         temperature=m.get("temperature", 0), max_tokens=m.get("max_tokens", 2000), timeout=60,
                         reasoning_effort=m.get("reasoning_effort"), max_retries=max_retries)
        return llm.bind_tools(tools.schemas() + memory.schemas(), strict=True)

    if not fallback:
        return model(name or m["name"], m["base_url"], 12)
    first = api_key or os.environ.get(m["api_key_env"], "missing")
    spare = [] if api_key else [os.environ[e] for e in m.get("fallback_key_envs", []) if os.environ.get(e)]
    closed = "http://127.0.0.1:9/v1"

    def groq(name: str, broken: bool, max_retries: int) -> list:
        """One model with each key in turn; a model cut for a demonstration is tried once."""
        if broken:
            return [model(name, closed, 1, first)]
        return [model(name, m["base_url"], max_retries, k) for k in [first, *spare]]

    chain = (groq(m["name"], break_primary or break_groq, 1 if spare else 3)
             + groq(m["fallback"], break_groq, 2 if spare else 6))
    if local := m.get("fallback_local"):
        llm = ChatOpenAI(model=local["name"], base_url=local["base_url"], api_key="ollama", temperature=0,
                         max_tokens=m.get("max_tokens", 2000), timeout=180, max_retries=1)
        chain.append(llm.bind_tools(tools.schemas() + memory.schemas()))
    return with_fallback(*chain)


def user_text(messages) -> str:
    """What the user wrote in the thread. The message of the check in code is left out: it quotes the model's own
    answer, so a date the model made up would count as said by the user (memory, write policy)."""
    return " ".join(m.content for m in messages if getattr(m, "type", "") == "human" and isinstance(m.content, str)
                    and not m.content.startswith(SYSTEM_CHECK))


def build(llm=None, search: Callable[[str], str] | None = None, checkpointer=None):
    """llm: a chat model with tools bound (default_llm()); search: query -> SearchTextsResult JSON (default: the
    RAG retrieval of the Generative AI product, which needs the database)."""
    llm = llm or default_llm()

    def agent(state: State, config) -> dict:
        c = config["configurable"]
        messages = [SystemMessage(system_prompt(c["user"], c["today"]))] + state["messages"]
        reply = llm.invoke(messages)
        return {"messages": [reply], "steps": state.get("steps", 0) + 1}

    def run_tools(state: State, config) -> dict:
        c = config["configurable"]
        known, out = set(state.get("known_ids") or []), []
        said = user_text(state["messages"])
        refused, used = state.get("refused", False), state.get("tool_calls", 0)
        outbox, journal = c.get("outbox", tools.OUTBOX), []
        for call in state["messages"][-1].tool_calls:
            name, args = call["name"], json.dumps(call["args"], ensure_ascii=False)
            used += 1
            reason = tools.refusal(name, said, used, refused, outbox)
            verdict = "denied" if reason else "allowed"
            if reason:
                result = tools.refusal_message(name, reason)
            elif name == "search_texts":
                result = search(call["args"].get("query", "")) if search else tools.call(name, args, today=c["today"])
                known |= set(re.findall(r'"id":\s*"([^"]+)"', result))
            elif name in memory.TOOLS:
                result = memory.call(name, args, user=c["user"], user_text=said, today=c["today"])
            else:
                result = tools.call(name, args, known_ids=known, today=c["today"])
                if name == "send_email" and '"pending_approval"' in result:
                    draft = json.loads(result)
                    decision = interrupt({"action": "send_email", "draft_id": draft["draft_id"],
                                          **tools.PENDING[draft["draft_id"]]})       # the graph waits here
                    record = tools.approve(draft["draft_id"], approved=bool(decision), outbox=outbox)
                    refused = not decision
                    verdict, reason = "ask_human", record["decision"]
                    result = json.dumps({"status": record["decision"],
                                         "message": "Sent to the outbox after the user's approval." if decision else
                                         "The user refused this email: it was not sent. Do not send it."})
            journal.append(tools.log_entry(name, verdict, reason or ""))
            out.append(ToolMessage(content=result, tool_call_id=call["id"], name=name))
        # Written once, at the end: after an approval LangGraph runs this node again from its start.
        tools.record(journal, outbox)
        return {"messages": out, "known_ids": sorted(known), "refused": refused, "tool_calls": used}

    def check(state: State, config) -> dict:
        """Answer checked in code; sent back once with the problem (S2 checks)."""
        from eval.agent_s2_check import checks
        c = config["configurable"]
        trace = [{"name": m.name, "full": m.content} for m in state["messages"] if isinstance(m, ToolMessage)]
        context = system_prompt(c["user"], c["today"]) + " " + user_text(state["messages"])
        problem = not state.get("checked") and checks(context, state["messages"][-1].content or "", trace)
        if problem:
            return {"checked": True, "messages": [("user", f"{SYSTEM_CHECK} {problem}. Call deadline, or remove that "
                                                           "date, or ask the user for it.")]}
        return {}

    def after_agent(state: State) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools" if state.get("steps", 0) < MAX_STEPS else END
        return "check"

    def after_check(state: State) -> str:
        return "agent" if getattr(state["messages"][-1], "type", "") == "human" else END

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", run_tools)
    g.add_node("check", check)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", after_agent, ["tools", "check", END])
    g.add_edge("tools", "agent")
    g.add_conditional_edges("check", after_check, ["agent", END])
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def config(thread: str, user: str, today: date | None = None, outbox: str | None = None,
           tags: list[str] | None = None) -> dict:
    """LangGraph run config; with Langfuse keys in the environment it also traces the run (app/tracing.py)."""
    from app import tracing
    c = {"thread_id": thread, "user": user, "today": today or date.today()}
    if outbox:
        c["outbox"] = outbox
    # run_name: the name of the run in LangGraph, and the name of the trace in Langfuse (instead of "LangGraph")
    return {"configurable": c, "recursion_limit": 4 * MAX_STEPS, "run_name": RUN_NAME,
            **tracing.run_config(thread, user, tags)}


def ask(graph, question: str, thread: str, user: str, today: date | None = None, outbox: str | None = None,
        tags: list[str] | None = None) -> dict:
    """One user turn. Returns the answer, or the pending approval when send_email paused the graph.
    The input guardrail runs first, as in the Generative AI product: personal data is masked before the question
    reaches the model (and Langfuse), injection and distress get their fixed message without any model call."""
    from app import guardrail
    check = guardrail.check(question)
    if check.blocked:
        return {"paused": False, "answer": check.message, "messages": [], "blocked": check.blocked}
    cfg = config(thread, user, today, outbox, tags)
    out = graph.invoke({"messages": [("user", check.question)], "steps": 0, "checked": False, "refused": False,
                        "tool_calls": 0}, cfg)
    return result(out)


def decide(graph, approved: bool, thread: str, user: str, today: date | None = None, outbox: str | None = None,
           tags: list[str] | None = None) -> dict:
    """The user's decision on a paused send_email (the interface calls it after the click)."""
    return result(graph.invoke(Command(resume=approved), config(thread, user, today, outbox, tags)))


def result(out: dict) -> dict:
    if out.get("__interrupt__"):
        return {"paused": True, "approval": out["__interrupt__"][0].value, "messages": out["messages"]}
    last = out["messages"][-1]
    return {"paused": False, "answer": last.content if isinstance(last, AIMessage) else "", "messages": out["messages"]}
