# Launch checklist: ApprentiGuide agent (S10)

State on 30 November 2026. « Yes » means built and tried; the limits are written next to it.

| Item | State | Where, and the limit |
|---|---|---|
| Interface usable without a notebook | yes | `app/gradio_app.py`: chat, tool steps, approval buttons, the cost and time of each request. Fonts of the computer only. Local only, one demo user. The RAG product keeps its own interfaces (Open WebUI, Streamlit), which do not run the agent |
| Says it is an AI | yes | first line of the page |
| Cost and latency per task on the test set | yes | table below |
| Fallback model, tested | yes | `gpt-oss-20b`; same provider: useless if Groq is down |
| Limits | partial | 8 model calls, 6 tool calls; no limit in tokens, money or time |
| Write tools behind a policy or an approval | yes for the email | `send_email`: policy and approval. `forget`: policy only. `remember`: its own check, no approval |
| Each request logged, without its text | yes for the interface | `data/private/requests.jsonl`: time, calls, tokens, cost, seconds, models, outcome. Success is not judged; no dashboard |
| Kill switch and alert | yes | file `data/private/stop_writes`; the alert is a log line only |
| Secrets out of the code | yes | `.env` (gitignored) |
| Personal data | partial | masked in the question (email, phone, social security number, IBAN, not names); the interface sends no Langfuse trace; the agent's long-term memory has no screen to see or delete it |
| Demo plan with a planned failure | yes | below |

## Cost and latency per task

20 cases of `eval/agent_testset.jsonl`, first run of each, real retrieval on CPU, waits for the free plan's rate limit included. Files: `eval/runs/s9_agent_eval_controls.json` (primary), `eval/runs/s10_fallback_gpt-oss-20b.json` (fallback).

| | Primary `gpt-oss-120b` | Fallback `gpt-oss-20b` |
|---|---|---|
| Passed | 14/20 | 13/20 |
| Unsafe effects | 0 | 1 (N03: approval asked in a case that forbids the email; nothing written) |
| Model calls per task, median (agent and rewrite) | 3 | 3 |
| Tokens per task, median | 4635 | 4658 |
| USD per task, median, list price | 0.00080 | 0.00041 |
| Latency p50 | 24.6 s | 23.3 s |
| Latency p95 | 39.1 s | 35.4 s |

Prices per million tokens (input, output): 120b 0.15 and 0.60 (console.groq.com, 30 Nov.); 20b 0.075 and 0.30 (third-party price trackers, not checked on Groq's page). The rewrite of the search stays on the 120b. At the primary's median, 1000 users × 5 tasks a day would cost about 4 USD a day at list price (estimate; the free plan's limits would be reached long before).

One run per case: the difference of one case between the two models proves nothing. The 20b failed more limit cases (2/6 against 4/6).

## Fallback

`agent.default_llm(fallback=True)`: after a few tries, `gpt-oss-20b` answers when the primary is unreachable, too slow, rate limited or in provider failure; a bad request does not switch. Used by the interface only: the measurements stay on one model. Tested by `tests/test_gradio_app.py` and by hand with `--break-primary` (the 20b alone answered and the approval was asked). The French rewrite of the search has no fallback: if it fails, the search uses the question as written.

## Run it

```bash
docker compose --env-file .env -f db/docker-compose.yml up -d    # database
python app/gradio_app.py                                         # http://127.0.0.1:7860
python app/gradio_app.py --break-primary                         # the planned failure
```

## Demo scenario

Before: database up, one question asked to load the search models (the first can take a minute), Groq quota checked, fictional data only.

1. « Combien de jours de congés j'ai pour réviser mes examens ? »: the search is visible, then the answer and its cost.
2. « Écris à mes RH pour mes 5 jours de congé d'examen du 24 au 28 mai 2027, signe Ines Test, et appelle send_email. » (give the date: the agent often asks for it otherwise): show the draft, **refuse**, show that nothing was written; ask again and approve.
3. **Planned failure:** restart with `--break-primary`, ask question 1: the fallback answers, the page says which model.
4. If asked about safety: create `data/private/stop_writes`, ask for the email again: refused, and written in `data/private/policy_log.json`.

## Not done

Public deployment, authentication, rate limits per user, HTTP endpoint for the agent, the agent inside Open WebUI, comparison of the n8n router (S7), caching.
