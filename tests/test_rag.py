from rag.retrieve import cited_ids, rrf


def test_cited_ids_normalises_article_and_fiche_numbers():
    assert cited_ids("Que disent l'article L 6222-35 et la fiche f2918 ?") == ["L6222-35", "F2918"]
    assert cited_ids("R5221-7 puis R5221-7 encore") == ["R5221-7"]
    assert cited_ids("How many days of leave?") == []


def test_rrf_rewards_agreement_between_rankings():
    assert rrf([["a", "b", "c"], ["b", "a"], ["b"]])[0] == "b"
    assert set(rrf([["a"], ["z"]])) == {"a", "z"}


def test_wilson_interval_matches_the_course_table():
    from eval.eval import wilson
    assert wilson(16, 20) == [0.584, 0.919]
    assert wilson(48, 60) == [0.682, 0.882]


def test_rewrite_loses_invented_article_numbers_keeps_asked_ones():
    from rag.retrieve import strip_unasked_ids
    invented = "Combien de jours de congés pour préparer mes examens en apprentissage ? (article L. 6323-1)"
    assert strip_unasked_ids("How many days off for exams?", invented) == \
        "Combien de jours de congés pour préparer mes examens en apprentissage ?"
    assert strip_unasked_ids("What does L6222-35 say?", "Que dit l'article L6222-35 ?") == "Que dit l'article L6222-35 ?"
    assert cited_ids("voir l'article L. 6222-35") == ["L6222-35"]


def test_a_refusal_is_not_used_as_a_search_query():
    from app.pipeline import REFUSAL
    assert REFUSAL.search("I’m sorry, but I can’t help with that.")
    assert REFUSAL.search("Je ne peux pas répondre")
    assert not REFUSAL.search("salaire minimum apprenti 22 ans première année")


def test_citations_come_from_retrieved_sources_never_from_the_model():
    from app.pipeline import citations
    sources = [{"id": "L6222-35", "text": "cinq jours", "title": "Article L6222-35", "url": "https://legifrance/x",
                "source_label": "Code du travail, Legifrance", "version_date": "2009-11-26"},
               {"id": "F2918", "text": "section 1", "title": "a", "url": "https://sp/F2918",
                "source_label": "Service-Public.fr/DILA", "version_date": "2026-09-08"},
               {"id": "F2918", "text": "section 2", "title": "b", "url": "https://sp/F2918",
                "source_label": "Service-Public.fr/DILA", "version_date": "2026-09-08"}]
    out = citations("Tu as 5 jours [L6222-35] et la fiche le confirme [F2918; L9999-1].", sources)
    assert [c["id"] for c in out["cited"]] == ["L6222-35", "F2918"]
    assert len(out["cited"][1]["passages"]) == 2
    assert out["invented"] == ["L9999-1"]
    assert out["consulted"] == []
    assert citations("NOT FOUND", sources)["consulted"][0]["id"] == "L6222-35"


def test_not_found_message_is_fixed_and_in_the_language_of_the_question():
    from app.pipeline import language, not_found_message
    assert language("Quel est le menu de la cantine ?", "Quel est le menu de la cantine ?") == "fr"
    assert language("Who is the director of aivancity?", "Qui est le directeur d'aivancity ?") == "en"
    assert language("How many days can I take?", None) == "en"
    msg = not_found_message("fr", ["L9999-1"])
    assert "école ou à tes RH" in msg and "L'article L9999-1 ne fait pas partie" in msg
    assert not_found_message("en").startswith("I could not find")


def test_cited_ids_read_every_citation_format_models_write():
    from app.pipeline import cited_ids
    text = "a [ F2918 ] b 【F33754】 c [F2918 ; D6222-1] d [​F21059​] e [L6222-1][R5221-7]"
    assert cited_ids(text) == ["F2918", "F33754", "D6222-1", "F21059", "L6222-1", "R5221-7"]
    assert cited_ids("la portabilité [L911-7 III] et [L. 6222-35]") == ["L911-7", "L6222-35"]


def test_diversify_caps_passages_per_document():
    from rag.retrieve import diversify
    ranked = [({"citation_id": c}, s) for c, s in
              [("F21059", .9), ("F21059", .8), ("F21059", .7), ("R3262-7", .6), ("L3262-1", .5)]]
    assert [r["citation_id"] for r, _ in diversify(ranked, 3, 2)] == ["F21059", "F21059", "R3262-7"]
    assert len(diversify(ranked, 3, None)) == 3


def test_public_sector_texts_go_last_unless_the_question_asks_about_it():
    from rag.retrieve import sector_priority
    pub = ({"citation_id": "F3059", "title": "Apprentissage dans la fonction publique : congés", "section_path": ""}, .9)
    pen = ({"citation_id": "R6227-7", "title": "Article R6227-7",
            "section_path": "Chapitre VII : Dispositions pénales"}, .8)
    priv = ({"citation_id": "F2918", "title": "Contrat d'apprentissage : congés", "section_path": ""}, .7)
    assert [r["citation_id"] for r, _ in sector_priority("Combien de congés ?", [pub, pen, priv])] == ["R6227-7", "F2918", "F3059"]
    assert sector_priority("Et dans une mairie ?", [pub, priv])[0][0]["citation_id"] == "F3059"


def test_think_blocks_never_reach_the_user():
    from app.pipeline import THINK
    assert THINK.sub("", "<think>\nlet me see\n</think>\nTu as 5 jours [L6222-35].").strip() == "Tu as 5 jours [L6222-35]."


def test_api_openai_compatible_with_tasks_history_and_streaming(monkeypatch):
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    from fastapi.testclient import TestClient
    import api, pipeline
    seen = {}
    def fake_standalone(q, history):
        seen["history"] = history
        return q + " (complete)"
    def fake_answer(q, history=()):
        seen["question"] = q
        return {"answer": "Tu as 5 jours [L6222-35].", "citations": {
            "cited": [{"id": "L6222-35", "url": "https://legifrance/x", "source_label": "Code du travail, Legifrance",
                       "version_date": "2009-11-26", "passages": [{"title": "t", "text": "cinq jours"}]}],
            "consulted": [], "invented": []}}
    monkeypatch.setattr(pipeline, "standalone", fake_standalone)
    monkeypatch.setattr(pipeline, "answer", fake_answer)
    client = TestClient(api.app, base_url="http://127.0.0.1")
    assert client.get("/v1/models").json()["data"][0]["id"] == "apprentiguide"
    # an interface task never reaches the pipeline
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "### Task: Generate a title"}]})
    assert "title" in r.json()["choices"][0]["message"]["content"] and "question" not in seen
    # a follow-up gets the previous turns, without the sources block of the previous answer
    msgs = [{"role": "user", "content": "Congés pour examens ?"},
            {"role": "assistant", "content": "5 jours.\n**Sources**\n- [L6222-35](x)"},
            {"role": "user", "content": [{"type": "text", "text": "Et si je suis mineur ?"}]}]
    out = client.post("/v1/chat/completions", json={"messages": msgs}).json()["choices"][0]["message"]["content"]
    assert seen["question"] == "Et si je suis mineur ? (complete)"
    assert seen["history"][1]["content"] == "5 jours."
    assert "[L6222-35](https://legifrance/x)" in out and "textes officiels" in out


def _stream_client(monkeypatch, pieces, abstain=False):
    import sys, os, json
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    from fastapi.testclient import TestClient
    from types import SimpleNamespace
    import api, pipeline
    src = {"id": "L6222-35", "text": "cinq jours", "title": "t", "url": "https://legifrance/x",
           "source_label": "Code du travail, Legifrance", "version_date": "2009-11-26"}
    monkeypatch.setattr(pipeline, "retrieve", lambda q: SimpleNamespace(
        abstain=abstain, sources=[src], missing_ids=[], question_fr=q, best_score=0.9))
    monkeypatch.setattr(pipeline, "generate_stream", lambda *a, **k: iter(pieces))
    body = {"stream": True, "messages": [{"role": "user", "content": "Congés pour examens ?"}]}
    raw = TestClient(api.app, base_url="http://127.0.0.1").post("/v1/chat/completions", json=body).text
    chunks = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: {")]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c["choices"])
    events = [c["event"] for c in chunks if "event" in c]
    return raw, text, reasoning, events


def test_stream_shows_status_reasoning_answer_and_source_cards(monkeypatch):
    pieces = [("reasoning", "Je lis L6222-35."), ("content", "Tu as 5 jours "), ("content", "[L6222-35].\n\nSour"),
              ("content", "ces\n[L6222-35]")]
    raw, text, reasoning, events = _stream_client(monkeypatch, pieces)
    assert raw.strip().endswith("data: [DONE]")
    assert text.startswith("Tu as 5 jours [1].") and "[L6222-35]" not in text.split("**Sources")[0] and "textes officiels" in text
    assert "[1] Article [L6222-35](https://legifrance/x) · Code du travail, Legifrance · version en vigueur depuis le 26/11/2009" in text
    assert reasoning == "Je lis L6222-35."
    assert [e["type"] for e in events][0] == "status" and events[-1]["data"]["done"] is True
    cards = [e["data"] for e in events if e["type"] == "source"]
    assert cards[0]["source"]["name"] == "L6222-35" and cards[0]["metadata"][0]["name"] == "L6222-35"
    doc = cards[0]["document"][0]
    assert doc.startswith("Article L6222-35 · Code du travail, Legifrance, version du 26/11/2009")
    assert "Ce qui répond à ta question :\n« cinq jours »" in doc


def test_stream_never_shows_the_models_not_found(monkeypatch):
    _, text, _, _ = _stream_client(monkeypatch, [("content", "NOT "), ("content", "FOUND")])
    assert "NOT FOUND" not in text and text.startswith("Je n'ai pas trouvé")
    _, text, _, _ = _stream_client(monkeypatch, [], abstain=True)
    assert text.startswith("Je n'ai pas trouvé")


def test_model_sources_line_is_replaced_by_the_database_block():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    import api
    out = {"answer": "43 % du Smic [F2918].\n\nSources :  \n[F2918]  \n[D6222-26]",
           "citations": {"cited": [], "consulted": [], "invented": []}}
    text = api.render(out)
    assert text.startswith("43 % du Smic [F2918].") and "[D6222-26]" not in text


def test_citations_become_numbers_in_order_and_partial_brackets_wait():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    import api
    known = {"L6222-35", "F2918"}
    text = "5 jours [L6222-35], rappelé par la fiche [F2918] et [L6222-35 ; F2918]. Voir [L9999-1]"
    assert api.numbered(text, known, final=True) == "5 jours [1], rappelé par la fiche [2] et [1][2]. Voir [L9999-1]"
    assert api.numbered("5 jours [L62", known) == "5 jours "


def test_passage_cleaned_of_heading_and_entry_into_force_note():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    import api
    title, body = api.clean_passage("Article R5221-7\nL'étudiant étranger   peut conclure. Nota : Conformément au décret.", "R5221-7")
    assert title == "" and body == "L'étudiant étranger peut conclure."
    title, _ = api.clean_passage("Contrat d'apprentissage : Quels sont les congés ?\nTexte.", "F2918")
    assert title == "Contrat d'apprentissage : Quels sont les congés ?"


def test_chat_title_is_the_start_of_the_first_question():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    import api
    task = "### Task:\nGenerate a concise title\n### Chat History:\n<chat_history>\nUSER: combien de jours de congés pour mes examens en tant qu'apprenti ?\nASSISTANT: 5 jours\n</chat_history>"
    assert api.chat_title(task) == "Combien de jours de congés pour mes examens en…"
    assert api.chat_title("### Task: title") == "ApprentiGuide"


def test_rotating_client_switches_key_on_daily_limit_only(monkeypatch):
    import httpx
    from openai import RateLimitError
    from app.keys import RotatingClient, keys_from_env
    monkeypatch.setenv("TEST_KEY", "a"); monkeypatch.setenv("TEST_KEY_2", ""); monkeypatch.setenv("TEST_KEY_3", "c")
    assert keys_from_env("TEST_KEY") == ["a", "c"]
    response = httpx.Response(429, request=httpx.Request("POST", "https://x"))
    calls = []
    def fake_create(key, message):
        def create(**kwargs):
            calls.append(key)
            if message:
                raise RateLimitError(message, response=response, body=None)
            return "ok"
        return create
    client = RotatingClient("https://x", ["a", "c"])
    client._clients[0].chat.completions.create = fake_create("a", "Rate limit reached on tokens per day (TPD): Limit 200000")
    client._clients[1].chat.completions.create = fake_create("c", None)
    assert client.chat.completions.create(model="m") == "ok" and calls == ["a", "c"] and client.index == 1
    minute = RotatingClient("https://x", ["a", "c"])
    minute._clients[0].chat.completions.create = fake_create("a", "Rate limit reached on tokens per minute (TPM)")
    try:
        minute.chat.completions.create(model="m")
        assert False, "a per-minute limit must not switch keys"
    except RateLimitError:
        assert minute.index == 0


def test_rotating_client_skips_a_refused_key():
    import httpx
    from openai import AuthenticationError
    from app.keys import RotatingClient
    response = httpx.Response(401, request=httpx.Request("POST", "https://x"))
    client = RotatingClient("https://x", ["bad", "good"])
    def refused(**kwargs):
        raise AuthenticationError("Invalid API Key", response=response, body=None)
    client._clients[0].chat.completions.create = refused
    client._clients[1].chat.completions.create = lambda **kwargs: "ok"
    assert client.chat.completions.create(model="m") == "ok" and client.index == 1


def test_answer_model_sees_the_conversation_only_when_there_is_one():
    from app import pipeline
    src = [{"id": "D6222-26", "text": "55 % du Smic en 3e année"}]
    alone = pipeline._messages("Combien ?", src, [], "fr")
    assert [m["role"] for m in alone] == ["system", "user"]  # evaluation runs: unchanged
    history = [{"role": "user", "content": "Apprenti de 17 ans en dernière année de Master, combien ?"},
               {"role": "assistant", "content": "55 % du Smic [1]."}]
    msgs = pipeline._messages("Pourquoi la 3e année ?", src, [], "fr", history)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[2]["content"] == "55 % du Smic [1]." and "Pourquoi la 3e année ?" in msgs[-1]["content"]


def test_previous_answers_lose_their_licence_line_before_going_back_to_the_model(monkeypatch):
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    from fastapi.testclient import TestClient
    import api, pipeline
    seen = {}
    monkeypatch.setattr(pipeline, "standalone", lambda q, h: q)
    def fake_answer(q, history=()):
        seen["history"] = history
        return {"answer": "ok", "citations": {"cited": [], "consulted": [], "invented": []}}
    monkeypatch.setattr(pipeline, "answer", fake_answer)
    msgs = [{"role": "user", "content": "Combien ?"},
            {"role": "assistant", "content": "55 % du Smic [1].\n\n---\n*Textes : Légifrance ... RH.*"},
            {"role": "user", "content": "Pourquoi ?"}]
    TestClient(api.app, base_url="http://127.0.0.1").post("/v1/chat/completions", json={"messages": msgs})
    assert seen["history"][1]["content"] == "55 % du Smic [1]."


def test_retriever_reopens_a_closed_database_connection(monkeypatch):
    import psycopg
    from rag.retrieve import Retriever
    r = Retriever.__new__(Retriever)
    calls = {"connect": 0, "retrieve": 0}
    def fake_retrieve(q, qfr):
        calls["retrieve"] += 1
        if calls["retrieve"] == 1:
            raise psycopg.OperationalError("server closed the connection unexpectedly")
        return "found"
    monkeypatch.setattr(r, "_retrieve", fake_retrieve)
    monkeypatch.setattr(r, "connect", lambda: calls.__setitem__("connect", calls["connect"] + 1))
    assert r("question") == "found" and calls == {"connect": 1, "retrieve": 2}


def test_sources_listed_only_in_the_models_final_line_still_give_cards(monkeypatch):
    _, text, _, events = _stream_client(monkeypatch, [("content", "Oui, sous conditions.\n\nSources :\n[L6222-35]")])
    assert text.startswith("Oui, sous conditions.") and "[L6222-35]" not in text.split("**Sources**")[0]
    assert [e["data"]["source"]["name"] for e in events if e["type"] == "source"] == ["L6222-35"]
    assert "[1] Article [L6222-35](" in text


def test_cited_ids_read_typographic_hyphens():
    from app.pipeline import cited_ids
    assert cited_ids("[ aivancity\u2011RP\u20113.3.9 ] et [L6222\u201135]") == ["AIVANCITY-RP-3.3.9", "L6222-35"]


def test_school_regulations_are_shown_by_readable_name_not_internal_id():
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    import api
    s = {"id": "aivancity-RP-3.3.9", "url": None, "source_label": "Règlement pédagogique 2025-2026",
         "version_date": "2025-05-02", "passages": [{"title": "Règlement pédagogique, section 3.3.9 : L'Alternance en Années 4 et/ou 5",
                                                     "text": "Règlement pédagogique, section 3.3.9 : L'Alternance\nLes deux dernières années."}]}
    card = api.source_card(s, "Non [aivancity-RP-3.3.9].")
    assert card["source"]["name"] == "Règlement pédagogique 2025-2026, section 3.3.9"
    assert "aivancity-RP" not in api.versions_line([s]) and "version du 02/05/2025" in api.versions_line([s]) and "à demander à la scolarité" in api.versions_line([s])
    assert card["document"][0].startswith("Règlement pédagogique 2025-2026, section 3.3.9, version du 02/05/2025")


def test_transcription_endpoint_uses_our_voice_module(monkeypatch):
    import sys, os, types
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    from fastapi.testclient import TestClient
    import api
    fake = types.SimpleNamespace(transcribe=lambda audio, language=None: {"text": f"{len(audio)} octets {language}", "language": "fr"})
    monkeypatch.setitem(sys.modules, "voice", fake)
    r = TestClient(api.app, base_url="http://127.0.0.1").post("/v1/audio/transcriptions", files={"file": ("q.webm", b"abc", "audio/webm")},
                                 data={"model": "whisper", "language": "FR"})
    assert r.json() == {"text": "3 octets fr", "language": "fr"}


def test_segments_whisper_judges_without_speech_are_dropped():
    import sys, os, types
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
    from voice import speech_segments
    seg = lambda p, lp, t: types.SimpleNamespace(no_speech_prob=p, avg_logprob=lp, text=t)
    kept = speech_segments([seg(0.1, -0.3, "Combien de jours ?"), seg(0.9, -1.5, "Merci d'avoir regardé"), seg(0.9, -0.2, "oui")])
    assert [s.text for s in kept] == ["Combien de jours ?", "oui"]


def test_answer_display_in_english_without_em_dashes():
    from app import api
    # Em dashes read as commas, and the result only grows while streaming (no character taken back).
    for full in ("5 weeks — the employer decides — and 30 days.", "5 weeks\u202f—\u202fthe employer\u00a0— decides."):
        shown = [api.no_dashes(full[:i]) for i in range(len(full) + 1)]
        assert all(b.startswith(a) for a, b in zip(shown, shown[1:]))
        assert "—" not in shown[-1] and "  " not in shown[-1] and shown[-1].startswith("5 weeks, the employer")
    # "**" alone on the last line may become "**Sources**": it waits.
    assert api.held_back("Answer.\n\n**") == "Answer.\n\n"
    s = {"id": "F2918", "url": "https://x", "source_label": "Service-Public.fr/DILA", "version_date": "2026-09-08"}
    assert "Fact sheet F2918" in api.versions_line([s], lang="en") and "updated on 08/09/2026" in api.versions_line([s], lang="en")
    law = [{"id": "F2918", "url": "https://x"}]
    assert "check with your school or HR" in api.footer("en", law) and "vérifie avec ton école ou tes RH" in api.footer("fr", law)


def test_cited_id_with_another_letter_is_the_retrieved_one():
    from app import pipeline
    src = lambda i: {"id": i, "source_label": "x", "url": "u", "version_date": None, "text": "t"}
    refs = pipeline.citations("Yes [L5221-7]. Leave [L2327].", [src("R5221-7"), src("F2327"), src("F2713")])
    assert [c["id"] for c in refs["cited"]] == ["R5221-7", "F2327"] and refs["invented"] == []
    # two candidates, or no candidate: not guessed
    refs = pipeline.citations("[L100-1] [L999-9]", [src("R100-1"), src("D100-1")])
    assert refs["cited"] == [] and refs["invented"] == ["L100-1", "L999-9"]


def test_footer_names_what_the_answer_used():
    from app import api
    law, school = {"id": "F2918", "url": "https://x"}, {"id": "aivancity-RP-3.3.9", "url": ""}
    assert "Tiré du règlement de l'école." in api.footer("fr", [school])
    assert "Service-Public.fr, à jour au" in api.footer("fr", [law]) and "règlement" not in api.footer("fr", [law])
    assert "et du règlement de l'école" in api.footer("fr", [law, school])
    assert "From the school regulations." in api.footer("en", [school])
    assert api.footer("fr") == "" and api.footer("en") == ""  # NOT FOUND: the message names the texts searched


def test_ask_label_only_for_a_prompt_that_asks_for_it(monkeypatch):
    from app import pipeline
    monkeypatch.setattr(pipeline, "SYSTEM", "... end with one line that starts with the label given at the end of the request ...")
    assert pipeline.ask_label("en").endswith('"To ask:".') and pipeline.ask_label("fr").endswith('"À demander :".')
    monkeypatch.setattr(pipeline, "SYSTEM", "prompt v2, no such line")
    assert pipeline.ask_label("en") == ""


def test_whom_to_ask_label_in_bold_and_stable_while_streaming():
    from app import api
    for raw, label in (("Rule [1].\n\nTo ask: HR, the payslip.", "**To ask:** HR"),
                       ("Règle [1].\n\n**À demander** : tes RH.", "**À demander :** tes RH"),
                       ("Règle [1].\n\nÀ demander : tes RH.", "**À demander :** tes RH")):
        shown = [api.bold_ask(api.held_back(raw[:i])) for i in range(len(raw) + 1)]
        assert all(b.startswith(a) for a, b in zip(shown, shown[1:])), raw
        assert label in shown[-1]
    assert api.bold_ask("To sign a contract you need [1].") == "To sign a contract you need [1]."


def test_links_and_images_written_by_the_model_are_not_shown():
    from app import api
    raw = 'Tu as 5 jours [L6222-35]. ![x](https://evil.example/p.png?q=secret) Voir [ce site](https://evil.example/a) <img src="https://evil.example/i">.'
    out = api.no_model_links(raw, final=True)
    assert "evil.example" not in out and "ce site" in out and "[L6222-35]" in out
    shown = [api.no_model_links(raw[:i]) for i in range(len(raw) + 1)]
    assert all("evil.example" not in x for x in shown)
    assert all(b.startswith(a) for a, b in zip(shown, shown[1:]))
