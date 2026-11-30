import asyncio

from fastmcp import Client

from server import mcp


def run(coro):
    return asyncio.run(coro)


async def listed():
    async with Client(mcp) as c:          # in memory, the same protocol as stdio
        return {t.name: t for t in await c.list_tools()}


def test_server_lists_the_two_read_tools_with_the_sheet_schemas():
    from app import tools
    t = run(listed())
    assert set(t) == {"deadline", "search_texts"}          # send_email, the write tool, is not exposed
    assert t["deadline"].inputSchema["properties"]["unit"]["enum"] == \
        tools.schema("deadline")["function"]["parameters"]["properties"]["unit"]["enum"]
    assert t["deadline"].inputSchema["additionalProperties"] is False and t["deadline"].outputSchema


def test_deadline_over_mcp_returns_the_result_model():
    async def call():
        async with Client(mcp) as c:
            return await c.call_tool("deadline", {"event_date": "2026-11-03", "event_time": "10:00", "amount": 48, "unit": "hours"})
    r = run(call()).structured_content
    assert (r["deadline_date"], r["deadline_weekday"], r["deadline_time"]) == ("2026-11-05", "jeudi", "10:00")


def test_invalid_call_is_refused_by_the_server():
    async def call():
        async with Client(mcp) as c:
            return await c.call_tool("deadline", {"event_date": "mardi", "event_time": None, "amount": 48, "unit": "jours"},
                                     raise_on_error=False)
    r = run(call())
    assert r.is_error and "event_date" in r.content[0].text and "unit" in r.content[0].text


def test_search_texts_passages_are_cut_for_mcp_clients(monkeypatch):
    import importlib
    monkeypatch.delenv("MCP_PORT", raising=False)
    import server
    importlib.reload(server)
    from app import tools
    passage = tools.Passage(id="F1", title=None, source="s", version_date=None, url=None, text="x" * 4000)
    monkeypatch.setattr(tools, "search_texts",
                        lambda args: tools.SearchTextsResult(not_found=False, passages=[passage], missing_ids=[]))

    async def call():
        async with Client(server.mcp) as c:
            return await c.call_tool("search_texts", {"query": "conges examens"})
    assert len(run(call()).structured_content["passages"][0]["text"]) == server.PASSAGE_CHARS
    assert len(passage.text) == 4000          # the retrieval result itself is not changed


def test_search_result_is_sent_once_over_http(monkeypatch):
    import importlib
    import server
    from app import tools
    passage = tools.Passage(id="F1", title=None, source="s", version_date=None, url=None, text="regle")
    monkeypatch.setattr(tools, "search_texts",
                        lambda args: tools.SearchTextsResult(not_found=False, passages=[passage], missing_ids=[]))
    monkeypatch.setenv("MCP_PORT", "8765")
    try:
        http = importlib.reload(server)

        async def call():
            async with Client(http.mcp) as c:
                return await c.call_tool("search_texts", {"query": "conges examens"})
        r = run(call())
        assert r.structured_content is None and r.content[0].text.count("regle") == 1
    finally:
        monkeypatch.delenv("MCP_PORT")
        importlib.reload(server)


def test_search_texts_when_database_unavailable_returns_error(monkeypatch):
    import importlib
    import server
    from app import tools
    monkeypatch.delenv("MCP_PORT", raising=False)
    importlib.reload(server)
    monkeypatch.setattr(tools, "search_texts", lambda args: (_ for _ in ()).throw(Exception("connection refused")))

    async def call():
        async with Client(server.mcp) as c:
            return await c.call_tool("search_texts", {"query": "conges examens"}, raise_on_error=False)
    r = run(call())
    assert r.is_error and "search_texts needs the ApprentiGuide database and models" in r.content[0].text
