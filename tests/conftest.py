"""Shared test setup: tests never send traces to Langfuse, even when the keys are in .env."""
import pytest


@pytest.fixture(autouse=True)
def no_langfuse(monkeypatch):
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    from app import tracing
    monkeypatch.setattr(tracing, "_CLIENT", None)


@pytest.fixture(autouse=True)
def no_real_outbox(monkeypatch, tmp_path):
    """The outbox, the policy journal beside it and its kill switch of data/private/ are never touched by a test."""
    from app import tools
    monkeypatch.setattr(tools, "OUTBOX", str(tmp_path / "default_outbox" / "outbox.json"))

