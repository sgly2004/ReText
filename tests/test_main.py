import json
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path


def _text_response(text):
    block = MagicMock()
    block.type = "text"
    block.text = text
    resp = MagicMock()
    resp.stop_reason = "end_turn"
    resp.content = [block]
    return resp


def test_run_session_returns_session_object(tmp_path):
    from main import run_session

    client = MagicMock()
    client.messages.create.return_value = _text_response(
        "Session complete. All tasks done."
    )

    session = run_session(
        article_text="Hello world.",
        revision_request="Make it shorter.",
        auto_accept=True,
        workdir=tmp_path,
        client=client,
        model="test-model",
    )
    assert session is not None
    assert session.article_text == "Hello world."


def test_run_session_lead_agent_called(tmp_path):
    from main import run_session

    client = MagicMock()
    client.messages.create.return_value = _text_response("Done.")

    run_session(
        article_text="Test article.",
        revision_request="Fix grammar.",
        auto_accept=True,
        workdir=tmp_path,
        client=client,
        model="test-model",
    )
    assert client.messages.create.called


def test_run_session_creates_tasks_dir(tmp_path):
    from main import run_session

    client = MagicMock()
    client.messages.create.return_value = _text_response("Done.")

    run_session(
        article_text="Article.",
        revision_request="Edit it.",
        auto_accept=True,
        workdir=tmp_path,
        client=client,
        model="test-model",
    )
    assert (tmp_path / ".tasks").exists()
