"""Offline tests: console output never shows API keys or provider account IDs."""

import io
import logging
import sys

import pytest

from research_agent.main import _configure_cli_logging, run_cli_session
from research_agent.redaction import redact

ORG = "org_01kabcdefghijk"
KEY = "gsk_live0123456789abcdef"
ERROR = f"Error code: 429 - Rate limit reached for organization `{ORG}` with key {KEY}"


@pytest.mark.parametrize("secret", [
    ORG, "org_kabcdefghijkmnpqrstvwx", "org-AbCdEf123456", "proj_AbCdEf123456", KEY, "tvly-dev-0123456789abcdef", "nvapi-0123456789abcdef",
    "AIzaSyA0123456789abcdefghijklmnopqrstuv", "sk-or-v1-0123456789abcdef",
])
def test_ids_and_key_shapes_are_removed(secret):
    assert redact(f"before {secret} after") == "before [removed] after"


def test_configured_keys_are_removed_whatever_they_look_like(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "plain-looking-value")
    assert redact("key=plain-looking-value.") == "key=[removed]."


@pytest.mark.parametrize("text", [
    "https://www.idc.com/getdoc.jsp?containerId=prUS53061925", "organization_support", "the org reported 17 million",
    "https://a.org/user-friendly-cars", "single_source [E11][E2]", "user_generated", "org_support", "project-based plans",
])
def test_ordinary_text_is_unchanged(text):
    assert redact(text) == text


@pytest.fixture
def console(monkeypatch):
    """Return the text that the CLI's own log handler writes."""
    logger = logging.getLogger("research_agent")
    before = (logger.level, list(logger.handlers))
    logger.handlers.clear()
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    _configure_cli_logging()
    yield stream
    logger.setLevel(before[0])
    logger.handlers[:] = before[1]


def test_log_messages_arguments_and_tracebacks_are_redacted(console):
    log = logging.getLogger("research_agent.nodes.planner")
    log.warning("failed: %s", RuntimeError(ERROR))
    try:
        raise ValueError(ERROR)
    except ValueError:
        log.exception("attempt failed")
    text = console.getvalue()
    assert "Rate limit reached" in text and "Traceback" in text
    assert ORG not in text and KEY not in text


def test_the_pipeline_error_shown_to_the_user_is_redacted(monkeypatch, capsys):
    class _App:
        def invoke(self, *_args, **_kwargs):
            raise RuntimeError(ERROR)

    answers = iter(["a question", "exit"])
    run_cli_session(app=_App(), input_fn=lambda _prompt="": next(answers))
    captured = capsys.readouterr()
    assert "Rate limit reached" in captured.err
    assert ORG not in captured.err + captured.out and KEY not in captured.err + captured.out
