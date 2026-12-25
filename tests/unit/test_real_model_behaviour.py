"""Regressions found by running the factory and pipeline against the real Gemini model."""

from __future__ import annotations

import httpx
import pytest

from app.config.llm_config import GeminiProvider
from app.rag.generation.citation_generator import build_citations
from app.rag.types import RetrievedChunk
from app.schemas.agent import AgentRequirements
from app.utils.exceptions import ProviderError
from tests.fixtures.agent_support import LEAD_REQ, build_agent_env, publish, say

OK = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}


def _provider(*responses, waits=None):
    queue = list(responses)

    def handler(req):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return GeminiProvider("k", "m", transport=httpx.MockTransport(handler), sleep=(waits if waits is not None else []).append)


def _limited(delay: str):
    return httpx.Response(429, json={"error": {"details": [{"retryDelay": delay}]}})


def test_rate_limit_and_timeout_are_retried():
    waits: list[float] = []
    llm = _provider(_limited("7s"), httpx.ReadTimeout("slow"), httpx.Response(200, json=OK), waits=waits)
    assert llm.complete("hi").text == "ok"
    assert waits == [7.0, 2.0]


@pytest.mark.parametrize("response", [_limited("50s"), httpx.Response(400, json={"error": {}})])
def test_long_waits_and_bad_requests_fail_at_once_as_provider_error(response):
    waits: list[float] = []
    with pytest.raises(ProviderError):
        _provider(response, waits=waits).complete("hi")
    assert waits == []


def test_stream_retries_before_the_first_byte():
    body = 'data: {"candidates": [{"content": {"parts": [{"text": "hi"}]}}]}\n\n'
    llm = _provider(httpx.Response(503), httpx.Response(200, text=body))
    assert "".join(c.text for c in llm.stream("x")) == "hi"


def _supported(answer: str, question: str) -> bool:
    chunk = RetrievedChunk(chunk_id="c", document_id="d", source_id="s", similarity=0.9, metadata={}, chunk_index=0, content_hash="h", knowledge_version=1,
                           text="Orders over fifty dollars ship free. Returns are accepted within thirty days.")
    return all(s.supported for s in build_citations(answer, [chunk], question).sentences)


def test_number_from_question_is_accepted_beside_a_sourced_number():
    assert _supported("No, you do not pay postage on an $80 order because orders over fifty dollars ship free [1].", "Do I pay postage on a $80 order?")


@pytest.mark.parametrize("answer", ["Yes, returns are accepted within 90 days [1].", "Orders over fifty dollars ship free in 2 days [1]."])
def test_unsourced_numbers_are_still_rejected(answer):
    assert not _supported(answer, "Can I return orders after 90 days?")


def test_lead_agent_works_when_the_model_names_fields_differently():
    ae = build_agent_env()
    req = {**LEAD_REQ, "inputRequirements": [
        {"name": "customer_name", "type": "string", "forIntents": ["become_lead"]},
        {"name": "customer_email", "type": "email", "forIntents": ["become_lead"]},
    ]}
    res = ae.pipeline.generate_agent(ae.tenant, AgentRequirements.model_validate(req))
    assert res.status == "READY", res.validation
    assert {s.name for s in res.spec.slots} == {"name", "email", "consent"}
    publish(ae, res.spec)
    msgs = say("I'd like a demo. I'm Dana Lee, dana@example.com", "May we store your details?", "yes")
    run = ae.pipeline.run_agent(ae.tenant, conversation_id="c", messages=msgs)
    assert run.status.value == "APPROVAL_REQUIRED", (run.status, run.errorCode)


def test_validator_rejects_a_tool_call_missing_required_inputs():
    ae = build_agent_env()
    spec = ae.pipeline.generate_agent(ae.tenant, AgentRequirements.model_validate(LEAD_REQ)).spec
    next(n for n in spec.workflow.nodes if n.type.value == "tool").inputMapping = {}
    _, report = ae.pipeline.validate_agent(ae.tenant, spec)
    assert "tool_inputs_missing" in {e.code for e in report.errors}
