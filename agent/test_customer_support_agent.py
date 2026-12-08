import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from agents import SQLiteSession
from pydantic import ValidationError

from agent import customer_support_agent
from agent.customer_support_agent import (
    AgentSettings,
    BuscarPredicaoInput,
    ClassificationAPIError,
    build_agent,
    buscar_predicao,
    classify_text,
    run_demo,
)


def test_classify_text_authenticates_and_calls_classify():
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/auth/signin":
            return httpx.Response(
                200,
                json={"access_token": "jwt-de-teste", "token_type": "bearer"},
            )
        if request.url.path == "/classify":
            assert request.headers["authorization"] == "Bearer jwt-de-teste"
            return httpx.Response(
                200,
                json={"intent": "Billing inquiry", "probability": 0.61},
            )
        return httpx.Response(404)

    settings = AgentSettings(
        api_url="http://api.test",
        api_username="alice",
        api_password="alice123",
        api_token=None,
        gemini_api_key="chave-de-teste",
        gemini_model="modelo-de-teste",
    )
    client = httpx.AsyncClient(
        base_url=settings.api_url,
        transport=httpx.MockTransport(handler),
    )

    async def exercise():
        try:
            return await classify_text(
                "Fui cobrado duas vezes.", settings=settings, client=client
            )
        finally:
            await client.aclose()

    result = asyncio.run(exercise())

    assert result == {"intent": "Billing inquiry", "probability": 0.61}
    assert [request.url.path for request in requests] == [
        "/auth/signin",
        "/classify",
    ]


def test_classify_text_accepts_preconfigured_token():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/classify"
        assert request.headers["authorization"] == "Bearer token-pronto"
        return httpx.Response(
            200,
            json={"intent": "Technical issue", "probability": 0.55},
        )

    settings = AgentSettings(
        api_url="http://api.test",
        api_username="unused",
        api_password="unused",
        api_token="token-pronto",
        gemini_api_key="chave-de-teste",
        gemini_model="modelo-de-teste",
    )
    client = httpx.AsyncClient(
        base_url=settings.api_url,
        transport=httpx.MockTransport(handler),
    )

    async def exercise():
        try:
            return await classify_text("O aplicativo não abre.", settings=settings, client=client)
        finally:
            await client.aclose()

    result = asyncio.run(exercise())
    assert result["intent"] == "Technical issue"


def test_empty_text_is_rejected_before_http_call():
    try:
        asyncio.run(classify_text("   "))
    except ValueError as exc:
        assert "não pode ser vazio" in str(exc)
    else:
        raise AssertionError("Era esperado ValueError para texto vazio")


def test_demo_runs_three_turns_with_same_session(monkeypatch, tmp_path):
    calls = []

    async def fake_run(agent, message, *, session):
        calls.append((agent, message, session))
        return SimpleNamespace(final_output=f"Resposta para: {message}")

    monkeypatch.setattr(
        "agent.customer_support_agent.Runner.run",
        fake_run,
    )
    transcript_path = tmp_path / "conversation.json"
    messages = ["Turno 1", "Turno 2", "Turno 3"]
    settings = AgentSettings(
        api_url="http://api.test",
        api_username="unused",
        api_password="unused",
        api_token="token-pronto",
        gemini_api_key="chave-de-teste",
        gemini_model="modelo-de-teste",
    )

    transcript = asyncio.run(
        run_demo(
            messages,
            transcript_path=transcript_path,
            settings=settings,
            db_path=tmp_path / "sessao.db",
        )
    )

    assert len(calls) == 3
    assert calls[0][2] is calls[1][2] is calls[2][2]
    assert [item["user"] for item in transcript] == messages
    assert json.loads(transcript_path.read_text(encoding="utf-8")) == transcript


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}

    @property
    def ok(self) -> bool:
        return self.status_code < 400

    def json(self) -> dict:
        return self._payload


def _settings_sem_token() -> AgentSettings:
    return AgentSettings(
        api_url="http://api.test",
        api_username="alice",
        api_password="alice123",
        api_token=None,
        gemini_api_key="chave-de-teste",
        gemini_model="modelo-de-teste",
    )


def _fake_session_factory(calls: list, get_response: _FakeResponse):
    class FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def post(self, url, json, timeout):
            calls.append(("POST", url, json))
            return _FakeResponse(200, {"access_token": "jwt-de-teste"})

        def get(self, url, headers, timeout):
            calls.append(("GET", url, headers))
            return get_response

    return FakeSession


def test_buscar_predicao_signs_in_and_returns_typed_prediction(monkeypatch):
    calls: list = []
    payload = {
        "id": 7,
        "text": "Quero cancelar minha assinatura.",
        "intent": "Cancellation request",
        "confidence": 0.83,
        "owner_id": 1,
        "created_at": "2026-12-01T10:00:00Z",
    }
    monkeypatch.setattr(
        customer_support_agent.requests,
        "Session",
        _fake_session_factory(calls, _FakeResponse(200, payload)),
    )

    resultado = customer_support_agent._buscar_predicao_sync(7, _settings_sem_token())

    assert resultado.id == 7
    assert resultado.intent == "Cancellation request"
    assert calls[0] == ("POST", "http://api.test/auth/signin", {"username": "alice", "password": "alice123"})
    assert calls[1] == ("GET", "http://api.test/predictions/7", {"Authorization": "Bearer jwt-de-teste"})


def test_buscar_predicao_reports_not_found_without_leaking_details(monkeypatch):
    calls: list = []
    monkeypatch.setattr(
        customer_support_agent.requests,
        "Session",
        _fake_session_factory(calls, _FakeResponse(404, {"detail": "Prediction não encontrada"})),
    )

    with pytest.raises(ClassificationAPIError, match="não encontrada"):
        customer_support_agent._buscar_predicao_sync(99, _settings_sem_token())


def test_buscar_predicao_input_rejects_extra_fields_and_non_positive_ids():
    with pytest.raises(ValidationError):
        BuscarPredicaoInput.model_validate({"prediction_id": 1, "campo_extra": "x"})
    with pytest.raises(ValidationError):
        BuscarPredicaoInput.model_validate({"prediction_id": 0})


def test_buscar_predicao_tool_exposes_typed_schema():
    schema = buscar_predicao.params_json_schema
    assert "prediction_id" in str(schema)
    assert "campo_extra" not in str(schema)


def _settings_com_modelo() -> AgentSettings:
    return AgentSettings(
        api_url="http://api.test",
        api_username="unused",
        api_password="unused",
        api_token="token-pronto",
        gemini_api_key="chave-de-teste",
        gemini_model="modelo-de-teste",
    )


def test_production_agent_declares_tool_use_behavior_and_tool_choice():
    agent = build_agent(_settings_com_modelo())

    assert agent.tool_use_behavior == "run_llm_again"
    assert agent.model_settings.tool_choice == "auto"
    assert [tool.name for tool in agent.tools] == ["classify_intent", "buscar_predicao"]


def test_session_history_persists_in_sqlite_file_across_instances(tmp_path):
    import asyncio as _asyncio

    db = tmp_path / "memoria.db"
    itens = [
        {"role": "user", "content": "Fui cobrado duas vezes."},
        {"role": "assistant", "content": "Vou verificar a cobrança."},
    ]

    async def escrever():
        await SQLiteSession("sessao-teste", db_path=db).add_items(itens)

    async def reabrir():
        return await SQLiteSession("sessao-teste", db_path=db).get_items()

    _asyncio.run(escrever())
    recuperados = _asyncio.run(reabrir())

    assert [item["content"] for item in recuperados] == [item["content"] for item in itens]
