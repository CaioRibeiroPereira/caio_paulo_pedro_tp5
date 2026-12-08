import asyncio

from agents import set_tracing_disabled
from agents.testing import ScriptedModel, assistant_message, function_call

from agent import customer_support_agent
from agent.tool_behavior_demo import (
    MENSAGEM_COM_PEDIDO,
    MENSAGEM_SEM_PEDIDO,
    construir_variante,
    executar,
)


CLASSIFICACAO = {"intent": "Billing inquiry", "probability": 0.61}


async def _classify_text_falso(text, **_):
    return CLASSIFICACAO


def _modelo_que_classifica(resposta_final: str) -> ScriptedModel:
    return ScriptedModel(
        [
            [function_call("classify_intent", {"text": MENSAGEM_COM_PEDIDO}, call_id="call-1")],
            [assistant_message(resposta_final)],
        ]
    )


def _rodar(agent, mensagem):
    set_tracing_disabled(True)
    return asyncio.run(executar(agent, "cenario", mensagem))


def test_stop_on_first_tool_ends_cycle_after_classification(monkeypatch):
    monkeypatch.setattr(customer_support_agent, "classify_text", _classify_text_falso)
    modelo = _modelo_que_classifica("esta resposta não deveria aparecer")

    observado = _rodar(
        construir_variante(modelo, tool_use_behavior="stop_on_first_tool"),
        MENSAGEM_COM_PEDIDO,
    )

    assert observado.chamadas_ao_modelo == 1
    assert observado.ferramentas_chamadas == ["classify_intent"]
    assert observado.saida_final == str(CLASSIFICACAO)


def test_run_llm_again_sends_tool_result_back_to_model(monkeypatch):
    monkeypatch.setattr(customer_support_agent, "classify_text", _classify_text_falso)
    modelo = _modelo_que_classifica("Entendi sua cobrança duplicada.")

    observado = _rodar(construir_variante(modelo), MENSAGEM_COM_PEDIDO)

    assert observado.chamadas_ao_modelo == 2
    assert observado.ferramentas_chamadas == ["classify_intent"]
    assert observado.saida_final == "Entendi sua cobrança duplicada."


def test_without_tool_choice_model_can_answer_without_tools():
    modelo = ScriptedModel([[assistant_message("Até mais!")]])

    observado = _rodar(construir_variante(modelo, tool_choice=None), MENSAGEM_SEM_PEDIDO)

    assert observado.chamadas_ao_modelo == 1
    assert observado.ferramentas_chamadas == []
    assert modelo.calls[0].model_settings.tool_choice is None


def test_forced_tool_choice_reaches_model_and_is_reset_after_tool_use(monkeypatch):
    monkeypatch.setattr(customer_support_agent, "classify_text", _classify_text_falso)
    modelo = _modelo_que_classifica("Até mais!")

    observado = _rodar(
        construir_variante(modelo, tool_choice="classify_intent"),
        MENSAGEM_SEM_PEDIDO,
    )

    assert modelo.calls[0].model_settings.tool_choice == "classify_intent"
    assert modelo.calls[1].model_settings.tool_choice != "classify_intent"
    assert observado.ferramentas_chamadas == ["classify_intent"]
    assert observado.chamadas_ao_modelo == 2
