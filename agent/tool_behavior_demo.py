"""Compara o ciclo do agente com e sem tool_use_behavior e tool_choice."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from agents import Agent, ModelSettings, Runner, ToolCallItem, set_tracing_disabled
from agents.models.interface import Model

from agent.customer_support_agent import (
    SYSTEM_PROMPT,
    buscar_predicao,
    build_agent,
    classify_intent,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTADOS_PATH = PROJECT_ROOT / "agent" / "tool_behavior_results.json"

MENSAGEM_COM_PEDIDO = "Fui cobrado duas vezes na minha fatura deste mês."
MENSAGEM_SEM_PEDIDO = "Obrigado, até mais!"

INSTRUCOES_NEUTRAS = (
    "Você é um assistente de atendimento ao cliente. Responda em português, de forma "
    "cordial e curta. Use ferramentas somente se forem necessárias."
)


@dataclass
class ExecucaoObservada:
    cenario: str
    chamadas_ao_modelo: int
    ferramentas_chamadas: list[str] = field(default_factory=list)
    saida_final: Any = None


def construir_variante(
    model: Model,
    *,
    tool_use_behavior: str = "run_llm_again",
    tool_choice: str | None = None,
    instructions: str = SYSTEM_PROMPT,
) -> Agent:
    return Agent(
        name="Agente de Atendimento ao Cliente",
        instructions=instructions,
        model=model,
        tools=[classify_intent, buscar_predicao],
        tool_use_behavior=tool_use_behavior,
        model_settings=ModelSettings(tool_choice=tool_choice),
    )


async def executar(agent: Agent, cenario: str, mensagem: str) -> ExecucaoObservada:
    resultado = await Runner.run(agent, mensagem)
    ferramentas = [
        item.raw_item.name for item in resultado.new_items if isinstance(item, ToolCallItem)
    ]
    return ExecucaoObservada(
        cenario=cenario,
        chamadas_ao_modelo=len(resultado.raw_responses),
        ferramentas_chamadas=ferramentas,
        saida_final=resultado.final_output,
    )


async def executar_demonstracao() -> list[ExecucaoObservada]:
    set_tracing_disabled(True)
    modelo = build_agent().model

    return [
        await executar(
            construir_variante(modelo, tool_use_behavior="run_llm_again"),
            "run_llm_again (padrão), mensagem com pedido",
            MENSAGEM_COM_PEDIDO,
        ),
        await executar(
            construir_variante(modelo, tool_use_behavior="stop_on_first_tool"),
            "stop_on_first_tool, mensagem com pedido",
            MENSAGEM_COM_PEDIDO,
        ),
        await executar(
            construir_variante(modelo, tool_choice=None, instructions=INSTRUCOES_NEUTRAS),
            "tool_choice automático, instruções neutras, mensagem sem pedido",
            MENSAGEM_SEM_PEDIDO,
        ),
        await executar(
            construir_variante(
                modelo, tool_choice="classify_intent", instructions=INSTRUCOES_NEUTRAS
            ),
            "tool_choice='classify_intent', instruções neutras, mensagem sem pedido",
            MENSAGEM_SEM_PEDIDO,
        ),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Demonstra tool_use_behavior e tool_choice com o modelo configurado."
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=RESULTADOS_PATH,
        help="Arquivo JSON com os resultados observados.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    execucoes = asyncio.run(executar_demonstracao())
    args.saida.write_text(
        json.dumps([asdict(execucao) for execucao in execucoes], ensure_ascii=False, indent=2, default=str)
        + "\n",
        encoding="utf-8",
    )
    for execucao in execucoes:
        print(f"[{execucao.cenario}]")
        print(f"  chamadas ao modelo: {execucao.chamadas_ao_modelo}")
        print(f"  ferramentas: {execucao.ferramentas_chamadas}")
        print(f"  saída final: {execucao.saida_final}\n")
    print(f"Resultados salvos em: {args.saida}")


if __name__ == "__main__":
    main()
