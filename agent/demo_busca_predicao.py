"""Consulta uma predição real na API local, direto e pelo agente."""

import asyncio

from agents import Runner, ToolCallItem

from agent.customer_support_agent import AgentSettings, _buscar_predicao_sync, build_agent


PREDICAO_ID = 1
MENSAGEM = f"Pode consultar a predição de id {PREDICAO_ID} para mim?"


def main() -> None:
    settings = AgentSettings.from_env()

    direta = _buscar_predicao_sync(PREDICAO_ID, settings)
    print("Consulta direta à API:")
    print(direta.model_dump_json(indent=2))

    resultado = asyncio.run(Runner.run(build_agent(settings), MENSAGEM))
    ferramentas = [
        item.raw_item.name for item in resultado.new_items if isinstance(item, ToolCallItem)
    ]
    print("\nConsulta pelo agente:")
    print(f"  ferramentas chamadas: {ferramentas}")
    print(f"  resposta final: {resultado.final_output}")


if __name__ == "__main__":
    main()
