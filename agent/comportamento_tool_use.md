# Comportamento do agente: `tool_use_behavior` e `tool_choice`

Demonstração executada com o modelo Gemini (`gemini-3.5-flash-lite`) pelo script `agent/tool_behavior_demo.py`, com a API FastAPI local em execução. Os resultados brutos estão em `agent/tool_behavior_results.json`.

## Resultados observados

| Cenário | Configuração | Chamadas ao modelo | Ferramentas executadas | Saída final |
|---|---|---|---|---|
| 1 | `tool_use_behavior="run_llm_again"` (padrão), mensagem com pedido | 2 | `classify_intent` | Texto em português, explicando a classificação incerta |
| 2 | `tool_use_behavior="stop_on_first_tool"`, mensagem com pedido | 1 | `classify_intent` | Dicionário da ferramenta: `{'intent': 'Cancellation request', 'probability': 0.2702}` |
| 3 | `tool_choice=None` (automático), instruções neutras, mensagem sem pedido | 1 | nenhuma | Despedida em texto |
| 4 | `tool_choice="classify_intent"`, instruções neutras, mensagem sem pedido | 2 | `classify_intent` | Despedida em texto, depois da chamada à ferramenta |

## Diferença com e sem cada configuração

**`tool_use_behavior`**

- Sem a configuração (`run_llm_again`): o resultado da ferramenta volta para o modelo, que gera a resposta final em linguagem natural. No cenário 1 foram 2 chamadas ao modelo.
- Com `stop_on_first_tool`: a saída da primeira ferramenta vira a resposta final e o ciclo termina sem nova chamada ao modelo. No cenário 2 foi 1 chamada. A saída é o retorno bruto da ferramenta, convertido em string pelo SDK, e não uma frase para o cliente.

**`tool_choice`**

- Sem `tool_choice` (automático): o modelo decide se usa ferramentas. Com instruções neutras, respondeu diretamente sem classificar (cenário 3).
- Com `tool_choice="classify_intent"`: o modelo foi obrigado a chamar a ferramenta antes de responder (cenário 4). A chamada foi feita mesmo em uma mensagem sem pedido de classificação.
- Depois que a ferramenta é usada, o SDK reseta o `tool_choice` para automático por padrão (`reset_tool_choice=True`). Sem esse reset, o modelo continuaria obrigado a chamar a mesma ferramenta em toda rodada e o ciclo não terminaria. Nos testes offline isso aparece na segunda chamada ao modelo, que não recebe mais `tool_choice="classify_intent"`.

## Observações sobre o experimento

- O `SYSTEM_PROMPT` do agente manda usar `classify_intent` em toda mensagem. Por isso a primeira versão do experimento, com o prompt de produção nos cenários 3 e 4, não isolou o efeito do `tool_choice`: o modelo chamou a ferramenta mesmo no modo automático. Os cenários 3 e 4 usam instruções neutras para medir só a configuração.
- Os resultados vêm de uma execução única. O modelo não é determinístico, então a redação das respostas pode variar entre execuções. A quantidade de chamadas e as ferramentas usadas são o que deve se repetir.
- O modelo `gemini-2.5-flash` retornou 404 ("no longer available to new users"), por isso a demonstração usa `gemini-3.5-flash-lite`.
- Nos testes automatizados (`agent/test_tool_behavior_demo.py`) o modelo é simulado com `ScriptedModel`, do próprio SDK. Eles verificam a lógica de parada, a contagem de chamadas e o envio e reset do `tool_choice`, sem depender da rede.
