# Agente de atendimento — OpenAI Agents SDK

O agente usa `Agent`, `Runner.run` e duas ferramentas `@function_tool`:

- `classify_intent`: envia a solicitação do cliente ao endpoint JWT-protegido `POST /classify`.
- `buscar_predicao`: consulta uma predição já registrada em `GET /predictions/{id}`, com
  entrada validada por um modelo Pydantic (`BuscarPredicaoInput`).

O histórico da conversa fica em uma `SQLiteSession` guardada no arquivo
`agent/memoria_atendimento.db`, que sobrevive entre execuções do Python. O `build_agent`
declara `tool_use_behavior="run_llm_again"` e `tool_choice="auto"`.

## Configuração

Na raiz do projeto:

```bash
cp .env.example .env
```

Edite `.env` e configure pelo menos:

```dotenv
GEMINI_API_KEY="chave-do-google-ai-studio"
GEMINI_MODEL="identificador-do-modelo"
AGENT_API_URL="http://127.0.0.1:8000"
AGENT_API_USERNAME="alice"
AGENT_API_PASSWORD="alice123"
```

Como alternativa ao usuário e senha, defina `AGENT_API_TOKEN` com um JWT válido.

O agente usa `AsyncOpenAI` com o endpoint compatível do Google
(`https://generativelanguage.googleapis.com/v1beta/openai/`) e entrega esse cliente
ao `OpenAIChatCompletionsModel`. O tracing da plataforma OpenAI é desabilitado, pois
esta configuração não utiliza `OPENAI_API_KEY`.

## Execução

No primeiro terminal, inicie a API:

```bash
source .venv/bin/activate
cd fastapi
uvicorn main:app --reload
```

No segundo terminal, a partir da raiz:

```bash
source .venv/bin/activate
python -m agent.customer_support_agent
```

O script executa três turnos usando a mesma sessão, grava o histórico em
`agent/memoria_atendimento.db` e salva a transcrição em `agent/conversation_demo.json`.

Para reabrir a mesma sessão em outra execução (memória persistente):

```bash
python -m agent.customer_support_agent --mensagem "Qual era o problema da cobrança que eu te falei?"
```

Para consultar uma predição pelo agente e diretamente na API:

```bash
python -m agent.demo_busca_predicao
```

Demonstração do comportamento de `tool_use_behavior` e `tool_choice`: ver
`agent/comportamento_tool_use.md`.

## Testes sem consumo da OpenAI API

```bash
.venv/bin/python -m pytest agent/test_customer_support_agent.py -v
```

Os testes usam transporte HTTP simulado e não consomem créditos nem exigem chave.
